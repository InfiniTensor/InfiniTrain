#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/vision.h"
#include "infini_train/include/tensor.h"

using namespace infini_train;

static std::vector<float> ReadBin(const std::string &path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    std::cerr << "Failed to open " << path << "\n";
    std::exit(2);
  }
  ifs.seekg(0, std::ios::end);
  size_t bytes = static_cast<size_t>(ifs.tellg());
  ifs.seekg(0, std::ios::beg);
  std::vector<float> buf(bytes / sizeof(float));
  ifs.read(reinterpret_cast<char *>(buf.data()), bytes);
  return buf;
}

static std::shared_ptr<Tensor> Make(const std::vector<float> &v,
                                    const std::vector<int64_t> &dims,
                                    const Device &dev, bool req_grad = false) {
  auto cpu_t =
      std::make_shared<Tensor>(v.data(), dims, DataType::kFLOAT32, Device());
  auto t = dev.IsCPU() ? cpu_t : std::make_shared<Tensor>(cpu_t->To(dev));
  if (req_grad) {
    t->RequiresGrad();
  }
  return t;
}

static void Report(const std::string &name, const std::shared_ptr<Tensor> &got,
                   const std::vector<float> &ref, double abs_tol,
                   int &failures) {
  auto host = got->GetDevice().IsCPU()
                  ? got
                  : std::make_shared<Tensor>(got->To(Device()));
  const float *g = static_cast<const float *>(host->DataPtr());
  if (host->NumElements() != ref.size()) {
    std::cout << "FAIL " << name << " size mismatch\n";
    failures++;
    return;
  }
  double max_abs = 0.0, num = 0.0, den = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    double d =
        std::abs(static_cast<double>(g[i]) - static_cast<double>(ref[i]));
    if (d > max_abs) max_abs = d;
    num += d * d;
    den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
  }
  double rel_l2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
  bool ok = max_abs <= abs_tol;
  if (!ok) failures++;
  std::cout << (ok ? "PASS " : "FAIL ") << name << " max_abs=" << max_abs
            << " rel_l2=" << rel_l2 << "\n";
}

int main(int argc, char **argv) {
  std::string dir = argc > 1 ? argv[1] : ".";
  bool use_cuda = (argc > 2 && std::string(argv[2]) == "--cuda");
  Device dev = use_cuda ? Device(Device::DeviceType::kCUDA, 0) : Device();
  std::cout << "DEVICE=" << dev.ToString() << "\n";
  int fails = 0;
  const double conv_tol = use_cuda ? 1e-3 : 1e-4;
  const double bn_tol = 1e-5;

  // 1. Conv2d standard 3x3 s1 p1 bias=True
  {
    auto x = Make(ReadBin(dir + "/conv_std_x.bin"), {2, 3, 8, 8}, dev, true);
    auto conv = std::make_shared<nn::Conv2d>(3, 4, 3, 1, 1, 1, true, dev);
    conv->parameter("weight")->CopyFrom(
        *Make(ReadBin(dir + "/conv_std_w.bin"), {4, 3, 3, 3}, dev));
    conv->parameter("bias")->CopyFrom(
        *Make(ReadBin(dir + "/conv_std_b.bin"), {4}, dev));
    auto y = (*conv)({x})[0];
    Report("conv_std.fwd", y, ReadBin(dir + "/conv_std_y.bin"), conv_tol,
           fails);
    y->Backward(Make(ReadBin(dir + "/conv_std_dy.bin"), {2, 4, 8, 8}, dev));
    Report("conv_std.dx", x->grad(), ReadBin(dir + "/conv_std_dx.bin"),
           conv_tol, fails);
    Report("conv_std.dw", conv->parameter("weight")->grad(),
           ReadBin(dir + "/conv_std_dw.bin"), conv_tol, fails);
    Report("conv_std.db", conv->parameter("bias")->grad(),
           ReadBin(dir + "/conv_std_db.bin"), conv_tol, fails);
  }

  // 2. Conv2d 1x1 pointwise s2 p0 bias=False
  {
    auto x = Make(ReadBin(dir + "/conv_pw_x.bin"), {2, 4, 8, 8}, dev, true);
    auto conv = std::make_shared<nn::Conv2d>(4, 6, 1, 2, 0, 1, false, dev);
    conv->parameter("weight")->CopyFrom(
        *Make(ReadBin(dir + "/conv_pw_w.bin"), {6, 4, 1, 1}, dev));
    auto y = (*conv)({x})[0];
    Report("conv_1x1.fwd", y, ReadBin(dir + "/conv_pw_y.bin"), conv_tol, fails);
    y->Backward(Make(ReadBin(dir + "/conv_pw_dy.bin"), {2, 6, 4, 4}, dev));
    Report("conv_1x1.dx", x->grad(), ReadBin(dir + "/conv_pw_dx.bin"), conv_tol,
           fails);
    Report("conv_1x1.dw", conv->parameter("weight")->grad(),
           ReadBin(dir + "/conv_pw_dw.bin"), conv_tol, fails);
  }

  // 3. Conv2d depthwise 3x3 s1 p1 groups=C bias=True
  {
    auto x = Make(ReadBin(dir + "/conv_dw_x.bin"), {2, 4, 8, 8}, dev, true);
    auto conv = std::make_shared<nn::Conv2d>(4, 4, 3, 1, 1, 4, true, dev);
    conv->parameter("weight")->CopyFrom(
        *Make(ReadBin(dir + "/conv_dw_w.bin"), {4, 1, 3, 3}, dev));
    conv->parameter("bias")->CopyFrom(
        *Make(ReadBin(dir + "/conv_dw_b.bin"), {4}, dev));
    auto y = (*conv)({x})[0];
    Report("conv_dw.fwd", y, ReadBin(dir + "/conv_dw_y.bin"), conv_tol, fails);
    y->Backward(Make(ReadBin(dir + "/conv_dw_dy.bin"), {2, 4, 8, 8}, dev));
    Report("conv_dw.dx", x->grad(), ReadBin(dir + "/conv_dw_dx.bin"), conv_tol,
           fails);
    Report("conv_dw.dw", conv->parameter("weight")->grad(),
           ReadBin(dir + "/conv_dw_dw.bin"), conv_tol, fails);
    Report("conv_dw.db", conv->parameter("bias")->grad(),
           ReadBin(dir + "/conv_dw_db.bin"), conv_tol, fails);
  }

  // 4. BatchNorm2d train + eval + running stats
  {
    auto bn = std::make_shared<nn::BatchNorm2d>(4, 1e-5f, 0.1f, dev);
    bn->parameter("weight")->CopyFrom(
        *Make(ReadBin(dir + "/bn_w.bin"), {4}, dev));
    bn->parameter("bias")->CopyFrom(
        *Make(ReadBin(dir + "/bn_b.bin"), {4}, dev));
    auto x = Make(ReadBin(dir + "/bn_x.bin"), {2, 4, 6, 6}, dev, true);
    auto y = (*bn)({x})[0];
    Report("bn_train.fwd", y, ReadBin(dir + "/bn_y.bin"), bn_tol, fails);
    Report("bn_train.running_mean", bn->buffer("running_mean"),
           ReadBin(dir + "/bn_rm.bin"), bn_tol, fails);
    Report("bn_train.running_var", bn->buffer("running_var"),
           ReadBin(dir + "/bn_rv.bin"), bn_tol, fails);
    y->Backward(Make(ReadBin(dir + "/bn_dy.bin"), {2, 4, 6, 6}, dev));
    Report("bn_train.dx", x->grad(), ReadBin(dir + "/bn_dx.bin"), bn_tol,
           fails);
    Report("bn_train.dw", bn->parameter("weight")->grad(),
           ReadBin(dir + "/bn_dw.bin"), bn_tol, fails);
    Report("bn_train.db", bn->parameter("bias")->grad(),
           ReadBin(dir + "/bn_db.bin"), bn_tol, fails);

    bn->Eval();
    auto x2 = Make(ReadBin(dir + "/bn_x.bin"), {2, 4, 6, 6}, dev, false);
    auto y_eval = (*bn)({x2})[0];
    Report("bn_eval.fwd", y_eval, ReadBin(dir + "/bn_eval_y.bin"), bn_tol,
           fails);
  }

  // 5. MaxPool2d 2x2 s2
  {
    auto x = Make(ReadBin(dir + "/mp_x.bin"), {2, 3, 8, 8}, dev, true);
    auto mp = std::make_shared<nn::MaxPool2d>(2, 2, 0);
    auto y = (*mp)({x})[0];
    Report("maxpool.fwd", y, ReadBin(dir + "/mp_y.bin"), 1e-6, fails);
    y->Backward(Make(ReadBin(dir + "/mp_dy.bin"), {2, 3, 4, 4}, dev));
    Report("maxpool.dx", x->grad(), ReadBin(dir + "/mp_dx.bin"), 1e-6, fails);
  }

  // 6. AdaptiveAvgPool2d 1x1
  {
    auto x = Make(ReadBin(dir + "/gap_x.bin"), {2, 3, 7, 7}, dev, true);
    auto gap = std::make_shared<nn::AdaptiveAvgPool2d>(1);
    auto y = (*gap)({x})[0];
    Report("aap_1x1.fwd", y, ReadBin(dir + "/gap_y.bin"), 1e-6, fails);
    y->Backward(Make(ReadBin(dir + "/gap_dy.bin"), {2, 3, 1, 1}, dev));
    Report("aap_1x1.dx", x->grad(), ReadBin(dir + "/gap_dx.bin"), 1e-6, fails);
  }

  // 7. ReLU6
  {
    auto x = Make(ReadBin(dir + "/relu6_x.bin"), {2, 4, 5, 5}, dev, true);
    auto r = std::make_shared<nn::ReLU6>();
    auto y = (*r)({x})[0];
    Report("relu6.fwd", y, ReadBin(dir + "/relu6_y.bin"), 1e-6, fails);
    y->Backward(Make(ReadBin(dir + "/relu6_dy.bin"), {2, 4, 5, 5}, dev));
    Report("relu6.dx", x->grad(), ReadBin(dir + "/relu6_dx.bin"), 1e-6, fails);
  }

  std::cout << "TOTAL_FAILS=" << fails << "\n";
  return fails == 0 ? 0 : 1;
}
