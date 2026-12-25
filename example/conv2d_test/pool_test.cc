// Alignment test for ReLU / ReLU6 / MaxPool2d / AdaptiveAvgPool2d.
// Loads PyTorch reference (.bin) and compares InfiniTrain forward + backward.
// Usage: ./pool_test <ref_dir> [--device cpu|cuda]
#include <stdint.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "gflags/gflags.h"
#include "glog/flags.h"
#include "glog/logging.h"

#include "infini_train/include/autograd/adaptiveavgpool2d.h"
#include "infini_train/include/autograd/maxpool2d.h"
#include "infini_train/include/autograd/relu.h"
#include "infini_train/include/autograd/relu6.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

DEFINE_string(device, "cpu", "device (cpu/cuda)");

using namespace infini_train;

namespace {

struct Summary {
  int passed_cases = 0, failed_cases = 0;
  int passed_checks = 0, failed_checks = 0;
  int case_start_failures = 0;

  void BeginCase() { case_start_failures = failed_checks; }
  void EndCase() {
    if (failed_checks == case_start_failures) {
      ++passed_cases;
    } else {
      ++failed_cases;
    }
  }
  void Record(bool ok) {
    if (ok) {
      ++passed_checks;
    } else {
      ++failed_checks;
    }
  }
  void Print(int cases_run) const {
    std::printf("\n=== %d cases run ===\n", cases_run);
    std::printf(
        "=== SUMMARY: %d passed, %d failed (checks: %d passed, %d failed) "
        "===\n",
        passed_cases, failed_cases, passed_checks, failed_checks);
  }
  int ExitCode() const { return failed_checks == 0 ? 0 : 1; }
};

Device ParseDevice(const std::string &name) {
  auto type = Device::ParseType(name);
  CHECK(type.has_value() && (*type == Device::DeviceType::kCPU ||
                             *type == Device::DeviceType::kCUDA))
      << "unsupported --device=" << name << " (use cpu or cuda)";
  return *type == Device::DeviceType::kCPU ? Device() : Device(*type, 0);
}

// CPU-only builds have no CUDA DeviceGuardImpl registered; treat that (and a
// driver reporting zero devices) as an automatic skip instead of an abort.
bool CudaUnavailable() {
  if (!core::DeviceGuardImplRegistry::Instance().Has(
          Device::DeviceType::kCUDA)) {
    return true;
  }
  // DeviceCount() calls cuDeviceGetCount (driver API), which needs cuInit.
  // Entering a CUDA DeviceGuard goes through cudaSetDevice (runtime API) and
  // performs that initialization implicitly.
  core::DeviceGuard guard(Device(Device::DeviceType::kCUDA, 0));
  return core::GetDeviceGuardImpl(Device::DeviceType::kCUDA)->DeviceCount() <=
         0;
}

std::vector<float> LoadBin(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  CHECK(f) << "cannot open " << path;
  f.seekg(0, std::ios::end);
  size_t bytes = f.tellg();
  f.seekg(0, std::ios::beg);
  std::vector<float> v(bytes / sizeof(float));
  f.read(reinterpret_cast<char *>(v.data()), bytes);
  return v;
}

std::shared_ptr<Tensor> MakeTensor(const std::vector<int64_t> &dims,
                                   const std::vector<float> &data,
                                   bool requires_grad, Device device) {
  auto t =
      std::make_shared<Tensor>(data.data(), dims, DataType::kFLOAT32, device);
  // H2D is async; the host-side `data` may be a temporary, so wait for the
  // copy before it can go out of scope (CPU impl is a no-op).
  core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
  if (requires_grad) {
    t = t->RequiresGrad();
  }
  return t;
}

// D2H copy + device sync before reading host memory, following
// tests/autograd/test_autograd_elementwise_backward.cc:33-37.
std::shared_ptr<Tensor> ToHost(const std::shared_ptr<Tensor> &t) {
  auto cpu = std::make_shared<Tensor>(t->To(Device()));
  core::GetDeviceGuardImpl(t->GetDevice().type())
      ->SynchronizeDevice(t->GetDevice());
  return cpu;
}

bool Compare(const std::string &tag, const float *a, const float *b, size_t n) {
  double max_abs = 0.0, sum_sq = 0.0, ref_sq = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
    sum_sq += d * d;
    ref_sq += (double)b[i] * (double)b[i];
  }
  double rel_l2 = std::sqrt(sum_sq) / (std::sqrt(ref_sq) + 1e-12);
  bool ok = (max_abs <= 1e-4) && (rel_l2 <= 1e-4);
  std::printf("  %-16s max_abs=%.3e  rel_l2=%.3e  %s\n", tag.c_str(), max_abs,
              rel_l2, ok ? "PASS" : "FAIL");
  return ok;
}

}  // namespace

int main(int argc, char **argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  FLAGS_logtostderr = true;
  google::InitGoogleLogging(argv[0]);
  CHECK_GE(argc, 2);
  std::string ref = argv[1];
  Device device = ParseDevice(FLAGS_device);
  std::printf("DEVICE=%s\n", device.IsCUDA() ? "cuda" : "cpu");
  if (device.IsCUDA() && CudaUnavailable()) {
    std::printf("SKIP=cuda backend or device unavailable\n");
    std::printf("=== SUMMARY: 0 passed, 0 failed (skipped) ===\n");
    return 0;
  }
  int cases = 0;
  Summary summary;

  // ---- ReLU ----
  {
    summary.BeginCase();
    std::printf("\n=== relu_basic (2,4,8,8) ===\n");
    auto x = MakeTensor({2, 4, 8, 8}, LoadBin(ref + "/relu_basic/input.bin"),
                        true, device);
    auto out = std::make_shared<autograd::ReLU>()->Apply({x})[0];
    auto ref_out = LoadBin(ref + "/relu_basic/output.bin");
    summary.Record(Compare("forward",
                           static_cast<float *>(ToHost(out)->DataPtr()),
                           ref_out.data(), ref_out.size()));
    std::vector<float> ones(out->NumElements(), 1.0f);
    out->Backward(MakeTensor(out->Dims(), ones, false, device));
    auto gi = x->grad();
    if (gi)
      summary.Record(Compare("grad_input",
                             static_cast<float *>(ToHost(gi)->DataPtr()),
                             LoadBin(ref + "/relu_basic/grad_input.bin").data(),
                             x->NumElements()));
    summary.EndCase();
    cases++;
  }

  // ---- ReLU6 ----
  {
    summary.BeginCase();
    std::printf("\n=== relu6_basic (2,4,8,8) ===\n");
    auto x = MakeTensor({2, 4, 8, 8}, LoadBin(ref + "/relu6_basic/input.bin"),
                        true, device);
    auto out = std::make_shared<autograd::ReLU6>()->Apply({x})[0];
    auto ref_out = LoadBin(ref + "/relu6_basic/output.bin");
    summary.Record(Compare("forward",
                           static_cast<float *>(ToHost(out)->DataPtr()),
                           ref_out.data(), ref_out.size()));
    std::vector<float> ones(out->NumElements(), 1.0f);
    out->Backward(MakeTensor(out->Dims(), ones, false, device));
    auto gi = x->grad();
    if (gi)
      summary.Record(
          Compare("grad_input", static_cast<float *>(ToHost(gi)->DataPtr()),
                  LoadBin(ref + "/relu6_basic/grad_input.bin").data(),
                  x->NumElements()));
    summary.EndCase();
    cases++;
  }

  // ---- MaxPool2d k=3 s=2 p=1 ----
  {
    summary.BeginCase();
    std::printf("\n=== maxpool2d_3x3_s2_p1 (2,4,9,9)->(2,4,5,5) ===\n");
    auto x = MakeTensor({2, 4, 9, 9},
                        LoadBin(ref + "/maxpool2d_3x3_s2_p1/input.bin"), true,
                        device);
    auto out =
        std::make_shared<autograd::MaxPool2d>(/*kH=*/3, /*kW=*/3,
                                              /*stride=*/2, /*padding=*/1)
            ->Apply({x})[0];
    auto ref_out = LoadBin(ref + "/maxpool2d_3x3_s2_p1/output.bin");
    summary.Record(Compare("forward",
                           static_cast<float *>(ToHost(out)->DataPtr()),
                           ref_out.data(), ref_out.size()));
    std::vector<float> ones(out->NumElements(), 1.0f);
    out->Backward(MakeTensor(out->Dims(), ones, false, device));
    auto gi = x->grad();
    if (gi)
      summary.Record(
          Compare("grad_input", static_cast<float *>(ToHost(gi)->DataPtr()),
                  LoadBin(ref + "/maxpool2d_3x3_s2_p1/grad_input.bin").data(),
                  x->NumElements()));
    summary.EndCase();
    cases++;
  }

  // ---- AdaptiveAvgPool2d output_size=1 ----
  {
    summary.BeginCase();
    std::printf("\n=== adaptiveavgpool2d_out1 (2,4,8,8)->(2,4,1,1) ===\n");
    auto x = MakeTensor({2, 4, 8, 8},
                        LoadBin(ref + "/adaptiveavgpool2d_out1/input.bin"),
                        true, device);
    auto out = std::make_shared<autograd::AdaptiveAvgPool2d>(/*output_size=*/1)
                   ->Apply({x})[0];
    auto ref_out = LoadBin(ref + "/adaptiveavgpool2d_out1/output.bin");
    summary.Record(Compare("forward",
                           static_cast<float *>(ToHost(out)->DataPtr()),
                           ref_out.data(), ref_out.size()));
    std::vector<float> ones(out->NumElements(), 1.0f);
    out->Backward(MakeTensor(out->Dims(), ones, false, device));
    auto gi = x->grad();
    if (gi)
      summary.Record(Compare(
          "grad_input", static_cast<float *>(ToHost(gi)->DataPtr()),
          LoadBin(ref + "/adaptiveavgpool2d_out1/grad_input.bin").data(),
          x->NumElements()));
    summary.EndCase();
    cases++;
  }

  summary.Print(cases);
  return summary.ExitCode();
}
