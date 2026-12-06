// Operator-level CUDA benchmark for the vision MVP ops.
// Calls the raw dispatcher/autograd ops (no autograd graph) and reports
// median milliseconds, matching the torch/tensorplay reference scripts.
// Build: linked against infini_train + cuda kernels (see CMakeLists bench
// target).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "infini_train/include/autograd/conv.h"
#include "infini_train/include/autograd/vision.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/tensor.h"

using infini_train::DataType;
using infini_train::Device;
using infini_train::Tensor;

namespace {

std::vector<std::shared_ptr<std::vector<float>>> g_keepalive;

std::shared_ptr<Tensor> MakeTensor(const std::vector<int64_t> &dims,
                                   const Device &device) {
  int64_t n = 1;
  for (auto d : dims) n *= d;
  auto buf = std::make_shared<std::vector<float>>(n, 0.1f);
  g_keepalive.push_back(buf);
  auto t =
      std::make_shared<Tensor>(buf->data(), dims, DataType::kFLOAT32, device);
  return t;
}

std::shared_ptr<Tensor> ReduceToScalar(std::shared_ptr<Tensor> t) {
  while (t->Dims().size() > 1) {
    t = t->Sum(0);
  }
  if (t->Dims().size() == 1) {
    t = t->Sum(0);
  }
  if (t->Dims().size() == 1) {
    t = t->Squeeze(0);
  }
  return t;
}

template <typename F>
double MedianMs(F &&fn, int warmup, int reps) {
  for (int i = 0; i < warmup; ++i) fn();
  cudaDeviceSynchronize();
  std::vector<double> samples;
  samples.reserve(reps);
  for (int i = 0; i < reps; ++i) {
    cudaDeviceSynchronize();
    auto t0 = std::chrono::high_resolution_clock::now();
    fn();
    cudaDeviceSynchronize();
    auto t1 = std::chrono::high_resolution_clock::now();
    samples.push_back(
        std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

void Line(const char *op, const std::string &name, const char *phase,
          double ms) {
  std::printf("infini,%s,%s,%s,1,%.4f\n", op, name.c_str(), phase, ms);
}

// ---- Conv cases (name,N,Cin,H,W,Cout,k,stride,pad,groups) ----
struct ConvCase {
  const char *name;
  int n, c, h, w, cout, k, stride, pad, groups;
};

void RunConv(const ConvCase &cc, const Device &dev) {
  auto x = MakeTensor({cc.n, cc.c, cc.h, cc.w}, dev);
  auto w = MakeTensor({cc.cout, cc.c / cc.groups, cc.k, cc.k}, dev);
  auto g =
      MakeTensor({cc.n, cc.cout, (cc.h + 2 * cc.pad - cc.k) / cc.stride + 1,
                  (cc.w + 2 * cc.pad - cc.k) / cc.stride + 1},
                 dev);
  std::vector<int64_t> xd = {cc.n, cc.c, cc.h, cc.w};
  std::vector<int64_t> wd = {cc.cout, cc.c / cc.groups, cc.k, cc.k};

  auto fwd = [&]() {
    auto y = infini_train::autograd::conv::Forward(x, w, nullptr, cc.stride,
                                                   cc.pad, 1, cc.groups);
  };
  Line("conv", cc.name, "fwd", MedianMs(fwd, 5, 30));

  auto fwd_bwd = [&]() {
    auto y = infini_train::autograd::conv::Forward(x, w, nullptr, cc.stride,
                                                   cc.pad, 1, cc.groups);
    infini_train::autograd::conv::BackwardInput(w, g, xd, cc.stride, cc.pad, 1,
                                                cc.groups);
    infini_train::autograd::conv::BackwardWeight(x, g, wd, cc.stride, cc.pad, 1,
                                                 cc.groups);
  };
  Line("conv", cc.name, "fwd+bwd", MedianMs(fwd_bwd, 5, 30));
}

void RunVision(const Device &dev) {
  // ReLU / ReLU6 on [128,64,32,32]
  {
    auto x = MakeTensor({128, 64, 32, 32}, dev);
    auto g = MakeTensor({128, 64, 32, 32}, dev);
    Line("relu", "128x64x32x32", "fwd",
         MedianMs([&] { infini_train::autograd::vision::ReluForward(x); }, 5,
                  30));
    Line("relu", "128x64x32x32", "bwd",
         MedianMs([&] { infini_train::autograd::vision::ReluBackward(g, x); },
                  5, 30));
    Line("relu6", "128x64x32x32", "fwd",
         MedianMs([&] { infini_train::autograd::vision::Relu6Forward(x); }, 5,
                  30));
    Line("relu6", "128x64x32x32", "bwd",
         MedianMs([&] { infini_train::autograd::vision::Relu6Backward(g, x); },
                  5, 30));
  }
  // MaxPool2d [128,64,32,32] k2 s2
  {
    auto x = MakeTensor({128, 64, 32, 32}, dev);
    Line("maxpool", "128x64x32x32", "fwd",
         MedianMs(
             [&] {
               infini_train::autograd::vision::MaxPool2dForward(x, 2, 2, 0);
             },
             5, 30));
  }
}

// ---- BatchNorm cases over the vision-model shapes ----
struct BnCase {
  const char *name;
  int n, c, h, w;
};

void RunBn(const Device &dev) {
  const std::vector<BnCase> cases = {
      {"res_64x32", 128, 64, 32, 32},   {"res_128x16", 128, 128, 16, 16},
      {"res_256x8", 128, 256, 8, 8},    {"res_512x4", 128, 512, 4, 4},
      {"mnet_96x16", 128, 96, 16, 16},  {"mnet_144x16", 128, 144, 16, 16},
      {"mnet_192x8", 128, 192, 8, 8},   {"mnet_240x8", 128, 240, 8, 8},
      {"mnet_320x4", 128, 320, 4, 4},   {"mnet_480x4", 128, 480, 4, 4},
      {"mnet_576x2", 128, 576, 2, 2},   {"mnet_960x2", 128, 960, 2, 2},
      {"mnet_1280x1", 128, 1280, 1, 1},
  };
  for (const auto &cc : cases) {
    auto x = MakeTensor({cc.n, cc.c, cc.h, cc.w}, dev);
    auto bn =
        std::make_shared<infini_train::nn::BatchNorm2d>(cc.c, 1e-5f, 0.1f, dev);
    Line("bn", cc.name, "fwd",
         MedianMs([&] { auto y = (*bn)({x})[0]; }, 10, 50));
    Line("bn", cc.name, "fwd+bwd",
         MedianMs(
             [&] {
               auto y = (*bn)({x})[0];
               ReduceToScalar(y)->Backward();
             },
             10, 50));
  }
}

void RunGeneral(const Device &dev) {
  // Linear: [4096,1024] x [1000,1024] + bias
  {
    auto x = MakeTensor({4096, 1024}, dev);
    auto lin =
        std::make_shared<infini_train::nn::Linear>(1024, 1000, true, dev);
    auto fwd = [&] { auto y = (*lin)({x})[0]; };
    Line("linear", "4096x1024x1000", "fwd", MedianMs(fwd, 5, 30));
    auto fwd_bwd = [&] {
      auto y = (*lin)({x})[0];
      ReduceToScalar(y)->Backward();
    };
    Line("linear", "4096x1024x1000", "fwd+bwd", MedianMs(fwd_bwd, 5, 30));
  }
  // BatchNorm2d training: [128,64,32,32]
  {
    auto x = MakeTensor({128, 64, 32, 32}, dev);
    auto bn =
        std::make_shared<infini_train::nn::BatchNorm2d>(64, 1e-5f, 0.1f, dev);
    auto fwd = [&] { auto y = (*bn)({x})[0]; };
    Line("bn", "128x64x32x32", "fwd", MedianMs(fwd, 5, 30));
    auto fwd_bwd = [&] {
      auto y = (*bn)({x})[0];
      ReduceToScalar(y)->Backward();
    };
    Line("bn", "128x64x32x32", "fwd+bwd", MedianMs(fwd_bwd, 5, 30));
  }
  // Add: [1024,4096] + [1024,4096]
  {
    auto a = MakeTensor({1024, 4096}, dev);
    auto b = MakeTensor({1024, 4096}, dev);
    auto g = MakeTensor({1024, 4096}, dev);
    std::vector<int64_t> d = {1024, 4096};
    Line("add", "1024x4096", "fwd",
         MedianMs(
             [&] {
               infini_train::Dispatcher::Instance()
                   .Call<std::shared_ptr<Tensor>>({dev.type(), "AddForward"}, a,
                                                  b);
             },
             5, 30));
    Line("add", "1024x4096", "fwd+bwd",
         MedianMs(
             [&] {
               infini_train::Dispatcher::Instance()
                   .Call<std::shared_ptr<Tensor>>({dev.type(), "AddForward"}, a,
                                                  b);
               infini_train::Dispatcher::Instance()
                   .Call<std::pair<std::shared_ptr<Tensor>,
                                   std::shared_ptr<Tensor>>>(
                       {dev.type(), "AddBackward"}, g, d, d);
             },
             5, 30));
  }
}

}  // namespace

int main(int argc, char **argv) {
  Device dev(Device::DeviceType::kCUDA, 0);
  const char *only = argc > 1 ? argv[1] : "all";

  if (std::string(only) == "all" || std::string(only) == "conv") {
    std::vector<ConvCase> cases = {
        {"resnet_stem", 128, 3, 32, 32, 64, 3, 1, 1, 1},
        {"resnet_l1a", 128, 64, 32, 32, 64, 3, 1, 1, 1},
        {"resnet_l2a", 128, 64, 16, 16, 128, 3, 2, 1, 1},
        {"resnet_l3a", 128, 128, 8, 8, 256, 3, 2, 1, 1},
        {"resnet_l4a", 128, 256, 4, 4, 512, 3, 2, 1, 1},
        {"mnet_dw1", 128, 32, 32, 32, 32, 3, 1, 1, 32},
        {"mnet_pw1", 128, 32, 32, 32, 96, 1, 1, 0, 1},
        {"mnet_dw2", 128, 96, 16, 16, 96, 3, 2, 1, 96},
        {"mnet_pw2", 128, 96, 16, 16, 144, 1, 1, 0, 1},
        {"mnet_dw3", 128, 144, 8, 8, 144, 3, 2, 1, 144},
    };
    for (auto &c : cases) RunConv(c, dev);
  }
  if (std::string(only) == "all" || std::string(only) == "vision") {
    RunVision(dev);
  }
  if (std::string(only) == "all" || std::string(only) == "general") {
    RunGeneral(dev);
  }
  if (std::string(only) == "bn") {
    RunBn(dev);
  }
  return 0;
}