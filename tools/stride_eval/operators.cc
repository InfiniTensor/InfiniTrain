// Run unchanged on the upstream and candidate trees. A pipeline includes
// its source transformation so the upstream copy cost cannot disappear.
#include <chrono>
#include <cstdint>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <memory>
#include <ratio>
#include <string>
#include <vector>

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"
#include "infini_train/include/tensor.h"

#include <nvtx3/nvtx3.hpp>

namespace infini_train {
namespace {
using Ptr = std::shared_ptr<Tensor>;

void Run() {
  nn::parallel::ModelParallelConfig parallel;
  nn::parallel::global::GlobalEnv::Instance().Init(1, parallel);
  Device device(Device::DeviceType::kCUDA, 0);
  core::DeviceGuard guard(device);
  autograd::NoGradGuard no_grad;
  auto *runtime = core::GetDeviceGuardImpl(device.type());
  auto make = [&](const std::vector<int64_t> &shape) {
    auto t = std::make_shared<Tensor>(shape, DataType::kFLOAT32, device);
    t->Fill(0.125f);
    return t;
  };
  auto x = make({16, 64, 256}), padded = make({16, 64, 272});
  auto weight = make({256, 256}), bias = make({256});
  auto a = make({32, 64, 64}), b = make({32, 64, 64});
  nn::LayerNorm norm({256}, 1e-5f, device);
  nn::RMSNorm rms(256, 1e-5f, device);

  auto measure = [&](const std::string &name, const auto &call) {
    constexpr int count = 1024;
    for (int i = 0; i < 64; ++i) {
      call();
    }
    runtime->SynchronizeDevice(device);
    std::chrono::steady_clock::time_point start, end;
    {
      nvtx3::scoped_range range{name.c_str()};
      start = std::chrono::steady_clock::now();
      for (int i = 0; i < count; ++i) {
        call();
      }
      runtime->SynchronizeDevice(device);
      end = std::chrono::steady_clock::now();
    }
    const double us =
        std::chrono::duration<double, std::micro>(end - start).count() / count;
    std::cout << "operator," << name << "," << count << "," << us << std::endl;
  };
  std::cout << std::setprecision(10);
  measure("views",
          [&] { return padded->Slice(-1, 8, 264, 1)->Transpose(0, 1); });
  for (bool pitched : {false, true}) {
    const std::string group = pitched ? "pipeline/" : "dense/";
    auto input = [&]() -> Ptr {
      return pitched ? padded->Slice(-1, 8, 264, 1) : x;
    };
    measure(group + "neg", [&] { return input()->Neg(); });
    measure(group + "add_bias", [&] { return input()->Add(bias); });
    measure(group + "cast_bf16",
            [&] { return input()->To(DataType::kBFLOAT16); });
    measure(group + "fill", [&] { input()->Fill(0.125f); });
    measure(group + "linear", [&] {
      return std::make_shared<autograd::Linear>()->Apply(
          {input(), weight, bias});
    });
    measure(group + "layer_norm", [&] { return norm.Forward({input()}); });
    measure(group + "rms_norm", [&] { return rms.Forward({input()}); });
    measure(group + "bmm",
            [&] { return a->Matmul(pitched ? b->Transpose(1, 2) : b); });
  }
}
}  // namespace
}  // namespace infini_train

int main() { infini_train::Run(); }
