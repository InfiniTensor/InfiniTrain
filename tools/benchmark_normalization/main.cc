#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <string_view>
#include <vector>

#include <cuda_runtime_api.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/tensor.h"

namespace {

using namespace infini_train;

constexpr int64_t kBatch = 80;
constexpr int64_t kSequence = 64;
constexpr int64_t kRows = kBatch * kSequence;
constexpr int64_t kWidth = 2048;
constexpr int64_t kPadding = 32;
constexpr auto kDtype = DataType::kFLOAT32;
constexpr float kEpsilon = 1e-5f;
constexpr int kWarmup = 5;
constexpr int kSamples = 31;

void Measure(std::string_view name, nn::Module &norm, Device device,
             bool padded) {
  const int64_t offset = padded ? kPadding : 0;
  const int64_t row_width = kWidth + offset;
  std::vector<float> values(kRows * row_width, 0.0f);
  std::vector<float> gradient(kRows * kWidth);
  for (int64_t row = 0; row < kRows; ++row) {
    for (int64_t column = 0; column < kWidth; ++column) {
      const int64_t index = row * kWidth + column;
      values[row * row_width + offset + column] =
          static_cast<float>(index % 31 - 15) * 0.0625f;
      gradient[index] = static_cast<float>(index % 17 - 8) * 0.125f;
    }
  }
  auto base = std::make_shared<Tensor>(
      values.data(), std::vector<int64_t>{kBatch, kSequence, row_width}, kDtype,
      device);
  base->set_requires_grad(true);
  auto upstream = std::make_shared<Tensor>(
      gradient.data(), std::vector<int64_t>{kBatch, kSequence, kWidth}, kDtype,
      device);
  const auto parameters = norm.Parameters();

  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto *stream = impl->GetStream(device);
  auto make_event = [impl] {
    core::Event *event = nullptr;
    impl->EventCreate(&event);
    auto destroy = [impl](core::Event *event) { impl->EventDestroy(event); };
    return std::unique_ptr<core::Event, decltype(destroy)>(event, destroy);
  };
  auto start = make_event(), middle = make_event(), end = make_event();
  std::array<float, kSamples> forward_ms, backward_ms, total_ms;
  bool input_contiguous = false;
  for (int i = 0; i < kWarmup + kSamples; ++i) {
    base->ZeroGrad();
    for (const auto &parameter : parameters) {
      parameter->ZeroGrad();
    }

    // Include the slice and its gradient in the padded-input workload.
    impl->EventRecord(start.get(), stream);
    auto input = padded ? base->Slice(-1, offset, row_width, 1) : base;
    auto output = norm({input})[0];
    impl->EventRecord(middle.get(), stream);
    output->Backward(upstream);
    impl->EventRecord(end.get(), stream);
    CHECK(impl->EventSynchronize(end.get()) == core::RuntimeStatus::kSuccess);
    CHECK(base->grad() != nullptr);
    input_contiguous = input->IsContiguous();
    if (i >= kWarmup) {
      const int sample = i - kWarmup;
      forward_ms[sample] = impl->EventElapsedTime(start.get(), middle.get());
      backward_ms[sample] = impl->EventElapsedTime(middle.get(), end.get());
      total_ms[sample] = impl->EventElapsedTime(start.get(), end.get());
    }
  }

  auto median = [](auto &samples) {
    std::sort(samples.begin(), samples.end());
    return samples[kSamples / 2];
  };
  std::cout << name << " layout=" << (padded ? "padded" : "contiguous")
            << " input_contiguous=" << input_contiguous
            << " samples=" << kSamples << " forward_ms=" << median(forward_ms)
            << " backward_ms=" << median(backward_ms)
            << " total_ms=" << median(total_ms) << '\n';
}

}  // namespace

int main(int, char **argv) {
  google::InitGoogleLogging(argv[0]);
  nn::parallel::global::InitAllEnv(/*nthread_per_process=*/1);
  const Device device(Device::DeviceType::kCUDA, 0);
  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  impl->GetStream(device);

  // Keep a small, identical allocation cache for the two benchmark binaries.
  cudaMemPool_t pool;
  CUDA_CHECK(cudaDeviceGetDefaultMemPool(&pool, device.index()));
  uint64_t threshold = uint64_t{1024} * 1024 * 1024;
  CUDA_CHECK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold,
                                     &threshold));
  CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReleaseThreshold,
                                     &threshold));
  std::cout << "shape=[" << kBatch << ',' << kSequence << ',' << kWidth
            << "] dtype=fp32 row_padding=" << kPadding << " warmup=" << kWarmup
            << " pool_threshold_bytes=" << threshold << std::endl;

  auto layer_norm = std::make_shared<nn::LayerNorm>(
      std::vector<int64_t>{kWidth}, kEpsilon, device);
  auto rms_norm = std::make_shared<nn::RMSNorm>(kWidth, kEpsilon, device);
  for (bool padded : {false, true}) {
    Measure("LayerNorm", *layer_norm, device, padded);
    Measure("RMSNorm", *rms_norm, device, padded);
  }
}
