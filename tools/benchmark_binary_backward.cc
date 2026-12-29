// cmake --build build-cuda --target benchmark_binary_backward
// Run with [fp32|bf16|fp16] [--trace]. The default pair (fp32, bf16) also
// works on the pre-FP16 baseline. Collect path traces separately from timings.
#include <stdlib.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace {
using infini_train::DataType;
using infini_train::Device;
using infini_train::Tensor;
namespace core = infini_train::core;
using Shape = std::vector<int64_t>;

struct Case {
  Shape a;
  Shape b;
};

const std::vector<Case> kCases = {
    {{2, 4, 32}, {2, 4, 32}},
    {{2, 4, 32}, {32}},
    {{2, 4, 32}, {2, 4, 1}},
    {{8, 128, 1024}, {8, 128, 1024}},
    {{8, 128, 1024}, {1024}},
    {{8, 128, 1024}, {128, 1024}},
    {{8, 128, 1024}, {8, 1, 1024}},
    {{8, 128, 1024}, {8, 128, 1}},
    {{8, 128, 64}, {64}},
    {{8, 128, 128}, {128}},
    {{32, 128, 128}, {128}},
    {{32, 128, 256}, {256}},
    {{32, 128, 512}, {512}},
    {{32, 128, 1024}, {1024}},
    {{128, 128, 64}, {64}},
    {{16, 16, 2048}, {2048}},
    {{16, 16, 4095}, {4095}},
    {{16, 16, 4096}, {4096}},
    {{16, 16, 4097}, {4097}},
    {{16, 16, 8192}, {8192}},
    {{512, 8192}, {8192}},
    {{64, 768, 1024}, {1024}},
    {{64, 256, 4096}, {256, 4096}},
    {{64, 256, 4096}, {64, 1, 4096}},
    {{64, 256, 4096}, {64, 256, 1}},
};

std::string FormatShape(const Shape &shape) {
  std::string result;
  for (auto d : shape) {
    if (!result.empty()) {
      result += 'x';
    }
    result += std::to_string(d);
  }
  return result;
}

float FirstValue(const Tensor &gradient) {
  auto first = std::make_shared<Tensor>(gradient, 0, Shape{1});
  auto host = first->To(DataType::kFLOAT32).To(Device());
  const auto device = gradient.GetDevice();
  auto *impl = core::GetDeviceGuardImpl(device.type());
  impl->SynchronizeStream(impl->GetStream(device));
  return *static_cast<const float *>(host.DataPtr());
}

void Benchmark(const Case &shape, DataType dtype, bool trace) {
  const Device device(Device::DeviceType::kCUDA, 0);
  const auto label = infini_train::kDataTypeToDesc.at(dtype) + "," +
                     FormatShape(shape.a) + "," + FormatShape(shape.b);
  auto a = std::make_shared<Tensor>(shape.a, dtype, device);
  auto b = std::make_shared<Tensor>(shape.b, dtype, device);
  a->Fill(0.5f);
  b->Fill(0.5f);
  infini_train::autograd::Add op;
  // Reuse the all-ones forward output as upstream gradient.
  auto grad = op.Forward({a, b});
  op.SetupContext({a, b}, grad);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto *stream = impl->GetStream(device);
  if (trace) {
    std::cerr << "case=" << label << '\n';
    op.Backward(grad);
    impl->SynchronizeStream(stream);
    return;
  }

  constexpr int kSamples = 9;
  const int iterations = a->NumElements() > (1 << 24) ? 3 : 30;
  std::array<core::Event *, kSamples + 1> events{};
  for (auto &event : events) {
    impl->EventCreate(&event);
  }
  for (int i = 0; i < 5; ++i) {
    op.Backward(grad);
  }
  // The CUDA backend records cudaEvents on the same stream as the backward
  // kernels. Synchronize once so the async memory pool stays warm across runs.
  impl->EventRecord(events.front(), stream);
  for (int sample = 0; sample < kSamples; ++sample) {
    for (int i = 0; i < iterations; ++i) {
      op.Backward(grad);
    }
    impl->EventRecord(events[sample + 1], stream);
  }
  CHECK(impl->EventSynchronize(events.back()) == core::RuntimeStatus::kSuccess);
  std::array<float, kSamples> times{};
  for (int i = 0; i < kSamples; ++i) {
    const float ms = impl->EventElapsedTime(events[i], events[i + 1]);
    times[i] = ms * 1000 / iterations;
  }
  for (auto *event : events) {
    impl->EventDestroy(event);
  }
  std::sort(times.begin(), times.end());

  // Report rounding/saturation in the baseline instead of discarding samples.
  auto grads = op.Backward(grad);
  CHECK(grads[0]->Dims() == shape.a && grads[1]->Dims() == shape.b);
  std::cout << label << ',' << a->NumElements() << ',' << iterations << ','
            << std::fixed << std::setprecision(3) << times[kSamples / 2] << ','
            << FirstValue(*grads[0]) << ',' << FirstValue(*grads[1]) << ','
            << a->NumElements() / b->NumElements() << std::endl;
}
}  // namespace

int main(int argc, char **argv) {
  bool trace = false;
  std::vector<DataType> types{DataType::kFLOAT32, DataType::kBFLOAT16};
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--trace") {
      trace = true;
    } else if (arg == "fp32") {
      types = {DataType::kFLOAT32};
    } else if (arg == "bf16") {
      types = {DataType::kBFLOAT16};
    } else if (arg == "fp16") {
      types = {DataType::kFLOAT16};
    } else {
      std::cerr << "Usage: " << argv[0] << " [fp32|bf16|fp16] [--trace]\n";
      return 2;
    }
  }
  if (trace) {
    CHECK_EQ(setenv("INFINITRAIN_LOG_BINARY_BACKWARD", "1", 1), 0);
  } else {
    CHECK_EQ(unsetenv("INFINITRAIN_LOG_BINARY_BACKWARD"), 0);
    std::cout << "dtype,a,b,numel,iterations,median_us,da0,db0,expected_db0\n";
  }
  for (auto dtype : types) {
    for (const auto &shape : kCases) {
      Benchmark(shape, dtype, trace);
    }
  }
}
