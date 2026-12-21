#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <ratio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#ifdef STRIDE_IMPLEMENTATION
// measure_shapes.py enables stride with an empty #define.
#define INFINITRAIN_BENCH_FLAG(...) (1 __VA_OPT__(&&(__VA_ARGS__)))
#define INFINITRAIN_BENCH_STRIDE INFINITRAIN_BENCH_FLAG(STRIDE_IMPLEMENTATION)
#elif __has_include("infini_train/include/layout_config.h")
#define INFINITRAIN_BENCH_STRIDE 1
#else
#define INFINITRAIN_BENCH_STRIDE 0
#endif

#if INFINITRAIN_BENCH_STRIDE
#include "infini_train/include/stride_feedback.h"
#endif

namespace {
using infini_train::Tensor;
using infini_train::nn::RMSNorm;

infini_train::Device benchmark_device;
infini_train::DataType benchmark_dtype = infini_train::DataType::kFLOAT32;

// A modern tensor can be strided even when feedback is disabled explicitly.
float HostElement(const Tensor &host, size_t logical_index) {
#if __has_include("infini_train/include/layout_config.h")
  const size_t offset = host.ElementOffset(logical_index);
#else
  const size_t offset = logical_index;
#endif
  if (host.Dtype() == infini_train::DataType::kBFLOAT16)
    return static_cast<float>(
        static_cast<const infini_train::BF16 *>(host.DataPtr())[offset]);
  if (host.Dtype() == infini_train::DataType::kFLOAT16)
    return static_cast<float>(
        static_cast<const infini_train::FP16 *>(host.DataPtr())[offset]);
  return static_cast<const float *>(host.DataPtr())[offset];
}

Tensor Download(Tensor &tensor) {
  auto host = tensor.To(infini_train::Device());
  const auto device = tensor.GetDevice();
  if (!device.IsCPU()) {
    auto *impl = infini_train::core::GetDeviceGuardImpl(device.type());
    impl->SynchronizeStream(impl->GetStream(device));
  }
  return host;
}

float HostValue(Tensor &tensor) { return HostElement(Download(tensor), 0); }

double MultiPointChecksum(Tensor &tensor) {
  constexpr size_t kPoints = 32;
  const size_t count = tensor.NumElements();
  if (count == 0) return 0.0;
  const Tensor host = Download(tensor);
  double sum = 0.0;
  for (size_t p = 0; p < std::min(count, kPoints); ++p) {
    const size_t index = count <= kPoints ? p : p * (count - 1) / (kPoints - 1);
    const float value = HostElement(host, index);
    if (!std::isfinite(value))
      throw std::runtime_error("Non-finite benchmark output");
    sum += (1.0 + 0.03125 * static_cast<double>(p)) * value;
  }
  return sum;
}

using Workload = std::function<std::shared_ptr<Tensor>()>;
std::shared_ptr<Tensor> Input(const std::vector<int64_t> &dims,
                              infini_train::DataType dtype = benchmark_dtype) {
  auto x = std::make_shared<Tensor>(dims, infini_train::DataType::kFLOAT32);
  for (size_t i = 0; i < x->NumElements(); ++i)
    static_cast<float *>(x->DataPtr())[i] = 0.01f * (1 + i % 37);
  if (dtype != infini_train::DataType::kFLOAT32)
    x = std::make_shared<Tensor>(x->To(dtype));
  return std::make_shared<Tensor>(x->To(benchmark_device));
}
void Measure(const std::string &name, const Workload &fn, int repeats) {
  for (int i = 0; i < 5; ++i) fn();
  auto impl = infini_train::core::GetDeviceGuardImpl(benchmark_device.type());
  auto *stream = impl->GetStream(benchmark_device);
  const bool accelerator = !benchmark_device.IsCPU();
  infini_train::core::Event *start = nullptr, *stop = nullptr;
  if (accelerator) {
    impl->EventCreateWithFlags(&start, infini_train::core::EventFlag::kDefault);
    impl->EventCreateWithFlags(&stop, infini_train::core::EventFlag::kDefault);
  }
  std::vector<double> times;
  std::shared_ptr<Tensor> last;
  for (int sample = 0; sample < 11; ++sample) {
    if (accelerator) {
      impl->EventRecord(start, stream);
    }
    auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < repeats; ++i) {
      last = fn();
    }
    if (accelerator) {
      impl->EventRecord(stop, stream);
      impl->EventSynchronize(stop);
      times.push_back(1000.0 * impl->EventElapsedTime(start, stop) / repeats);
      continue;
    }
    auto end = std::chrono::steady_clock::now();
    times.push_back(
        std::chrono::duration<double, std::micro>(end - begin).count() /
        repeats);
  }
  if (accelerator) {
    impl->EventDestroy(start);
    impl->EventDestroy(stop);
  }
  const double checksum = last ? MultiPointChecksum(*last) : 0.0;
  std::sort(times.begin(), times.end());
  std::cout << name << ',' << times.front() << ',' << times[times.size() / 2]
            << ',' << times.back() << ',' << checksum;
#if INFINITRAIN_BENCH_STRIDE
  infini_train::StrideFeedback::Enable(true);
  infini_train::StrideFeedback::Reset();
  auto before = infini_train::TensorBuffer::AllocationCount();
  fn();
  auto allocations = infini_train::TensorBuffer::AllocationCount() - before;
  size_t materialized = 0;
  for (const auto &event : infini_train::StrideFeedback::Events())
    materialized += event.materialized_bytes;
  infini_train::StrideFeedback::Enable(false);
  std::cout << ',' << allocations << ',' << materialized << ','
            << infini_train::StrideFeedback::KernelCalls();
#else
  std::cout << ",NA,NA,NA";
#endif
  std::cout << ',' << repeats << ',';
  for (size_t i = 0; i < times.size(); ++i)
    std::cout << (i ? ";" : "") << times[i];
  std::cout << '\n';
}

std::shared_ptr<RMSNorm> MakeRmsNorm(const std::shared_ptr<Tensor> &weight) {
  infini_train::autograd::NoGradGuard no_grad;
  auto rms_norm = std::make_shared<RMSNorm>(64, 1e-5f, benchmark_device);
  if (benchmark_dtype != infini_train::DataType::kFLOAT32)
    rms_norm->To(benchmark_dtype);
  rms_norm->parameter(RMSNorm::kParamWeightName)->CopyFrom(*weight);
  return rms_norm;
}

void MeasureRmsNormBackward() {
  auto x = Input({4, 32, 64})->RequiresGrad();
  auto grad_out = Input({4, 32, 64});
  auto rms_norm = MakeRmsNorm(Input({64}));
  auto weight = rms_norm->parameter(RMSNorm::kParamWeightName);
  Measure(
      "rmsnorm_contiguous_backward",
      [&] {
        x->ZeroGrad();
        weight->ZeroGrad();
        auto y = (*rms_norm)({x})[0];
        y->Backward(grad_out);
        return x->grad();
      },
      100);
}

void MeasureTraining() {
  constexpr auto master = infini_train::DataType::kFLOAT32;
  auto x = Input({2, 32, 16}, master)->RequiresGrad();
  auto w = Input({32, 32}, master)->RequiresGrad();
  auto bias = Input({32}, master)->RequiresGrad();
  auto scale = Input({32}, master), shift = Input({32}, master);
  scale->Fill(1.0f);
  shift->Fill(0.0f);
  infini_train::optimizers::SGD optimizer(
      std::vector<std::shared_ptr<Tensor>>{x, w, bias}, 0.001f);
  auto step = [&] {
    optimizer.ZeroGrad();
    std::optional<infini_train::AutocastGuard> autocast;
    if (benchmark_dtype == infini_train::DataType::kBFLOAT16)
      autocast.emplace(benchmark_device.type(), benchmark_dtype);
    auto h = std::make_shared<infini_train::autograd::Linear>()->Apply(
        {x->Transpose(1, 2), w->Transpose(0, 1), bias})[0];
    auto rms = h->Mul(h->Pow(2)->Mean(-1, true)->Add(1e-5f)->Rsqrt());
    auto rotated = infini_train::nn::function::Concat(
        {rms->Slice(-1, 16, 32)->Neg(), rms->Slice(-1, 0, 16)}, -1);
    auto q = std::make_shared<infini_train::autograd::LayerNorm>(1e-5f)->Apply(
        {rms->Add(rotated->Mul(0.2f)), scale, shift})[0];
    auto y = h->Add(infini_train::nn::function::Softmax(
                        q->Matmul(q->Transpose(-1, -2))->Mul(0.1767767f), -1)
                        ->Matmul(q));
    auto loss = y->Pow(2)->Mean(-1)->Mean(-1)->Mean(-1);
    if (!std::isfinite(HostValue(*loss))) {
      throw std::runtime_error("Non-finite benchmark loss");
    }
    if (autocast) autocast->Disable();
    loss->Backward();
    optimizer.Step();
    return loss;
  };
  Measure("training_attention_rope_norm_sgd", step, 5);
}
}  // namespace

int main(int argc, char **argv) {
  using infini_train::DataType;
  using infini_train::Device;
  const auto is_force = [](const char *arg) {
    const std::string s(arg);
    return s == "force" || s == "--force";
  };
  const bool leading_force = argc > 1 && is_force(argv[1]);
  const int base = leading_force ? 2 : 1;
  if (argc > base) {
    const auto type = Device::ParseType(argv[base]);
    if (!type) {
      std::cerr << "Unknown benchmark device: " << argv[base] << '\n';
      return 2;
    }
    benchmark_device = Device(*type, 0);
  }
  if (argc > base + 1) {
    const std::string dtype(argv[base + 1]);
    if (dtype != "float32" && dtype != "bfloat16") {
      std::cerr << "Unknown benchmark dtype: " << dtype << '\n';
      return 2;
    }
    benchmark_dtype =
        dtype == "float32" ? DataType::kFLOAT32 : DataType::kBFLOAT16;
  }
  const bool trailing_force = argc > base + 2 && is_force(argv[base + 2]);
  if (leading_force && trailing_force) {
    std::cerr << "Duplicate force benchmark argument\n";
    return 2;
  }
  const bool force = leading_force || trailing_force;
  if (!infini_train::core::DeviceGuardImplRegistry::Instance().Has(
          benchmark_device.type())) {
    std::cerr << "Requested benchmark backend is not registered\n";
    return 2;
  }
  if (benchmark_device.IsCPU() && benchmark_dtype != DataType::kFLOAT32) {
    std::cerr << "CPU benchmark arithmetic requires float32\n";
    return 2;
  }
#if INFINITRAIN_BENCH_STRIDE
  if (force) {
    infini_train::StrideFeedback::ForceContiguous(true);
  }
#else
  if (force) {
    std::cerr << "--force requires a stride implementation\n";
    return 2;
  }
#endif
  infini_train::core::DeviceGuard device_guard(benchmark_device);
  // RMSNorm reads the sequence-parallel setting during construction.
  infini_train::nn::parallel::global::InitAllEnv(/*nthread_per_process=*/1);
  std::cout << std::setprecision(8)
            << "case,min_us,median_us,max_us,checksum,allocations,materialized_"
               "bytes,dispatcher_calls,repeats,samples_us\n";
  {
    infini_train::autograd::NoGradGuard no_grad;
    // measure_shapes.py replaces this workload and uses argv[3] for the model.
    auto big = Input({256, 256});
    if (const int max_args = (leading_force || trailing_force) ? 4 : 3;
        argc > max_args) {
      std::cerr << "Unexpected benchmark argument: " << argv[max_args] << '\n';
      return 2;
    }
    auto bias = Input({256});
    auto a = Input({32, 64}), w = Input({64, 64});
    auto batch = Input({4, 32, 32});
    auto norm_input = Input({4, 32, 64}), norm_base = Input({4, 64, 32});
    auto norm_weight = Input({64}), norm_bias = Input({64});
    Measure(
        "transpose", [&] { return big->Transpose(0, 1); }, 2000);
    Measure(
        "slice", [&] { return big->Slice(1, 0, 128); }, 2000);
    Measure(
        "unary_contiguous", [&] { return big->Neg(); }, 200);
    Measure(
        "unary_transpose", [&] { return big->Transpose(0, 1)->Neg(); }, 200);
    Measure(
        "binary_contiguous", [&] { return big->Mul(big); }, 200);
    Measure(
        "binary_broadcast", [&] { return big->Add(bias); }, 200);
    Measure(
        "binary_backward_contiguous",
        [&] {
          return infini_train::Dispatcher::Instance()
              .Call<
                  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
                  {big->GetDevice().type(), "MulBackward"}, big, big, big)
              .first;
        },
        200);
    Measure(
        "binary_backward_broadcast",
        [&] {
          return infini_train::Dispatcher::Instance()
              .Call<
                  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
                  {big->GetDevice().type(), "MulBackward"}, big, big, bias)
              .first;
        },
        200);
    auto transposed = big->Transpose(0, 1);
    Measure(
        "binary_backward_transpose",
        [&] {
          return infini_train::Dispatcher::Instance()
              .Call<
                  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
                  {big->GetDevice().type(), "MulBackward"}, transposed,
                  transposed, transposed)
              .first;
        },
        200);
    Measure(
        "fill_contiguous",
        [&] {
          big->Fill(0.5f);
          return big;
        },
        200);
#if INFINITRAIN_BENCH_STRIDE
    auto expanded = Input({1})->Expand({256, 256});
    Measure(
        "fill_expand",
        [&] {
          expanded->Fill(0.5f);
          return expanded;
        },
        200);
#endif
    Measure(
        "linear_contiguous",
        [&] { return infini_train::autograd::linear::Forward(a, w, true); },
        200);
    Measure(
        "linear_transposed_weight",
        [&] {
          return infini_train::autograd::linear::Forward(a, w->Transpose(0, 1),
                                                         true);
        },
        200);
    Measure(
        "bmm_contiguous", [&] { return batch->Matmul(batch); }, 200);
    Measure(
        "bmm_transposed",
        [&] { return batch->Matmul(batch->Transpose(-1, -2)); }, 200);
    Measure(
        "layernorm_contiguous",
        [&] {
          return std::make_shared<infini_train::autograd::LayerNorm>(1e-5f)
              ->Apply({norm_input, norm_weight, norm_bias})[0];
        },
        100);
    Measure(
        "layernorm_transpose",
        [&] {
          return std::make_shared<infini_train::autograd::LayerNorm>(1e-5f)
              ->Apply({norm_base->Transpose(1, 2), norm_weight, norm_bias})[0];
        },
        100);
    auto rms_norm = MakeRmsNorm(norm_weight);
    Measure(
        "rmsnorm_contiguous_forward",
        [&] { return (*rms_norm)({norm_input})[0]; }, 100);
    Measure(
        "rmsnorm_module_transpose",
        [&] { return (*rms_norm)({norm_base->Transpose(1, 2)})[0]; }, 100);
    Measure(
        "rmsnorm_transpose",
        [&] {
          auto t = norm_base->Transpose(1, 2);
          return t->Mul(t->Pow(2)->Mean(-1, true)->Add(1e-5f)->Rsqrt())
              ->Mul(norm_weight);
        },
        100);
    const auto other_dtype = benchmark_dtype == infini_train::DataType::kFLOAT32
                                 ? infini_train::DataType::kBFLOAT16
                                 : infini_train::DataType::kFLOAT32;
    Measure(
        "cast_contiguous",
        [&] { return std::make_shared<Tensor>(big->To(other_dtype)); }, 200);
    Measure(
        "cast_transpose_fp16_roundtrip",
        [&] {
          auto t = norm_base->Transpose(1, 2);
          auto half =
              std::make_shared<Tensor>(t->To(infini_train::DataType::kFLOAT16));
          return std::make_shared<Tensor>(
              half->To(infini_train::DataType::kFLOAT32));
        },
        100);
  }
  MeasureRmsNormBackward();
  MeasureTraining();
  return 0;
}
