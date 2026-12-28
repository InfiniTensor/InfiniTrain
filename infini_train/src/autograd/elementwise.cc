#include "infini_train/include/autograd/elementwise.h"

#include <algorithm>
#include <cstdlib>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/core/privateuse1_backend.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"
#include "infini_train/include/view_mode.h"

namespace infini_train::autograd {
namespace {
using Tensors = std::vector<std::shared_ptr<Tensor>>;

Tensors BinaryForward(const Tensors &inputs, const char *kernel) {
  CHECK_EQ(inputs.size(), 2);
  const auto &a = inputs[0];
  const auto &b = inputs[1];
  CHECK(a->GetDevice() == b->GetDevice());
  CHECK(layout::IsOneWayBroadcastable(a->Dims(), b->Dims()))
      << kernel << ": cannot broadcast second operand to first";
  const Device device = a->GetDevice();
  if (a->NumElements() == 0) {
    // CPU emits FP32 even for comparisons. Accelerator kernels use the
    // promoted operand type for both arithmetic and predicate results.
    if (device.IsCPU()) {
      CHECK(a->Dtype() == b->Dtype());
    }
    const auto dtype = device.IsCPU()
                           ? DataType::kFLOAT32
                           : PromoteDataTypes(a->Dtype(), b->Dtype());
    return {std::make_shared<Tensor>(a->Dims(), dtype, device)};
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device.type(), kernel}, a, b)};
}

Tensors BinaryBackward(const Tensors &grads, const char *kernel,
                       const std::vector<int64_t> &a_dims,
                       const std::vector<int64_t> &b_dims,
                       const Tensors &saved = {}) {
  CHECK_EQ(grads.size(), 1);
  const auto &grad = grads[0];
  CHECK(grad && grad->Dims() == a_dims);
  CHECK(layout::IsOneWayBroadcastable(a_dims, b_dims))
      << kernel << ": cannot broadcast second operand to first";
  const Device device = grad->GetDevice();
  if (!saved.empty()) {
    CHECK(saved[0]->GetDevice() == device && saved[1]->GetDevice() == device);
  }
  // A valid one-way broadcast with either operand empty always has empty A.
  // B may still need a nonempty buffer for its zero reduction.
  if (grad->NumElements() == 0) {
    DataType dtype = DataType::kFLOAT32;
    if (!device.IsCPU()) {
      dtype = saved.empty()
                  ? grad->Dtype()
                  : PromoteDataTypes(saved[0]->Dtype(), saved[1]->Dtype());
    }
    auto grad_a = std::make_shared<Tensor>(a_dims, dtype, device);
    auto grad_b = std::make_shared<Tensor>(b_dims, dtype, device);
    if (grad_b->NumElements() != 0) {
      grad_b->Fill(0.0f);
    }
    return {grad_a, grad_b};
  }
  using Grads = std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>;
  const auto &dispatcher = Dispatcher::Instance();
  const Dispatcher::KeyView key{device.type(), kernel};
  auto [grad_a, grad_b] =
      saved.empty() ? dispatcher.Call<Grads>(key, grad, a_dims, b_dims)
                    : dispatcher.Call<Grads>(key, grad, saved[0], saved[1]);
  return {grad_a, grad_b};
}

// A suffix bias has one output per column. Reduce an entire column in one
// native block rather than accumulating rows into a shared destination.
Tensors StableMacaAdd(const std::shared_ptr<Tensor> &g,
                      const std::vector<int64_t> &a,
                      const std::vector<int64_t> &b) {
  static const bool enabled = [] {
    const auto *flag = std::getenv("INFINITRAIN_MACA_STABLE_ADD");
    return flag && std::string_view(flag) == "1";
  }();
  if (!enabled || !g || !g->GetDevice().IsPrivateUse1() ||
      g->Dtype() != DataType::kFLOAT32 || !IsStridedViewMode() || a == b ||
      g->Dims() != a || b.size() > a.size() || !g->IsContiguous() ||
      !g->NumElements() || core::GetPrivateUse1BackendName() != "maca")
    return {};
  const auto first =
      std::find_if(b.begin(), b.end(), [](int64_t n) { return n != 1; });
  const auto n = b.end() - first;
  if (!std::equal(first, b.end(), a.end() - n)) return {};
  int64_t cols = 1;
  for (auto i = first; i != b.end(); ++i) cols *= *i;
  if (cols <= 0 || g->NumElements() <= static_cast<size_t>(cols)) return {};
  const int64_t rows = static_cast<int64_t>(g->NumElements()) / cols;
  auto flat = g->AsStridedInternal({rows, cols}, {cols, 1}, g->StorageOffset());
  auto bias = linear::BackwardBias(flat, cols);
  auto identity = std::make_shared<Tensor>(a, g->Dtype(), g->GetDevice());
  identity->CopyFrom(*g);
  return {identity, bias->View(b)};
}
}  // namespace

std::vector<std::shared_ptr<Tensor>> Neg::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "NegForward"}, input)};
}

std::vector<std::shared_ptr<Tensor>> Neg::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "NegBackward"}, grad_output)};
}

std::vector<std::shared_ptr<Tensor>> Reciprocal::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "ReciprocalForward"}, input)};
}

void Reciprocal::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  ctx_.SaveForBackward({input});
}

std::vector<std::shared_ptr<Tensor>> Reciprocal::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "ReciprocalBackward"}, grad_output, input)};
}

std::vector<std::shared_ptr<Tensor>> Sin::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SinForward"}, input)};
}

void Sin::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  ctx_.SaveForBackward({input});
}

std::vector<std::shared_ptr<Tensor>> Sin::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SinBackward"}, grad_output, input)};
}

std::vector<std::shared_ptr<Tensor>> Cos::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "CosForward"}, input)};
}

void Cos::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  ctx_.SaveForBackward({input});
}

std::vector<std::shared_ptr<Tensor>> Cos::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "CosBackward"}, grad_output, input)};
}

std::vector<std::shared_ptr<Tensor>> Tanh::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TanhForward"}, input)};
}

void Tanh::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &output = output_tensors[0];
  ctx_.SaveForBackward({output});
}

std::vector<std::shared_ptr<Tensor>> Tanh::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &output = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TanhBackward"}, grad_output, output)};
}

std::vector<std::shared_ptr<Tensor>> Pow::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "PowForward"}, input, exponent_, scalar_is_base_)};
}

void Pow::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  ctx_.SaveForBackward({input});
}

std::vector<std::shared_ptr<Tensor>> Pow::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "PowBackward"}, grad_output, input, exponent_, scalar_is_base_)};
}

std::vector<std::shared_ptr<Tensor>> Rsqrt::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "RsqrtForward"}, input)};
}

void Rsqrt::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  ctx_.SaveForBackward({input});
}

std::vector<std::shared_ptr<Tensor>> Rsqrt::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "RsqrtBackward"}, grad_output, input)};
}

std::vector<std::shared_ptr<Tensor>> Exp::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "ExpForward"}, input)};
}

void Exp::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &output = output_tensors[0];
  ctx_.SaveForBackward({output});
}

std::vector<std::shared_ptr<Tensor>> Exp::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &output = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "ExpBackward"}, grad_output, output)};
}

std::vector<std::shared_ptr<Tensor>> Log::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "LogForward"}, input)};
}

void Log::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  ctx_.SaveForBackward({input});
}

std::vector<std::shared_ptr<Tensor>> Log::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "LogBackward"}, grad_output, input)};
}

std::vector<std::shared_ptr<Tensor>> Equals::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  return BinaryForward(input_tensors, "EqualsForward");
}

std::vector<std::shared_ptr<Tensor>> Equals::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "Equals::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> EqualsScalar::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "EqualsScalarForward"}, input, scalar_)};
}

std::vector<std::shared_ptr<Tensor>> EqualsScalar::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "EqualsScalar::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> Lt::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  return BinaryForward(input_tensors, "LtForward");
}

std::vector<std::shared_ptr<Tensor>> Lt::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "Lt::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> LtScalar::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "LtScalarForward"}, input, scalar_)};
}

std::vector<std::shared_ptr<Tensor>> LtScalar::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "LtScalar::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> Le::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  return BinaryForward(input_tensors, "LeForward");
}

std::vector<std::shared_ptr<Tensor>> Le::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "Le::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> LeScalar::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "LeScalarForward"}, input, scalar_)};
}

std::vector<std::shared_ptr<Tensor>> LeScalar::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "LeScalar::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> Gt::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  return BinaryForward(input_tensors, "GtForward");
}

std::vector<std::shared_ptr<Tensor>> Gt::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "Gt::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> GtScalar::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "GtScalarForward"}, input, scalar_)};
}

std::vector<std::shared_ptr<Tensor>> GtScalar::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "GtScalar::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> Ge::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  return BinaryForward(input_tensors, "GeForward");
}

std::vector<std::shared_ptr<Tensor>> Ge::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "Ge::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> GeScalar::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "GeScalarForward"}, input, scalar_)};
}

std::vector<std::shared_ptr<Tensor>> GeScalar::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "GeScalar::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> Or::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  return BinaryForward(input_tensors, "OrForward");
}

std::vector<std::shared_ptr<Tensor>> Or::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "Or::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> And::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  return BinaryForward(input_tensors, "AndForward");
}

std::vector<std::shared_ptr<Tensor>> And::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "And::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> Add::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  return BinaryForward(input_tensors, "AddForward");
}

void Add::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  a_dims_ = input_tensors[0]->Dims();
  b_dims_ = input_tensors[1]->Dims();
}

std::vector<std::shared_ptr<Tensor>> Add::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  if (grad_outputs.size() == 1) {
    auto stable = StableMacaAdd(grad_outputs[0], a_dims_, b_dims_);
    if (!stable.empty()) return stable;
  }
  // An exclusively owned dY is the identity gradient of the first
  // operand. Preserve ordinary copies for views, hooks and fan-in.
  if (grad_outputs.size() == 1) {
    const auto &g = grad_outputs[0];
    if (g && g->Dims() == a_dims_ && g->Dtype() == DataType::kFLOAT32 &&
        g->GetDevice().type() == Device::DeviceType::kCUDA &&
        g->NumElements() && g.use_count() == 1 &&
        g->GetStorage().use_count() == 1 && g->IsContiguous() && !g->IsView() &&
        !g->IsReadOnly()) {
      if (a_dims_ == b_dims_ &&
          Linear::CanFuseBfloat16Cast(ExclusiveGradientDestination(1))) {
        return {g,
                Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                    {g->GetDevice().type(), "Cast"}, g, DataType::kBFLOAT16)};
      }
      // Long trailing bias sums use the same FP32 reduction as Linear.
      // Keep the short, row-ordered reduction in AddBackward.
      if (a_dims_.size() >= 2 && b_dims_.size() == 1 &&
          b_dims_[0] == a_dims_.back() && b_dims_[0] > 0 &&
          g->NumElements() / b_dims_[0] > 256 &&
          Linear::CanFuseBfloat16Cast(ExclusiveGradientDestination(0))) {
        return {g, linear::BackwardBias(g, b_dims_[0])};
      }
    }
  }
  return BinaryBackward(grad_outputs, "AddBackward", a_dims_, b_dims_);
}

std::vector<std::shared_ptr<Tensor>> AddScalar::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "AddScalarForward"}, input, scalar_)};
}

std::vector<std::shared_ptr<Tensor>> AddScalar::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "AddScalarBackward"}, grad_output)};
}

std::vector<std::shared_ptr<Tensor>> Sub::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  return BinaryForward(input_tensors, "SubForward");
}

void Sub::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  a_dims_ = input_tensors[0]->Dims();
  b_dims_ = input_tensors[1]->Dims();
}

std::vector<std::shared_ptr<Tensor>> Sub::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return BinaryBackward(grad_outputs, "SubBackward", a_dims_, b_dims_);
}

std::vector<std::shared_ptr<Tensor>> Mul::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  return BinaryForward(input_tensors, "MulForward");
}

void Mul::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];
  ctx_.SaveForBackward({a, b});
}

std::vector<std::shared_ptr<Tensor>> Mul::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 2);
  return BinaryBackward(grad_outputs, "MulBackward", saved[0]->Dims(),
                        saved[1]->Dims(), saved);
}

std::vector<std::shared_ptr<Tensor>> MulScalar::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MulScalarForward"}, input, scalar_)};
}

std::vector<std::shared_ptr<Tensor>> MulScalar::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MulScalarBackward"}, grad_output, scalar_)};
}

std::vector<std::shared_ptr<Tensor>> Div::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  return BinaryForward(input_tensors, "DivForward");
}

void Div::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];
  ctx_.SaveForBackward({a, b});
}

std::vector<std::shared_ptr<Tensor>> Div::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 2);
  return BinaryBackward(grad_outputs, "DivBackward", saved[0]->Dims(),
                        saved[1]->Dims(), saved);
}
}  // namespace infini_train::autograd
