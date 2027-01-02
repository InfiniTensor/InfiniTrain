#include "infini_train/include/autograd/elementwise.h"

#include <stddef.h>

#include <ostream>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
namespace {

std::shared_ptr<Tensor> ExternalBroadcastLeft(
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
  const auto device = a->GetDevice();
  if (!device.IsPrivateUse1() ||
      Dispatcher::Instance().HasKernel({device.type(), "StridedCopy"})) {
    return a;
  }
  const auto &ad = a->Dims();
  const auto &bd = b->Dims();
  if (ad == bd) {
    return a;
  }
  const auto rank = ad.size() > bd.size() ? ad.size() : bd.size();
  std::vector<int64_t> dims(rank, 1);
  for (size_t axis = 0; axis < rank; ++axis) {
    const auto da = axis < rank - ad.size() ? 1 : ad[axis - (rank - ad.size())];
    const auto db = axis < rank - bd.size() ? 1 : bd[axis - (rank - bd.size())];
    CHECK(da == db || da == 1 || db == 1) << "Incompatible broadcast shapes";
    dims[axis] = da == 1 ? db : da;
  }
  if (dims == ad) {
    return a;
  }
  feedback::StrideFeedback::Instance().RecordDecision(
      "BinaryForward", "external left operand broadcast view");
  return a->Expand(dims);
}

bool IsBroadcastReductionType(DataType dtype) {
  return dtype == DataType::kFLOAT32 || dtype == DataType::kBFLOAT16;
}

bool HasExternalBroadcastReduction(const std::shared_ptr<Tensor> &grad) {
  const auto device = grad->GetDevice();
  if (!device.IsPrivateUse1() || grad->NumElements() == 0 ||
      !IsBroadcastReductionType(grad->Dtype())) {
    return false;
  }
  const auto &dispatcher = Dispatcher::Instance();
  return !dispatcher.HasKernel({device.type(), "StridedCopy"}) &&
         dispatcher.HasKernel({device.type(), "SumForward"}) &&
         dispatcher.HasKernel({device.type(), "NoOpForward"}) &&
         dispatcher.HasKernel({device.type(), "Cast"});
}

std::shared_ptr<Tensor> CastGradient(const std::shared_ptr<Tensor> &input,
                                     DataType dtype) {
  return input->Dtype() == dtype ? input
                                 : std::make_shared<Tensor>(input->To(dtype));
}

// Older external binary-backward kernels use unordered atomic accumulation.
// Reuse device reductions while leaving CPU and CUDA kernel selection intact.
std::shared_ptr<Tensor> ReduceBroadcastGradient(
    const std::shared_ptr<Tensor> &grad,
    const std::vector<int64_t> &input_dims) {
  if (grad->Dims() == input_dims) {
    return grad;
  }
  const auto dtype = grad->Dtype();
  auto result = CastGradient(grad, DataType::kFLOAT32);
  CHECK_LE(input_dims.size(), result->Dims().size());
  const auto rank = result->Dims().size();
  const auto padding = rank - input_dims.size();
  const auto device = grad->GetDevice().type();
  for (size_t axis = 0; axis < rank;) {
    const int64_t target = axis < padding ? 1 : input_dims[axis - padding];
    CHECK(target == 1 || target == result->Dims()[axis]);
    if (target != 1 || result->Dims()[axis] == 1) {
      ++axis;
      continue;
    }
    // Adjacent broadcast axes form one contiguous reduction dimension. This
    // avoids launching a block for every intermediate element when H is small.
    auto dims = result->Dims();
    size_t end = axis;
    int64_t reduction = 1;
    while (end < rank) {
      const auto size = end < padding ? 1 : input_dims[end - padding];
      if (size != 1) {
        break;
      }
      reduction *= dims[end];
      ++end;
    }
    int64_t outer = 1;
    int64_t inner = 1;
    for (size_t i = 0; i < axis; ++i) {
      outer *= dims[i];
    }
    for (size_t i = end; i < rank; ++i) {
      inner *= dims[i];
    }
    result = result->ViewLayout({outer, reduction, inner});
    CHECK(result != nullptr);
    result = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "SumForward"}, result, int64_t{1}, true);
    for (size_t i = axis; i < end; ++i) {
      dims[i] = 1;
    }
    result = result->ViewLayout(dims);
    CHECK(result != nullptr);
    axis = end;
  }
  if (result->Dims() != input_dims) {
    result = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "NoOpForward"}, result, input_dims);
  }
  return CastGradient(result, dtype);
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
  CHECK_EQ(input_tensors.size(), 2);
  const auto &input = input_tensors[0];
  const auto &other = input_tensors[1];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "EqualsForward"}, input, other)};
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
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto device = a->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "LtForward"}, a, b)};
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
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto device = a->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "LeForward"}, a, b)};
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
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto device = a->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "GtForward"}, a, b)};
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
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto device = a->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "GeForward"}, a, b)};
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
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto device = a->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "OrForward"}, a, b)};
}

std::vector<std::shared_ptr<Tensor>> Or::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "Or::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> And::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto device = a->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "AndForward"}, a, b)};
}

std::vector<std::shared_ptr<Tensor>> And::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "And::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> Add::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto device = a->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "AddForward"}, ExternalBroadcastLeft(a, b), b)};
}

void Add::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  a_dims_ = input_tensors[0]->Dims();
  b_dims_ = input_tensors[1]->Dims();
}

std::vector<std::shared_ptr<Tensor>> Add::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  if (a_dims_ != b_dims_ && HasExternalBroadcastReduction(grad_output)) {
    feedback::StrideFeedback::Instance().RecordDecision(
        "AddBackward", "external broadcast device reduction");
    // Obtain independent buffers for both edges, including an unreduced edge.
    auto [da, db] =
        Dispatcher::Instance()
            .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
                {device, "AddBackward"}, grad_output, grad_output->Dims(),
                grad_output->Dims());
    return {ReduceBroadcastGradient(da, a_dims_),
            ReduceBroadcastGradient(db, b_dims_)};
  }
  auto [grad_a, grad_b] =
      Dispatcher::Instance()
          .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "AddBackward"}, grad_output, a_dims_, b_dims_);
  return {grad_a, grad_b};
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
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto device = a->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SubForward"}, a, b)};
}

void Sub::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  a_dims_ = input_tensors[0]->Dims();
  b_dims_ = input_tensors[1]->Dims();
}

std::vector<std::shared_ptr<Tensor>> Sub::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  auto [grad_a, grad_b] =
      Dispatcher::Instance()
          .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "SubBackward"}, grad_output, a_dims_, b_dims_);
  return {grad_a, grad_b};
}

std::vector<std::shared_ptr<Tensor>> Mul::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto device = a->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MulForward"}, ExternalBroadcastLeft(a, b), b)};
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
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  const auto &a = saved_tensors[0];
  const auto &b = saved_tensors[1];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  // Older external kernels round each partial broadcast reduction to BF16.
  // Accumulate in FP32, then round once at the input-gradient boundary.
  if (a->Dims() != b->Dims() && HasExternalBroadcastReduction(grad_output) &&
      IsBroadcastReductionType(a->Dtype()) &&
      IsBroadcastReductionType(b->Dtype()) &&
      Dispatcher::Instance().HasKernel({device, "MulForward"})) {
    feedback::StrideFeedback::Instance().RecordDecision(
        "MulBackward", "external broadcast device reduction");
    const auto dtype = PromoteDataTypes(a->Dtype(), b->Dtype());
    // Match the existing external BF16 compatibility path before reduction.
    const auto compute_dtype =
        dtype == DataType::kBFLOAT16 ? DataType::kFLOAT32 : dtype;
    const auto grad = CastGradient(grad_output, compute_dtype);
    const auto &needs_grad = ctx_.needs_input_grad();
    // Explicit Backward calls without a differentiable graph still request
    // both outputs. A recorded active graph can omit its constant edges.
    const bool active_graph =
        needs_grad.size() == 2 && (needs_grad[0] || needs_grad[1]);
    const bool need_a = !active_graph || needs_grad[0];
    const bool need_b = !active_graph || needs_grad[1];
    if (!need_a || !need_b) {
      feedback::StrideFeedback::Instance().RecordDecision(
          "MulBackward", "external broadcast skip constant gradient");
    }
    std::vector<std::shared_ptr<Tensor>> gradients(2);
    if (need_a) {
      auto da = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device, "MulForward"}, grad, CastGradient(b, compute_dtype));
      gradients[0] =
          CastGradient(ReduceBroadcastGradient(da, a->Dims()), dtype);
    }
    if (need_b) {
      auto db = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device, "MulForward"}, grad, CastGradient(a, compute_dtype));
      gradients[1] =
          CastGradient(ReduceBroadcastGradient(db, b->Dims()), dtype);
    }
    return gradients;
  }
  if (grad_output->GetDevice().IsPrivateUse1() && a->Dims() != b->Dims() &&
      a->Dtype() == DataType::kBFLOAT16 && b->Dtype() == DataType::kBFLOAT16 &&
      !Dispatcher::Instance().HasKernel({device, "StridedCopy"})) {
    feedback::StrideFeedback::Instance().RecordDecision(
        "MulBackward", "external BF16 broadcast reduction in FP32");
    auto fp32 = [](const std::shared_ptr<Tensor> &input) {
      return input->Dtype() == DataType::kFLOAT32
                 ? input
                 : std::make_shared<Tensor>(input->To(DataType::kFLOAT32));
    };
    auto [da, db] =
        Dispatcher::Instance()
            .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
                {device, "MulBackward"}, fp32(grad_output), fp32(a), fp32(b));
    return {std::make_shared<Tensor>(da->To(a->Dtype())),
            std::make_shared<Tensor>(db->To(b->Dtype()))};
  }
  auto [grad_a, grad_b] =
      Dispatcher::Instance()
          .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "MulBackward"}, grad_output, a, b);
  return {grad_a, grad_b};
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
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto device = a->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "DivForward"}, a, b)};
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
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  const auto &a = saved_tensors[0];
  const auto &b = saved_tensors[1];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  auto [grad_a, grad_b] =
      Dispatcher::Instance()
          .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "DivBackward"}, grad_output, a, b);
  return {grad_a, grad_b};
}
}  // namespace infini_train::autograd
