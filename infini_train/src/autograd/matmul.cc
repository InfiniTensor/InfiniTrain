#include "infini_train/include/autograd/matmul.h"

#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
namespace {
using Ptr = std::shared_ptr<Tensor>;
using Shape = std::vector<int64_t>;
}  // namespace

std::vector<std::shared_ptr<Tensor>> Matmul::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &input1 = input_tensors[0];
  const auto &input2 = input_tensors[1];

  auto device = input1->GetDevice().type();
  return {Dispatcher::Instance()
              .GetKernel({device, "MatmulForward"})
              .Call<Ptr, const Ptr &, const Ptr &>(input1, input2)};
}

void Matmul::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input1 = input_tensors[0];
  const auto &input2 = input_tensors[1];

  // grad_input1 = grad_output @ input2^T, so input2 is needed
  // grad_input2 = input1^T @ grad_output, so input1 is needed
  bool need_grad_input1 =
      ctx_.needs_input_grad().size() > 0 && ctx_.needs_input_grad()[0];
  bool need_grad_input2 =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];

  ctx_.SaveForBackward({need_grad_input2 ? input1 : nullptr,
                        need_grad_input1 ? input2 : nullptr});
  input1_dims_ = input1->Dims();
  input2_dims_ = input2->Dims();
}

std::vector<std::shared_ptr<Tensor>> Matmul::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  const auto &input1 = saved_tensors[0];
  const auto &input2 = saved_tensors[1];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  CHECK(!ctx_.needs_input_grad().empty())
      << "needs_input_grad not populated in Matmul::Backward";
  bool need_grad_input1 =
      ctx_.needs_input_grad().size() > 0 && ctx_.needs_input_grad()[0];
  bool need_grad_input2 =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];

  auto device = grad_output->GetDevice().type();

  std::shared_ptr<Tensor> grad_input = nullptr;
  std::shared_ptr<Tensor> grad_other = nullptr;

  if (need_grad_input1) {
    CHECK(input2 != nullptr) << "input2 not saved but need_grad_input1 is true";
    grad_input = Dispatcher::Instance()
                     .GetKernel({device, "MatmulBackwardInput"})
                     .Call<Ptr, const Ptr &, const Ptr &, const Shape &>(
                         input2, grad_output, input1_dims_);
  }
  if (need_grad_input2) {
    CHECK(input1 != nullptr) << "input1 not saved but need_grad_input2 is true";
    grad_other = Dispatcher::Instance()
                     .GetKernel({device, "MatmulBackwardOther"})
                     .Call<Ptr, const Ptr &, const Ptr &, const Shape &>(
                         input1, grad_output, input2_dims_);
  }

  return {grad_input, grad_other};
}
}  // namespace infini_train::autograd
