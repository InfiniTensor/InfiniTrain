#include "infini_train/include/kernel_layout.h"

#include <stdexcept>

#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train {
namespace {
thread_local std::function<void(const StrideFeedback &)> feedback_handler;
bool IsWriteArgument(std::string_view kernel, size_t argument) {
  return (kernel == "Fill" && argument == 0) ||
         (kernel == "AccumulateGrad" && argument == 2) ||
         (kernel == "AdamAccumulateGrad" && argument >= 1 && argument <= 3);
}
}  // namespace

void SetStrideFeedbackHandler(
    std::function<void(const StrideFeedback &)> handler) {
  feedback_handler = std::move(handler);
}

KernelLayoutGuard::KernelLayoutGuard(std::string_view kernel,
                                     bool supports_strides)
    : kernel_(kernel), supports_strides_(supports_strides) {}

void KernelLayoutGuard::Prepare(size_t argument,
                                std::shared_ptr<Tensor> &tensor) {
  if (!tensor) return;
  const bool write = IsWriteArgument(kernel_, argument) && !supports_strides_;
  if (write && !tensor->IsContiguous() && !tensor->Layout().IsNonOverlapping())
    throw std::invalid_argument("Cannot update an overlapping tensor layout");
  if (write) tensor->BumpVersion();
  if (tensor->IsContiguous()) return;
  if (feedback_handler) {
    feedback_handler(
        {std::string(kernel_), tensor->GetDevice(), tensor->Dims(),
         tensor->Strides(), tensor->StorageOffset(), !supports_strides_,
         supports_strides_ ? "" : "kernel requires contiguous layout"});
  }
  if (supports_strides_) return;
  auto dense = tensor->DenseCopy();
  if (write) writes_.emplace_back(tensor, dense);
  tensor = std::move(dense);
}

void KernelLayoutGuard::Prepare(size_t argument,
                                std::vector<std::shared_ptr<Tensor>> &tensors) {
  for (auto &tensor : tensors) Prepare(argument, tensor);
}

void KernelLayoutGuard::Commit() {
  for (const auto &[destination, dense] : writes_)
    destination->CopyFrom(*dense);
}
}  // namespace infini_train
