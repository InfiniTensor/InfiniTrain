#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/layout_dispatch.h"

namespace infini_train::kernels::cpu {
namespace {

void CheckOperands(const Tensor &a, const Tensor &b) {
  if (!a.GetDevice().IsCPU() || a.GetDevice() != b.GetDevice() ||
      a.Dtype() != DataType::kFLOAT32 || b.Dtype() != DataType::kFLOAT32 ||
      a.Dims() != b.Dims()) {
    throw std::invalid_argument(
        "StridedMul requires same-shape CPU FP32 inputs");
  }
}

// Reuse the earlier borrow for aliases, keeping each operand's own logical
// start and strides. The outputs always use the compact logical index.
class MulInput {
 public:
  explicit MulInput(const Tensor &tensor)
      : read_(tensor),
        data_(static_cast<const float *>(read_.Data())),
        dims_(tensor.Dims()),
        strides_(tensor.Strides()),
        contiguous_(tensor.IsContiguous()) {}

  float operator[](size_t i) const {
    return data_[contiguous_ ? i : LayoutOffset(i, dims_, strides_)];
  }

 private:
  LayoutRead read_;
  const float *data_;
  const std::vector<int64_t> &dims_;
  const std::vector<int64_t> &strides_;
  bool contiguous_;
};
}  // namespace

std::shared_ptr<Tensor> StridedMulForward(const std::shared_ptr<Tensor> &a,
                                          const std::shared_ptr<Tensor> &b) {
  CheckOperands(*a, *b);
  MulInput left(*a);
  MulInput right(*b);
  auto output = std::make_shared<Tensor>(a->Dims(), a->Dtype(), a->GetDevice());
  auto write = output->BeginWrite();
  auto *result = static_cast<float *>(write.MutableDataPtr());
  const auto count = output->NumElements();
  for (size_t i = 0; i < count; ++i) {
    result[i] = left[i] * right[i];
  }
  return output;
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> StridedMulBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
  CheckOperands(*a, *b);
  CheckOperands(*a, *grad_output);
  MulInput left(*a);
  MulInput right(*b);
  MulInput upstream(*grad_output);
  auto grad_a = std::make_shared<Tensor>(a->Dims(), a->Dtype(), a->GetDevice());
  auto grad_b = std::make_shared<Tensor>(b->Dims(), b->Dtype(), b->GetDevice());
  auto write_a = grad_a->BeginWrite();
  auto write_b = grad_b->BeginWrite();
  auto *da = static_cast<float *>(write_a.MutableDataPtr());
  auto *db = static_cast<float *>(write_b.MutableDataPtr());
  const auto count = grad_output->NumElements();
  for (size_t i = 0; i < count; ++i) {
    const float grad = upstream[i];
    da[i] = grad * right[i];
    db[i] = grad * left[i];
  }
  return {grad_a, grad_b};
}
}  // namespace infini_train::kernels::cpu

REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, StridedMulForward,
                infini_train::kernels::cpu::StridedMulForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, StridedMulBackward,
                infini_train::kernels::cpu::StridedMulBackward)
