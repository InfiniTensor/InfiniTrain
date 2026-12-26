#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/cpu/layout_traversal.h"

namespace infini_train::kernels::cpu {
namespace {
template <typename Visitor>
void ForEachSliceOffset(const Tensor &full, const std::vector<int64_t> &shape,
                        const std::vector<int64_t> &starts,
                        const std::vector<int64_t> &steps, Visitor visit) {
  auto strides = full.Strides();
  size_t base = 0;
  for (size_t d = 0; d < shape.size(); ++d) {
    base += starts[d] * strides[d];
    // A singleton slice may have an arbitrarily large, unused step.
    strides[d] = shape[d] > 1 ? strides[d] * steps[d] : 0;
  }
  layout::ForEachOffset(shape, strides, [&](size_t index, size_t offset) {
    visit(index, base + offset);
  });
}
}  // namespace

std::shared_ptr<Tensor> SliceForward(const std::shared_ptr<Tensor> &input,
                                     const std::vector<int64_t> &starts,
                                     const std::vector<int64_t> &ends,
                                     const std::vector<int64_t> &steps) {
  const auto shape = layout::SliceShape(input->Dims(), starts, ends, steps);
  auto output =
      std::make_shared<Tensor>(shape, input->Dtype(), input->GetDevice());
  if (output->NumElements() == 0) return output;

  const auto bytes = kDataTypeToSize.at(input->Dtype());
  const auto *src = static_cast<const uint8_t *>(input->DataPtr());
  auto *dst = static_cast<uint8_t *>(output->DataPtr());
  ForEachSliceOffset(
      *input, shape, starts, steps, [&](size_t index, size_t offset) {
        std::memcpy(dst + index * bytes, src + offset * bytes, bytes);
      });
  return output;
}

std::shared_ptr<Tensor> SliceBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input, const std::vector<int64_t> &starts,
    const std::vector<int64_t> &ends, const std::vector<int64_t> &steps) {
  const auto shape = layout::SliceShape(input->Dims(), starts, ends, steps);
  if (grad_output->Dims() != shape)
    throw std::invalid_argument("Slice gradient shape mismatch");
  auto grad_input = std::make_shared<Tensor>(
      input->Dims(), grad_output->Dtype(), input->GetDevice());
  grad_input->Fill(0.0f);
  if (grad_output->NumElements() == 0) return grad_input;

  const auto bytes = kDataTypeToSize.at(grad_output->Dtype());
  const auto *src = static_cast<const uint8_t *>(grad_output->DataPtr());
  auto *dst = static_cast<uint8_t *>(grad_input->DataPtr());
  ForEachSliceOffset(
      *grad_input, shape, starts, steps, [&](size_t index, size_t offset) {
        std::memcpy(dst + offset * bytes, src + index * bytes, bytes);
      });
  return grad_input;
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_SLICE_KERNEL(kernel_name)             \
  REGISTER_KERNEL_WITH_CAPABILITIES(                       \
      infini_train::Device::DeviceType::kCPU, kernel_name, \
      infini_train::kernels::cpu::kernel_name, false, false)

REGISTER_CPU_SLICE_KERNEL(SliceForward)
REGISTER_CPU_SLICE_KERNEL(SliceBackward)

#undef REGISTER_CPU_SLICE_KERNEL
