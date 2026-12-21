#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"
#include "infini_train/src/kernels/common/embedding_validation.h"
#include "infini_train/src/tensor_access.h"

namespace infini_train::kernels::cpu {

std::shared_ptr<Tensor> EmbeddingForward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &weight) {
  CHECK(input->Dtype() == DataType::kINT64);
  CHECK(weight->Dtype() == DataType::kFLOAT32);
  CHECK(!input->Dims().empty());
  CHECK_EQ(weight->Dims().size(), 2);
  const auto vocab_size = weight->Dims()[0];
  const auto width = weight->Dims()[1];
  auto shape = input->Dims();
  shape.push_back(width);
  auto output =
      std::make_shared<Tensor>(shape, weight->Dtype(), weight->GetDevice());
  if (!output->NumElements()) return output;

  const auto *ids = static_cast<const int64_t *>(input->DataPtr());
  const auto *src = static_cast<const float *>(weight->DataPtr());
  auto *dst = static_cast<float *>(output->DataPtr());
  const auto row_stride = weight->Strides()[0];
  const auto col_stride = weight->Strides()[1];
  for (size_t i = 0; i < input->NumElements(); ++i) {
    const auto id = ids[input->ElementOffset(i)];
    for (int64_t j = 0; j < width; ++j)
      dst[i * width + j] = id >= 0 && id < vocab_size
                               ? src[id * row_stride + j * col_stride]
                               : 0.f;
  }
  return output;
}

std::shared_ptr<Tensor> EmbeddingBackward(
    const std::shared_ptr<Tensor> &input,
    const std::vector<int64_t> &weight_dims,
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK(input->Dtype() == DataType::kINT64);
  CHECK(grad_output->Dtype() == DataType::kFLOAT32);
  CHECK(!input->Dims().empty());
  CHECK_EQ(weight_dims.size(), 2);
  const auto width = weight_dims[1];
  auto shape = input->Dims();
  shape.push_back(width);
  CHECK(grad_output->Dims() == shape);
  auto grad_weight = std::make_shared<Tensor>(weight_dims, grad_output->Dtype(),
                                              grad_output->GetDevice());
  if (!grad_weight->NumElements()) return grad_weight;
  grad_weight->Fill(0.0);
  const auto *ids = static_cast<const int64_t *>(input->DataPtr());
  const auto *src = static_cast<const float *>(grad_output->DataPtr());
  auto *dst = static_cast<float *>(grad_weight->DataPtr());
  const auto col_stride = grad_output->Strides().back();
  for (size_t i = 0; i < input->NumElements(); ++i) {
    const auto id = ids[input->ElementOffset(i)];
    if (id < 0 || id >= weight_dims[0]) continue;
    const auto row = grad_output->ElementOffset(i * width);
    for (int64_t j = 0; j < width; ++j)
      dst[id * width + j] += src[row + j * col_stride];
  }
  return grad_weight;
}

void EmbeddingBackwardAccumulate(const std::shared_ptr<Tensor> &input,
                                 const std::shared_ptr<Tensor> &grad_output,
                                 const std::shared_ptr<Tensor> &grad_weight) {
  detail::ValidateEmbeddingAccumulation(input, grad_output, grad_weight);
  if (!grad_weight->NumElements() || !input->NumElements()) return;
  const auto width = grad_weight->Dims()[1];
  const auto *ids = static_cast<const int64_t *>(input->DataPtr());
  // A stable sort keeps token order even when physical offsets are permuted.
  std::vector<std::pair<int64_t, size_t>> rows;
  rows.reserve(input->NumElements());
  for (size_t i = 0; i < input->NumElements(); ++i) {
    const auto id = ids[input->ElementOffset(i)];
    if (id >= 0 && id < grad_weight->Dims()[0])
      rows.emplace_back(id, grad_output->ElementOffset(i * width));
  }
  std::stable_sort(rows.begin(), rows.end(),
                   [](auto a, auto b) { return a.first < b.first; });
  const auto stride = grad_output->Strides().back();
  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [&]<typename T>() {
        using Acc =
            std::conditional_t<std::is_same_v<T, double>, double, float>;
        const auto *src = static_cast<const T *>(grad_output->DataPtr());
        auto *dst = static_cast<T *>(grad_weight->DataPtr());
        for (size_t begin = 0; begin < rows.size();) {
          const auto id = rows[begin].first;
          size_t end = begin + 1;
          while (end < rows.size() && rows[end].first == id) ++end;
          for (int64_t j = 0; j < width; ++j) {
            Acc sum = 0;
            for (size_t i = begin; i < end; ++i)
              sum += static_cast<Acc>(src[rows[i].second + j * stride]);
            auto &value = dst[id * width + j];
            value = T(static_cast<Acc>(value) + static_cast<Acc>(T(sum)));
          }
          begin = end;
        }
      },
      "CPU EmbeddingBackwardAccumulate");
  TensorAccess::BumpVersion(*grad_weight);
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_EMBEDDING_KERNEL(kernel_name)         \
  REGISTER_KERNEL_WITH_CAPABILITIES(                       \
      infini_train::Device::DeviceType::kCPU, kernel_name, \
      infini_train::kernels::cpu::kernel_name, true, false)

REGISTER_CPU_EMBEDDING_KERNEL(EmbeddingForward)
REGISTER_CPU_EMBEDDING_KERNEL(EmbeddingBackward)
REGISTER_KERNEL_WITH_CAPABILITIES(
    infini_train::Device::DeviceType::kCPU, EmbeddingBackwardAccumulate,
    infini_train::kernels::cpu::EmbeddingBackwardAccumulate, true, false,
    infini_train::MutatedArgs<2>(), infini_train::ContiguousArgs<2>())

#undef REGISTER_CPU_EMBEDDING_KERNEL
