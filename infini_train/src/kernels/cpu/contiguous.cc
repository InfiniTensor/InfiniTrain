#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

#include "glog/logging.h"

#include "infini_train/include/common/stride_meta.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/view_utils.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {

namespace {

template <typename T>
void StridedCopyCpuImpl(T *dst, const T *src,
                        const common::StridedCopyMeta &meta,
                        size_t num_elements) {
  if (num_elements == 0) {
    return;
  }
  if (meta.ndim == 0) {
    dst[0] = src[0];
    return;
  }

  const int last_dim = meta.ndim - 1;
  const int64_t inner_size = meta.sizes[last_dim];
  const bool inner_contiguous =
      (meta.dst_strides[last_dim] == 1 && meta.src_strides[last_dim] == 1);

  if (inner_contiguous && inner_size > 0) {
    const size_t outer_count = num_elements / static_cast<size_t>(inner_size);
    const size_t row_bytes = static_cast<size_t>(inner_size) * sizeof(T);
#pragma omp parallel for schedule(static) if (outer_count > 64)
    for (int64_t outer = 0; outer < static_cast<int64_t>(outer_count);
         ++outer) {
      int64_t rem = outer;
      int64_t dst_off = 0;
      int64_t src_off = 0;
      for (int d = last_dim - 1; d >= 0; --d) {
        const int64_t coord = rem % meta.sizes[d];
        rem /= meta.sizes[d];
        dst_off += coord * meta.dst_strides[d];
        src_off += coord * meta.src_strides[d];
      }
      std::memcpy(dst + dst_off, src + src_off, row_bytes);
    }
    return;
  }

#pragma omp parallel for schedule(static) if (num_elements > 4096)
  for (int64_t idx = 0; idx < static_cast<int64_t>(num_elements); ++idx) {
    int64_t rem = idx;
    int64_t dst_off = 0;
    int64_t src_off = 0;
    for (int d = 0; d < meta.ndim; ++d) {
      const int64_t coord = rem / meta.linear_strides[d];
      rem %= meta.linear_strides[d];
      dst_off += coord * meta.dst_strides[d];
      src_off += coord * meta.src_strides[d];
    }
    dst[dst_off] = src[src_off];
  }
}

}  // namespace

std::shared_ptr<Tensor> Contiguous(const std::shared_ptr<Tensor> &input) {
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  const size_t num_elements = input->NumElements();
  if (num_elements == 0) {
    return output;
  }
  if (input->IsContiguous()) {
    std::memcpy(output->DataPtr(), input->DataPtr(), output->SizeInBytes());
    return output;
  }

  const auto meta = utils::BuildStridedCopyMeta(
      input->Dims(), output->Strides(), input->Strides());
  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      input->Dtype(),
      [&]<typename T>() {
        StridedCopyCpuImpl<T>(static_cast<T *>(output->DataPtr()),
                              static_cast<const T *>(input->DataPtr()), meta,
                              num_elements);
      },
      "CPU Contiguous");
  return output;
}

void StridedCopy(const std::shared_ptr<Tensor> &dst,
                 const std::shared_ptr<Tensor> &src) {
  CHECK(dst->Dtype() == src->Dtype()) << "StridedCopy dtype mismatch";
  CHECK(dst->Dims() == src->Dims()) << "StridedCopy shape mismatch";
  const size_t num_elements = dst->NumElements();
  if (num_elements == 0) {
    return;
  }
  if (dst->IsContiguous() && src->IsContiguous()) {
    std::memcpy(dst->DataPtr(), src->DataPtr(), dst->SizeInBytes());
    return;
  }

  const auto meta = utils::BuildStridedCopyMeta(dst->Dims(), dst->Strides(),
                                                src->Strides());
  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      dst->Dtype(),
      [&]<typename T>() {
        StridedCopyCpuImpl<T>(static_cast<T *>(dst->DataPtr()),
                              static_cast<const T *>(src->DataPtr()), meta,
                              num_elements);
      },
      "CPU StridedCopy");
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_CONTIGUOUS_KERNEL(kernel_name)                    \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_CONTIGUOUS_KERNEL(Contiguous)
REGISTER_CPU_CONTIGUOUS_KERNEL(StridedCopy)

#undef REGISTER_CPU_CONTIGUOUS_KERNEL
