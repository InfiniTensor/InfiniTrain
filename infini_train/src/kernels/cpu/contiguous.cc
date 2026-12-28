#include <cstdint>
#include <cstring>
#include <memory>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/stride_utils.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {

namespace {

template <typename T>
void StridedCopyCpuImpl(T *dst, const T *src, int64_t num_elements,
                        const std::vector<int64_t> &dims,
                        const std::vector<int64_t> &dst_strides,
                        const std::vector<int64_t> &src_strides) {
  if (num_elements == 0) {
    return;
  }
  const size_t ndim = dims.size();
  if (ndim == 0) {
    dst[0] = src[0];
    return;
  }

  std::vector<int64_t> div_strides(ndim, 1);
  for (int64_t d = static_cast<int64_t>(ndim) - 2; d >= 0; --d) {
    div_strides[d] = div_strides[d + 1] * dims[d + 1];
  }

#pragma omp parallel for schedule(static)
  for (int64_t idx = 0; idx < num_elements; ++idx) {
    int64_t rem = idx;
    int64_t dst_off = 0;
    int64_t src_off = 0;
    for (size_t d = 0; d < ndim; ++d) {
      const int64_t coord = rem / div_strides[d];
      rem %= div_strides[d];
      dst_off += coord * dst_strides[d];
      src_off += coord * src_strides[d];
    }
    dst[dst_off] = src[src_off];
  }
}

}  // namespace

void CopyStrided(const std::shared_ptr<Tensor> &dst,
                 const std::shared_ptr<Tensor> &src) {
  CHECK(dst->Dtype() == src->Dtype()) << "CopyStrided dtype mismatch";
  CHECK(dst->Dims() == src->Dims()) << "CopyStrided shape mismatch";
  CHECK(!HasInternalOverlap(dst->Dims(), dst->Strides()))
      << "CopyStrided destination tensor has internal memory overlap";

  const int64_t num_elements = static_cast<int64_t>(dst->NumElements());
  if (num_elements == 0) {
    return;
  }
  if (dst->GetStorage()) {
    dst->GetStorage()->BumpVersion();
  }

  if (dst->IsContiguous() && src->IsContiguous()) {
    std::memcpy(dst->DataPtr(), src->DataPtr(), dst->SizeInBytes());
    return;
  }

  const auto coalesced =
      CoalesceDimensions(dst->Dims(), {dst->Strides(), src->Strides()});

  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      dst->Dtype(),
      [&]<typename T>() {
        StridedCopyCpuImpl<T>(static_cast<T *>(dst->DataPtr()),
                              static_cast<const T *>(src->DataPtr()),
                              num_elements, coalesced.dims,
                              coalesced.strides_list[0],
                              coalesced.strides_list[1]);
      },
      "CPU CopyStrided");
}

std::shared_ptr<Tensor> Contiguous(const std::shared_ptr<Tensor> &input) {
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  CopyStrided(output, input);
  return output;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_CONTIGUOUS_KERNEL(kernel_name)                    \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_CONTIGUOUS_KERNEL(Contiguous)
REGISTER_CPU_CONTIGUOUS_KERNEL(CopyStrided)

#undef REGISTER_CPU_CONTIGUOUS_KERNEL
