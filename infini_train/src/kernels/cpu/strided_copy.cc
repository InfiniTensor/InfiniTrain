#include <cstdint>
#include <cstring>
#include <memory>
#include <ostream>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {

template <typename T>
void StridedCopyLoop(const T *src, T *dst, int dim, int ndim,
                     const std::vector<int64_t> &dims,
                     const std::vector<int64_t> &src_strides,
                     const std::vector<int64_t> &dst_strides,
                     int64_t src_offset, int64_t dst_offset) {
  if (dim == ndim - 1) {
    const int64_t len = dims[dim];
    const int64_t s_step = src_strides[dim];
    const int64_t d_step = dst_strides[dim];
    if (s_step == 1 && d_step == 1) {
      std::memcpy(dst + dst_offset, src + src_offset,
                  static_cast<size_t>(len) * sizeof(T));
    } else {
      for (int64_t i = 0; i < len; ++i) {
        dst[dst_offset + i * d_step] = src[src_offset + i * s_step];
      }
    }
    return;
  }

  for (int64_t i = 0; i < dims[dim]; ++i) {
    StridedCopyLoop(src, dst, dim + 1, ndim, dims, src_strides, dst_strides,
                    src_offset + i * src_strides[dim],
                    dst_offset + i * dst_strides[dim]);
  }
}

template <typename T>
void DispatchTypedStridedCopy(const std::shared_ptr<Tensor> &src,
                              const std::shared_ptr<Tensor> &dst) {
  const auto &dims = src->Dims();
  const auto *src_ptr = static_cast<const T *>(src->DataPtr());
  auto *dst_ptr = static_cast<T *>(dst->DataPtr());
  if (dims.empty()) {
    *dst_ptr = *src_ptr;
    return;
  }
  StridedCopyLoop(src_ptr, dst_ptr, 0, static_cast<int>(dims.size()), dims,
                  src->Strides(), dst->Strides(), 0, 0);
}

}  // namespace

void StridedCopy(const std::shared_ptr<Tensor> &src,
                 const std::shared_ptr<Tensor> &dst) {
  CHECK(src->Dims() == dst->Dims()) << "StridedCopy shape mismatch.";
  CHECK(src->Dtype() == dst->Dtype()) << "StridedCopy dtype mismatch.";
  CHECK(src->GetDevice() == dst->GetDevice()) << "StridedCopy device mismatch.";
  if (src->NumElements() == 0) {
    return;
  }

  const size_t elem_size = kDataTypeToSize.at(src->Dtype());
  switch (elem_size) {
    case 1:
      DispatchTypedStridedCopy<uint8_t>(src, dst);
      break;
    case 2:
      DispatchTypedStridedCopy<uint16_t>(src, dst);
      break;
    case 4:
      DispatchTypedStridedCopy<uint32_t>(src, dst);
      break;
    case 8:
      DispatchTypedStridedCopy<uint64_t>(src, dst);
      break;
    default:
      LOG(FATAL) << "Unsupported element size in CPU StridedCopy: "
                 << elem_size;
  }
}

}  // namespace infini_train::kernels::cpu

REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, StridedCopy,
                infini_train::kernels::cpu::StridedCopy)
