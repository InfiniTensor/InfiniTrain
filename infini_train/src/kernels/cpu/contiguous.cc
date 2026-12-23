#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {

void CollapseContiguousDims(const std::vector<int64_t> &dims,
                            const std::vector<int64_t> &strides,
                            std::vector<int64_t> &eff_dims,
                            std::vector<int64_t> &eff_strides) {
  eff_dims.clear();
  eff_strides.clear();
  for (size_t i = 0; i < dims.size(); ++i) {
    if (dims[i] == 1) {
      continue;
    }
    if (!eff_dims.empty() && eff_strides.back() == strides[i] * dims[i]) {
      eff_dims.back() *= dims[i];
      eff_strides.back() = strides[i];
    } else {
      eff_dims.push_back(dims[i]);
      eff_strides.push_back(strides[i]);
    }
  }
  if (eff_dims.empty()) {
    eff_dims.push_back(1);
    eff_strides.push_back(0);
  }
}

template <typename ElemT>
void ContiguousCpuImpl(const ElemT *src, ElemT *dst,
                       const std::vector<int64_t> &eff_dims,
                       const std::vector<int64_t> &eff_strides,
                       size_t num_elements) {
  const size_t ndim = eff_dims.size();
  std::vector<int64_t> dst_strides(ndim, 1);
  for (int64_t d = static_cast<int64_t>(ndim) - 2; d >= 0; --d) {
    dst_strides[d] = dst_strides[d + 1] * eff_dims[d + 1];
  }

#pragma omp parallel for
  for (int64_t dst_idx = 0; dst_idx < static_cast<int64_t>(num_elements);
       ++dst_idx) {
    int64_t rem = dst_idx;
    int64_t src_offset = 0;
    for (size_t d = 0; d < ndim; ++d) {
      const int64_t coord = rem / dst_strides[d];
      rem %= dst_strides[d];
      src_offset += coord * eff_strides[d];
    }
    dst[dst_idx] = src[src_offset];
  }
}

}  // namespace

std::shared_ptr<Tensor> Contiguous(const std::shared_ptr<Tensor> &input) {
  CHECK_NOTNULL(input);
  if (input->IsContiguous()) {
    return input;
  }

  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  const size_t num_elements = input->NumElements();
  if (num_elements == 0) {
    return output;
  }

  std::vector<int64_t> eff_dims;
  std::vector<int64_t> eff_strides;
  CollapseContiguousDims(input->Dims(), input->Strides(), eff_dims,
                         eff_strides);

  const size_t elem_size = kDataTypeToSize.at(input->Dtype());
  switch (elem_size) {
    case 1:
      ContiguousCpuImpl<uint8_t>(static_cast<const uint8_t *>(input->DataPtr()),
                                 static_cast<uint8_t *>(output->DataPtr()),
                                 eff_dims, eff_strides, num_elements);
      break;
    case 2:
      ContiguousCpuImpl<uint16_t>(
          static_cast<const uint16_t *>(input->DataPtr()),
          static_cast<uint16_t *>(output->DataPtr()), eff_dims, eff_strides,
          num_elements);
      break;
    case 4:
      ContiguousCpuImpl<uint32_t>(
          static_cast<const uint32_t *>(input->DataPtr()),
          static_cast<uint32_t *>(output->DataPtr()), eff_dims, eff_strides,
          num_elements);
      break;
    case 8:
      ContiguousCpuImpl<uint64_t>(
          static_cast<const uint64_t *>(input->DataPtr()),
          static_cast<uint64_t *>(output->DataPtr()), eff_dims, eff_strides,
          num_elements);
      break;
    default:
      LOG(FATAL) << "CPU Contiguous: unsupported element byte size "
                 << elem_size;
  }

  return output;
}

}  // namespace infini_train::kernels::cpu

REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, Contiguous,
                infini_train::kernels::cpu::Contiguous)
