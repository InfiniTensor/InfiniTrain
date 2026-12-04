#include <cstdint>
#include <cstring>
#include <memory>
#include <unordered_map>

#include "infini_train/include/common/tensor_index.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
void StridedCopy(const std::shared_ptr<Tensor> &source,
                 const std::shared_ptr<Tensor> &destination) {
  destination->BumpVersion();
  const auto src = common::MakeTensorIndex(*source);
  const auto dst = common::MakeTensorIndex(*destination);
  const auto bytes = kDataTypeToSize.at(source->Dtype());
  const auto *input = static_cast<const uint8_t *>(source->DataPtr());
  auto *output = static_cast<uint8_t *>(destination->DataPtr());
  for (size_t i = 0; i < source->NumElements(); ++i)
    std::memcpy(output + common::TensorIndexOffset(dst, i) * bytes,
                input + common::TensorIndexOffset(src, i) * bytes, bytes);
}
}  // namespace infini_train::kernels::cpu

REGISTER_STRIDED_KERNEL(infini_train::Device::DeviceType::kCPU, StridedCopy,
                        infini_train::kernels::cpu::StridedCopy)
