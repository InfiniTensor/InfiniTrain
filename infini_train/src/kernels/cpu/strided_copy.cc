#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
void StridedCopy(Tensor *dst, const Tensor *src) {
  const auto width = kDataTypeToSize.at(src->Dtype());
  auto in = static_cast<const uint8_t *>(src->DataPtr());
  auto out = static_cast<uint8_t *>(dst->DataPtr());
  const auto &dims = src->Dims();
  for (size_t i = 0; i < src->NumElements(); ++i) {
    size_t index = i, a = 0, b = 0;
    for (int j = static_cast<int>(dims.size()) - 1; j >= 0; --j) {
      auto coord = index % dims[j];
      index /= dims[j];
      a += coord * src->Strides()[j];
      b += coord * dst->Strides()[j];
    }
    std::memcpy(out + b * width, in + a * width, width);
  }
}
}  // namespace infini_train::kernels::cpu
REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, StridedCopy,
                infini_train::kernels::cpu::StridedCopy)
