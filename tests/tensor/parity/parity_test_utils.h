#pragma once

#include <initializer_list>
#include <string>
#include <unordered_map>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"

#include "tests/common/layout_test_support.h"

namespace infini_train::test {

// Callers require the FP32 graph first. Only add lower precision cases
// when every participating kernel can handle that dtype.
inline std::vector<DataType> SupportedParityDtypes(
    Device device, std::initializer_list<LayoutKernel> kernels,
    std::initializer_list<LayoutKernel> extra = {}) {
  std::vector<DataType> dtypes{DataType::kFLOAT32};
  constexpr auto bf16 = DataType::kBFLOAT16;
  if (MissingLayoutSupport(device, kernels, bf16).empty() &&
      MissingLayoutSupport(device, extra, bf16).empty()) {
    dtypes.push_back(bf16);
  }
  return dtypes;
}

inline const std::string& ParityDtypeName(DataType dtype) {
  return kDataTypeToDesc.at(dtype);
}

}  // namespace infini_train::test
