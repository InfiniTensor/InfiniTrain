#pragma once

#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>

#include "glog/logging.h"
#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/strided_copy.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train::test {

// Creates an FP32 tensor on `device` holding `values` (row-major).
inline std::shared_ptr<Tensor> MakeTensor(const std::vector<float> &values,
                                          const std::vector<int64_t> &dims,
                                          Device device) {
  CHECK_EQ(static_cast<int64_t>(values.size()), layout::NumElements(dims));
  auto t =
      std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32, device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  impl->SynchronizeDevice(device);
  return t;
}

inline std::vector<float> Iota(int64_t n, float start = 0.0f) {
  std::vector<float> v(n);
  std::iota(v.begin(), v.end(), start);
  return v;
}

// Logical (row-major order) FP32 values of any tensor, independent of its
// layout or device.
inline std::vector<float> HostValues(const std::shared_ptr<Tensor> &t) {
  auto dense = t->IsContiguous() ? t : layout::CloneContiguous(t);
  Tensor host = dense->To(Device());
  auto *impl = core::GetDeviceGuardImpl(t->GetDevice().type());
  impl->SynchronizeDevice(t->GetDevice());
  EXPECT_EQ(host.Dtype(), DataType::kFLOAT32);
  const float *data = static_cast<const float *>(host.DataPtr());
  return std::vector<float>(data, data + host.NumElements());
}

// Reference gather: element i of the view (sizes, strides, offset) over a
// flat host buffer.
inline std::vector<float> ReferenceGather(const std::vector<float> &storage,
                                          const std::vector<int64_t> &sizes,
                                          const std::vector<int64_t> &strides,
                                          int64_t offset) {
  const int64_t n = layout::NumElements(sizes);
  std::vector<float> out;
  out.reserve(n);
  std::vector<int64_t> idx(sizes.size(), 0);
  for (int64_t i = 0; i < n; ++i) {
    int64_t pos = offset;
    for (size_t d = 0; d < sizes.size(); ++d) {
      pos += idx[d] * strides[d];
    }
    out.push_back(storage[pos]);
    for (int64_t d = static_cast<int64_t>(sizes.size()) - 1; d >= 0; --d) {
      if (++idx[d] < sizes[d]) {
        break;
      }
      idx[d] = 0;
    }
  }
  return out;
}

inline void ExpectValues(const std::shared_ptr<Tensor> &t,
                         const std::vector<float> &expected) {
  const auto actual = HostValues(t);
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(actual[i], expected[i]) << "at flat index " << i;
  }
}

}  // namespace infini_train::test
