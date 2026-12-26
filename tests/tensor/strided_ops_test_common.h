#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <vector>

#ifdef USE_CUDA
#include <cuda_runtime_api.h>
#endif

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"
#include "tests/tensor/tensor_test_utils.h"

class StridedOpsTest : public infini_train::test::InfiniTrainTest {
 protected:
  void SetUp() override;
  void TearDown() override;

 private:
  std::optional<infini_train::test::StrideFeedbackGuard> feedback_;
};

namespace infini_train::test {

using TensorPtr = std::shared_ptr<Tensor>;
using TensorList = std::vector<TensorPtr>;

inline TensorPtr BinaryOperand(const std::vector<int64_t>& shape,
                               const std::vector<float>& values, Device device,
                               DataType dtype) {
  Tensor host(values.data(), shape, DataType::kFLOAT32);
  return std::make_shared<Tensor>(host.To(device).To(dtype));
}

inline TensorPtr LinearOperand(std::vector<int64_t> dims, Device device,
                               DataType dtype, bool strided) {
  if (strided) dims.back() *= 2;
  size_t count = 1;
  for (auto dim : dims) count *= dim;
  std::vector<float> values(count);
  for (size_t i = 0; i < count; ++i)
    values[i] = (static_cast<float>((29 * i + 13) % 53) - 26.f) / 7.f;
  auto tensor = BinaryOperand(dims, values, device, dtype);
  return strided ? tensor->Slice(-1, 0, dims.back(), 2) : tensor;
}

inline void ExpectExactValues(const TensorPtr& tensor,
                              const std::vector<float>& expected) {
  ExpectHostFloatsNear(tensor, expected, 0.0f, 0.0f);
}

inline void ExpectSameBits(const TensorPtr& actual, const TensorPtr& expected) {
  ASSERT_EQ(actual->Dims(), expected->Dims());
  ASSERT_EQ(actual->Dtype(), expected->Dtype());
  auto lhs = actual->To(Device());
  auto rhs = expected->To(Device());
  const auto device = actual->GetDevice();
  core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
  ASSERT_TRUE(lhs.IsContiguous());
  ASSERT_TRUE(rhs.IsContiguous());
  if (lhs.SizeInBytes())
    EXPECT_EQ(std::memcmp(lhs.DataPtr(), rhs.DataPtr(), lhs.SizeInBytes()), 0);
}

inline void ExpectDirectStrideEvents() {
  const auto events = StrideFeedback::Events();
  ASSERT_FALSE(events.empty());
  for (const auto& event : events) {
    EXPECT_EQ(event.reason, "direct") << event.op;
    EXPECT_EQ(event.materialized_bytes, 0u) << event.op;
  }
}

inline Tensor HostFloatGradient(const TensorPtr& grad) {
  return HostFloatTensor(grad);
}

#ifdef USE_CUDA
inline void ClearCudaError(Device device) {
  if (device.IsCUDA()) (void)cudaGetLastError();
}

inline void ExpectNoCudaError(Device device, const char* operation) {
  if (device.IsCUDA()) EXPECT_EQ(cudaGetLastError(), cudaSuccess) << operation;
}
#else
inline void ClearCudaError(Device) {}
inline void ExpectNoCudaError(Device, const char*) {}
#endif

}  // namespace infini_train::test
