#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"
#include "tests/tensor/tensor_test_utils.h"

namespace infini_train::test {

class TensorPyTorch : public InfiniTrainTest {
 protected:
  void SetUp() override;

 private:
  StrideFeedbackGuard feedback_;
};

namespace parity {

inline constexpr float kFp32Atol = 3e-4f;
inline constexpr float kFp32Rtol = 2e-4f;

inline std::shared_ptr<Tensor> MakeHostTensor(const std::vector<int64_t>& dims,
                                              const float* values) {
  auto tensor = std::make_shared<Tensor>(dims, DataType::kFLOAT32);
  if (tensor->NumElements() > 0) {
    std::copy_n(values, tensor->NumElements(),
                static_cast<float*>(tensor->DataPtr()));
  }
  return tensor;
}

inline std::shared_ptr<Tensor> MakeExpectedGradient(
    const std::vector<int64_t>& dims, const float* values, bool has_grad) {
  return has_grad ? MakeHostTensor(dims, values) : nullptr;
}

inline void AssertInput(const std::shared_ptr<Tensor>& tensor, Device device,
                        DataType dtype) {
  ASSERT_EQ(tensor->GetDevice(), device);
  ASSERT_EQ(tensor->Dtype(), dtype);
}

inline std::shared_ptr<Tensor> MakeInput(Device device, DataType dtype,
                                         const std::vector<int64_t>& dims,
                                         const float* values) {
  auto host = MakeHostTensor(dims, values);
  auto tensor = std::make_shared<Tensor>(host->To(device).To(dtype));
  AssertInput(tensor, device, dtype);
  return tensor;
}

inline void CompareReference(Device device, DataType dtype,
                             const std::shared_ptr<Tensor>& actual,
                             const std::shared_ptr<Tensor>& expected,
                             const std::string& label = "output",
                             float* max_abs_err = nullptr) {
  if (actual) {
    ASSERT_EQ(actual->GetDevice(), device);
  }
  const float atol = dtype == DataType::kFLOAT32 ? kFp32Atol : 2e-2f;
  const float rtol = dtype == DataType::kFLOAT32 ? kFp32Rtol : 2e-2f;
  CompareWithTolerance(actual, expected, atol, rtol, label, max_abs_err);
}

}  // namespace parity
}  // namespace infini_train::test
