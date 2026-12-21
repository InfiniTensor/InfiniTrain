#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/layout_test_support.h"
#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradNormalizationForwardTest
    : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradNormalizationForwardTest, LayerNormForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 4},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                         DataType::kFLOAT32, GetDevice(), true);
  weight->Fill(1.0f);
  auto bias = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice(), true);
  bias->Fill(0.0f);
  auto layernorm_fn = std::make_shared<autograd::LayerNorm>(1e-5f);
  auto result = layernorm_fn->Apply({a, weight, bias});
  EXPECT_EQ(result.size(), 3);
  EXPECT_FALSE(result[1]->requires_grad());
  EXPECT_EQ(result[1]->grad_fn(), nullptr);
  EXPECT_FALSE(result[2]->requires_grad());
  EXPECT_EQ(result[2]->grad_fn(), nullptr);
}

TEST_P(AutogradNormalizationForwardTest, LayerNormEmptyChannelsHasNaNStats) {
  const auto device = GetDevice();
  REQUIRE_LAYOUT_SUPPORT({"LayerNormForward"});
  core::DeviceGuard guard(device);
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 0},
                                        DataType::kFLOAT32, device);
  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{0},
                                         DataType::kFLOAT32, device);
  auto bias = std::make_shared<Tensor>(weight->Dims(), weight->Dtype(), device);
  auto result = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
      {input, weight, bias});
  ASSERT_EQ(result.size(), 3);
  EXPECT_EQ(result[0]->Dims(), input->Dims());
  auto *impl = core::GetDeviceGuardImpl(device.type());
  for (size_t i = 1; i < result.size(); ++i) {
    auto stat = result[i]->To(Device());
    impl->SynchronizeStream(impl->GetStream(device));
    ASSERT_EQ(stat.Dims(), (std::vector<int64_t>{2, 3}));
    ASSERT_EQ(stat.Dtype(), DataType::kFLOAT32);
    const auto *values = static_cast<const float *>(stat.DataPtr());
    for (size_t j = 0; j < stat.NumElements(); ++j) {
      EXPECT_TRUE(std::isnan(values[j])) << "result " << i << ", element " << j;
    }
  }
}

TEST_P(AutogradNormalizationForwardTest,
       LayerNormAutocastPromotesInputsToFp32) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 4},
                                        DataType::kBFLOAT16, GetDevice(), true);
  input->Fill(1.0f);
  auto weight = std::make_shared<Tensor>(
      std::vector<int64_t>{4}, DataType::kBFLOAT16, GetDevice(), true);
  weight->Fill(1.0f);
  auto bias = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                       DataType::kBFLOAT16, GetDevice(), true);
  bias->Fill(0.0f);

  AutocastGuard autocast_guard(GetDevice().type(), DataType::kBFLOAT16);
  auto result = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
      {input, weight, bias});

  ASSERT_EQ(result.size(), 3);
  EXPECT_EQ(result[0]->Dtype(), DataType::kFLOAT32);
  EXPECT_EQ(result[1]->Dtype(), DataType::kFLOAT32);
  EXPECT_EQ(result[2]->Dtype(), DataType::kFLOAT32);
}

TEST_P(AutogradNormalizationForwardTest, LayerNormZeroBias) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 4},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                         DataType::kFLOAT32, GetDevice(), true);
  weight->Fill(1.0f);
  auto bias = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice(), true);
  bias->Fill(0.0f);
  auto layernorm_fn = std::make_shared<autograd::LayerNorm>(1e-5f);
  auto result = layernorm_fn->Apply({a, weight, bias});
  EXPECT_EQ(result.size(), 3);
  EXPECT_FALSE(result[1]->requires_grad());
  EXPECT_EQ(result[1]->grad_fn(), nullptr);
  EXPECT_FALSE(result[2]->requires_grad());
  EXPECT_EQ(result[2]->grad_fn(), nullptr);
}

TEST_P(AutogradNormalizationForwardTest, LayerNormThreeDim) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 1, 4},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                         DataType::kFLOAT32, GetDevice(), true);
  weight->Fill(1.0f);
  auto bias = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice(), true);
  bias->Fill(0.0f);
  auto layernorm_fn = std::make_shared<autograd::LayerNorm>(1e-5f);
  auto result = layernorm_fn->Apply({a, weight, bias});
  EXPECT_EQ(result.size(), 3);
  EXPECT_FALSE(result[1]->requires_grad());
  EXPECT_EQ(result[1]->grad_fn(), nullptr);
  EXPECT_FALSE(result[2]->requires_grad());
  EXPECT_EQ(result[2]->grad_fn(), nullptr);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{2, 1, 4}));
}

TEST_P(AutogradNormalizationForwardTest, StridedBiasPreservesDenseVariance) {
  const auto device = GetDevice();
  REQUIRE_LAYOUT_SUPPORT({test::StridedRead("LayerNormForward", 2)});
  core::DeviceGuard guard(device);
  test::StrideFeedbackGuard feedback;
  // E[x*x] and E[x]^2 round to the same float for this input, making the
  // contiguous and centered variance formulas observably different.
  const float values[] = {4095.75f, 4096.25f, 4095.75f, 4096.25f};
  auto input = std::make_shared<Tensor>(values, std::vector<int64_t>{1, 1, 4},
                                        DataType::kFLOAT32, device);
  const float params[] = {2, 99, 3, 99, 4, 99, 5, 99};
  auto backing = std::make_shared<Tensor>(params, std::vector<int64_t>{8},
                                          DataType::kFLOAT32, device);
  auto bias = backing->Slice(0, 0, 8, 2);
  ASSERT_FALSE(bias->IsContiguous());
  auto weight = bias->Contiguous();
  auto dense = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
      {input, weight, weight});
  auto strided = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
      {input, weight, bias});
  auto *impl = core::GetDeviceGuardImpl(device.type());
  ASSERT_EQ(dense.size(), 3);
  ASSERT_EQ(strided.size(), dense.size());
  for (size_t i = 0; i < dense.size(); ++i) {
    auto expected = dense[i]->To(Device());
    auto actual = strided[i]->To(Device());
    impl->SynchronizeStream(impl->GetStream(device));
    ASSERT_EQ(actual.SizeInBytes(), expected.SizeInBytes());
    EXPECT_EQ(std::memcmp(actual.DataPtr(), expected.DataPtr(),
                          expected.SizeInBytes()),
              0)
        << "LayerNorm output " << i;
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradNormalizationForwardTest);
