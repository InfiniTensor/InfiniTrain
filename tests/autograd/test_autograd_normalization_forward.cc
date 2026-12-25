#include <stdint.h>

#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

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

TEST_P(AutogradNormalizationForwardTest, LayerNormArbitraryLeadingDims) {
  std::vector<float> vals{-1.5f, -0.5f, 0.5f, 1.5f, -3.0f, -1.0f, 1.0f, 3.0f};
  std::vector<float> w_vals{1.0f, 0.5f, -1.0f, 2.0f};
  std::vector<float> b_vals{0.5f, -0.5f, 1.0f, -1.0f};
  auto weight = std::make_shared<Tensor>(w_vals.data(), std::vector<int64_t>{4},
                                         DataType::kFLOAT32, GetDevice());
  auto bias = std::make_shared<Tensor>(b_vals.data(), std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice());
  auto ref_in =
      std::make_shared<Tensor>(vals.data(), std::vector<int64_t>{1, 2, 4},
                               DataType::kFLOAT32, GetDevice());
  auto ref = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
      {ref_in, weight, bias});
  auto ref_cpu = ref[0]->To(Device());
  const auto *ref_p = static_cast<const float *>(ref_cpu.DataPtr());
  std::vector<float> ref_vec(ref_p, ref_p + ref_cpu.NumElements());

  for (const std::vector<int64_t> &shape :
       {std::vector<int64_t>{2, 4}, std::vector<int64_t>{1, 1, 2, 4}}) {
    auto x = std::make_shared<Tensor>(vals.data(), shape, DataType::kFLOAT32,
                                      GetDevice());
    auto res =
        std::make_shared<autograd::LayerNorm>(1e-5f)->Apply({x, weight, bias});
    std::vector<int64_t> lead(shape.begin(), shape.end() - 1);
    EXPECT_EQ(res[0]->Dims(), shape);
    EXPECT_EQ(res[1]->Dims(), lead);
    EXPECT_EQ(res[2]->Dims(), lead);
    test::ExpectTensorNear(res[0], ref_vec, 1e-5f);
  }

  auto empty = std::make_shared<Tensor>(std::vector<int64_t>{0, 3, 4},
                                        DataType::kFLOAT32, GetDevice());
  auto empty_res = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
      {empty, weight, bias});
  EXPECT_EQ(empty_res[0]->Dims(), (std::vector<int64_t>{0, 3, 4}));
  EXPECT_EQ(empty_res[1]->Dims(), (std::vector<int64_t>{0, 3}));
  EXPECT_EQ(empty_res[2]->Dims(), (std::vector<int64_t>{0, 3}));
}

INFINI_TRAIN_REGISTER_TEST(AutogradNormalizationForwardTest);
