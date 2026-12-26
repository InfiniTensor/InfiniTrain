#include <stddef.h>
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

TEST_P(AutogradNormalizationForwardTest, LayerNormAcceptsNonContiguousInput) {
  constexpr int64_t batch_size = 2;
  constexpr int64_t seq_len = 5;
  constexpr int64_t embed_dim = 4;
  std::vector<float> input_values(batch_size * embed_dim * seq_len);
  for (size_t i = 0; i < input_values.size(); ++i) {
    input_values[i] =
        static_cast<float>(static_cast<int>(i * 7 % 19) - 9) * 0.25f;
  }
  std::vector<float> weight_values{0.5f, -1.0f, 2.0f, 1.5f};
  std::vector<float> bias_values{0.25f, -0.5f, 0.75f, -0.125f};

  auto base = std::make_shared<Tensor>(
      input_values.data(), std::vector<int64_t>{batch_size, embed_dim, seq_len},
      DataType::kFLOAT32, GetDevice());
  auto input = base->Transpose(1, 2);
  ASSERT_EQ(input->Dims(),
            (std::vector<int64_t>{batch_size, seq_len, embed_dim}));
  ASSERT_FALSE(input->IsContiguous());
  auto weight = std::make_shared<Tensor>(weight_values.data(),
                                         std::vector<int64_t>{embed_dim},
                                         DataType::kFLOAT32, GetDevice());
  auto bias = std::make_shared<Tensor>(bias_values.data(),
                                       std::vector<int64_t>{embed_dim},
                                       DataType::kFLOAT32, GetDevice());

  auto got = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
      {input, weight, bias})[0];
  auto expected = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
      {input->Contiguous(), weight, bias})[0];
  auto got_host = test::ToFlatHostTensor(got);
  auto expected_host = test::ToFlatHostTensor(expected);
  ASSERT_EQ(got_host->NumElements(), expected_host->NumElements());
  const auto *got_data = static_cast<const float *>(got_host->DataPtr());
  const auto *expected_data =
      static_cast<const float *>(expected_host->DataPtr());
  for (size_t i = 0; i < got_host->NumElements(); ++i) {
    EXPECT_NEAR(got_data[i], expected_data[i], 1e-5f) << "i=" << i;
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradNormalizationForwardTest);
