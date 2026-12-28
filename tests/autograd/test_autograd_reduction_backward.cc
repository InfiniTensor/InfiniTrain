#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/reduction.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradReductionBackwardTest
    : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradReductionBackwardTest, SumBackward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto sum_fn = std::make_shared<autograd::Sum>(1, false);
  auto result = sum_fn->Apply({a});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = sum_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 1);
  test::ExpectTensorFloatEqual(grad_inputs[0],
                               {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f});
}

TEST_P(AutogradReductionBackwardTest, MeanBackward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto mean_fn = std::make_shared<autograd::Mean>(1, false);
  auto result = mean_fn->Apply({a});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = mean_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 1);
  test::ExpectTensorFloatEqual(
      grad_inputs[0], {1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f,
                       1.0f / 3.0f, 1.0f / 3.0f});
}

TEST_P(AutogradReductionBackwardTest, MaxBackward) {
  std::vector<float> values{1.0f, 3.0f, 2.0f, 4.0f, 0.0f, -1.0f};
  auto a = std::make_shared<Tensor>(values.data(), std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice());
  auto max_fn = std::make_shared<autograd::Max>(1, false);
  auto result = max_fn->Apply({a});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = max_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 1);
  test::ExpectTensorFloatEqual(grad_inputs[0],
                               {0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f});
}

TEST_P(AutogradReductionBackwardTest, MinBackward) {
  std::vector<float> values{1.0f, 3.0f, 2.0f, 4.0f, 0.0f, -1.0f};
  auto a = std::make_shared<Tensor>(values.data(), std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice());
  auto min_fn = std::make_shared<autograd::Min>(1, false);
  auto result = min_fn->Apply({a});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = min_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 1);
  test::ExpectTensorFloatEqual(grad_inputs[0],
                               {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f});
}

TEST_P(AutogradReductionBackwardTest, SumBackwardKeepDim) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto sum_fn = std::make_shared<autograd::Sum>(1, true);
  auto result = sum_fn->Apply({a});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 1},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = sum_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 1);
  test::ExpectTensorFloatEqual(grad_inputs[0],
                               {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f});
}

TEST_P(AutogradReductionBackwardTest, MeanBackwardKeepDim) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto mean_fn = std::make_shared<autograd::Mean>(1, true);
  auto result = mean_fn->Apply({a});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 1},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = mean_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 1);
  test::ExpectTensorFloatEqual(
      grad_inputs[0], {1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f,
                       1.0f / 3.0f, 1.0f / 3.0f});
}

TEST_P(AutogradReductionBackwardTest, InnerVectorizedSumAndMeanBackward) {
  const std::vector<std::pair<int64_t, int64_t>> shapes{
      {300, 128}, {10, 1024}, {5, 275}};
  for (const auto &[N, H] : shapes) {
    SCOPED_TRACE(::testing::Message() << "N=" << N << ", H=" << H);
    std::vector<float> go_vals(static_cast<size_t>(N));
    std::vector<float> exp_sum(static_cast<size_t>(N * H));
    std::vector<float> exp_mean(static_cast<size_t>(N * H));
    for (int64_t n = 0; n < N; ++n) {
      go_vals[static_cast<size_t>(n)] = static_cast<float>((n % 11) - 5) * 0.5f;
      for (int64_t h = 0; h < H; ++h) {
        exp_sum[static_cast<size_t>(n * H + h)] =
            go_vals[static_cast<size_t>(n)];
        exp_mean[static_cast<size_t>(n * H + h)] =
            go_vals[static_cast<size_t>(n)] / static_cast<float>(H);
      }
    }
    auto a = std::make_shared<Tensor>(std::vector<int64_t>{N, H},
                                      DataType::kFLOAT32, GetDevice(), true);
    a->Fill(1.0f);
    auto go = std::make_shared<Tensor>(go_vals.data(), std::vector<int64_t>{N},
                                       DataType::kFLOAT32, GetDevice());
    auto sum_fn = std::make_shared<autograd::Sum>(1, false);
    (void)sum_fn->Apply({a});
    test::ExpectTensorFloatEqual(sum_fn->Backward({go})[0], exp_sum);

    auto mean_fn = std::make_shared<autograd::Mean>(1, false);
    (void)mean_fn->Apply({a});
    test::ExpectTensorFloatEqual(mean_fn->Backward({go})[0], exp_mean);
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradReductionBackwardTest);
