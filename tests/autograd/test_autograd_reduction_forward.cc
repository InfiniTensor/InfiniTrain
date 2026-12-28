#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/reduction.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradReductionForwardTest
    : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradReductionForwardTest, SumForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto sum_fn = std::make_shared<autograd::Sum>(1, false);
  auto result = sum_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradReductionForwardTest, MeanForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto mean_fn = std::make_shared<autograd::Mean>(1, false);
  auto result = mean_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradReductionForwardTest, MaxForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto max_fn = std::make_shared<autograd::Max>(1, false);
  auto result = max_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradReductionForwardTest, MinForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto min_fn = std::make_shared<autograd::Min>(1, false);
  auto result = min_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradReductionForwardTest, SumKeepDim) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto sum_fn = std::make_shared<autograd::Sum>(1, true);
  auto result = sum_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradReductionForwardTest, MeanKeepDim) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto mean_fn = std::make_shared<autograd::Mean>(1, true);
  auto result = mean_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradReductionForwardTest, InnerVectorizedAndTailShapes) {
  const std::vector<std::pair<int64_t, int64_t>> shapes{
      {300, 128}, {72, 1024}, {12, 1024}, {5, 275}};
  for (const auto &[N, H] : shapes) {
    SCOPED_TRACE(::testing::Message() << "N=" << N << ", H=" << H);
    std::vector<float> vals(static_cast<size_t>(N * H));
    std::vector<float> exp_sum(static_cast<size_t>(N), 0.0f);
    std::vector<float> exp_mean(static_cast<size_t>(N), 0.0f);
    std::vector<float> exp_max(static_cast<size_t>(N));
    std::vector<float> exp_min(static_cast<size_t>(N));
    for (int64_t n = 0; n < N; ++n) {
      for (int64_t h = 0; h < H; ++h) {
        const float v = static_cast<float>(((n * 17 + h * 7) % 19) - 9) * 0.25f;
        vals[static_cast<size_t>(n * H + h)] = v;
        exp_sum[static_cast<size_t>(n)] += v;
        exp_max[static_cast<size_t>(n)] =
            h == 0 ? v : std::max(exp_max[static_cast<size_t>(n)], v);
        exp_min[static_cast<size_t>(n)] =
            h == 0 ? v : std::min(exp_min[static_cast<size_t>(n)], v);
      }
      exp_mean[static_cast<size_t>(n)] =
          exp_sum[static_cast<size_t>(n)] / static_cast<float>(H);
    }
    auto a = std::make_shared<Tensor>(vals.data(), std::vector<int64_t>{N, H},
                                      DataType::kFLOAT32, GetDevice());
    test::ExpectTensorNear(
        std::make_shared<autograd::Sum>(1, false)->Apply({a})[0], exp_sum,
        1e-4f);
    test::ExpectTensorNear(
        std::make_shared<autograd::Mean>(1, false)->Apply({a})[0], exp_mean,
        1e-5f);
    test::ExpectTensorFloatEqual(
        std::make_shared<autograd::Max>(1, false)->Apply({a})[0], exp_max);
    test::ExpectTensorFloatEqual(
        std::make_shared<autograd::Min>(1, false)->Apply({a})[0], exp_min);
  }
}

TEST_P(AutogradReductionForwardTest, SmallHVectorizedAndTailShapes) {
  struct Shape3D {
    int64_t n;
    int64_t h;
    int64_t w;
  };
  const std::vector<Shape3D> shapes{{4, 4, 128}, {3, 2, 35}};
  for (const auto &s : shapes) {
    SCOPED_TRACE(::testing::Message()
                 << "N=" << s.n << ", H=" << s.h << ", W=" << s.w);
    std::vector<float> vals(static_cast<size_t>(s.n * s.h * s.w));
    std::vector<float> exp_sum(static_cast<size_t>(s.n * s.w), 0.0f);
    for (int64_t n = 0; n < s.n; ++n) {
      for (int64_t h = 0; h < s.h; ++h) {
        for (int64_t w = 0; w < s.w; ++w) {
          const float v =
              static_cast<float>(((n * 13 + h * 5 + w * 3) % 17) - 8) * 0.25f;
          vals[static_cast<size_t>((n * s.h + h) * s.w + w)] = v;
          exp_sum[static_cast<size_t>(n * s.w + w)] += v;
        }
      }
    }
    auto a = std::make_shared<Tensor>(vals.data(),
                                      std::vector<int64_t>{s.n, s.h, s.w},
                                      DataType::kFLOAT32, GetDevice());
    test::ExpectTensorNear(
        std::make_shared<autograd::Sum>(1, false)->Apply({a})[0], exp_sum,
        1e-4f);
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradReductionForwardTest);
