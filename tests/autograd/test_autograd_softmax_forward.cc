#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/softmax.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradSoftmaxForwardTest : public infini_train::test::InfiniTrainTest {
};

TEST_P(AutogradSoftmaxForwardTest, SoftmaxForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto softmax_fn = std::make_shared<autograd::Softmax>(1);
  auto result = softmax_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{2, 3}));
}

TEST_P(AutogradSoftmaxForwardTest, SoftmaxDim0) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{4, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto softmax_fn = std::make_shared<autograd::Softmax>(0);
  auto result = softmax_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{4, 3}));
}

TEST_P(AutogradSoftmaxForwardTest, SoftmaxLastDim) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 4},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto softmax_fn = std::make_shared<autograd::Softmax>(2);
  auto result = softmax_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{2, 3, 4}));
}

TEST_P(AutogradSoftmaxForwardTest, WarpAndBlockLastDimShapes) {
  const std::vector<std::pair<int64_t, int64_t>> shapes{
      {3, 3}, {35, 17}, {130, 64}, {40, 128}, {33, 200}, {10, 300}};
  for (const auto &[outer, axis] : shapes) {
    SCOPED_TRACE(::testing::Message()
                 << "outer=" << outer << ", axis=" << axis);
    std::vector<float> vals(static_cast<size_t>(outer * axis));
    std::vector<float> expected(static_cast<size_t>(outer * axis));
    for (int64_t r = 0; r < outer; ++r) {
      double row_max = -1e30;
      for (int64_t c = 0; c < axis; ++c) {
        const float v =
            static_cast<float>(((r * 13 + c * 7) % 23) - 11) * 0.25f;
        vals[static_cast<size_t>(r * axis + c)] = v;
        row_max = std::max(row_max, static_cast<double>(v));
      }
      double row_sum = 0.0;
      for (int64_t c = 0; c < axis; ++c) {
        const double e = std::exp(
            static_cast<double>(vals[static_cast<size_t>(r * axis + c)]) -
            row_max);
        expected[static_cast<size_t>(r * axis + c)] = static_cast<float>(e);
        row_sum += e;
      }
      for (int64_t c = 0; c < axis; ++c) {
        const double e = std::exp(
            static_cast<double>(vals[static_cast<size_t>(r * axis + c)]) -
            row_max);
        expected[static_cast<size_t>(r * axis + c)] =
            static_cast<float>(e / row_sum);
      }
    }
    auto a =
        std::make_shared<Tensor>(vals.data(), std::vector<int64_t>{outer, axis},
                                 DataType::kFLOAT32, GetDevice());
    auto out = std::make_shared<autograd::Softmax>(1)->Apply({a});
    test::ExpectTensorNear(out[0], expected, 1e-5f);
  }
}

TEST_P(AutogradSoftmaxForwardTest, WarpLastDimBFloat16) {
  SKIP_CPU();
  const std::vector<std::pair<int64_t, int64_t>> shapes{{65, 64}, {33, 200}};
  for (const auto &[outer, axis] : shapes) {
    SCOPED_TRACE(::testing::Message()
                 << "outer=" << outer << ", axis=" << axis);
    std::vector<float> vals(static_cast<size_t>(outer * axis));
    std::vector<float> expected(static_cast<size_t>(outer * axis));
    for (int64_t r = 0; r < outer; ++r) {
      double row_max = -1e30;
      for (int64_t c = 0; c < axis; ++c) {
        // Exact in BF16 (multiples of 0.25 within [-2, 2]).
        const float v = static_cast<float>(((r * 11 + c * 5) % 17) - 8) * 0.25f;
        vals[static_cast<size_t>(r * axis + c)] = v;
        row_max = std::max(row_max, static_cast<double>(v));
      }
      double row_sum = 0.0;
      for (int64_t c = 0; c < axis; ++c) {
        row_sum += std::exp(
            static_cast<double>(vals[static_cast<size_t>(r * axis + c)]) -
            row_max);
      }
      for (int64_t c = 0; c < axis; ++c) {
        const double e = std::exp(
            static_cast<double>(vals[static_cast<size_t>(r * axis + c)]) -
            row_max);
        expected[static_cast<size_t>(r * axis + c)] =
            static_cast<float>(e / row_sum);
      }
    }
    auto a_fp32 =
        std::make_shared<Tensor>(vals.data(), std::vector<int64_t>{outer, axis},
                                 DataType::kFLOAT32, GetDevice());
    auto a_bf16 = std::make_shared<Tensor>(a_fp32->To(DataType::kBFLOAT16));
    auto out = std::make_shared<autograd::Softmax>(1)->Apply({a_bf16});
    auto out_fp32 = std::make_shared<Tensor>(out[0]->To(DataType::kFLOAT32));
    test::ExpectTensorNear(out_fp32, expected, 5e-3f);
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradSoftmaxForwardTest);
