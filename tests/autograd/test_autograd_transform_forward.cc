#include <stddef.h>
#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradTransformForwardTest
    : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradTransformForwardTest, TransposeForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto transpose_fn = std::make_shared<autograd::Transpose>(0, 1);
  auto result = transpose_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{3, 2}));
}

TEST_P(AutogradTransformForwardTest, SliceForward) {
  std::vector<float> values(16);
  std::iota(values.begin(), values.end(), 0.0f);
  auto a = std::make_shared<Tensor>(values.data(), std::vector<int64_t>{4, 4},
                                    DataType::kFLOAT32, GetDevice());
  auto slice_fn = std::make_shared<autograd::Slice>(std::vector<int64_t>{1, 1},
                                                    std::vector<int64_t>{3, 3},
                                                    std::vector<int64_t>{1, 1});
  auto result = slice_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
  test::ExpectTensorFloatEqual(result[0], {5.0f, 6.0f, 9.0f, 10.0f});
}

TEST_P(AutogradTransformForwardTest, SplitForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{4, 4},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto split_fn = std::make_shared<autograd::Split>(2, 0);
  auto result = split_fn->Apply({a});
  EXPECT_EQ(result.size(), 2);
}

TEST_P(AutogradTransformForwardTest, ConcatForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(2.0f);
  auto concat_fn = std::make_shared<autograd::Concat>(0);
  auto result = concat_fn->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{4, 2}));
}

TEST_P(AutogradTransformForwardTest, StackForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(2.0f);
  auto stack_fn = std::make_shared<autograd::Stack>(0);
  auto result = stack_fn->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{2, 2, 3}));
}

TEST_P(AutogradTransformForwardTest, TrilForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{3, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto tril_fn = std::make_shared<autograd::Tril>(0);
  auto result = tril_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradTransformForwardTest, TriuForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{3, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto triu_fn = std::make_shared<autograd::Triu>(0);
  auto result = triu_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradTransformForwardTest, MaskForwardBackwardVectorizedAndMixed) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "CUDA-only vectorized and broadcast Mask kernel test";
  }
  auto run_tail_case = [&](int64_t batch, int64_t mask_size, DataType in_dtype,
                           DataType mask_dtype) {
    const int64_t total = batch * mask_size;
    std::vector<float> x_vals(static_cast<size_t>(total));
    std::vector<float> m_vals(static_cast<size_t>(mask_size));
    std::vector<float> go_vals(static_cast<size_t>(total));
    std::vector<float> exp_y(static_cast<size_t>(total));
    std::vector<float> exp_gx(static_cast<size_t>(total));
    for (int64_t c = 0; c < mask_size; ++c) {
      m_vals[static_cast<size_t>(c)] = (c % 3 == 0) ? 1.0f : 0.0f;
    }
    for (int64_t b = 0; b < batch; ++b) {
      for (int64_t c = 0; c < mask_size; ++c) {
        const size_t idx = static_cast<size_t>(b * mask_size + c);
        const float xv = static_cast<float>(((b * 5 + c * 3) % 13) - 6) * 0.5f;
        const float gv = static_cast<float>(((b * 7 + c * 2) % 11) - 5) * 0.5f;
        x_vals[idx] = xv;
        go_vals[idx] = gv;
        const bool masked = (m_vals[static_cast<size_t>(c)] == 1.0f);
        exp_y[idx] = masked ? -9.5f : xv;
        exp_gx[idx] = masked ? 0.0f : gv;
      }
    }
    auto x_f32 = std::make_shared<Tensor>(
        x_vals.data(), std::vector<int64_t>{batch, mask_size},
        DataType::kFLOAT32, GetDevice());
    auto m_f32 = std::make_shared<Tensor>(m_vals.data(),
                                          std::vector<int64_t>{1, mask_size},
                                          DataType::kFLOAT32, GetDevice());
    auto go_f32 = std::make_shared<Tensor>(
        go_vals.data(), std::vector<int64_t>{batch, mask_size},
        DataType::kFLOAT32, GetDevice());
    auto x = in_dtype == DataType::kFLOAT32
                 ? x_f32
                 : std::make_shared<Tensor>(x_f32->To(in_dtype));
    auto m = mask_dtype == DataType::kFLOAT32
                 ? m_f32
                 : std::make_shared<Tensor>(m_f32->To(mask_dtype));
    auto go = in_dtype == DataType::kFLOAT32
                  ? go_f32
                  : std::make_shared<Tensor>(go_f32->To(in_dtype));
    x->set_requires_grad(true);
    auto fn = std::make_shared<autograd::Mask>(m, -9.5f);
    auto y = fn->Apply({x})[0];
    auto y_f32 = std::make_shared<Tensor>(y->To(DataType::kFLOAT32));
    test::ExpectTensorNear(y_f32, exp_y, 1e-4f);
    auto gx = fn->Backward({go})[0];
    auto gx_f32 = std::make_shared<Tensor>(gx->To(DataType::kFLOAT32));
    test::ExpectTensorNear(gx_f32, exp_gx, 1e-4f);
  };
  run_tail_case(70, 64, DataType::kFLOAT32, DataType::kFLOAT32);
  run_tail_case(70, 64, DataType::kBFLOAT16, DataType::kFLOAT32);
  run_tail_case(70, 64, DataType::kBFLOAT16, DataType::kBFLOAT16);
  run_tail_case(5, 13, DataType::kFLOAT32, DataType::kFLOAT32);
  run_tail_case(5, 1, DataType::kFLOAT32, DataType::kFLOAT32);
  // Row-broadcast {4, 1} on {4, 16} must not take trailing-broadcast vector
  // path.
  std::vector<float> rx(64, 2.0f);
  std::vector<float> rm = {0.0f, 1.0f, 0.0f, 1.0f};
  std::vector<float> rexp(64, 2.0f);
  for (int r : {1, 3}) {
    for (int c = 0; c < 16; ++c) {
      rexp[static_cast<size_t>(r * 16 + c)] = -4.0f;
    }
  }
  auto tx = std::make_shared<Tensor>(rx.data(), std::vector<int64_t>{4, 16},
                                     DataType::kFLOAT32, GetDevice());
  auto tm = std::make_shared<Tensor>(rm.data(), std::vector<int64_t>{4, 1},
                                     DataType::kFLOAT32, GetDevice());
  auto ty = std::make_shared<autograd::Mask>(tm, -4.0f)->Apply({tx})[0];
  test::ExpectTensorNear(ty, rexp, 1e-5f);
}

INFINI_TRAIN_REGISTER_TEST(AutogradTransformForwardTest);
