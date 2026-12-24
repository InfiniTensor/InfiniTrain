#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradViewStrideTest : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradViewStrideTest, ChainedViewForwardBackward) {
  std::vector<float> vals(24);
  std::iota(vals.begin(), vals.end(), 1.0f);
  auto x = std::make_shared<Tensor>(vals.data(), std::vector<int64_t>{2, 3, 4},
                                    DataType::kFLOAT32, GetDevice());
  x->RequiresGrad();

  // Slice -> View -> Transpose -> Permute -> Sum
  auto s = x->Slice(2, 0, 2, 1);         // [2, 3, 2], non-contiguous
  auto v = s->View({2, 3, 1, 2});        // non-contiguous View
  auto t = v->Transpose(1, 3);           // [2, 2, 1, 3]
  auto p = t->Permute({0, 3, 2, 1});     // [2, 3, 1, 2]
  auto loss = p->Sum(3)->Sum(2)->Sum(1)->Sum(0);
  loss->Backward();

  ASSERT_NE(x->grad(), nullptr);
  // First 2 columns of each row of length 4 were selected => grad 1, rest 0.
  std::vector<float> expected_grad(24, 0.0f);
  for (int b = 0; b < 2; ++b) {
    for (int r = 0; r < 3; ++r) {
      expected_grad[b * 12 + r * 4 + 0] = 1.0f;
      expected_grad[b * 12 + r * 4 + 1] = 1.0f;
    }
  }
  test::ExpectTensorNear(x->grad(), expected_grad, 1e-5f);
}

TEST_P(AutogradViewStrideTest, ExpandBackwardBroadcastReduction) {
  std::vector<float> vals = {1.0f, 2.0f, 3.0f};
  auto x = std::make_shared<Tensor>(vals.data(), std::vector<int64_t>{1, 3, 1},
                                    DataType::kFLOAT32, GetDevice());
  x->RequiresGrad();

  // Expand adds leading dim=2 and broadcasts dim 1 (1->4) and dim 3 (1->5).
  auto y = x->Expand({2, 4, 3, 5});
  auto grad_y = std::make_shared<Tensor>(std::vector<int64_t>{2, 4, 3, 5},
                                         DataType::kFLOAT32, GetDevice());
  grad_y->Fill(1.0f);
  y->Backward(grad_y);

  ASSERT_NE(x->grad(), nullptr);
  EXPECT_EQ(x->grad()->Dims(), (std::vector<int64_t>{1, 3, 1}));
  // Each element of x is repeated 2 * 4 * 5 = 40 times.
  test::ExpectTensorNear(x->grad(), {40.0f, 40.0f, 40.0f}, 1e-4f);
}

TEST_P(AutogradViewStrideTest, StridedElementwiseBinaryBackward) {
  std::vector<float> a_vals(12);
  std::iota(a_vals.begin(), a_vals.end(), 1.0f);
  std::vector<float> b_vals = {2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f};
  auto a = std::make_shared<Tensor>(a_vals.data(), std::vector<int64_t>{2, 6},
                                    DataType::kFLOAT32, GetDevice());
  auto b = std::make_shared<Tensor>(b_vals.data(), std::vector<int64_t>{1, 6},
                                    DataType::kFLOAT32, GetDevice());
  a->RequiresGrad();
  b->RequiresGrad();

  // RoPE-like strided slice with step=2 + broadcast multiply.
  auto a_even = a->Slice(1, 0, 6, 2);  // [2, 3]
  auto b_odd = b->Slice(1, 1, 6, 2);   // [1, 3] -> {3, 5, 7}
  auto out = a_even->Mul(b_odd);       // [2, 3]
  auto loss = out->Sum(1)->Sum(0);
  loss->Backward();

  ASSERT_NE(a->grad(), nullptr);
  ASSERT_NE(b->grad(), nullptr);
  // grad_a at even columns equals b_odd = {3, 5, 7}; odd columns = 0.
  test::ExpectTensorNear(
      a->grad(),
      {3.0f, 0.0f, 5.0f, 0.0f, 7.0f, 0.0f, 3.0f, 0.0f, 5.0f, 0.0f, 7.0f, 0.0f},
      1e-4f);
  // grad_b at odd columns equals sum over batch of a_even:
  // col0: 1+7=8, col2: 3+9=12, col4: 5+11=16.
  test::ExpectTensorNear(b->grad(), {0.0f, 8.0f, 0.0f, 12.0f, 0.0f, 16.0f},
                         1e-4f);
}

TEST_P(AutogradViewStrideTest, MatmulWithTransposedRhsZeroCopyParity) {
  std::vector<float> q_vals = {1, 2, 3, 4, 5, 6};   // [1, 2, 3]
  std::vector<float> k_vals = {1, 0, 2, 0, 1, -1};  // [1, 2, 3]
  auto q = std::make_shared<Tensor>(q_vals.data(), std::vector<int64_t>{1, 2, 3},
                                    DataType::kFLOAT32, GetDevice());
  auto k = std::make_shared<Tensor>(k_vals.data(), std::vector<int64_t>{1, 2, 3},
                                    DataType::kFLOAT32, GetDevice());
  q->RequiresGrad();
  k->RequiresGrad();

  auto kt = k->Transpose(-2, -1);  // [1, 3, 2], col-major zero-copy view
  EXPECT_EQ(kt->Storage(), k->Storage());
  auto att = q->Matmul(kt);  // [1, 2, 2]: [[7, -1], [16, -1]]
  test::ExpectTensorNear(att, {7.0f, -1.0f, 16.0f, -1.0f}, 1e-4f);

  auto loss = att->Sum(2)->Sum(1)->Sum(0);
  loss->Backward();

  // grad_q = ones(2,2) @ k = [[1, 1, 1], [1, 1, 1]]
  test::ExpectTensorNear(q->grad(), {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f}, 1e-4f);
  // grad_k = ones(2,2)^T @ q = [[5, 7, 9], [5, 7, 9]]
  test::ExpectTensorNear(k->grad(), {5.0f, 7.0f, 9.0f, 5.0f, 7.0f, 9.0f}, 1e-4f);
}

TEST_P(AutogradViewStrideTest, LinearNonContiguousInputAndWeightParity) {
  // Input [3, 2] transposed -> [2, 3] (non-contiguous); weight [4, 3] sliced ->
  // [2, 3] (non-contiguous).
  std::vector<float> x_vals = {1, 4, 2, 5, 3, 6};  // transpose => [[1,2,3],[4,5,6]]
  std::vector<float> w_vals = {1, 0, 1, 0, 1, 0, 2, 1, 0, 1, 1, 1};  // [4, 3]
  auto x_raw = std::make_shared<Tensor>(
      x_vals.data(), std::vector<int64_t>{3, 2}, DataType::kFLOAT32,
      GetDevice());
  auto w_raw = std::make_shared<Tensor>(
      w_vals.data(), std::vector<int64_t>{4, 3}, DataType::kFLOAT32,
      GetDevice());
  x_raw->RequiresGrad();
  w_raw->RequiresGrad();

  auto x = x_raw->Transpose(0, 1);           // [2, 3]
  auto w = w_raw->Slice(0, 0, 4, 2);         // rows 0 & 2: [[1,0,1],[2,1,0]]
  auto y = std::make_shared<autograd::Linear>()->Apply({x, w})[0];
  // y = [[1*1+2*0+3*1, 1*2+2*1+3*0], [4*1+5*0+6*1, 4*2+5*1+6*0]] = [[4,4],[10,13]]
  test::ExpectTensorNear(y, {4.0f, 4.0f, 10.0f, 13.0f}, 1e-4f);

  auto loss = y->Sum(1)->Sum(0);
  loss->Backward();
  ASSERT_NE(x_raw->grad(), nullptr);
  ASSERT_NE(w_raw->grad(), nullptr);
  // dL/dx = [[3, 1, 1], [3, 1, 1]] -> dL/dx_raw = transpose = [[3,3],[1,1],[1,1]]
  test::ExpectTensorNear(x_raw->grad(), {3.0f, 3.0f, 1.0f, 1.0f, 1.0f, 1.0f},
                         1e-4f);
  // dL/dw_slice = [[5, 7, 9], [5, 7, 9]] at rows 0 and 2, rows 1 and 3 are 0.
  test::ExpectTensorNear(
      w_raw->grad(),
      {5.0f, 7.0f, 9.0f, 0.0f, 0.0f, 0.0f, 5.0f, 7.0f, 9.0f, 0.0f, 0.0f, 0.0f},
      1e-4f);
}

TEST_P(AutogradViewStrideTest, SplitAndNarrowBackwardWithSharedStorageStep) {
  std::vector<float> vals = {1.0f, 2.0f, 3.0f, 4.0f};
  auto param = std::make_shared<Tensor>(vals.data(), std::vector<int64_t>{4},
                                        DataType::kFLOAT32, GetDevice());
  param->RequiresGrad();

  auto parts = param->Split(2, 0);
  ASSERT_EQ(parts.size(), 2u);
  EXPECT_EQ(parts[0]->Storage(), param->Storage());
  EXPECT_EQ(parts[1]->Storage(), param->Storage());

  auto loss = parts[0]->Mul(2.0f)->Sum(0);  // only branch 0 used
  loss->Backward();

  test::ExpectTensorNear(param->grad(), {2.0f, 2.0f, 0.0f, 0.0f}, 1e-5f);

  optimizers::SGD opt({param}, /*lr=*/0.5f);
  opt.Step();
  test::ExpectTensorNear(param, {0.0f, 1.0f, 3.0f, 4.0f}, 1e-5f);
}

INFINI_TRAIN_REGISTER_TEST(AutogradViewStrideTest);
