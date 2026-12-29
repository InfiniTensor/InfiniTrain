#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/sparse.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradTransformBackwardTest
    : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradTransformBackwardTest, TransposeBackward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto transpose_fn = std::make_shared<autograd::Transpose>(0, 1);
  auto result = transpose_fn->Apply({a});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{3, 2},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = transpose_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 1);
}

TEST_P(AutogradTransformBackwardTest, SplitBackwardValues) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 5},
                                        DataType::kFLOAT32, GetDevice(), true);
  auto split = std::make_shared<autograd::Split>(2, 1);
  auto outputs = split->Apply({input});
  ASSERT_EQ(outputs.size(), 3);

  std::vector<std::shared_ptr<Tensor>> grad_outputs;
  for (size_t i = 0; i < outputs.size(); ++i) {
    auto grad = std::make_shared<Tensor>(outputs[i]->Dims(), DataType::kFLOAT32,
                                         GetDevice());
    grad->Fill(static_cast<float>(i + 1));
    grad_outputs.push_back(grad);
  }

  auto grad_inputs = split->Backward(grad_outputs);
  ASSERT_EQ(grad_inputs.size(), 1);
  test::ExpectTensorFloatEqual(grad_inputs[0], {1.0f, 1.0f, 2.0f, 2.0f, 3.0f,
                                                1.0f, 1.0f, 2.0f, 2.0f, 3.0f});
}

TEST_P(AutogradTransformBackwardTest, StackBackwardValues) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  auto stack = std::make_shared<autograd::Stack>(1);
  auto outputs = stack->Apply({a, b});
  ASSERT_EQ(outputs.size(), 1);

  std::vector<float> grad_values(12);
  std::iota(grad_values.begin(), grad_values.end(), 0.0f);
  auto grad_output = std::make_shared<Tensor>(
      grad_values.data(), outputs[0]->Dims(), DataType::kFLOAT32, GetDevice());
  auto grad_inputs = stack->Backward({grad_output});
  ASSERT_EQ(grad_inputs.size(), 2);
  test::ExpectTensorFloatEqual(grad_inputs[0],
                               {0.0f, 1.0f, 2.0f, 6.0f, 7.0f, 8.0f});
  test::ExpectTensorFloatEqual(grad_inputs[1],
                               {3.0f, 4.0f, 5.0f, 9.0f, 10.0f, 11.0f});
}

TEST_P(AutogradTransformBackwardTest, ConcatBackwardValues) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                    DataType::kFLOAT32, GetDevice(), true);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 1},
                                    DataType::kFLOAT32, GetDevice(), true);
  auto concat = std::make_shared<autograd::Concat>(1);
  auto outputs = concat->Apply({a, b});
  ASSERT_EQ(outputs.size(), 1);

  std::vector<float> grad_values(6);
  std::iota(grad_values.begin(), grad_values.end(), 0.0f);
  auto grad_output = std::make_shared<Tensor>(
      grad_values.data(), outputs[0]->Dims(), DataType::kFLOAT32, GetDevice());
  auto grad_inputs = concat->Backward({grad_output});
  ASSERT_EQ(grad_inputs.size(), 2);
  test::ExpectTensorFloatEqual(grad_inputs[0], {0.0f, 1.0f, 3.0f, 4.0f});
  test::ExpectTensorFloatEqual(grad_inputs[1], {2.0f, 5.0f});
}

TEST_P(AutogradTransformBackwardTest, ExpandedIndexEmbeddingForwardAndBackward) {
  std::vector<float> weight_vals = {
      1.0f, 2.0f, 3.0f,  // row 0
      4.0f, 5.0f, 6.0f,  // row 1
      7.0f, 8.0f, 9.0f,  // row 2
      10.0f, 11.0f, 12.0f,  // row 3
  };
  auto weight_exp = std::make_shared<Tensor>(
      weight_vals.data(), std::vector<int64_t>{4, 3}, DataType::kFLOAT32,
      GetDevice());
  weight_exp->RequiresGrad();
  auto weight_ref = std::make_shared<Tensor>(
      weight_vals.data(), std::vector<int64_t>{4, 3}, DataType::kFLOAT32,
      GetDevice());
  weight_ref->RequiresGrad();

  auto idx_1_cpu =
      std::make_shared<Tensor>(std::vector<int64_t>{1}, DataType::kINT64);
  static_cast<int64_t *>(idx_1_cpu->DataPtr())[0] = 2;
  auto idx_1 = std::make_shared<Tensor>(idx_1_cpu->To(GetDevice()));
  auto idx_expanded = idx_1->Expand({4});
  EXPECT_FALSE(idx_expanded->IsContiguous());

  auto idx_rep_cpu =
      std::make_shared<Tensor>(std::vector<int64_t>{4}, DataType::kINT64);
  for (int i = 0; i < 4; ++i) {
    static_cast<int64_t *>(idx_rep_cpu->DataPtr())[i] = 2;
  }
  auto idx_rep = std::make_shared<Tensor>(idx_rep_cpu->To(GetDevice()));

  auto emb_exp = std::make_shared<autograd::Embedding>();
  auto out_exp = emb_exp->Apply({idx_expanded, weight_exp})[0];
  auto emb_ref = std::make_shared<autograd::Embedding>();
  auto out_ref = emb_ref->Apply({idx_rep, weight_ref})[0];

  test::ExpectTensorFloatEqual(
      out_exp, {7.0f, 8.0f, 9.0f, 7.0f, 8.0f, 9.0f,
                7.0f, 8.0f, 9.0f, 7.0f, 8.0f, 9.0f});
  test::ExpectTensorFloatEqual(
      out_ref, {7.0f, 8.0f, 9.0f, 7.0f, 8.0f, 9.0f,
                7.0f, 8.0f, 9.0f, 7.0f, 8.0f, 9.0f});

  std::vector<float> grad_vals = {
      1.0f, 2.0f, 3.0f,
      4.0f, 5.0f, 6.0f,
      7.0f, 8.0f, 9.0f,
      10.0f, 11.0f, 12.0f,
  };
  auto grad_exp = std::make_shared<Tensor>(
      grad_vals.data(), std::vector<int64_t>{4, 3}, DataType::kFLOAT32,
      GetDevice());
  auto grad_ref = std::make_shared<Tensor>(
      grad_vals.data(), std::vector<int64_t>{4, 3}, DataType::kFLOAT32,
      GetDevice());
  out_exp->Backward(grad_exp);
  out_ref->Backward(grad_ref);

  // Row 2 should receive the sum of all 4 rows: (22, 26, 30); others 0.
  test::ExpectTensorFloatEqual(
      weight_exp->grad(),
      {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
       22.0f, 26.0f, 30.0f, 0.0f, 0.0f, 0.0f});
  test::ExpectTensorFloatEqual(
      weight_ref->grad(),
      {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
       22.0f, 26.0f, 30.0f, 0.0f, 0.0f, 0.0f});
}

TEST_P(AutogradTransformBackwardTest,
       TransposeBranchMergeAsymmetricGradBothOrders) {
  std::vector<float> x_vals = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> upstream_vals = {1.0f, 2.0f, 3.0f, 4.0f};

  // Order 1: y = mid + mid.T (contiguous branch first, transposed second)
  {
    auto x = std::make_shared<Tensor>(
        x_vals.data(), std::vector<int64_t>{2, 2}, DataType::kFLOAT32,
        GetDevice());
    x->RequiresGrad();
    auto mid = x * 1.0f;
    auto y = mid + mid->Transpose(0, 1);
    auto upstream = std::make_shared<Tensor>(
        upstream_vals.data(), std::vector<int64_t>{2, 2}, DataType::kFLOAT32,
        GetDevice());
    y->Backward(upstream);
    test::ExpectTensorFloatEqual(x->grad(), {2.0f, 5.0f, 5.0f, 8.0f});
    // Upstream grad must not be mutated in-place.
    test::ExpectTensorFloatEqual(upstream, {1.0f, 2.0f, 3.0f, 4.0f});
  }

  // Order 2: y = mid.T + mid (transposed branch first, contiguous second)
  {
    auto x = std::make_shared<Tensor>(
        x_vals.data(), std::vector<int64_t>{2, 2}, DataType::kFLOAT32,
        GetDevice());
    x->RequiresGrad();
    auto mid = x * 1.0f;
    auto y = mid->Transpose(0, 1) + mid;
    auto upstream = std::make_shared<Tensor>(
        upstream_vals.data(), std::vector<int64_t>{2, 2}, DataType::kFLOAT32,
        GetDevice());
    y->Backward(upstream);
    test::ExpectTensorFloatEqual(x->grad(), {2.0f, 5.0f, 5.0f, 8.0f});
    test::ExpectTensorFloatEqual(upstream, {1.0f, 2.0f, 3.0f, 4.0f});
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradTransformBackwardTest);
