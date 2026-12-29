#include <stddef.h>
#include <stdint.h>

#include <functional>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradTransformBackwardTest
    : public infini_train::test::InfiniTrainTest {
 protected:
  void CheckTranspose(const std::vector<int64_t> &dims, int dim0, int dim1) {
    SCOPED_TRACE(::testing::Message()
                 << "rank=" << dims.size() << " axes=" << dim0 << "," << dim1);
    const int rank = static_cast<int>(dims.size());
    const int a = dim0 < 0 ? dim0 + rank : dim0;
    const int b = dim1 < 0 ? dim1 + rank : dim1;
    auto out_dims = dims;
    std::swap(out_dims[a], out_dims[b]);

    const int64_t n = std::accumulate(dims.begin(), dims.end(), int64_t{1},
                                      std::multiplies<int64_t>());
    std::vector<float> values(n), grad(n), expected(n), expected_grad(n);
    std::iota(values.begin(), values.end(), 0.0f);
    std::iota(grad.begin(), grad.end(), 1.0f);

    // Scatter input values and gather gradients using explicit coordinates.
    std::vector<int64_t> coords(rank);
    for (int64_t i = 0; i < n; ++i) {
      int64_t remaining = i;
      for (int d = rank - 1; d >= 0; --d) {
        coords[d] = remaining % dims[d];
        remaining /= dims[d];
      }
      std::swap(coords[a], coords[b]);
      int64_t j = 0;
      for (int d = 0; d < rank; ++d) {
        j = j * out_dims[d] + coords[d];
      }
      expected[j] = values[i];
      expected_grad[i] = grad[j];
    }

    auto input = std::make_shared<Tensor>(values.data(), dims,
                                          DataType::kFLOAT32, GetDevice());
    input->set_requires_grad(true);
    auto output = input->Transpose(dim0, dim1);
    ASSERT_EQ(output->Dims(), out_dims);
    test::ExpectTensorFloatEqual(output, expected);

    output->Backward(std::make_shared<Tensor>(grad.data(), out_dims,
                                              DataType::kFLOAT32, GetDevice()));
    ASSERT_NE(input->grad(), nullptr);
    EXPECT_EQ(input->grad()->Dims(), dims);
    test::ExpectTensorFloatEqual(input->grad(), expected_grad);
  }
};

TEST_P(AutogradTransformBackwardTest, TransposeForwardAndBackwardValues) {
  CheckTranspose({2, 3}, 0, 1);
  CheckTranspose({2, 3, 4}, -1, 0);
  CheckTranspose({2, 3, 4}, 1, 1);
  CheckTranspose({2, 3, 2, 2, 2, 2, 2, 2}, 1, 6);
  CheckTranspose({2, 1, 2, 1, 1, 2, 1, 1, 3, 2, 1, 2, 1, 1, 2, 4}, 8, 15);
}

TEST_P(AutogradTransformBackwardTest, Transpose9D) {
  CheckTranspose({2, 2, 2, 2, 2, 2, 2, 2, 3}, -9, -1);
}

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

INFINI_TRAIN_REGISTER_TEST(AutogradTransformBackwardTest);
