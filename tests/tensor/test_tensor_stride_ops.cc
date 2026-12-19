#include <cstdint>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/stride_feedback.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class TensorStrideOpsTest : public infini_train::test::InfiniTrainTest {};

namespace {
std::shared_ptr<Tensor> MakeRange(const std::vector<int64_t> &dims, float start,
                                  Device device) {
  int64_t num_elements = 1;
  for (const auto dim : dims) {
    num_elements *= dim;
  }
  std::vector<float> values(num_elements);
  std::iota(values.begin(), values.end(), start);
  return std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32,
                                  device);
}

std::vector<float> FlatValues(const std::shared_ptr<Tensor> &tensor) {
  auto cpu_tensor = tensor->To(Device());
  const float *data = static_cast<const float *>(cpu_tensor.DataPtr());
  return std::vector<float>(data, data + cpu_tensor.NumElements());
}
}  // namespace

TEST_P(TensorStrideOpsTest, ElementwiseUnaryOnTransposedView) {
  auto base = MakeRange({2, 3}, 0.0f, GetDevice());
  auto view = base->Transpose(0, 1);
  ASSERT_FALSE(view->IsContiguous());

  auto out = view->Neg();

  EXPECT_TRUE(out->IsContiguous());
  EXPECT_EQ(out->Dims(), (std::vector<int64_t>{3, 2}));
  test::ExpectTensorFloatEqual(out, {0.0f, -3.0f, -1.0f, -4.0f, -2.0f, -5.0f});
}

TEST_P(TensorStrideOpsTest, ElementwiseBinaryOnTransposedViews) {
  auto a = MakeRange({2, 3}, 0.0f, GetDevice())->Transpose(0, 1);
  auto b = MakeRange({2, 3}, 10.0f, GetDevice())->Transpose(0, 1);
  ASSERT_FALSE(a->IsContiguous());
  ASSERT_FALSE(b->IsContiguous());

  auto out = a->Add(b);

  EXPECT_EQ(out->Dims(), (std::vector<int64_t>{3, 2}));
  test::ExpectTensorFloatEqual(out, {10.0f, 16.0f, 12.0f, 18.0f, 14.0f, 20.0f});
}

TEST_P(TensorStrideOpsTest, ElementwiseScalarOnSlicedView) {
  auto base = MakeRange({4, 4}, 0.0f, GetDevice());
  auto view = base->Slice(1, 1, 3);
  ASSERT_FALSE(view->IsContiguous());

  auto out = view->Add(100.0f);

  EXPECT_EQ(out->Dims(), (std::vector<int64_t>{4, 2}));
  test::ExpectTensorFloatEqual(
      out, {101.0f, 102.0f, 105.0f, 106.0f, 109.0f, 110.0f, 113.0f, 114.0f});
}

TEST_P(TensorStrideOpsTest, CastOnTransposedView) {
  auto base = MakeRange({2, 3}, 0.0f, GetDevice());
  auto view = base->Transpose(0, 1);
  ASSERT_FALSE(view->IsContiguous());

  // To() needs a shared owner, so the by-value results are wrapped again.
  auto casted = std::make_shared<Tensor>(view->To(DataType::kBFLOAT16));
  EXPECT_EQ(casted->Dtype(), DataType::kBFLOAT16);

  auto back = std::make_shared<Tensor>(casted->To(DataType::kFLOAT32));
  test::ExpectTensorFloatEqual(back, {0.0f, 3.0f, 1.0f, 4.0f, 2.0f, 5.0f});
}

TEST_P(TensorStrideOpsTest, FillOnNarrowViewOnlyTouchesViewElements) {
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{3, 4},
                                       DataType::kFLOAT32, GetDevice());
  base->Fill(0.0f);

  auto view = base->Narrow(1, 1, 2);
  ASSERT_FALSE(view->IsContiguous());
  view->Fill(7.0f);

  test::ExpectTensorFloatEqual(base, {0.0f, 7.0f, 7.0f, 0.0f, 0.0f, 7.0f, 7.0f,
                                      0.0f, 0.0f, 7.0f, 7.0f, 0.0f});
  test::ExpectTensorFloatEqual(view->Contiguous(),
                               {7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f});
}

TEST_P(TensorStrideOpsTest, FillOnTransposedViewCoversWholeStorage) {
  auto base = MakeRange({2, 3}, 0.0f, GetDevice());
  auto view = base->Transpose(0, 1);
  ASSERT_FALSE(view->IsContiguous());

  view->Fill(9.0f);

  test::ExpectTensorFloatEqual(base, 9.0f);
}

TEST_P(TensorStrideOpsTest, LayerNormOnTransposedViewMatchesDense) {
  // LayerNorm only accepts [bs, seq, embed] inputs.
  auto base = MakeRange({2, 3, 2}, 0.0f, GetDevice());
  auto view = base->Transpose(1, 2);
  ASSERT_FALSE(view->IsContiguous());
  ASSERT_EQ(view->Dims(), (std::vector<int64_t>{2, 2, 3}));

  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{3},
                                         DataType::kFLOAT32, GetDevice());
  weight->Fill(1.0f);
  auto bias = std::make_shared<Tensor>(std::vector<int64_t>{3},
                                       DataType::kFLOAT32, GetDevice());
  bias->Fill(0.0f);

  auto fn = std::make_shared<autograd::LayerNorm>(1e-5f);
  auto strided = fn->Apply({view, weight, bias})[0];
  auto dense = fn->Apply({view->Contiguous(), weight, bias})[0];

  EXPECT_EQ(strided->Dims(), dense->Dims());
  test::ExpectTensorNear(strided, FlatValues(dense), 1e-6f);
}

TEST_P(TensorStrideOpsTest, RMSNormOnTransposedViewMatchesDense) {
  auto base = MakeRange({2, 3}, 1.0f, GetDevice());
  auto view = base->Transpose(0, 1);
  ASSERT_FALSE(view->IsContiguous());

  nn::RMSNorm norm(2, 1e-6f, GetDevice());
  auto strided = norm.Forward({view})[0];
  auto dense = norm.Forward({view->Contiguous()})[0];

  EXPECT_EQ(strided->Dims(), dense->Dims());
  test::ExpectTensorNear(strided, FlatValues(dense), 1e-6f);
}

TEST_P(TensorStrideOpsTest, LinearOnTransposedInputMatchesDense) {
  auto base = MakeRange({3, 4}, 0.0f, GetDevice());
  auto view = base->Transpose(0, 1);
  ASSERT_FALSE(view->IsContiguous());

  auto weight = MakeRange({2, 3}, 1.0f, GetDevice());
  auto fn = std::make_shared<autograd::Linear>();
  auto strided = fn->Apply({view, weight})[0];
  auto dense = fn->Apply({view->Contiguous(), weight})[0];

  EXPECT_EQ(strided->Dims(), (std::vector<int64_t>{4, 2}));
  test::ExpectTensorNear(strided, FlatValues(dense), 1e-5f);
}

TEST_P(TensorStrideOpsTest, MatmulOnTransposedInputsMatchesDense) {
  auto a = MakeRange({3, 2}, 0.0f, GetDevice())->Transpose(0, 1);
  auto b = MakeRange({4, 3}, 1.0f, GetDevice())->Transpose(0, 1);
  ASSERT_FALSE(a->IsContiguous());
  ASSERT_FALSE(b->IsContiguous());

  auto strided = a->Matmul(b);
  auto dense = a->Contiguous()->Matmul(b->Contiguous());

  EXPECT_EQ(strided->Dims(), (std::vector<int64_t>{2, 4}));
  test::ExpectTensorNear(strided, FlatValues(dense), 1e-5f);
}

TEST_P(TensorStrideOpsTest, LinearOnNarrowedInputMatchesDense) {
  auto base = MakeRange({4, 6}, 0.0f, GetDevice());
  auto view = base->Narrow(1, 1, 4);
  ASSERT_FALSE(view->IsContiguous());

  auto weight = MakeRange({3, 4}, 1.0f, GetDevice());
  auto fn = std::make_shared<autograd::Linear>();
  auto strided = fn->Apply({view, weight})[0];
  auto dense = fn->Apply({view->Contiguous(), weight})[0];

  EXPECT_EQ(strided->Dims(), (std::vector<int64_t>{4, 3}));
  test::ExpectTensorNear(strided, FlatValues(dense), 1e-5f);
}

TEST_P(TensorStrideOpsTest, MatmulOnSlicedBatchMatchesDense) {
  // Slicing an inner dimension keeps the batch stride larger than the dense
  // one, so both operands stay strided views.
  auto a = MakeRange({2, 3, 3}, 0.0f, GetDevice())->Slice(1, 1, 3);
  auto b = MakeRange({2, 3, 4}, 1.0f, GetDevice())->Slice(2, 1, 3);
  ASSERT_FALSE(a->IsContiguous());
  ASSERT_FALSE(b->IsContiguous());

  auto strided = a->Matmul(b);
  auto dense = a->Contiguous()->Matmul(b->Contiguous());

  EXPECT_EQ(strided->Dims(), (std::vector<int64_t>{2, 2, 2}));
  test::ExpectTensorNear(strided, FlatValues(dense), 1e-5f);
}

TEST_P(TensorStrideOpsTest, LinearGradientsOnTransposedInputMatchDense) {
  auto fn = std::make_shared<autograd::Linear>();

  auto strided_base = MakeRange({3, 4}, 0.0f, GetDevice());
  strided_base->RequiresGrad();
  auto strided_weight = MakeRange({2, 3}, 1.0f, GetDevice());
  strided_weight->RequiresGrad();
  auto strided_out =
      fn->Apply({strided_base->Transpose(0, 1), strided_weight})[0];
  auto strided_grad = std::make_shared<Tensor>(std::vector<int64_t>{4, 2},
                                               DataType::kFLOAT32, GetDevice());
  strided_grad->Fill(1.0f);
  strided_out->Backward(strided_grad);

  auto dense_base = MakeRange({3, 4}, 0.0f, GetDevice());
  dense_base->RequiresGrad();
  auto dense_weight = MakeRange({2, 3}, 1.0f, GetDevice());
  dense_weight->RequiresGrad();
  auto dense_out =
      fn->Apply({dense_base->Transpose(0, 1)->Contiguous(), dense_weight})[0];
  auto dense_grad = std::make_shared<Tensor>(std::vector<int64_t>{4, 2},
                                             DataType::kFLOAT32, GetDevice());
  dense_grad->Fill(1.0f);
  dense_out->Backward(dense_grad);

  ASSERT_NE(strided_base->grad(), nullptr);
  ASSERT_NE(dense_base->grad(), nullptr);
  EXPECT_EQ(strided_base->grad()->Dims(), (std::vector<int64_t>{3, 4}));
  test::ExpectTensorNear(strided_base->grad(), FlatValues(dense_base->grad()),
                         1e-5f);
  test::ExpectTensorNear(strided_weight->grad(),
                         FlatValues(dense_weight->grad()), 1e-5f);
}

TEST_P(TensorStrideOpsTest, MatmulGradientsOnTransposedInputsMatchDense) {
  auto strided_a = MakeRange({3, 2}, 0.0f, GetDevice());
  strided_a->RequiresGrad();
  auto strided_b = MakeRange({4, 3}, 1.0f, GetDevice());
  strided_b->RequiresGrad();
  auto strided_out =
      strided_a->Transpose(0, 1)->Matmul(strided_b->Transpose(0, 1));
  auto strided_grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                               DataType::kFLOAT32, GetDevice());
  strided_grad->Fill(1.0f);
  strided_out->Backward(strided_grad);

  auto dense_a = MakeRange({3, 2}, 0.0f, GetDevice());
  dense_a->RequiresGrad();
  auto dense_b = MakeRange({4, 3}, 1.0f, GetDevice());
  dense_b->RequiresGrad();
  auto dense_out = dense_a->Transpose(0, 1)->Contiguous()->Matmul(
      dense_b->Transpose(0, 1)->Contiguous());
  auto dense_grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                             DataType::kFLOAT32, GetDevice());
  dense_grad->Fill(1.0f);
  dense_out->Backward(dense_grad);

  ASSERT_NE(strided_a->grad(), nullptr);
  ASSERT_NE(dense_a->grad(), nullptr);
  test::ExpectTensorNear(strided_a->grad(), FlatValues(dense_a->grad()), 1e-5f);
  test::ExpectTensorNear(strided_b->grad(), FlatValues(dense_b->grad()), 1e-5f);
}

TEST_P(TensorStrideOpsTest, ReductionOnTransposedView) {
  auto base = MakeRange({2, 3}, 0.0f, GetDevice());
  auto view = base->Transpose(0, 1);
  ASSERT_FALSE(view->IsContiguous());

  // Logical view is [[0, 3], [1, 4], [2, 5]].
  auto sums = view->Sum(0, false);
  test::ExpectTensorFloatEqual(sums, {3.0f, 12.0f});
}

TEST_P(TensorStrideOpsTest, GradientFlowsThroughTransposedView) {
  auto base = MakeRange({2, 3}, 1.0f, GetDevice());
  base->RequiresGrad();

  auto view = base->Transpose(0, 1);
  auto out = view->Mul(2.0f);

  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{3, 2},
                                       DataType::kFLOAT32, GetDevice());
  grad->Fill(1.0f);
  out->Backward(grad);

  ASSERT_NE(base->grad(), nullptr);
  EXPECT_EQ(base->grad()->Dims(), (std::vector<int64_t>{2, 3}));
  test::ExpectTensorFloatEqual(base->grad(), 2.0f);
}

TEST_P(TensorStrideOpsTest, ElementwiseBinaryBackwardOnTransposedViews) {
  auto a_base = MakeRange({2, 3}, 1.0f, GetDevice());
  a_base->RequiresGrad();
  auto b_base = MakeRange({2, 3}, 4.0f, GetDevice());
  b_base->RequiresGrad();
  auto a = a_base->Transpose(0, 1);
  auto b = b_base->Transpose(0, 1);
  ASSERT_FALSE(a->IsContiguous());
  ASSERT_FALSE(b->IsContiguous());

  auto out = a->Mul(b);
  // A strided gradient flows back into the stride-aware kernel as well.
  auto grad_base = MakeRange({2, 3}, 0.0f, GetDevice());
  auto grad = grad_base->Transpose(0, 1);
  ASSERT_FALSE(grad->IsContiguous());
  out->Backward(grad);

  // a = [[1,4],[2,5],[3,6]], b = [[4,7],[5,8],[6,9]].
  test::ExpectTensorFloatEqual(out, {4.0f, 28.0f, 10.0f, 40.0f, 18.0f, 54.0f});

  // grad = [[0,3],[1,4],[2,5]]; dL/da = grad * b, dL/db = grad * a.
  ASSERT_NE(a_base->grad(), nullptr);
  ASSERT_NE(b_base->grad(), nullptr);
  test::ExpectTensorNear(a_base->grad(),
                         {0.0f, 5.0f, 12.0f, 21.0f, 32.0f, 45.0f}, 1e-5f);
  test::ExpectTensorNear(b_base->grad(),
                         {0.0f, 2.0f, 6.0f, 12.0f, 20.0f, 30.0f}, 1e-5f);
}

TEST_P(TensorStrideOpsTest, ElementwiseBinaryBroadcastOnStridedOperand) {
  // a = [[0,1,2,3],[4,5,6,7]], b = [[10,12,14,16]] viewed through a step-2
  // slice, so b broadcasts along rows through its own strided layout.
  auto a = MakeRange({2, 4}, 0.0f, GetDevice());
  auto b = MakeRange({1, 8}, 10.0f, GetDevice())->Slice(1, 0, 7, 2);
  ASSERT_FALSE(b->IsContiguous());
  ASSERT_EQ(b->Dims(), (std::vector<int64_t>{1, 4}));

  auto out = a->Add(b);

  test::ExpectTensorFloatEqual(
      out, {10.0f, 13.0f, 16.0f, 19.0f, 14.0f, 17.0f, 20.0f, 23.0f});
}

TEST_P(TensorStrideOpsTest,
       ElementwiseBinaryBackwardAccumulatesThroughBroadcastViews) {
  auto a_base = MakeRange({2, 4}, 0.0f, GetDevice());
  a_base->RequiresGrad();
  auto b_base = MakeRange({1, 8}, 10.0f, GetDevice());
  b_base->RequiresGrad();
  auto b = b_base->Slice(1, 0, 7, 2);
  ASSERT_FALSE(b->IsContiguous());

  auto out = a_base->Mul(b);
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                       DataType::kFLOAT32, GetDevice());
  grad->Fill(1.0f);
  out->Backward(grad);

  ASSERT_NE(a_base->grad(), nullptr);
  ASSERT_NE(b_base->grad(), nullptr);
  // dL/da broadcasts b along rows; dL/db sums a along rows and scatters the
  // result into the stride-2 slice positions.
  test::ExpectTensorNear(
      a_base->grad(), {10.0f, 12.0f, 14.0f, 16.0f, 10.0f, 12.0f, 14.0f, 16.0f},
      1e-5f);
  test::ExpectTensorNear(
      b_base->grad(), {4.0f, 0.0f, 6.0f, 0.0f, 8.0f, 0.0f, 10.0f, 0.0f}, 1e-5f);
}

TEST_P(TensorStrideOpsTest, SqueezeOnStridedViewIsZeroCopyAndDifferentiable) {
  auto base = MakeRange({2, 4, 1}, 0.0f, GetDevice());
  base->RequiresGrad();
  auto view = base->Transpose(0, 1);  // dims {4, 2, 1}, strides {1, 4, 1}
  ASSERT_FALSE(view->IsContiguous());
  ASSERT_EQ(view->Dims(), (std::vector<int64_t>{4, 2, 1}));

  auto squeezed = view->Squeeze(2);
  EXPECT_EQ(squeezed->Dims(), (std::vector<int64_t>{4, 2}));
  EXPECT_FALSE(squeezed->IsContiguous());
  test::ExpectTensorFloatEqual(
      squeezed, {0.0f, 4.0f, 1.0f, 5.0f, 2.0f, 6.0f, 3.0f, 7.0f});

  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{4, 2},
                                       DataType::kFLOAT32, GetDevice());
  grad->Fill(1.0f);
  squeezed->Backward(grad);
  ASSERT_NE(base->grad(), nullptr);
  test::ExpectTensorFloatEqual(base->grad(), 1.0f);
}

TEST_P(TensorStrideOpsTest, RepeatInterleaveOnTransposedViewMatchesDense) {
  auto base = MakeRange({2, 3}, 0.0f, GetDevice());
  base->RequiresGrad();
  auto view = base->Transpose(0, 1);  // dims {3, 2}
  ASSERT_FALSE(view->IsContiguous());

  auto out = view->RepeatInterleave(2, 0);
  EXPECT_EQ(out->Dims(), (std::vector<int64_t>{6, 2}));
  EXPECT_TRUE(out->IsContiguous());
  test::ExpectTensorFloatEqual(out, {0.0f, 3.0f, 0.0f, 3.0f, 1.0f, 4.0f, 1.0f,
                                     4.0f, 2.0f, 5.0f, 2.0f, 5.0f});

  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{6, 2},
                                       DataType::kFLOAT32, GetDevice());
  grad->Fill(1.0f);
  out->Backward(grad);
  ASSERT_NE(base->grad(), nullptr);
  test::ExpectTensorFloatEqual(base->grad(), 2.0f);
}

TEST_P(TensorStrideOpsTest, ElementwiseStrideAwareDoesNotMaterialize) {
  auto &feedback = utils::StrideFeedback::Instance();
  feedback.set_enabled(true);
  feedback.Clear();

  auto base = MakeRange({2, 3}, 0.0f, GetDevice());
  auto view = base->Transpose(0, 1);
  auto out = view->Neg();

  const auto records = feedback.records();
  feedback.Clear();
  feedback.set_enabled(false);

  bool materialized = false;
  for (const auto &record : records) {
    if (record.op_name == "NegFunction" &&
        record.handling == utils::StrideHandling::kMaterialized) {
      materialized = true;
    }
  }
  EXPECT_FALSE(materialized);
  test::ExpectTensorFloatEqual(out, {0.0f, -3.0f, -1.0f, -4.0f, -2.0f, -5.0f});
}

TEST_P(TensorStrideOpsTest, FeedbackRecordsMaterializedInput) {
  auto &feedback = utils::StrideFeedback::Instance();
  feedback.set_enabled(true);
  feedback.Clear();

  // LayerNorm still materializes its input, unlike the stride-aware
  // elementwise kernels.
  auto base = MakeRange({2, 3, 2}, 0.0f, GetDevice());
  auto view = base->Transpose(1, 2);
  auto weight = MakeRange({3}, 1.0f, GetDevice());
  auto bias = MakeRange({3}, 0.0f, GetDevice());
  auto fn = std::make_shared<autograd::LayerNorm>(1e-5f);
  auto out = fn->Apply({view, weight, bias})[0];

  const auto records = feedback.records();
  const std::string summary = feedback.Summary();
  feedback.Clear();
  feedback.set_enabled(false);

  bool found = false;
  for (const auto &record : records) {
    if (record.op_name == "LayerNormFunction" &&
        record.handling == utils::StrideHandling::kMaterialized) {
      found = true;
      EXPECT_EQ(record.dims, (std::vector<int64_t>{2, 2, 3}));
      EXPECT_EQ(record.strides, (std::vector<int64_t>{6, 1, 2}));
      EXPECT_FALSE(record.reason.empty());
    }
  }
  EXPECT_TRUE(found);
  EXPECT_NE(summary.find("LayerNormFunction"), std::string::npos);
  EXPECT_TRUE(out->IsContiguous());
}

TEST_P(TensorStrideOpsTest, FeedbackSinkReceivesZeroCopyView) {
  auto &feedback = utils::StrideFeedback::Instance();
  feedback.Clear();

  std::vector<utils::StrideRecord> captured;
  feedback.RegisterSink([&captured](const utils::StrideRecord &record) {
    captured.push_back(record);
  });

  auto base = MakeRange({2, 3}, 0.0f, GetDevice());
  auto view = base->Transpose(0, 1);

  feedback.ClearSinks();

  bool found = false;
  for (const auto &record : captured) {
    if (record.op_name == "TransposeFunction" &&
        record.handling == utils::StrideHandling::kZeroCopyView) {
      found = true;
    }
  }
  EXPECT_TRUE(found);
  EXPECT_FALSE(view->IsContiguous());
}

INFINI_TRAIN_REGISTER_TEST(TensorStrideOpsTest);
