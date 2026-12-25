#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/kernel_layout.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

#include "tests/common/test_utils.h"

namespace infini_train {
namespace {
using TensorPtr = std::shared_ptr<Tensor>;

TensorPtr Make(Device device, const std::vector<int64_t> &shape,
               const std::vector<float> &values) {
  auto cpu = std::make_shared<Tensor>(values.data(), shape, DataType::kFLOAT32);
  auto result = std::make_shared<Tensor>(cpu->To(device));
  core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
  return result;
}

TensorPtr Sequence(Device device, const std::vector<int64_t> &shape,
                   float scale = 1.0f, float shift = 0.0f) {
  const auto count = TensorLayout(shape).NumElements();
  std::vector<float> values(count);
  for (size_t i = 0; i < count; ++i) values[i] = shift + scale * i;
  return Make(device, shape, values);
}

std::vector<float> Values(const TensorPtr &tensor) {
  auto fp32 = tensor->Dtype() == DataType::kFLOAT32
                  ? tensor
                  : std::make_shared<Tensor>(tensor->To(DataType::kFLOAT32));
  auto cpu = fp32->Contiguous()->To(Device());
  core::GetDeviceGuardImpl(tensor->GetDevice().type())
      ->SynchronizeDevice(tensor->GetDevice());
  const auto *data = static_cast<const float *>(cpu.DataPtr());
  if (cpu.NumElements() == 0) return {};
  return {data, data + cpu.NumElements()};
}

void Expect(const TensorPtr &tensor, const std::vector<float> &expected,
            float tolerance = 1e-5f) {
  ASSERT_NE(tensor, nullptr);
  const auto values = Values(tensor);
  ASSERT_EQ(values.size(), expected.size());
  for (size_t i = 0; i < values.size(); ++i)
    EXPECT_NEAR(values[i], expected[i], tolerance) << "index " << i;
}

TensorPtr SumAll(TensorPtr input) {
  while (!input->Dims().empty()) input = input->Sum(0);
  return input;
}

class FeedbackCapture {
 public:
  FeedbackCapture() {
    SetStrideFeedbackHandler(
        [this](const StrideFeedback &event) { events.push_back(event); });
  }
  ~FeedbackCapture() { SetStrideFeedbackHandler({}); }
  std::vector<StrideFeedback> events;
};

void Oracle(const std::string &name, const TensorPtr &tensor) {
  if (!std::getenv("INFINITRAIN_VIEW_ORACLE")) return;
  if (!tensor) {
    ADD_FAILURE() << name << " has no tensor";
    return;
  }
  std::cout << "VIEW_ORACLE " << name << " [" << std::setprecision(9);
  const auto values = Values(tensor);
  for (size_t i = 0; i < values.size(); ++i) {
    if (i) std::cout << ',';
    std::cout << values[i];
  }
  std::cout << "]\n";
}

class TensorViewTest : public test::InfiniTrainTest {};

TEST_P(TensorViewTest, MetadataTransformsShareStorageWithoutDispatch) {
  auto base = Sequence(GetDevice(), {4, 6});
  FeedbackCapture feedback;
  auto transposed = base->Transpose(0, 1);
  auto sliced = transposed->Slice(0, 1, 6, 2);
  auto viewed = sliced->View({3, 2, 2});
  auto permuted = viewed->Permute({2, 0, 1});
  for (const auto &alias : {transposed, sliced, viewed, permuted})
    EXPECT_EQ(&alias->Storage(), &base->Storage());
  EXPECT_EQ(transposed->Strides(), (std::vector<int64_t>{1, 6}));
  EXPECT_EQ(sliced->StorageOffset(), 1);
  EXPECT_FALSE(sliced->IsContiguous());
  EXPECT_EQ(viewed->Strides(), (std::vector<int64_t>{2, 12, 6}));
  EXPECT_TRUE(feedback.events.empty());
  EXPECT_THROW(sliced->View({-1}), std::invalid_argument);
  auto compatible = base->Slice(1, 0, 6, 2)->View({-1});
  EXPECT_EQ(&compatible->Storage(), &base->Storage());
  EXPECT_EQ(compatible->Strides(), (std::vector<int64_t>{2}));
  EXPECT_EQ(base->Contiguous().get(), base.get());
  Expect(sliced, {1, 7, 13, 19, 3, 9, 15, 21, 5, 11, 17, 23});
  Oracle("slice", sliced);
}

TEST_P(TensorViewTest, ReshapeMaterializesOnlyWhenRequired) {
  auto base = Sequence(GetDevice(), {2, 3});
  auto transposed = base->Transpose(0, 1);
  auto packed = transposed->Contiguous();
  EXPECT_NE(&packed->Storage(), &base->Storage());
  EXPECT_TRUE(packed->IsContiguous());
  auto reshaped = transposed->Reshape({-1});
  EXPECT_NE(&reshaped->Storage(), &base->Storage());
  Expect(reshaped, {0, 3, 1, 4, 2, 5});
  auto detached = transposed->Detach();
  auto same_device = transposed->To(GetDevice());
  auto same_dtype = transposed->To(DataType::kFLOAT32);
  EXPECT_EQ(detached->Strides(), transposed->Strides());
  EXPECT_EQ(same_device.Strides(), transposed->Strides());
  EXPECT_EQ(same_dtype.Strides(), transposed->Strides());
  EXPECT_EQ(&detached->Storage(), &base->Storage());
  EXPECT_THROW(base->View({-1, 0}), std::invalid_argument);
  EXPECT_THROW(base->View({-1, -1}), std::invalid_argument);
}

TEST_P(TensorViewTest, StridedWritesPreserveAliasesAndSnapshotOverlaps) {
  auto base = Sequence(GetDevice(), {3, 4});
  auto target = base->Slice(1, 0, 4, 2);
  target->Fill(-1.0f);
  Expect(base, {-1, 1, -1, 3, -1, 5, -1, 7, -1, 9, -1, 11});
  target->CopyFrom(*Sequence(GetDevice(), {3, 2}, 1, 20));
  Expect(base, {20, 1, 21, 3, 22, 5, 23, 7, 24, 9, 25, 11});
  auto line = Sequence(GetDevice(), {6});
  line->Narrow(0, 0, 5)->CopyFrom(*line->Narrow(0, 1, 5));
  Expect(line, {1, 2, 3, 4, 5, 5});
  auto expanded = base->Narrow(0, 0, 1)->Expand({3, 4});
  EXPECT_THROW(expanded->Fill(0.0f), std::invalid_argument);
  EXPECT_THROW(expanded->CopyFrom(*base), std::invalid_argument);
  EXPECT_THROW(base->Slice(0, 0, 2, 0), std::invalid_argument);
  EXPECT_THROW(base->Narrow(0, 2, 2), std::out_of_range);
  EXPECT_THROW(base->Permute({0, 0}), std::invalid_argument);
}

TEST_P(TensorViewTest, CopyFromHandlesSparseOffsetsAndBroadcastRuns) {
  auto source = Sequence(GetDevice(), {5, 8});
  auto input = source->Slice(0, 1, 5, 2)->Slice(1, 1, 8, 2);
  auto base = Sequence(GetDevice(), {5, 9});
  auto output = base->Slice(0, 1, 5, 2)->Slice(1, 1, 9, 2);
  const auto version = base->Storage().VersionCounter()->load();
  output->CopyFrom(*input);
  EXPECT_EQ(base->Storage().VersionCounter()->load(), version + 1);
  std::vector<float> expected(45);
  for (size_t i = 0; i < expected.size(); ++i) expected[i] = i;
  for (size_t row = 0; row < 2; ++row)
    for (size_t col = 0; col < 4; ++col)
      expected[(1 + 2 * row) * 9 + 1 + 2 * col] =
          (1 + 2 * row) * 8 + 1 + 2 * col;
  Expect(base, expected);

  auto broadcast = Sequence(GetDevice(), {1, 4})->Expand({3, 4});
  auto dense = Sequence(GetDevice(), {3, 4});
  dense->CopyFrom(*broadcast);
  Expect(dense, {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3});
}

TEST_P(TensorViewTest, CopyFromSnapshotsOverlappingStridedAliases) {
  auto base = Sequence(GetDevice(), {3, 6});
  base->Narrow(1, 1, 4)->CopyFrom(*base->Narrow(1, 0, 4));
  Expect(base, {0, 0, 1, 2, 3, 5, 6, 6, 7, 8, 9, 11, 12, 12, 13, 14, 15, 17});
}

TEST_P(TensorViewTest, CopyFromPreservesBfloat16Offsets) {
  auto source = std::make_shared<Tensor>(
      Sequence(GetDevice(), {4, 6})->To(DataType::kBFLOAT16));
  auto input = source->Transpose(0, 1)->Narrow(0, 1, 3);
  auto output = std::make_shared<Tensor>(
      Sequence(GetDevice(), {4, 3})->To(DataType::kBFLOAT16));
  output->Transpose(0, 1)->CopyFrom(*input);
  Expect(output, {1, 2, 3, 7, 8, 9, 13, 14, 15, 19, 20, 21});
}

TEST_P(TensorViewTest, ElementwiseCastAndFillConsumeStridesNatively) {
  auto base = Sequence(GetDevice(), {3, 4}, 0.125f, 1.0f);
  auto input = base->Transpose(0, 1)->Slice(0, 0, 4, 2);
  auto factor = Make(GetDevice(), {1, 3}, {1, 2, 3})->Expand({2, 3});
  FeedbackCapture feedback;
  auto output = input->Mul(factor)->Neg()->Add(0.5f);
  auto bf16 = std::make_shared<Tensor>(input->To(DataType::kBFLOAT16));
  auto fp32 = std::make_shared<Tensor>(bf16->To(DataType::kFLOAT32));
  for (const auto &event : feedback.events) EXPECT_FALSE(event.materialized);
  Expect(output, {-0.5f, -2.5f, -5.5f, -0.75f, -3.0f, -6.25f});
  Expect(fp32, {1, 1.5f, 2, 1.25f, 1.75f, 2.25f});
  Oracle("elementwise", output);
}

TEST_P(TensorViewTest, SliceTransposeAndReshapeBackwardScatterToBase) {
  auto base = Sequence(GetDevice(), {3, 4}, 0.25f, 1)->RequiresGrad();
  auto view = base->Transpose(0, 1)->Slice(0, 1, 4, 2)->Reshape({-1});
  SumAll(view->Mul(view))->Backward();
  std::vector<float> expected(12, 0.0f);
  for (size_t i = 0; i < expected.size(); ++i)
    if (i % 4 == 1 || i % 4 == 3) expected[i] = 2 * (1 + 0.25f * i);
  Expect(base->grad(), expected);
  Oracle("view_grad", base->grad());
}

TEST_P(TensorViewTest, OverlappingBranchesAccumulateWithoutChangingSeed) {
  auto base = Sequence(GetDevice(), {2, 4}, 0.25f, 1)->RequiresGrad();
  auto a = base->Slice(1, 0, 3);
  auto b = base->Slice(1, 1, 4);
  auto output = a->Mul(a)->Add(b->Mul(b));
  auto seed = Sequence(GetDevice(), {2, 3}, 0.125f, 1.0f);
  const auto original = Values(seed);
  output->Backward(seed);
  Expect(seed, original);
  std::vector<float> expected(8, 0.0f);
  for (size_t row = 0; row < 2; ++row)
    for (size_t col = 0; col < 3; ++col) {
      const float grad = original[row * 3 + col];
      expected[row * 4 + col] += 2 * (1 + 0.25f * (row * 4 + col)) * grad;
      expected[row * 4 + col + 1] +=
          2 * (1 + 0.25f * (row * 4 + col + 1)) * grad;
    }
  Expect(base->grad(), expected);
  Oracle("branch_grad", base->grad());
}

TEST_P(TensorViewTest, ExpandReducesGradientAndUnusedSplitIsDifferentiable) {
  auto base = Make(GetDevice(), {1, 3}, {1, 2, 3})->RequiresGrad();
  auto expanded = base->Expand({4, 3});
  SumAll(expanded->Mul(expanded))->Backward();
  Expect(base->grad(), {8, 16, 24});
  Oracle("expand_grad", base->grad());
  auto other = Sequence(GetDevice(), {2, 5})->RequiresGrad();
  auto pieces = other->Split(2, 1);
  ASSERT_EQ(pieces.size(), 3);
  EXPECT_EQ(&pieces[1]->Storage(), &other->Storage());
  SumAll(pieces[1])->Backward();
  Expect(other->grad(), {0, 0, 1, 1, 0, 0, 0, 1, 1, 0});
  EXPECT_EQ(other->Chunk(4, 1).size(), 3);
  Oracle("split_grad", other->grad());
}

TEST_P(TensorViewTest, MatmulAcceptsTransposedAndPaddedBatchLayouts) {
  auto left = Sequence(GetDevice(), {2, 4, 3}, 0.125f, 1)->RequiresGrad();
  auto right = Sequence(GetDevice(), {2, 5, 4}, 0.0625f, -0.5f)->RequiresGrad();
  auto a = left->Transpose(-1, -2);
  auto b = right->Transpose(-1, -2)->Narrow(-1, 1, 3);
  TensorPtr output;
  {
    FeedbackCapture feedback;
    output = a->Matmul(b);
    for (const auto &event : feedback.events) EXPECT_FALSE(event.materialized);
  }
  auto reference = a->DenseCopy()->Matmul(b->DenseCopy());
  Expect(output, Values(reference), 2e-5f);
  SumAll(output)->Backward();
  ASSERT_NE(left->grad(), nullptr);
  ASSERT_NE(right->grad(), nullptr);
  Oracle("bmm", output);
  Oracle("bmm_left_grad", left->grad());
  Oracle("bmm_right_grad", right->grad());
}

TEST_P(TensorViewTest,
       LinearAndLayerNormFallbackAreObservableAndDifferentiable) {
  auto original = Sequence(GetDevice(), {2, 4, 3}, 0.125f, -1)->RequiresGrad();
  auto input = original->Transpose(-1, -2);
  auto weight_base =
      Sequence(GetDevice(), {4, 2}, 0.125f, -0.25f)->RequiresGrad();
  auto weight = weight_base->Transpose(0, 1);
  TensorPtr linear;
  {
    FeedbackCapture feedback;
    linear = std::make_shared<autograd::Linear>()->Apply({input, weight})[0];
    EXPECT_TRUE(std::any_of(
        feedback.events.begin(), feedback.events.end(), [](const auto &event) {
          return event.materialized && event.kernel == "LinearForward";
        }));
  }
  SumAll(linear)->Backward();
  Oracle("linear", linear);
  Oracle("linear_input_grad", original->grad());
  Oracle("linear_weight_grad", weight_base->grad());
  auto norm_input_base =
      Sequence(GetDevice(), {2, 4, 3}, 0.125f, -1)->RequiresGrad();
  auto norm_input = norm_input_base->Transpose(1, 2);
  auto scale_base = Sequence(GetDevice(), {8}, 0.125f, 0.5f)->RequiresGrad();
  auto bias_base =
      Sequence(GetDevice(), {8}, 0.03125f, -0.125f)->RequiresGrad();
  auto scale = scale_base->Slice(0, 0, 8, 2);
  auto bias = bias_base->Slice(0, 0, 8, 2);
  auto normalized = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
      {norm_input, scale, bias})[0];
  auto seed = Sequence(GetDevice(), {2, 3, 4}, 0.03125f, 0.5f);
  normalized->Backward(seed);
  Oracle("layernorm", normalized);
  Oracle("layernorm_input_grad", norm_input_base->grad());
  Oracle("layernorm_scale_grad", scale_base->grad());
  Oracle("layernorm_bias_grad", bias_base->grad());
  auto reference = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
      {norm_input->DenseCopy(), scale->DenseCopy(), bias->DenseCopy()})[0];
  Expect(normalized, Values(reference), 3e-5f);
}

TEST_P(TensorViewTest, RMSNormAndOptimizerUpdateStridedLeafStorage) {
  auto original = Sequence(GetDevice(), {2, 4, 3}, 0.125f, 1)->RequiresGrad();
  auto norm = std::make_shared<nn::RMSNorm>(4, 1e-6f, GetDevice());
  auto output = norm->Forward({original->Transpose(1, 2)})[0];
  output->Backward(Sequence(GetDevice(), {2, 3, 4}, 0.03125f, 0.5f));
  Oracle("rmsnorm", output);
  Oracle("rmsnorm_grad", original->grad());
  for (bool adam : {false, true}) {
    auto storage = Make(GetDevice(), {2, 3}, {1, 2, 3, 4, 5, 6});
    auto parameter = storage->Transpose(0, 1)->Detach()->RequiresGrad();
    SumAll(parameter->Mul(parameter))->Backward();
    if (adam) {
      optimizers::Adam optimizer(std::vector<TensorPtr>{parameter}, 0.01f);
      optimizer.Step();
      Expect(storage, {0.99f, 1.99f, 2.99f, 3.99f, 4.99f, 5.99f}, 2e-5f);
    } else {
      optimizers::SGD optimizer(std::vector<TensorPtr>{parameter}, 0.1f);
      optimizer.Step();
      Expect(storage, {0.8f, 1.6f, 2.4f, 3.2f, 4, 4.8f});
    }
  }
}

TEST_P(TensorViewTest, EmptySliceAndNegativeBoundsHaveDefinedSemantics) {
  auto base = Sequence(GetDevice(), {2, 3});
  auto empty = base->Slice(1, 2, 1);
  EXPECT_EQ(empty->NumElements(), 0);
  EXPECT_TRUE(empty->IsContiguous());
  empty->Fill(1.0f);
  EXPECT_EQ(empty->Chunk(3, 1).size(), 3);
  EXPECT_EQ(empty->Split(1, 1).size(), 1);
  auto clipped = base->Slice(1, -100, 100, 2);
  Expect(clipped, {0, 2, 3, 5});
  auto singleton = base->Transpose(0, 1)->Unsqueeze(1)->Squeeze(1);
  EXPECT_EQ(singleton->Strides(), base->Transpose(0, 1)->Strides());
  auto parameter = Sequence(GetDevice(), {2, 3})->RequiresGrad();
  auto identity = parameter->Permute({0, 1});
  EXPECT_NE(identity.get(), parameter.get());
  identity->Backward(Make(GetDevice(), {2, 3}, {1, 1, 1, 1, 1, 1}));
  Expect(parameter->grad(), {1, 1, 1, 1, 1, 1});
}

TEST_P(TensorViewTest, Bfloat16ViewBackwardPreservesElementOffsets) {
  SKIP_CPU();
  auto source = Sequence(GetDevice(), {3, 4}, 0.25f, 1.0f);
  auto base =
      std::make_shared<Tensor>(source->To(DataType::kBFLOAT16))->RequiresGrad();
  auto view = base->Transpose(0, 1)->Slice(0, 1, 4, 2);
  SumAll(view->Mul(view))->Backward();
  std::vector<float> expected(12, 0.0f);
  for (size_t i = 0; i < expected.size(); ++i)
    if (i % 4 == 1 || i % 4 == 3) expected[i] = 2 * (1 + 0.25f * i);
  Expect(base->grad(), expected);
  Oracle("bf16_view_grad", base->grad());
}

TEST_P(TensorViewTest, SavedViewRejectsMutationThroughBaseStorage) {
  auto base = Sequence(GetDevice(), {2, 3}, 0.25f, 1)->RequiresGrad();
  auto alias = base->Transpose(0, 1);
  auto loss = SumAll(alias->Mul(alias));
  base->Fill(4.0f);
  EXPECT_THROW(loss->Backward(), std::runtime_error);
  base->ResetAccumulator();
}

TEST_P(TensorViewTest, ReductionsAcrossOuterAxesUseLogicalValues) {
  auto input = Sequence(GetDevice(), {2, 3}, 1.0f, 1.0f)->Transpose(0, 1);
  Expect(input->Sum(0), {6, 15});
  Expect(input->Mean(0), {2, 5});
  Expect(input->Min(0), {1, 4});
  Expect(input->Max(0), {3, 6});
}

TEST_P(TensorViewTest, EmptySliceBackwardProducesZeroBaseGradient) {
  auto base = Sequence(GetDevice(), {2, 3})->RequiresGrad();
  SumAll(base->Slice(1, 2, 1))->Backward();
  Expect(base->grad(), {0, 0, 0, 0, 0, 0});
}

TEST_P(TensorViewTest, SingletonExpandedMatricesUseCanonicalBlasLayout) {
  auto scalar = Make(GetDevice(), {1}, {2});
  auto matrix = scalar->Expand({1, 1});
  EXPECT_TRUE(matrix->IsContiguous());
  Expect(matrix->Matmul(matrix), {4});
}

INFINI_TRAIN_REGISTER_TEST(TensorViewTest);
}  // namespace
}  // namespace infini_train
