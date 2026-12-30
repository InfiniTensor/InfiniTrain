#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/stride_feedback.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

// ============================================================================
// Op tests - all configured test devices
// ============================================================================

class TensorOpTest : public infini_train::test::InfiniTrainTest {};

TEST_P(TensorOpTest, MatmulAllocatesOutputs) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice());
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{3, 4},
                                    DataType::kFLOAT32, GetDevice());
  auto c = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                    DataType::kFLOAT32, GetDevice());
  EXPECT_NE(a->DataPtr(), nullptr);
  EXPECT_NE(b->DataPtr(), nullptr);
  EXPECT_NE(c->DataPtr(), nullptr);
}

TEST_P(TensorOpTest, Detach) {
  auto tensor = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                         DataType::kFLOAT32, GetDevice(), true);
  tensor->set_is_leaf(false);
  tensor->set_output_idx(3);

  auto data = tensor->Detach();

  EXPECT_NE(data.get(), tensor.get());
  EXPECT_EQ(data->DataPtr(), tensor->DataPtr());
  EXPECT_EQ(data->Dims(), tensor->Dims());
  EXPECT_EQ(data->Dtype(), tensor->Dtype());
  EXPECT_EQ(data->GetDevice(), tensor->GetDevice());
  EXPECT_FALSE(data->requires_grad());
  EXPECT_TRUE(data->is_leaf());
  EXPECT_EQ(data->grad_fn(), nullptr);
  EXPECT_EQ(data->output_idx(), 0);
}

TEST_P(TensorOpTest, NarrowSharesStorageAndPreservesOffset) {
  constexpr float values[] = {1, 2, 3, 4, 5, 6};
  const auto input = std::make_shared<Tensor>(
      values, std::vector<int64_t>{2, 3}, DataType::kFLOAT32, GetDevice());
  EXPECT_EQ(input->Strides(), (std::vector<int64_t>{3, 1}));
  EXPECT_EQ(input->StorageOffset(), 0);

  const auto last_row = input->Narrow(0, -1, 1);
  EXPECT_EQ(last_row->Dims(), (std::vector<int64_t>{1, 3}));
  EXPECT_EQ(last_row->Strides(), (std::vector<int64_t>{3, 1}));
  EXPECT_EQ(last_row->StorageOffset(), 3);
  EXPECT_TRUE(last_row->SharesStorageWith(*input));
  EXPECT_TRUE(last_row->IsContiguous());

  const auto tail = last_row->Narrow(-1, 1, 2);
  EXPECT_TRUE(tail->Detach()->SharesStorageWith(*input));
  EXPECT_EQ(tail->Detach()->StorageOffset(), 4);
  tail->Fill(9.0f);
  test::ExpectTensorFloatEqual(input, {1, 2, 3, 4, 9, 9});
}

TEST_P(TensorOpTest, NarrowGradDoesNotUpdateOtherRows) {
  const auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                              DataType::kFLOAT32, GetDevice(),
                                              /*requires_grad=*/true);
  const auto last_row = input->Narrow(0, 1, 1);
  const auto grad = std::make_shared<Tensor>(last_row->Dims(),
                                             DataType::kFLOAT32, GetDevice());
  grad->Fill(2.0f);
  last_row->Backward(grad);
  test::ExpectTensorFloatEqual(input->grad(), {0, 0, 0, 2, 2, 2});
}

TEST_P(TensorOpTest, TransposeSharesStorageWithStridedLayout) {
  constexpr float values[] = {1, 2, 3, 4, 5, 6};
  const auto input = std::make_shared<Tensor>(
      values, std::vector<int64_t>{2, 3}, DataType::kFLOAT32, GetDevice());

  const auto view = input->Transpose(0, 1);
  EXPECT_EQ(view->Dims(), (std::vector<int64_t>{3, 2}));
  EXPECT_EQ(view->Strides(), (std::vector<int64_t>{1, 3}));
  EXPECT_TRUE(view->SharesStorageWith(*input));
  EXPECT_FALSE(view->IsContiguous());

  const auto contiguous = view->Contiguous();
  EXPECT_FALSE(contiguous->SharesStorageWith(*input));
  EXPECT_TRUE(contiguous->IsContiguous());
  test::ExpectTensorFloatEqual(contiguous, {1, 4, 2, 5, 3, 6});
}

TEST_P(TensorOpTest, StridedSliceSharesStorageAndFillUsesStrides) {
  constexpr float values[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const auto input = std::make_shared<Tensor>(
      values, std::vector<int64_t>{2, 4}, DataType::kFLOAT32, GetDevice());

  const auto view = input->Slice(1, 1, 3);
  EXPECT_EQ(view->Dims(), (std::vector<int64_t>{2, 2}));
  EXPECT_EQ(view->Strides(), (std::vector<int64_t>{4, 1}));
  EXPECT_EQ(view->StorageOffset(), 1);
  EXPECT_TRUE(view->SharesStorageWith(*input));
  EXPECT_FALSE(view->IsContiguous());
  test::ExpectTensorFloatEqual(view->Contiguous(), {2, 3, 6, 7});

  view->Fill(0.0f);
  test::ExpectTensorFloatEqual(input, {1, 0, 0, 4, 5, 0, 0, 8});
}

TEST_P(TensorOpTest, SliceBackwardAccumulatesOverlappingBF16Gradients) {
  AutocastGuard guard(AutocastContext{});
  const auto input = std::make_shared<Tensor>(
      std::vector<int64_t>{2, 5}, DataType::kBFLOAT16, GetDevice(), true);
  constexpr float values[] = {1, -2, 3, 8};
  const auto seed = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 2},
                                             DataType::kFLOAT32, GetDevice());
  const auto gradient = std::make_shared<Tensor>(seed->To(DataType::kBFLOAT16));

  const auto first = input->Slice(1, 0, 4, 2);
  ASSERT_FALSE(first->IsContiguous());
  first->Backward(gradient);
  ASSERT_NE(input->grad(), nullptr);
  ASSERT_EQ(input->grad()->Dtype(), DataType::kBFLOAT16);
  test::ExpectTensorFloatEqual(
      std::make_shared<Tensor>(input->grad()->To(DataType::kFLOAT32)),
      {1, 0, -2, 0, 0, 3, 0, 8, 0, 0});

  const auto second = input->Slice(1, 2, 5, 2);
  ASSERT_FALSE(second->IsContiguous());
  second->Backward(gradient);
  ASSERT_NE(input->grad(), nullptr);
  ASSERT_EQ(input->grad()->Dtype(), DataType::kBFLOAT16);
  test::ExpectTensorFloatEqual(
      std::make_shared<Tensor>(input->grad()->To(DataType::kFLOAT32)),
      {1, 0, -1, 0, -2, 3, 0, 11, 0, 8});
}

TEST_P(TensorOpTest, ContiguousBackwardRestoresTransposeGradientOrder) {
  const auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                              DataType::kFLOAT32, GetDevice(),
                                              /*requires_grad=*/true);
  const auto transpose = input->Transpose(0, 1);
  const auto contiguous = transpose->Contiguous();

  constexpr float values[] = {1, 2, 3, 4, 5, 6};
  const auto gradient = std::make_shared<Tensor>(
      values, contiguous->Dims(), DataType::kFLOAT32, GetDevice());
  contiguous->Backward(gradient);

  test::ExpectTensorFloatEqual(input->grad(), {1, 3, 5, 2, 4, 6});
}

TEST_P(TensorOpTest, ViewAndReshapeRespectTransposeLayout) {
  constexpr float values[] = {1, 2, 3, 4, 5, 6};
  const auto input = std::make_shared<Tensor>(
      values, std::vector<int64_t>{2, 3}, DataType::kFLOAT32, GetDevice());
  const auto transpose = input->Transpose(0, 1);
  const auto view = transpose->View({3, 1, -1});
  EXPECT_TRUE(view->SharesStorageWith(*input));
  EXPECT_EQ(view->Dims(), (std::vector<int64_t>{3, 1, 2}));
  test::ExpectTensorFloatEqual(view, {1, 4, 2, 5, 3, 6});
  auto low_precision = std::make_shared<Tensor>(view->To(DataType::kBFLOAT16));
  auto roundtrip =
      std::make_shared<Tensor>(low_precision->To(DataType::kFLOAT32));
  test::ExpectTensorFloatEqual(roundtrip, {1, 4, 2, 5, 3, 6});

  const auto flat = transpose->Reshape({-1});
  EXPECT_FALSE(flat->SharesStorageWith(*input));
  test::ExpectTensorFloatEqual(flat, {1, 4, 2, 5, 3, 6});
  test::ExpectTensorFloatEqual(transpose->Mul(2.0f), {2, 8, 4, 10, 6, 12});
}

TEST_P(TensorOpTest, ReshapeBackwardIgnoresUnusedViewBranches) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice(), true);
  input->Fill(1.0f);
  const auto transpose = input->Transpose(0, 1);
  const auto unused = transpose->View({3, 1, 2});
  EXPECT_TRUE(unused->SharesStorageWith(*input));
  const auto flat = transpose->Reshape({-1});
  constexpr float values[] = {1, 2, 3, 4, 5, 6};
  auto gradient = std::make_shared<Tensor>(values, flat->Dims(),
                                           DataType::kFLOAT32, GetDevice());
  flat->Backward(gradient);
  ASSERT_NE(input->grad(), nullptr);
  test::ExpectTensorFloatEqual(input->grad(), {1, 3, 5, 2, 4, 6});
}

TEST_P(TensorOpTest, ChunkBackwardZerosUnusedOutputs) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 5},
                                        DataType::kFLOAT32, GetDevice(), true);
  input->Fill(1.0f);
  const auto chunks = input->Chunk(3, 1);
  ASSERT_EQ(chunks.size(), 3);
  const auto sum = chunks[1]->Add(chunks[1]);
  auto gradient =
      std::make_shared<Tensor>(sum->Dims(), DataType::kFLOAT32, GetDevice());
  gradient->Fill(1.0f);
  sum->Backward(gradient);
  ASSERT_NE(input->grad(), nullptr);
  test::ExpectTensorFloatEqual(input->grad(), {0, 0, 2, 2, 0, 0, 0, 2, 2, 0});
}

TEST_P(TensorOpTest, ExpandSharesStorageAndReducesGradients) {
  constexpr float values[] = {1, 2, 3};
  const auto input = std::make_shared<Tensor>(
      values, std::vector<int64_t>{1, 3}, DataType::kFLOAT32, GetDevice());
  input->set_requires_grad(true);
  const auto expanded = input->Expand({2, 4, -1});
  EXPECT_TRUE(expanded->SharesStorageWith(*input));
  EXPECT_EQ(expanded->Strides(), (std::vector<int64_t>{0, 0, 1}));
  test::ExpectTensorFloatEqual(expanded, {1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3,
                                          1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3});
  const auto gradient = std::make_shared<Tensor>(
      expanded->Dims(), DataType::kFLOAT32, GetDevice());
  gradient->Fill(2.0f);
  expanded->Backward(gradient);
  test::ExpectTensorFloatEqual(input->grad(), {16, 16, 16});
}

TEST_P(TensorOpTest, ExpandBackwardReducesBF16Gradients) {
  AutocastGuard guard(AutocastContext{});
  const auto input = std::make_shared<Tensor>(
      std::vector<int64_t>{1, 2}, DataType::kBFLOAT16, GetDevice(), true);
  const auto expanded = input->Expand({2, 2});
  ASSERT_EQ(expanded->Dtype(), DataType::kBFLOAT16);

  constexpr float values[] = {1, -2, 3, 8};
  const auto seed = std::make_shared<Tensor>(values, expanded->Dims(),
                                             DataType::kFLOAT32, GetDevice());
  expanded->Backward(std::make_shared<Tensor>(seed->To(DataType::kBFLOAT16)));

  ASSERT_NE(input->grad(), nullptr);
  EXPECT_EQ(input->grad()->Dims(), input->Dims());
  ASSERT_EQ(input->grad()->Dtype(), DataType::kBFLOAT16);
  test::ExpectTensorFloatEqual(
      std::make_shared<Tensor>(input->grad()->To(DataType::kFLOAT32)), {4, 6});
}

TEST_P(TensorOpTest, PermuteAndChunkPreserveStorage) {
  constexpr float values[] = {1, 2, 3, 4, 5, 6};
  const auto input = std::make_shared<Tensor>(
      values, std::vector<int64_t>{2, 3}, DataType::kFLOAT32, GetDevice());
  const auto permuted = input->Permute({-1, 0});
  const auto chunks = permuted->Chunk(2);
  ASSERT_EQ(chunks.size(), 2);
  EXPECT_TRUE(chunks[0]->SharesStorageWith(*input));
  EXPECT_TRUE(chunks[1]->SharesStorageWith(*input));
  EXPECT_EQ(chunks[1]->StorageOffset(), 2);
  test::ExpectTensorFloatEqual(chunks[0], {1, 4, 2, 5});
  test::ExpectTensorFloatEqual(chunks[1], {3, 6});
}

TEST_P(TensorOpTest, MatmulAcceptsTransposedOperandsAndBackpropagates) {
  constexpr float left_values[] = {1, 2, 3, 4, 5, 6};
  constexpr float right_values[] = {1, 0, 2, 0, 1, 3};
  const auto left = std::make_shared<Tensor>(
      left_values, std::vector<int64_t>{3, 2}, DataType::kFLOAT32, GetDevice());
  const auto right =
      std::make_shared<Tensor>(right_values, std::vector<int64_t>{2, 3},
                               DataType::kFLOAT32, GetDevice());
  left->set_requires_grad(true);
  right->set_requires_grad(true);
  const auto result = left->Transpose(0, 1)->Matmul(right->Transpose(0, 1));
  test::ExpectTensorFloatEqual(result, {11, 18, 14, 22});
  const auto gradient =
      std::make_shared<Tensor>(result->Dims(), DataType::kFLOAT32, GetDevice());
  gradient->Fill(1.0f);
  result->Backward(gradient);
  test::ExpectTensorFloatEqual(left->grad(), {1, 1, 1, 1, 5, 5});
  test::ExpectTensorFloatEqual(right->grad(), {3, 7, 11, 3, 7, 11});
}

TEST_P(TensorOpTest, MatmulReadsNonuniformBatchStrides) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP() << "Checks CUDA pointer-batched matrix multiplication";
  }
  auto &feedback = utils::StrideFeedback::Instance();
  const bool native =
      feedback.enabled() &&
      feedback.AcceptsStridedForward(autograd::Matmul::kType, device.type()) &&
      feedback.AcceptsStridedBackward(autograd::Matmul::kType, device.type()) &&
      !feedback.ShouldUseLegacyViewOp("TransposeFunction", device.type()) &&
      !feedback.ShouldUseLegacyViewOp("SliceFunction", device.type());
  using Ptr = std::shared_ptr<Tensor>;
  auto make = [&](const std::vector<int64_t> &dims, int64_t offset = 0) {
    const int64_t count = std::accumulate(dims.begin(), dims.end(), int64_t{1},
                                          std::multiplies<int64_t>());
    // Exactly representable integers keep the comparison independent of
    // the reduction order chosen by cuBLAS for these small inner dimensions.
    std::vector<float> values(count + offset);
    for (int64_t i = 0; i < count + offset; ++i) {
      values[i] = static_cast<float>(1 + i % 17);
    }
    auto base = std::make_shared<Tensor>(values.data(),
                                         std::vector<int64_t>{count + offset},
                                         DataType::kFLOAT32, device);
    core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    return base->Narrow(0, offset, count)->View(dims);
  };
  auto run = [](const Ptr &left, const Ptr &right, const Ptr &dy) {
    auto x = left->Detach()->RequiresGrad();
    auto y = right->Detach()->RequiresGrad();
    auto z = x->Matmul(y);
    z->Backward(dy);
    return std::vector<Ptr>{z, x->grad(), y->grad()};
  };
  auto check = [&](const Ptr &left, const Ptr &right, const Ptr &dy,
                   size_t indexed_operands, size_t fallback_operands) {
    const auto dense =
        run(left->Contiguous(), right->Contiguous(), dy->Contiguous());
    feedback.ResetStats();
    const auto actual = run(left, right, dy);
    if (native) {
      size_t indexed = 0, fallback = 0;
      for (const auto &event : feedback.SnapshotRecords()) {
        if (event.op_type != autograd::Matmul::kType) {
          continue;
        }
        if (event.reason == "batched_gemm_pointer_table") {
          indexed += event.count;
        }
        if (event.reason == "unsupported_gemm_layout") {
          fallback += event.count;
        }
      }
      EXPECT_EQ(indexed, indexed_operands);
      EXPECT_EQ(fallback, fallback_operands);
    }
    for (size_t i = 0; i < actual.size(); ++i) {
      ASSERT_TRUE(actual[i] && dense[i]);
      ASSERT_EQ(actual[i]->Dims(), dense[i]->Dims());
      const auto x = actual[i]->To(Device());
      const auto y = dense[i]->To(Device());
      core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
      const auto *a = static_cast<const float *>(x.DataPtr());
      const auto *b = static_cast<const float *>(y.DataPtr());
      EXPECT_TRUE(std::equal(a, a + x.NumElements(), b)) << "Result " << i;
    }
  };

  // Reproduce both attention products and the upstream gradient layout.
  const auto q = make({80, 64, 4, 128})->Transpose(1, 2);
  const auto v = make({80, 4, 64, 128});
  const auto scores = make({80, 4, 64, 64});
  if (native) {
    EXPECT_EQ(q->Strides(), (std::vector<int64_t>{32768, 128, 512, 1}));
  }
  check(q, v->Transpose(2, 3), scores, 2, 0);
  check(scores, v, q, 2, 0);

  // Independent nonzero offsets on both operands and the gradient.
  check(make({2, 5, 3, 7}, 1)->Transpose(1, 2),
        make({2, 4, 3, 7}, 2)->Transpose(1, 2)->Transpose(2, 3),
        make({2, 5, 3, 4}, 3)->Transpose(1, 2), 6, 0);
  // A column step of two cannot be expressed by changing the matrix base.
  check(make({2, 3, 5, 14})->Slice(3, 0, 14, 2), make({2, 3, 7, 4}),
        make({2, 3, 5, 4}), 0, 2);
}

TEST_P(TensorOpTest, MulReadsStridedInputsAndReducesBroadcastGradient) {
  constexpr float left_values[] = {1, 2, 3, 4, 5, 6};
  constexpr float right_values[] = {2, 9, 3, 9};
  for (const bool expand : {false, true}) {
    const auto left =
        std::make_shared<Tensor>(left_values, std::vector<int64_t>{2, 3},
                                 DataType::kFLOAT32, GetDevice());
    const auto right =
        std::make_shared<Tensor>(right_values, std::vector<int64_t>{1, 4},
                                 DataType::kFLOAT32, GetDevice());
    left->set_requires_grad(true);
    right->set_requires_grad(true);
    auto right_view = right->Slice(1, 0, 4, 2);
    if (expand) {
      right_view = right_view->Expand({3, 2});
    }
    const auto result = left->Transpose(0, 1)->Mul(right_view);
    test::ExpectTensorFloatEqual(result, {2, 12, 4, 15, 6, 18});

    const auto gradient = std::make_shared<Tensor>(
        result->Dims(), DataType::kFLOAT32, GetDevice());
    gradient->Fill(1.0f);
    result->Backward(gradient);
    test::ExpectTensorFloatEqual(left->grad(), {2, 2, 2, 3, 3, 3});
    test::ExpectTensorFloatEqual(right->grad(), {6, 0, 15, 0});
  }
}

TEST_P(TensorOpTest, MulBF16StepTwoBroadcastMatchesContiguous) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP() << "Checks CUDA mixed-precision strided multiplication";
  }
  // Skip a head, then take the even/odd components. Nine heads give a
  // partial final block, and the last odd component ends at the storage edge.
  std::vector<float> values(2 * 3 * 10 * 64);
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = (static_cast<float>(i % 509) - 254.0f) / 31.0f;
  }
  auto source = std::make_shared<Tensor>(values.data(),
                                         std::vector<int64_t>{2, 3, 10, 64},
                                         DataType::kFLOAT32, device);
  auto table =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{1, 3, 1, 66},
                               DataType::kFLOAT32, device);
  auto packed = std::make_shared<Tensor>(source->To(DataType::kBFLOAT16));
  using Ptr = std::shared_ptr<Tensor>;
  auto run = [](const Ptr &x, const Ptr &freq, const Ptr &dy) {
    auto mul = std::make_shared<autograd::Mul>();
    auto y = mul->Apply({x->Detach()->RequiresGrad(), freq})[0];
    // Inspect the FP32 gradient before accumulation into a BF16 leaf.
    const auto grads = mul->Backward({dy});
    EXPECT_EQ(grads.at(1), nullptr);
    return std::vector<Ptr>{y, grads.at(0)};
  };
  for (int parity : {0, 1}) {
    auto x = packed->Narrow(2, 1, 9)->Slice(3, parity, 64, 2);
    auto freq = table->Slice(3, 2 + parity, 66, 2);
    auto dy = source->Narrow(2, 1, 9)->Slice(3, 1 - parity, 64, 2);
    const auto actual = run(x, freq, dy);
    const auto dense =
        run(x->Contiguous(), freq->Contiguous(), dy->Contiguous());
    for (size_t i = 0; i < actual.size(); ++i) {
      ASSERT_TRUE(actual[i] && dense[i]);
      ASSERT_EQ(actual[i]->Dims(), x->Dims());
      ASSERT_EQ(dense[i]->Dims(), x->Dims());
      ASSERT_EQ(actual[i]->Dtype(), DataType::kFLOAT32);
      ASSERT_EQ(dense[i]->Dtype(), DataType::kFLOAT32);
      const auto a = actual[i]->To(Device());
      const auto b = dense[i]->To(Device());
      core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
      const auto *data = static_cast<const float *>(a.DataPtr());
      EXPECT_TRUE(std::equal(data, data + a.NumElements(),
                             static_cast<const float *>(b.DataPtr())))
          << "parity " << parity << ", result " << i;
    }
  }
}

TEST_P(TensorOpTest, TransposeGradientRespectsSteppedSlice) {
  const auto input = std::make_shared<Tensor>(std::vector<int64_t>{4, 5},
                                              DataType::kFLOAT32, GetDevice(),
                                              /*requires_grad=*/true);
  const auto result = input->Slice(1, 1, 5, 2)->Transpose(0, 1);
  constexpr float values[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const auto gradient = std::make_shared<Tensor>(
      values, result->Dims(), DataType::kFLOAT32, GetDevice());
  result->Backward(gradient);
  test::ExpectTensorFloatEqual(input->grad(), {0, 1, 0, 5, 0, 0, 2, 0, 6, 0,
                                               0, 3, 0, 7, 0, 0, 4, 0, 8, 0});
}

TEST_P(TensorOpTest, RepeatInterleaveReadsStridedInputsAndGradients) {
  constexpr float values[] = {1, 2, 3, 4, 5, 6};
  const auto input = std::make_shared<Tensor>(
      values, std::vector<int64_t>{2, 3}, DataType::kFLOAT32, GetDevice());
  input->set_requires_grad(true);
  const auto result = input->Transpose(0, 1)->RepeatInterleave(2, 1);
  test::ExpectTensorFloatEqual(result, {1, 1, 4, 4, 2, 2, 5, 5, 3, 3, 6, 6});
  constexpr float grad_values[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  const auto grad = std::make_shared<Tensor>(
      grad_values, std::vector<int64_t>{4, 3}, DataType::kFLOAT32, GetDevice());
  result->Backward(grad->Transpose(0, 1));
  test::ExpectTensorFloatEqual(input->grad(), {5, 7, 9, 17, 19, 21});
}

TEST_P(TensorOpTest, LinearAcceptsTransposedInputWeightAndBias) {
  constexpr float input_values[] = {1, 2, 3, 4, 5, 6};
  constexpr float weight_values[] = {1, 4, 2, 5, 3, 6};
  constexpr float bias_values[] = {10, 99, 20, 88};
  constexpr float grad_values[] = {1, 3, 2, 4};

  auto input_base =
      std::make_shared<Tensor>(input_values, std::vector<int64_t>{3, 2},
                               DataType::kFLOAT32, GetDevice());
  auto weight_base =
      std::make_shared<Tensor>(weight_values, std::vector<int64_t>{3, 2},
                               DataType::kFLOAT32, GetDevice());
  auto bias_base = std::make_shared<Tensor>(
      bias_values, std::vector<int64_t>{4}, DataType::kFLOAT32, GetDevice());
  input_base->set_requires_grad(true);
  weight_base->set_requires_grad(true);
  bias_base->set_requires_grad(true);

  const auto input = input_base->Transpose(0, 1);
  const auto weight = weight_base->Transpose(0, 1);
  const auto bias = bias_base->Slice(0, 0, 4, 2);

  const auto output =
      std::make_shared<autograd::Linear>()->Apply({input, weight, bias})[0];
  test::ExpectTensorFloatEqual(output, {32, 69, 38, 84});

  const auto grad_base = std::make_shared<Tensor>(
      grad_values, std::vector<int64_t>{2, 2}, DataType::kFLOAT32, GetDevice());
  output->Backward(grad_base->Transpose(0, 1));
  test::ExpectTensorFloatEqual(input_base->grad(), {9, 19, 12, 26, 15, 33});
  test::ExpectTensorFloatEqual(weight_base->grad(), {7, 10, 15, 22, 23, 34});
  test::ExpectTensorFloatEqual(bias_base->grad(), {4, 0, 6, 0});
}

TEST_P(TensorOpTest, BF16GemmBackwardUsesStridedFP32Gradient) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "BF16 GEMM gradients require CUDA";
  }

  constexpr float x[] = {1, 2, 3, 5};
  constexpr float w[] = {1, 2, 0, 1};
  // The perturbation rounds away in BF16 but must survive bias reduction.
  constexpr float delta = 1.0f / 1024;
  constexpr float dy[] = {1 + delta, 3, 2, 4};
  const std::vector<int64_t> shape = {2, 2};
  const auto input =
      std::make_shared<Tensor>(x, shape, DataType::kFLOAT32, GetDevice());
  const auto weight =
      std::make_shared<Tensor>(w, shape, DataType::kFLOAT32, GetDevice());
  input->set_requires_grad(true);
  weight->set_requires_grad(true);
  const auto bias = std::make_shared<Tensor>(
      std::vector<int64_t>{2}, DataType::kFLOAT32, GetDevice(), true);
  bias->Fill(0.0f);
  const auto grad =
      std::make_shared<Tensor>(dy, shape, DataType::kFLOAT32, GetDevice())
          ->Transpose(0, 1);
  ASSERT_FALSE(grad->IsContiguous());

  auto linear = std::make_shared<autograd::Linear>();
  auto matmul = std::make_shared<autograd::Matmul>();
  auto input_only = std::make_shared<autograd::Linear>();
  auto weight_only = std::make_shared<autograd::Matmul>();
  {
    AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
    ASSERT_EQ(linear->Apply({input, weight, bias})[0]->Dtype(),
              DataType::kBFLOAT16);
    ASSERT_EQ(matmul->Apply({input, weight})[0]->Dtype(), DataType::kBFLOAT16);
    input_only->Apply({input, weight->Detach()});
    weight_only->Apply({input->Detach(), weight});
  }
  const auto linear_grads = linear->Backward({grad});
  ASSERT_EQ(linear_grads.size(), 3);
  test::ExpectTensorFloatEqual(linear_grads[0], {1, 4, 3, 10});
  test::ExpectTensorFloatEqual(linear_grads[1], {10, 17, 14, 24});
  test::ExpectTensorFloatEqual(linear_grads[2], {4 + delta, 6});

  const auto matmul_grads = matmul->Backward({grad});
  ASSERT_EQ(matmul_grads.size(), 2);
  test::ExpectTensorFloatEqual(matmul_grads[0], {5, 2, 11, 4});
  test::ExpectTensorFloatEqual(matmul_grads[1], {10, 14, 17, 24});

  const auto dx = input_only->Backward({grad});
  const auto dw = weight_only->Backward({grad});
  ASSERT_EQ(dx.size(), 2);
  ASSERT_EQ(dw.size(), 2);
  EXPECT_EQ(dx[1], nullptr);
  EXPECT_EQ(dw[0], nullptr);
  test::ExpectTensorFloatEqual(dx[0], {1, 4, 3, 10});
  test::ExpectTensorFloatEqual(dw[1], {10, 14, 17, 24});
}

TEST_P(TensorOpTest, LayerNormAcceptsStridedInputAndGradient) {
  std::vector<float> values(24);
  std::iota(values.begin(), values.end(), 0.0f);
  constexpr float weight_values[] = {1.5f, 99.0f, 0.5f, 99.0f,
                                     2.0f, 99.0f, 1.0f, 99.0f};
  constexpr float bias_values[] = {0.25f, 88.0f, -0.5f, 88.0f,
                                   0.75f, 88.0f, 0.0f,  88.0f};

  auto src_strided =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{2, 4, 3},
                               DataType::kFLOAT32, GetDevice());
  src_strided->set_requires_grad(true);
  auto w_base = std::make_shared<Tensor>(weight_values, std::vector<int64_t>{8},
                                         DataType::kFLOAT32, GetDevice());
  auto b_base = std::make_shared<Tensor>(bias_values, std::vector<int64_t>{8},
                                         DataType::kFLOAT32, GetDevice());
  w_base->set_requires_grad(true);
  b_base->set_requires_grad(true);

  const auto out_strided = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
      {src_strided->Transpose(1, 2), w_base->Slice(0, 0, 8, 2),
       b_base->Slice(0, 0, 8, 2)})[0];

  auto src_contig =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{2, 4, 3},
                               DataType::kFLOAT32, GetDevice());
  src_contig->set_requires_grad(true);
  auto w_contig = w_base->Slice(0, 0, 8, 2)->Detach()->Contiguous();
  auto b_contig = b_base->Slice(0, 0, 8, 2)->Detach()->Contiguous();
  w_contig->set_requires_grad(true);
  b_contig->set_requires_grad(true);
  const auto out_contig = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
      {src_contig->Transpose(1, 2)->Contiguous(), w_contig, b_contig})[0];

  auto expected_out_cpu = out_contig->To(Device());
  std::vector<float> expected_out(
      static_cast<const float *>(expected_out_cpu.DataPtr()),
      static_cast<const float *>(expected_out_cpu.DataPtr()) +
          expected_out_cpu.NumElements());
  test::ExpectTensorNear(out_strided, expected_out, 1e-5f);

  std::vector<float> grad_vals(24);
  std::iota(grad_vals.begin(), grad_vals.end(), 1.0f);
  const auto grad_base =
      std::make_shared<Tensor>(grad_vals.data(), std::vector<int64_t>{2, 4, 3},
                               DataType::kFLOAT32, GetDevice());
  out_strided->Backward(grad_base->Transpose(1, 2));
  out_contig->Backward(grad_base->Transpose(1, 2)->Contiguous());

  auto expected_in_grad_cpu = src_contig->grad()->To(Device());
  std::vector<float> expected_in_grad(
      static_cast<const float *>(expected_in_grad_cpu.DataPtr()),
      static_cast<const float *>(expected_in_grad_cpu.DataPtr()) +
          expected_in_grad_cpu.NumElements());
  test::ExpectTensorNear(src_strided->grad(), expected_in_grad, 1e-4f);
}

TEST_P(TensorOpTest, ElementwiseUnaryAndBinaryAcceptStridedInputs) {
  constexpr float a_values[] = {1, 2, 3, 4, 5, 6};
  constexpr float b_values[] = {2, 99, 4, 88};

  auto make_pair = [&]() {
    auto a = std::make_shared<Tensor>(a_values, std::vector<int64_t>{2, 3},
                                      DataType::kFLOAT32, GetDevice());
    auto b = std::make_shared<Tensor>(b_values, std::vector<int64_t>{1, 4},
                                      DataType::kFLOAT32, GetDevice());
    a->set_requires_grad(true);
    b->set_requires_grad(true);
    return std::make_pair(a, b);
  };
  auto ones = std::make_shared<Tensor>(std::vector<int64_t>{3, 2},
                                       DataType::kFLOAT32, GetDevice());
  ones->Fill(1.0f);

  {
    auto [a, b] = make_pair();
    const auto y = a->Transpose(0, 1)->Add(b->Slice(1, 0, 4, 2));
    test::ExpectTensorFloatEqual(y, {3, 8, 4, 9, 5, 10});
    y->Backward(ones);
    test::ExpectTensorFloatEqual(a->grad(), {1, 1, 1, 1, 1, 1});
    test::ExpectTensorFloatEqual(b->grad(), {3, 0, 3, 0});
  }
  {
    auto [a, b] = make_pair();
    const auto y = a->Transpose(0, 1)->Sub(b->Slice(1, 0, 4, 2));
    test::ExpectTensorFloatEqual(y, {-1, 0, 0, 1, 1, 2});
    y->Backward(ones);
    test::ExpectTensorFloatEqual(a->grad(), {1, 1, 1, 1, 1, 1});
    test::ExpectTensorFloatEqual(b->grad(), {-3, 0, -3, 0});
  }
  {
    auto [a, b] = make_pair();
    const auto y = a->Transpose(0, 1)->Div(b->Slice(1, 0, 4, 2));
    test::ExpectTensorFloatEqual(y, {0.5f, 1.0f, 1.0f, 1.25f, 1.5f, 1.5f});
    y->Backward(ones);
    test::ExpectTensorFloatEqual(a->grad(),
                                 {0.5f, 0.5f, 0.5f, 0.25f, 0.25f, 0.25f});
    test::ExpectTensorFloatEqual(b->grad(), {-1.5f, 0.0f, -0.9375f, 0.0f});
  }
  {
    auto [a, unused_b] = make_pair();
    (void)unused_b;
    const auto y = a->Transpose(0, 1)->Mul(2.0f)->Add(1.0f)->Neg();
    test::ExpectTensorFloatEqual(y, {-3, -9, -5, -11, -7, -13});
    const auto grad_base = std::make_shared<Tensor>(
        a_values, std::vector<int64_t>{2, 3}, DataType::kFLOAT32, GetDevice());
    y->Backward(grad_base->Transpose(0, 1));
    test::ExpectTensorFloatEqual(a->grad(), {-2, -4, -6, -8, -10, -12});
  }
}

TEST_P(TensorOpTest, ContiguousVectorizedAndTypedLayouts) {
  // Shape (2, 3, 4, 8): after Transpose(1, 2) -> (2, 4, 3, 8), inner dim 8 is
  // 16-byte aligned in both BF16 (16B) and FP32 (32B), exercising vectorized
  // uint4 ContiguousForward on CUDA.
  constexpr int64_t B = 2, H = 3, T = 4, D = 8;
  std::vector<float> values(B * H * T * D);
  std::iota(values.begin(), values.end(), 0.0f);
  std::vector<float> expected(B * T * H * D);
  for (int64_t b = 0; b < B; ++b) {
    for (int64_t t = 0; t < T; ++t) {
      for (int64_t h = 0; h < H; ++h) {
        for (int64_t d = 0; d < D; ++d) {
          expected[((b * T + t) * H + h) * D + d] =
              values[((b * H + h) * T + t) * D + d];
        }
      }
    }
  }

  const auto fp32 =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{B, H, T, D},
                               DataType::kFLOAT32, GetDevice());
  const auto fp32_contig = fp32->Transpose(1, 2)->Contiguous();
  EXPECT_TRUE(fp32_contig->IsContiguous());
  test::ExpectTensorFloatEqual(fp32_contig, expected);

  const auto bf16 = std::make_shared<Tensor>(fp32->To(DataType::kBFLOAT16));
  const auto bf16_contig = bf16->Transpose(1, 2)->Contiguous();
  EXPECT_TRUE(bf16_contig->IsContiguous());
  const auto bf16_roundtrip =
      std::make_shared<Tensor>(bf16_contig->To(DataType::kFLOAT32));
  test::ExpectTensorNear(bf16_roundtrip, expected, 1.0f);
}

TEST_P(TensorOpTest, StrideFeedbackTracksDirectAndFallbackModes) {
  struct FeedbackGuard {
    utils::StrideFallbackMode prev_mode;
    std::unordered_set<std::string> prev_ops;
    bool was_enabled;
    ~FeedbackGuard() {
      auto &fb = utils::StrideFeedback::Instance();
      fb.SetFallbackMode(prev_mode);
      fb.SetFallbackOps(std::move(prev_ops));
      fb.SetEnabled(was_enabled);
    }
  };

  auto &feedback = utils::StrideFeedback::Instance();
  FeedbackGuard guard{feedback.fallback_mode(), feedback.fallback_ops(),
                      feedback.enabled()};
  feedback.SetEnabled(true);
  feedback.SetFallbackMode(utils::StrideFallbackMode::kNone);
  feedback.SetFallbackOps({});
  feedback.ResetStats();

  constexpr float values[] = {1, 2, 3, 4, 5, 6};
  auto input = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice());
  input->set_requires_grad(true);
  const auto view = input->Transpose(0, 1);
  EXPECT_TRUE(view->SharesStorageWith(*input));
  const auto doubled = view->Mul(2.0f);
  test::ExpectTensorFloatEqual(doubled, {2, 8, 4, 10, 6, 12});

  const auto records = feedback.SnapshotRecords();
  EXPECT_FALSE(records.empty());
  EXPECT_FALSE(feedback.FormatSummary().empty());
  const auto expected_status =
      GetDevice().type() == Device::DeviceType::kCUDA
          ? utils::StrideSupportStatus::kDirectStrided
          : utils::StrideSupportStatus::kMaterializedFallback;
  const bool found_mul_scalar =
      std::any_of(records.begin(), records.end(), [&](const auto &rec) {
        return rec.op_type == "MulScalarFunction" &&
               rec.status == expected_status;
      });
  EXPECT_TRUE(found_mul_scalar);

  // Switch to legacy fallback mode and verify Transpose/Slice revert to eager
  // copies while preserving identical forward & backward semantics.
  feedback.ResetStats();
  feedback.SetFallbackMode(utils::StrideFallbackMode::kAll);
  auto fallback_input = std::make_shared<Tensor>(
      values, std::vector<int64_t>{2, 3}, DataType::kFLOAT32, GetDevice());
  fallback_input->set_requires_grad(true);
  const auto fallback_t = fallback_input->Transpose(0, 1);
  EXPECT_FALSE(fallback_t->SharesStorageWith(*fallback_input));
  EXPECT_TRUE(fallback_t->IsContiguous());
  test::ExpectTensorFloatEqual(fallback_t, {1, 4, 2, 5, 3, 6});
  const auto grad = std::make_shared<Tensor>(values, std::vector<int64_t>{3, 2},
                                             DataType::kFLOAT32, GetDevice());
  fallback_t->Backward(grad);
  test::ExpectTensorFloatEqual(fallback_input->grad(), {1, 3, 5, 2, 4, 6});

  // The legacy CPU path copies storage, including two-byte BF16 elements.
  if (GetDevice().type() == Device::DeviceType::kCPU) {
    AutocastGuard no_autocast(AutocastContext{});
    const auto bf16 = std::make_shared<Tensor>(input->To(DataType::kBFLOAT16));
    bf16->set_requires_grad(true);
    const auto column = bf16->Transpose(0, 1)->Slice(1, 0, 1);
    const auto parts = column->Split(2, 0);
    ASSERT_EQ(parts.size(), 2);
    ASSERT_EQ(parts[0]->Dtype(), DataType::kBFLOAT16);
    test::ExpectTensorFloatEqual(
        std::make_shared<Tensor>(parts[0]->To(DataType::kFLOAT32)), {1, 2});
    parts[1]->Backward(parts[1]->Detach());
    ASSERT_NE(bf16->grad(), nullptr);
    test::ExpectTensorFloatEqual(
        std::make_shared<Tensor>(bf16->grad()->To(DataType::kFLOAT32)),
        {0, 0, 3, 0, 0, 0});
  }

  const auto fallback_records = feedback.SnapshotRecords();
  const bool found_legacy = std::any_of(
      fallback_records.begin(), fallback_records.end(), [](const auto &rec) {
        return rec.op_type == "TransposeFunction" &&
               rec.status == utils::StrideSupportStatus::kLegacyOpFallback;
      });
  EXPECT_TRUE(found_legacy);

  // Extensibility API: registering a custom op capability works dynamically.
  feedback.SetFallbackMode(utils::StrideFallbackMode::kNone);
  feedback.RegisterOpSupport("CustomTestOpFunction", GetDevice().type(), true,
                             false);
  EXPECT_TRUE(feedback.AcceptsStridedForward("CustomTestOpFunction",
                                             GetDevice().type()));
  EXPECT_FALSE(feedback.AcceptsStridedBackward("CustomTestOpFunction",
                                               GetDevice().type()));
}

TEST_P(TensorOpTest, ZeroElementViewsPreserveMetadataAndNoCrash) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice(), true);
  input->Fill(1.0f);
  const auto empty = input->Slice(1, 2, 2);
  EXPECT_EQ(empty->Dims(), (std::vector<int64_t>{2, 0}));
  EXPECT_EQ(empty->NumElements(), 0);
  EXPECT_TRUE(empty->IsContiguous());

  const auto transposed = empty->Transpose(0, 1);
  EXPECT_EQ(transposed->Dims(), (std::vector<int64_t>{0, 2}));
  const auto expanded = transposed->Expand({3, 0, 2});
  EXPECT_EQ(expanded->Dims(), (std::vector<int64_t>{3, 0, 2}));
  const auto contig = expanded->Contiguous();
  EXPECT_EQ(contig->NumElements(), 0);
  contig->Fill(5.0f);

  const auto empty_grad = std::make_shared<Tensor>(
      std::vector<int64_t>{3, 0, 2}, DataType::kFLOAT32, GetDevice());
  expanded->Backward(empty_grad);
  test::ExpectTensorFloatEqual(input->grad(), {0, 0, 0, 0, 0, 0});
}

TEST_P(TensorOpTest, MixedPrecisionStridedBroadcastMulMatchesFP32) {
  if (GetDevice().type() == Device::DeviceType::kCPU) {
    GTEST_SKIP() << "BF16 mixed-precision broadcast kernel is CUDA-only";
  }
  constexpr int64_t B = 2, T = 3, H = 4, D = 8;
  std::vector<float> a_vals(B * T * H * D);
  std::iota(a_vals.begin(), a_vals.end(), 1.0f);
  for (auto &v : a_vals) {
    v *= 0.25f;
  }
  std::vector<float> b_vals(T * D * 2);
  std::iota(b_vals.begin(), b_vals.end(), 1.0f);
  for (auto &v : b_vals) {
    v *= 0.5f;
  }

  auto a_fp32_base =
      std::make_shared<Tensor>(a_vals.data(), std::vector<int64_t>{B, T, H, D},
                               DataType::kFLOAT32, GetDevice());
  auto a_bf16_base =
      std::make_shared<Tensor>(a_fp32_base->To(DataType::kBFLOAT16));
  auto a_ref_base =
      std::make_shared<Tensor>(a_bf16_base->To(DataType::kFLOAT32));

  auto b_base = std::make_shared<Tensor>(b_vals.data(),
                                         std::vector<int64_t>{1, T, 1, D, 2},
                                         DataType::kFLOAT32, GetDevice());
  auto b_ref_base = std::make_shared<Tensor>(
      b_vals.data(), std::vector<int64_t>{1, T, 1, D, 2}, DataType::kFLOAT32,
      GetDevice());
  b_base->set_requires_grad(true);
  b_ref_base->set_requires_grad(true);

  // Strided BF16 slice (step=2 along last dim) * strided FP32 cos/sin view
  auto a_mixed = a_bf16_base->Slice(-1, 0, D, 2);
  auto b_mixed = b_base->Slice(-1, 0, 1, 1)->Squeeze(-1)->Slice(-1, 0, D, 2);
  auto out_mixed = a_mixed->Mul(b_mixed);

  auto a_ref = a_ref_base->Slice(-1, 0, D, 2)->Contiguous();
  auto b_ref = b_ref_base->Slice(-1, 0, 1, 1)
                   ->Squeeze(-1)
                   ->Slice(-1, 0, D, 2)
                   ->Contiguous();
  auto out_ref = a_ref->Mul(b_ref);

  auto ref_out_cpu = out_ref->To(Device());
  std::vector<float> expected_out(
      static_cast<const float *>(ref_out_cpu.DataPtr()),
      static_cast<const float *>(ref_out_cpu.DataPtr()) +
          ref_out_cpu.NumElements());
  test::ExpectTensorNear(out_mixed, expected_out, 1e-5f);

  std::vector<float> g_vals(out_mixed->NumElements());
  std::iota(g_vals.begin(), g_vals.end(), 1.0f);
  for (auto &v : g_vals) {
    v *= 0.125f;
  }
  auto grad = std::make_shared<Tensor>(g_vals.data(), out_mixed->Dims(),
                                       DataType::kFLOAT32, GetDevice());
  out_mixed->Backward(grad);
  out_ref->Backward(grad);

  auto ref_gb_cpu = b_ref_base->grad()->To(Device());
  std::vector<float> expected_gb(
      static_cast<const float *>(ref_gb_cpu.DataPtr()),
      static_cast<const float *>(ref_gb_cpu.DataPtr()) +
          ref_gb_cpu.NumElements());
  test::ExpectTensorNear(b_base->grad(), expected_gb, 1e-4f);

  // Directly compare both grad_a and grad_b from the mixed-precision kernel.
  auto [ga_mixed, gb_mixed] =
      Dispatcher::Instance()
          .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {GetDevice().type(), "MulBackward"}, grad, a_mixed, b_mixed);
  auto [ga_ref, gb_ref] =
      Dispatcher::Instance()
          .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {GetDevice().type(), "MulBackward"}, grad, a_ref, b_ref);
  auto ref_ga_cpu = ga_ref->To(Device());
  std::vector<float> expected_ga(
      static_cast<const float *>(ref_ga_cpu.DataPtr()),
      static_cast<const float *>(ref_ga_cpu.DataPtr()) +
          ref_ga_cpu.NumElements());
  test::ExpectTensorNear(ga_mixed, expected_ga, 1e-5f);
  auto ref_gb2_cpu = gb_ref->To(Device());
  std::vector<float> expected_gb2(
      static_cast<const float *>(ref_gb2_cpu.DataPtr()),
      static_cast<const float *>(ref_gb2_cpu.DataPtr()) +
          ref_gb2_cpu.NumElements());
  test::ExpectTensorNear(gb_mixed, expected_gb2, 1e-4f);
}

TEST_P(TensorOpTest, SplitSharesStorageAndBackpropagatesWithUnusedBranch) {
  constexpr float values[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  auto input = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 5},
                                        DataType::kFLOAT32, GetDevice());
  input->set_requires_grad(true);

  const auto splits = input->Split(2, 1);
  ASSERT_EQ(splits.size(), 3);
  EXPECT_EQ(splits[0]->Dims(), (std::vector<int64_t>{2, 2}));
  EXPECT_EQ(splits[1]->Dims(), (std::vector<int64_t>{2, 2}));
  EXPECT_EQ(splits[2]->Dims(), (std::vector<int64_t>{2, 1}));
  EXPECT_EQ(splits[0]->StorageOffset(), 0);
  EXPECT_EQ(splits[1]->StorageOffset(), 2);
  EXPECT_EQ(splits[2]->StorageOffset(), 4);
  for (const auto &part : splits) {
    EXPECT_TRUE(part->SharesStorageWith(*input));
    EXPECT_FALSE(part->IsContiguous());
  }
  test::ExpectTensorFloatEqual(splits[1]->Contiguous(), {3, 4, 8, 9});
  test::ExpectTensorFloatEqual(splits[2]->Contiguous(), {5, 10});

  // Only splits[0] contributes, twice. Both unused parts receive zeros.
  const auto y0 = splits[0]->Add(splits[0]);
  const auto g0 =
      std::make_shared<Tensor>(y0->Dims(), DataType::kFLOAT32, GetDevice());
  g0->Fill(1.0f);
  y0->Backward(g0);
  test::ExpectTensorFloatEqual(input->grad(), {2, 2, 0, 0, 0, 2, 2, 0, 0, 0});
}

TEST_P(TensorOpTest, SplitBackwardRestoresBF16Gradients) {
  AutocastGuard guard(AutocastContext{});
  const auto check = [&](size_t index, const std::vector<float> &values,
                         const std::vector<float> &expected) {
    const auto input = std::make_shared<Tensor>(
        std::vector<int64_t>{2, 5}, DataType::kBFLOAT16, GetDevice(), true);
    const auto parts = input->Split(2, 1);
    ASSERT_EQ(parts.size(), 3);
    ASSERT_EQ(parts[index]->Dtype(), DataType::kBFLOAT16);
    ASSERT_EQ(parts[index]->NumElements(), values.size());
    const auto seed = std::make_shared<Tensor>(
        values.data(), parts[index]->Dims(), DataType::kFLOAT32, GetDevice());
    parts[index]->Backward(
        std::make_shared<Tensor>(seed->To(DataType::kBFLOAT16)));

    ASSERT_NE(input->grad(), nullptr);
    EXPECT_EQ(input->grad()->Dims(), input->Dims());
    ASSERT_EQ(input->grad()->Dtype(), DataType::kBFLOAT16);
    test::ExpectTensorFloatEqual(
        std::make_shared<Tensor>(input->grad()->To(DataType::kFLOAT32)),
        expected);
  };
  check(0, {1, -2, 3, 8}, {1, -2, 0, 0, 0, 3, 8, 0, 0, 0});
  check(2, {5, -6}, {0, 0, 0, 0, 5, 0, 0, 0, 0, -6});
}

TEST_P(TensorOpTest, ViewAndExpandRejectIncompatibleShapes) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice());
  input->Fill(1.0f);
  const auto transposed = input->Transpose(0, 1);
  EXPECT_DEATH_IF_SUPPORTED((void)transposed->View({6}), "");
  EXPECT_DEATH_IF_SUPPORTED((void)input->Expand({2, 4}), "");
}

TEST_P(TensorOpTest, RMSNormAcceptsStridedInputAndGradient) {
  std::vector<float> values(24);
  std::iota(values.begin(), values.end(), 1.0f);

  auto src_strided =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{2, 4, 3},
                               DataType::kFLOAT32, GetDevice());
  src_strided->set_requires_grad(true);
  nn::RMSNorm norm_strided(/*dim=*/4, /*eps=*/1e-5f, GetDevice());
  const auto out_strided =
      norm_strided.Forward({src_strided->Transpose(1, 2)})[0];

  auto src_contig =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{2, 4, 3},
                               DataType::kFLOAT32, GetDevice());
  src_contig->set_requires_grad(true);
  nn::RMSNorm norm_contig(/*dim=*/4, /*eps=*/1e-5f, GetDevice());
  const auto out_contig =
      norm_contig.Forward({src_contig->Transpose(1, 2)->Contiguous()})[0];

  auto ref_out_cpu = out_contig->To(Device());
  std::vector<float> expected_out(
      static_cast<const float *>(ref_out_cpu.DataPtr()),
      static_cast<const float *>(ref_out_cpu.DataPtr()) +
          ref_out_cpu.NumElements());
  test::ExpectTensorNear(out_strided, expected_out, 1e-5f);

  std::vector<float> grad_vals(24);
  std::iota(grad_vals.begin(), grad_vals.end(), 1.0f);
  const auto grad_base =
      std::make_shared<Tensor>(grad_vals.data(), std::vector<int64_t>{2, 4, 3},
                               DataType::kFLOAT32, GetDevice());
  out_strided->Backward(grad_base->Transpose(1, 2));
  out_contig->Backward(grad_base->Transpose(1, 2)->Contiguous());

  auto ref_grad_cpu = src_contig->grad()->To(Device());
  std::vector<float> expected_grad(
      static_cast<const float *>(ref_grad_cpu.DataPtr()),
      static_cast<const float *>(ref_grad_cpu.DataPtr()) +
          ref_grad_cpu.NumElements());
  test::ExpectTensorNear(src_strided->grad(), expected_grad, 1e-4f);
}

TEST_P(TensorOpTest, SharedStorageViewBackwardUpdatesOptimizerParameter) {
  constexpr float init_vals[] = {1.0f, 2.0f, 3.0f, 4.0f,
                                 5.0f, 6.0f, 7.0f, 8.0f};
  auto param = std::make_shared<Tensor>(init_vals, std::vector<int64_t>{2, 4},
                                        DataType::kFLOAT32, GetDevice());
  param->set_requires_grad(true);
  const auto alias_view = param->Slice(1, 0, 4, 2)->Transpose(0, 1);
  EXPECT_TRUE(alias_view->SharesStorageWith(*param));

  // Verify SGD update through strided view backward and shared-storage
  // visibility.
  optimizers::SGD sgd({param}, /*learning_rate=*/0.5f);
  sgd.ZeroGrad();
  const auto out = alias_view->Mul(2.0f);
  const auto grad =
      std::make_shared<Tensor>(out->Dims(), DataType::kFLOAT32, GetDevice());
  grad->Fill(1.0f);
  out->Backward(grad);
  test::ExpectTensorFloatEqual(param->grad(), {2, 0, 2, 0, 2, 0, 2, 0});
  sgd.Step();
  test::ExpectTensorFloatEqual(param, {0, 2, 2, 4, 4, 6, 6, 8});
  test::ExpectTensorFloatEqual(alias_view->Contiguous(), {0, 4, 2, 6});

  // Verify Adam update (including CUDA float4 vectorized Adam path) preserves
  // non-sliced untouched columns and updates sliced columns identically.
  optimizers::Adam adam({param}, /*learning_rate=*/0.1f);
  adam.ZeroGrad();
  const auto out2 = param->Slice(1, 1, 4, 2)->Mul(2.0f);
  const auto grad2 =
      std::make_shared<Tensor>(out2->Dims(), DataType::kFLOAT32, GetDevice());
  grad2->Fill(1.0f);
  out2->Backward(grad2);
  test::ExpectTensorFloatEqual(param->grad(), {0, 2, 0, 2, 0, 2, 0, 2});
  adam.Step();
  // Column 0 & 2 had zero grad so stay unchanged; column 1 & 3 decreased by
  // ~lr=0.1 on step 1.
  test::ExpectTensorNear(
      param, {0.0f, 1.9f, 2.0f, 3.9f, 4.0f, 5.9f, 6.0f, 7.9f}, 1e-4f);
}

TEST_P(TensorOpTest, RMSNormContiguousAndStridedMatchesManualReference) {
  constexpr float kEps = 1e-5f;

  // Case 1: Contiguous float4 fast path (embed_dim = 20, num_tokens = 18 > 16
  // so multi-CTA weight-grad accumulation is also exercised).
  {
    constexpr int64_t kRows = 18;
    constexpr int64_t kDim = 20;
    std::vector<float> x_vals(kRows * kDim);
    std::vector<float> w_vals(kDim);
    std::vector<float> g_vals(kRows * kDim);
    for (int64_t i = 0; i < kRows * kDim; ++i) {
      x_vals[i] = static_cast<float>((i % 13) - 6) * 0.25f + 0.1f;
      g_vals[i] = static_cast<float>((i % 11) - 5) * 0.15f - 0.05f;
    }
    for (int64_t j = 0; j < kDim; ++j) {
      w_vals[j] = 0.7f + 0.05f * static_cast<float>(j);
    }

    auto x = std::make_shared<Tensor>(x_vals.data(),
                                      std::vector<int64_t>{kRows, kDim},
                                      DataType::kFLOAT32, GetDevice());
    auto w = std::make_shared<Tensor>(w_vals.data(), std::vector<int64_t>{kDim},
                                      DataType::kFLOAT32, GetDevice());
    auto g = std::make_shared<Tensor>(g_vals.data(),
                                      std::vector<int64_t>{kRows, kDim},
                                      DataType::kFLOAT32, GetDevice());
    x->set_requires_grad(true);
    w->set_requires_grad(true);

    const auto out =
        std::make_shared<autograd::RMSNorm>(kEps)->Apply({x, w})[0];
    out->Backward(g);

    std::vector<float> exp_out(kRows * kDim, 0.0f);
    std::vector<float> exp_gx(kRows * kDim, 0.0f);
    std::vector<float> exp_gw(kDim, 0.0f);
    for (int64_t r = 0; r < kRows; ++r) {
      float sqsum = 0.0f;
      for (int64_t c = 0; c < kDim; ++c) {
        const float xv = x_vals[r * kDim + c];
        sqsum += xv * xv;
      }
      const float inv_rms =
          1.0f / std::sqrt(sqsum / static_cast<float>(kDim) + kEps);
      float dot = 0.0f;
      for (int64_t c = 0; c < kDim; ++c) {
        const float xv = x_vals[r * kDim + c];
        const float gv = g_vals[r * kDim + c];
        exp_out[r * kDim + c] = xv * inv_rms * w_vals[c];
        dot += gv * w_vals[c] * xv;
      }
      const float coeff = dot * inv_rms * inv_rms / static_cast<float>(kDim);
      for (int64_t c = 0; c < kDim; ++c) {
        const float xv = x_vals[r * kDim + c];
        const float gv = g_vals[r * kDim + c];
        exp_gw[c] += gv * xv * inv_rms;
        exp_gx[r * kDim + c] = inv_rms * (gv * w_vals[c] - xv * coeff);
      }
    }

    test::ExpectTensorNear(out, exp_out, 1e-4f);
    test::ExpectTensorNear(x->grad(), exp_gx, 1e-4f);
    test::ExpectTensorNear(w->grad(), exp_gw, 1e-4f);
  }

  // Case 2: Strided non-multiple-of-4 3D input and strided grad_output.
  {
    constexpr int64_t kB = 2;
    constexpr int64_t kD = 7;
    constexpr int64_t kT = 5;
    std::vector<float> x_vals(kB * kD * kT);
    std::vector<float> w_vals(kD);
    std::vector<float> g_vals(kB * kD * kT);
    for (int64_t i = 0; i < kB * kD * kT; ++i) {
      x_vals[i] = static_cast<float>((i % 9) - 4) * 0.3f + 0.2f;
      g_vals[i] = static_cast<float>((i % 7) - 3) * 0.2f + 0.1f;
    }
    for (int64_t j = 0; j < kD; ++j) {
      w_vals[j] = 1.2f - 0.1f * static_cast<float>(j);
    }

    auto x_strided = std::make_shared<Tensor>(x_vals.data(),
                                              std::vector<int64_t>{kB, kD, kT},
                                              DataType::kFLOAT32, GetDevice());
    auto w_strided =
        std::make_shared<Tensor>(w_vals.data(), std::vector<int64_t>{kD},
                                 DataType::kFLOAT32, GetDevice());
    auto g_base = std::make_shared<Tensor>(g_vals.data(),
                                           std::vector<int64_t>{kB, kD, kT},
                                           DataType::kFLOAT32, GetDevice());
    x_strided->set_requires_grad(true);
    w_strided->set_requires_grad(true);

    const auto out_strided = std::make_shared<autograd::RMSNorm>(kEps)->Apply(
        {x_strided->Transpose(1, 2), w_strided})[0];
    out_strided->Backward(g_base->Transpose(1, 2));

    auto x_ref = std::make_shared<Tensor>(x_vals.data(),
                                          std::vector<int64_t>{kB, kD, kT},
                                          DataType::kFLOAT32, GetDevice());
    auto w_ref =
        std::make_shared<Tensor>(w_vals.data(), std::vector<int64_t>{kD},
                                 DataType::kFLOAT32, GetDevice());
    x_ref->set_requires_grad(true);
    w_ref->set_requires_grad(true);

    const auto out_ref = std::make_shared<autograd::RMSNorm>(kEps)->Apply(
        {x_ref->Transpose(1, 2)->Contiguous(), w_ref})[0];
    out_ref->Backward(g_base->Transpose(1, 2)->Contiguous());

    auto ref_out_cpu = out_ref->To(Device());
    std::vector<float> exp_out(
        static_cast<const float *>(ref_out_cpu.DataPtr()),
        static_cast<const float *>(ref_out_cpu.DataPtr()) +
            ref_out_cpu.NumElements());
    auto ref_gx_cpu = x_ref->grad()->To(Device());
    std::vector<float> exp_gx(static_cast<const float *>(ref_gx_cpu.DataPtr()),
                              static_cast<const float *>(ref_gx_cpu.DataPtr()) +
                                  ref_gx_cpu.NumElements());
    auto ref_gw_cpu = w_ref->grad()->To(Device());
    std::vector<float> exp_gw(static_cast<const float *>(ref_gw_cpu.DataPtr()),
                              static_cast<const float *>(ref_gw_cpu.DataPtr()) +
                                  ref_gw_cpu.NumElements());

    test::ExpectTensorNear(out_strided, exp_out, 1e-4f);
    test::ExpectTensorNear(x_strided->grad(), exp_gx, 1e-4f);
    test::ExpectTensorNear(w_strided->grad(), exp_gw, 1e-4f);
  }
}

TEST_P(TensorOpTest, RoPE4DBroadcastAndTransposedCastAndRepeatInterleave) {
  // 1. 4D [B, T, H, D] * strided [1, T, 1, D] (and B=1 3D collapsed variant).
  for (int64_t batch : {int64_t{2}, int64_t{1}}) {
    constexpr int64_t kT = 5;
    constexpr int64_t kH = 4;
    constexpr int64_t kD = 8;
    std::vector<float> a_vals(batch * kT * kH * kD);
    std::vector<float> cis_vals(kT * kD * 2);
    for (size_t i = 0; i < a_vals.size(); ++i) {
      a_vals[i] = static_cast<float>(static_cast<int64_t>(i % 17) - 8) * 0.25f;
    }
    for (size_t i = 0; i < cis_vals.size(); ++i) {
      cis_vals[i] =
          static_cast<float>(static_cast<int64_t>(i % 13) - 6) * 0.1f + 0.3f;
    }

    auto a = std::make_shared<Tensor>(a_vals.data(),
                                      std::vector<int64_t>{batch, kT, kH, kD},
                                      DataType::kFLOAT32, GetDevice());
    auto cis = std::make_shared<Tensor>(cis_vals.data(),
                                        std::vector<int64_t>{1, kT, 1, kD, 2},
                                        DataType::kFLOAT32, GetDevice());
    auto cos_strided = cis->Slice(-1, 0, 1, 1)->Squeeze(-1);
    auto cos_contig = cos_strided->Contiguous();

    const auto out_strided = a->Mul(cos_strided);
    const auto out_ref = a->Mul(cos_contig);
    auto ref_cpu = out_ref->To(Device());
    std::vector<float> exp_out(
        static_cast<const float *>(ref_cpu.DataPtr()),
        static_cast<const float *>(ref_cpu.DataPtr()) + ref_cpu.NumElements());
    test::ExpectTensorNear(out_strided, exp_out, 1e-5f);
  }

  // 2. Transposed last-2D Cast (BF16 <-> FP32) on non-multiple-of-16 tiles.
  {
    constexpr int64_t kB = 2;
    constexpr int64_t kH = 3;
    constexpr int64_t kM = 19;
    constexpr int64_t kN = 17;
    std::vector<float> vals(kB * kH * kN * kM);
    for (size_t i = 0; i < vals.size(); ++i) {
      vals[i] = static_cast<float>(static_cast<int64_t>(i % 31) - 15) * 0.125f;
    }
    auto src = std::make_shared<Tensor>(vals.data(),
                                        std::vector<int64_t>{kB, kH, kN, kM},
                                        DataType::kFLOAT32, GetDevice());
    auto transposed = src->Transpose(-2, -1);  // [B, H, M=19, N=17]
    auto bf16_direct =
        std::make_shared<Tensor>(transposed->To(DataType::kBFLOAT16));
    auto bf16_ref = std::make_shared<Tensor>(
        transposed->Contiguous()->To(DataType::kBFLOAT16));
    auto direct_f32 =
        std::make_shared<Tensor>(bf16_direct->To(DataType::kFLOAT32));
    auto ref_f32_cpu = bf16_ref->To(DataType::kFLOAT32).To(Device());
    std::vector<float> exp_bf16(
        static_cast<const float *>(ref_f32_cpu.DataPtr()),
        static_cast<const float *>(ref_f32_cpu.DataPtr()) +
            ref_f32_cpu.NumElements());
    test::ExpectTensorNear(direct_f32, exp_bf16, 1e-5f);

    // Also test transposed BF16 -> FP32 tiled cast directly.
    auto bf16_base = std::make_shared<Tensor>(src->To(DataType::kBFLOAT16));
    auto bf16_t = bf16_base->Transpose(-2, -1);
    auto f32_direct = std::make_shared<Tensor>(bf16_t->To(DataType::kFLOAT32));
    auto f32_ref_cpu =
        bf16_t->Contiguous()->To(DataType::kFLOAT32).To(Device());
    std::vector<float> exp_f32(
        static_cast<const float *>(f32_ref_cpu.DataPtr()),
        static_cast<const float *>(f32_ref_cpu.DataPtr()) +
            f32_ref_cpu.NumElements());
    test::ExpectTensorNear(f32_direct, exp_f32, 1e-5f);
  }

  // 3. RepeatInterleaveBackward with transposed last-2D grad_output
  // (non-multiple-of-16 tiles [19, 17] and repeat=3).
  {
    constexpr int64_t kB = 2;
    constexpr int64_t kKv = 2;
    constexpr int64_t kRep = 3;
    constexpr int64_t kM = 19;
    constexpr int64_t kN = 17;
    std::vector<float> x_vals(kB * kKv * kM * kN, 1.0f);
    std::vector<float> go_vals(kB * kKv * kRep * kN * kM);
    for (size_t i = 0; i < go_vals.size(); ++i) {
      go_vals[i] = static_cast<float>(static_cast<int64_t>(i % 23) - 11) * 0.2f;
    }

    auto x_strided = std::make_shared<Tensor>(
        x_vals.data(), std::vector<int64_t>{kB, kKv, 1, kM, kN},
        DataType::kFLOAT32, GetDevice());
    x_strided->set_requires_grad(true);
    auto y_strided = x_strided->RepeatInterleave(kRep, 2)->Transpose(-2, -1);
    auto go_base = std::make_shared<Tensor>(
        go_vals.data(), std::vector<int64_t>{kB, kKv, kRep, kN, kM},
        DataType::kFLOAT32, GetDevice());
    y_strided->Backward(go_base);

    auto x_ref = std::make_shared<Tensor>(
        x_vals.data(), std::vector<int64_t>{kB, kKv, 1, kM, kN},
        DataType::kFLOAT32, GetDevice());
    x_ref->set_requires_grad(true);
    auto y_ref = x_ref->RepeatInterleave(kRep, 2);
    y_ref->Backward(go_base->Transpose(-2, -1)->Contiguous());

    auto ref_grad_cpu = x_ref->grad()->To(Device());
    std::vector<float> exp_grad(
        static_cast<const float *>(ref_grad_cpu.DataPtr()),
        static_cast<const float *>(ref_grad_cpu.DataPtr()) +
            ref_grad_cpu.NumElements());
    test::ExpectTensorNear(x_strided->grad(), exp_grad, 1e-4f);
  }
}

TEST_P(TensorOpTest,
       VectorizedZeroFusedSliceBackwardAndMixed4DRoPEMulBackward) {
  // 1. Last-dim step==2 SliceBackward (even & odd parity) without pre-Fill.
  {
    constexpr int64_t kB = 2;
    constexpr int64_t kT = 3;
    constexpr int64_t kD = 16;
    std::vector<float> x_vals(kB * kT * kD, 1.0f);
    std::vector<float> g_vals(kB * kT * (kD / 2));
    for (size_t i = 0; i < g_vals.size(); ++i) {
      g_vals[i] = static_cast<float>(i + 1) * 0.25f;
    }
    auto go = std::make_shared<Tensor>(g_vals.data(),
                                       std::vector<int64_t>{kB, kT, kD / 2},
                                       DataType::kFLOAT32, GetDevice());

    for (int parity : {0, 1}) {
      auto x = std::make_shared<Tensor>(x_vals.data(),
                                        std::vector<int64_t>{kB, kT, kD},
                                        DataType::kFLOAT32, GetDevice());
      x->set_requires_grad(true);
      auto sliced = x->Slice(-1, parity, kD, 2);
      sliced->Backward(go);

      std::vector<float> expected(kB * kT * kD, 0.0f);
      for (int64_t r = 0; r < kB * kT; ++r) {
        for (int64_t c = 0; c < kD / 2; ++c) {
          expected[r * kD + c * 2 + parity] = g_vals[r * (kD / 2) + c];
        }
      }
      test::ExpectTensorFloatEqual(x->grad(), expected);
    }
  }

  // 2. Single-axis step==1 Narrow/SliceBackward along middle axis (dim=2)
  //    with both contiguous and transposed strided grad_output (Q/K/V layout).
  {
    constexpr int64_t kB = 2;
    constexpr int64_t kT = 3;
    constexpr int64_t kH = 6;
    constexpr int64_t kD = 8;
    std::vector<float> x_vals(kB * kT * kH * kD, 1.0f);
    std::vector<float> go_vals(kB * 2 * kT * kD);
    for (size_t i = 0; i < go_vals.size(); ++i) {
      go_vals[i] = static_cast<float>(static_cast<int64_t>(i % 19) - 9) * 0.5f;
    }
    // Contiguous grad for heads [2, 4).
    auto x_c = std::make_shared<Tensor>(x_vals.data(),
                                        std::vector<int64_t>{kB, kT, kH, kD},
                                        DataType::kFLOAT32, GetDevice());
    x_c->set_requires_grad(true);
    auto go_c = std::make_shared<Tensor>(go_vals.data(),
                                         std::vector<int64_t>{kB, kT, 2, kD},
                                         DataType::kFLOAT32, GetDevice());
    x_c->Narrow(2, 2, 2)->Backward(go_c);

    std::vector<float> exp_c(kB * kT * kH * kD, 0.0f);
    for (int64_t b = 0; b < kB; ++b) {
      for (int64_t t = 0; t < kT; ++t) {
        for (int64_t h = 0; h < 2; ++h) {
          for (int64_t d = 0; d < kD; ++d) {
            exp_c[(((b * kT + t) * kH + (2 + h)) * kD) + d] =
                go_vals[(((b * kT + t) * 2 + h) * kD) + d];
          }
        }
      }
    }
    test::ExpectTensorFloatEqual(x_c->grad(), exp_c);

    // Transposed strided grad [B, H=2, T, D] -> Transpose(1, 2) for heads [4,
    // 6).
    auto x_s = std::make_shared<Tensor>(x_vals.data(),
                                        std::vector<int64_t>{kB, kT, kH, kD},
                                        DataType::kFLOAT32, GetDevice());
    x_s->set_requires_grad(true);
    auto go_base = std::make_shared<Tensor>(go_vals.data(),
                                            std::vector<int64_t>{kB, 2, kT, kD},
                                            DataType::kFLOAT32, GetDevice());
    x_s->Narrow(2, 4, 2)->Backward(go_base->Transpose(1, 2));

    auto x_ref = std::make_shared<Tensor>(x_vals.data(),
                                          std::vector<int64_t>{kB, kT, kH, kD},
                                          DataType::kFLOAT32, GetDevice());
    x_ref->set_requires_grad(true);
    x_ref->Narrow(2, 4, 2)->Backward(go_base->Transpose(1, 2)->Contiguous());

    auto ref_cpu = x_ref->grad()->To(Device());
    std::vector<float> exp_s(
        static_cast<const float *>(ref_cpu.DataPtr()),
        static_cast<const float *>(ref_cpu.DataPtr()) + ref_cpu.NumElements());
    test::ExpectTensorFloatEqual(x_s->grad(), exp_s);
  }

  // 3. Mixed-precision BF16 stride==2 (both parities) 4D broadcast MulBackward.
  if (GetDevice().IsCUDA()) {
    constexpr int64_t kB = 2;
    constexpr int64_t kT = 5;
    constexpr int64_t kH = 4;
    constexpr int64_t kD = 16;
    std::vector<float> x_vals(kB * kT * kH * kD);
    std::vector<float> cis_vals(kT * (kD / 2) * 2);
    std::vector<float> g_vals(kB * kT * kH * (kD / 2));
    for (size_t i = 0; i < x_vals.size(); ++i) {
      x_vals[i] = static_cast<float>(static_cast<int64_t>(i % 15) - 7) * 0.25f;
    }
    for (size_t i = 0; i < cis_vals.size(); ++i) {
      cis_vals[i] =
          static_cast<float>(static_cast<int64_t>(i % 11) - 5) * 0.125f + 0.25f;
    }
    for (size_t i = 0; i < g_vals.size(); ++i) {
      g_vals[i] = static_cast<float>(static_cast<int64_t>(i % 13) - 6) * 0.2f;
    }

    auto x_fp32 = std::make_shared<Tensor>(x_vals.data(),
                                           std::vector<int64_t>{kB, kT, kH, kD},
                                           DataType::kFLOAT32, GetDevice());
    auto cis_base = std::make_shared<Tensor>(
        cis_vals.data(), std::vector<int64_t>{1, kT, 1, kD / 2, 2},
        DataType::kFLOAT32, GetDevice());
    auto go = std::make_shared<Tensor>(g_vals.data(),
                                       std::vector<int64_t>{kB, kT, kH, kD / 2},
                                       DataType::kFLOAT32, GetDevice());

    for (int parity : {0, 1}) {
      auto x_bf16 = std::make_shared<Tensor>(x_fp32->To(DataType::kBFLOAT16));
      auto a_mixed = x_bf16->Slice(-1, parity, kD, 2);
      auto b_mixed = cis_base->Slice(-1, parity, parity + 1, 1)->Squeeze(-1);
      auto a_ref = std::make_shared<Tensor>(a_mixed->To(DataType::kFLOAT32));
      auto b_ref = b_mixed->Contiguous();

      auto [ga_mixed, gb_mixed] =
          Dispatcher::Instance()
              .Call<
                  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
                  {GetDevice().type(), "MulBackward"}, go, a_mixed, b_mixed);
      auto [ga_ref, gb_ref] =
          Dispatcher::Instance()
              .Call<
                  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
                  {GetDevice().type(), "MulBackward"}, go, a_ref, b_ref);

      auto ga_ref_cpu = ga_ref->To(Device());
      std::vector<float> exp_ga(
          static_cast<const float *>(ga_ref_cpu.DataPtr()),
          static_cast<const float *>(ga_ref_cpu.DataPtr()) +
              ga_ref_cpu.NumElements());
      auto gb_ref_cpu = gb_ref->To(Device());
      std::vector<float> exp_gb(
          static_cast<const float *>(gb_ref_cpu.DataPtr()),
          static_cast<const float *>(gb_ref_cpu.DataPtr()) +
              gb_ref_cpu.NumElements());
      test::ExpectTensorNear(ga_mixed, exp_ga, 1e-5f);
      test::ExpectTensorNear(gb_mixed, exp_gb, 1e-4f);
    }
  }
}

TEST_P(TensorOpTest, NewGELUMatchesComposedExpression) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "Checks CUDA NewGELU fusion";
  }
  const std::vector<int64_t> shape{3, 257};
  std::vector<float> data(3 * 257);
  for (int i = 0; i < 3 * 257; ++i) {
    data[i] = static_cast<float>(i % 211 - 105) / 19.f;
  }
  const auto source = std::make_shared<Tensor>(data.data(), shape,
                                               DataType::kFLOAT32, GetDevice());
  auto compare = [](const std::shared_ptr<Tensor> &actual,
                    const std::shared_ptr<Tensor> &expected) {
    ASSERT_EQ(actual->Dtype(), expected->Dtype());
    ASSERT_EQ(actual->Dims(), expected->Dims());
    auto host = expected->To(DataType::kFLOAT32).To(Device());
    const auto *ptr = static_cast<const float *>(host.DataPtr());
    test::ExpectTensorNear(
        std::make_shared<Tensor>(actual->To(DataType::kFLOAT32)),
        std::vector<float>(ptr, ptr + host.NumElements()), 1e-6f);
  };
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    auto a = std::make_shared<Tensor>(source->To(dtype))->RequiresGrad();
    auto b = std::make_shared<Tensor>(source->To(dtype))->RequiresGrad();
    auto gelu = std::make_shared<nn::NewGELU>();
    auto xa = a->Transpose(0, 1);
    auto xb = b->Transpose(0, 1);
    std::shared_ptr<Tensor> actual, expected, upstream_a, upstream_b;
    auto hook_a = xa->grad_fn()->RegisterBackwardPreHook(
        [&](autograd::Function *, const auto &g) { upstream_a = g.at(0); });
    auto hook_b = xb->grad_fn()->RegisterBackwardPreHook(
        [&](autograd::Function *, const auto &g) { upstream_b = g.at(0); });
    {
      AutocastGuard guard(GetDevice().type(), dtype);
      actual = (*gelu)({xa})[0];
      expected = 0.5 * xb *
                 (1.0 + nn::function::Tanh(
                            std::sqrt(2.0 / M_PI) *
                            (xb + 0.044715 * nn::function::Pow(xb, 3.0))));
    }
    compare(actual, expected);
    actual->Backward(source->Transpose(0, 1));
    expected->Backward(source->Transpose(0, 1));
    ASSERT_NE(upstream_a, nullptr);
    ASSERT_NE(upstream_b, nullptr);
    EXPECT_EQ(upstream_a->Dtype(), DataType::kFLOAT32);
    compare(upstream_a, upstream_b);
    ASSERT_NE(a->grad(), nullptr);
    ASSERT_NE(b->grad(), nullptr);
    compare(a->grad(), b->grad());
  }
}

TEST_P(TensorOpTest, SplitBackwardReadsTransposedGradientAndShortTail) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "CUDA split gradient layout";
  }
  // Two blocks (equal and unequal), three blocks, and the general fallback.
  for (const int width : {4, 5, 6, 7}) {
    auto input =
        std::make_shared<Tensor>(std::vector<int64_t>{3, width, 5},
                                 DataType::kFLOAT32, GetDevice(), true);
    const int chunk = width == 5 ? 3 : 2;
    const auto parts = input->Split(chunk, 1);
    for (const size_t index : {size_t{0}, parts.size() - 1}) {
      auto leaf = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32,
                                           GetDevice(), true);
      auto selected = leaf->Split(chunk, 1)[index];
      const int64_t span = selected->Dims()[1];
      std::vector<float> values(5 * span * 3);
      std::iota(values.begin(), values.end(), 1.f);
      auto source = std::make_shared<Tensor>(values.data(),
                                             std::vector<int64_t>{5, span, 3},
                                             DataType::kFLOAT32, GetDevice());
      auto seed = source->Transpose(0, 2);
      ASSERT_FALSE(seed->IsContiguous());
      selected->Backward(seed);
      std::vector<float> expected(leaf->NumElements(), 0.f);
      for (int b = 0; b < 3; ++b) {
        for (int64_t j = 0; j < span; ++j) {
          for (int c = 0; c < 5; ++c) {
            expected[(b * width + index * chunk + j) * 5 + c] =
                values[(c * span + j) * 3 + b];
          }
        }
      }
      test::ExpectTensorNear(leaf->grad(), expected, 0.f);
    }
  }
}

TEST_P(TensorOpTest, GroupedQuerySplitZerosMissingGradients) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "Checks the CUDA split backward path";
  }
  for (const int heads : {2, 4, 8}) {
    auto input =
        std::make_shared<Tensor>(std::vector<int64_t>{2, 3, heads + 4, 3},
                                 DataType::kFLOAT32, GetDevice(), true);
    const auto parts = input->Split(heads, 2);
    const auto key = heads == 2 ? parts[1] : parts[1]->Chunk(2, 2)[0];
    ASSERT_TRUE(key->SharesStorageWith(*input));
    auto grad =
        std::make_shared<Tensor>(key->Dims(), DataType::kFLOAT32, GetDevice());
    grad->Fill(2.0f);
    key->Backward(grad);
    std::vector<float> expected(input->NumElements(), 0.0f);
    for (int row = 0; row < 6; ++row) {
      for (int i = 0; i < 6; ++i) {
        expected[(row * (heads + 4) + heads) * 3 + i] = 2.0f;
      }
    }
    test::ExpectTensorNear(input->grad(), expected, 0.0f);
  }
}

TEST_P(TensorOpTest, AutocastSkipsAccumulatedLeafGradient) {
  const auto dims = std::vector<int64_t>{3, 4};
  auto p =
      std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice(), true);
  auto g = std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice());
  p->Fill(2.0f);
  g->Fill(3.0f);
  p->set_grad(g);
  auto cast = p;
  AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
  auto ctx = GetCurrentAutocastContext();
  ctx.Autocast("Linear", cast);
  ASSERT_EQ(cast->Dtype(), DataType::kBFLOAT16);
  EXPECT_TRUE(cast->requires_grad());
  EXPECT_EQ(cast->grad(), nullptr);
  EXPECT_EQ(p->grad(), g);
  test::ExpectTensorNear(p->grad(), 3.f, 0.f);
  // An explicit public conversion still includes the gradient.
  EXPECT_NE(p->To(DataType::kBFLOAT16).grad(), nullptr);
}

TEST_P(TensorOpTest, SplitBackwardWithStridedConstantFactor) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "Mixed BF16 strided Mul requires CUDA";
  }
  const auto input = std::make_shared<Tensor>(
      std::vector<int64_t>{2, 6}, DataType::kBFLOAT16, GetDevice(), true);
  input->Fill(1.0f);
  const auto parts = input->View({2, 3, 2})->Split(1, -1);
  ASSERT_EQ(parts.size(), 2);
  auto odd = parts[1]->Squeeze(-1);
  EXPECT_TRUE(odd->SharesStorageWith(*input));
  constexpr float scales[] = {0, 2, 0, -1, 0, 3};
  const auto factor =
      std::make_shared<Tensor>(scales, std::vector<int64_t>{1, 6},
                               DataType::kFLOAT32, GetDevice())
          ->Slice(-1, 1, 6, 2);
  constexpr float seed[] = {1, 2, 3, 4, 5, 6};
  std::weak_ptr<Tensor> saved_view = odd;
  auto product = odd->Mul(factor);
  odd.reset();
  EXPECT_TRUE(saved_view.expired());
  product->Backward(std::make_shared<Tensor>(seed, product->Dims(),
                                             DataType::kFLOAT32, GetDevice()));
  EXPECT_EQ(factor->grad(), nullptr);
  ASSERT_NE(input->grad(), nullptr);
  ASSERT_EQ(input->grad()->Dtype(), DataType::kBFLOAT16);
  test::ExpectTensorFloatEqual(
      std::make_shared<Tensor>(input->grad()->To(DataType::kFLOAT32)),
      {0, 2, 0, -2, 0, 9, 0, 8, 0, -5, 0, 18});
}

TEST_P(TensorOpTest, MixedMulBackwardRestoresBF16LeafGradient) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "Mixed BF16 strided Mul is CUDA-specific";
  }
  const auto input =
      std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 4, 16},
                               DataType::kBFLOAT16, GetDevice(), true);
  input->Fill(2.0f);
  const auto scale = std::make_shared<Tensor>(
      std::vector<int64_t>{1, 3, 1, 8}, DataType::kFLOAT32, GetDevice(), true);
  scale->Fill(1.5f);
  for (int parity : {0, 1}) {
    auto result = input->Slice(-1, parity, 16, 2)->Mul(scale);
    auto seed = std::make_shared<Tensor>(result->Dims(), DataType::kFLOAT32,
                                         GetDevice());
    seed->Fill(0.5f);
    result->Backward(seed);
    ASSERT_NE(input->grad(), nullptr);
    ASSERT_EQ(input->grad()->Dtype(), DataType::kBFLOAT16);
    ASSERT_NE(scale->grad(), nullptr);
    ASSERT_EQ(scale->grad()->Dtype(), DataType::kFLOAT32);
    auto actual =
        std::make_shared<Tensor>(input->grad()->To(DataType::kFLOAT32));
    std::vector<float> expected(input->NumElements(), 0.75f);
    if (parity == 0) {
      for (size_t index = 1; index < expected.size(); index += 2) {
        expected[index] = 0.0f;
      }
    }
    test::ExpectTensorFloatEqual(actual, expected);
    test::ExpectTensorFloatEqual(
        scale->grad(),
        std::vector<float>(scale->NumElements(), 8.0f * (parity + 1)));
  }
}

INFINI_TRAIN_REGISTER_TEST(TensorOpTest);
