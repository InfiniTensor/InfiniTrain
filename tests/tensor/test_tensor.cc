#include <stdint.h>

#include <atomic>
#include <initializer_list>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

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

TEST_P(TensorOpTest, NarrowSplitsHeadsWithoutCopying) {
  const float data[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  auto base = std::make_shared<Tensor>(data, std::vector<int64_t>{1, 2, 6},
                                       DataType::kFLOAT32, GetDevice());
  auto part = base->Narrow(-1, 2, 4);
  auto heads = part->View({1, 2, 2, 2});
  EXPECT_FALSE(heads->IsContiguous());
  EXPECT_EQ(heads->Strides(), (std::vector<int64_t>{12, 6, 2, 1}));
  EXPECT_EQ(heads->StorageOffset(), 2u);
  EXPECT_EQ(heads->DataPtr(), static_cast<float *>(base->DataPtr()) + 2);
  EXPECT_EQ(heads->Detach()->Strides(), heads->Strides());
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(heads->View({4, 2}), "stride gap");
  auto packed = heads->Contiguous();
  EXPECT_TRUE(packed->IsContiguous());
  EXPECT_NE(packed->DataPtr(), heads->DataPtr());
  test::ExpectTensorFloatEqual(packed, {2, 3, 4, 5, 8, 9, 10, 11});
  heads->Fill(17.0f);
  test::ExpectTensorFloatEqual(base,
                               {0, 1, 17, 17, 17, 17, 6, 7, 17, 17, 17, 17});
  base.reset();
  part.reset();
  test::ExpectTensorFloatEqual(heads->Contiguous(), 17.0f);
}

TEST_P(TensorOpTest, NarrowBackwardReachesPackedInput) {
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{2, 6},
                                       DataType::kFLOAT32, GetDevice(), true);
  auto part = base->Narrow(1, 1, 4)->View({2, 2, 2});
  const float weights[] = {1, 2, 3, 4, 5, 6, 7, 8};
  auto grad = std::make_shared<Tensor>(weights, part->Dims(),
                                       DataType::kFLOAT32, GetDevice());
  part->Backward(grad);
  ASSERT_NE(base->grad(), nullptr);
  test::ExpectTensorFloatEqual(base->grad(),
                               {0, 1, 2, 3, 4, 0, 0, 5, 6, 7, 8, 0});
}

TEST_P(TensorOpTest, PermuteAndStepSliceKeepStorageAndGradients) {
  const float data[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  auto input = std::make_shared<Tensor>(data, std::vector<int64_t>{3, 4},
                                        DataType::kFLOAT32, GetDevice());
  input->set_requires_grad(true);
  auto view = input->Permute({1, 0})->SliceView(0, 1, 4, 2);
  EXPECT_EQ(view->StorageOffset(), 1u);
  EXPECT_EQ(view->Strides(), (std::vector<int64_t>{2, 4}));
  EXPECT_EQ(view->DataPtr(), static_cast<float *>(input->DataPtr()) + 1);
  test::ExpectTensorFloatEqual(view->Detach()->Contiguous(),
                               {1, 5, 9, 3, 7, 11});
  auto cast = std::make_shared<Tensor>(view->To(DataType::kBFLOAT16));
  test::ExpectTensorFloatEqual(
      std::make_shared<Tensor>(cast->To(DataType::kFLOAT32)),
      {1, 5, 9, 3, 7, 11});
  auto grad =
      std::make_shared<Tensor>(view->Dims(), view->Dtype(), GetDevice());
  grad->Fill(1.0f);
  view->Backward(grad);
  ASSERT_NE(input->grad(), nullptr);
  test::ExpectTensorFloatEqual(input->grad(),
                               {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1});
  view->Fill(19.0f);
  test::ExpectTensorFloatEqual(input,
                               {0, 19, 2, 19, 4, 19, 6, 19, 8, 19, 10, 19});
}

TEST_P(TensorOpTest, PackedQKVAccumulatesSharedBranches) {
  auto make_packed = [&] {
    auto packed = std::make_shared<Tensor>(
        std::vector<int64_t>{2, 6}, DataType::kFLOAT32, GetDevice(), true);
    packed->Fill(0.0f);
    return packed;
  };
  auto packed = make_packed();
  auto parts = packed->SplitPackedQKV({3, 2, 1});
  EXPECT_EQ(parts[2]->StorageOffset(), 5u);
  EXPECT_EQ(parts[2]->DataPtr(), static_cast<float *>(packed->DataPtr()) + 5);
  auto q = parts[0]->Sum(1)->Sum(0);
  auto k = parts[1]->Sum(1)->Sum(0);
  auto v = parts[2]->Sum(1)->Sum(0);
  (q + k + k * 2.0f + v)->Backward();
  ASSERT_NE(packed->grad(), nullptr);
  test::ExpectTensorFloatEqual(packed->grad(),
                               {1, 1, 1, 3, 3, 1, 1, 1, 1, 3, 3, 1});

  auto single = make_packed();
  auto unused = single->SplitPackedQKV({3, 2, 1});
  auto discarded = unused[1]->Mul(4.0f);
  unused[2]->Sum(1)->Sum(0)->Backward();
  ASSERT_NE(single->grad(), nullptr);
  test::ExpectTensorFloatEqual(single->grad(),
                               {0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1});
}

TEST_P(TensorOpTest, StridedElementwiseBroadcastGradient) {
  const float values[]{-1, 2, -3, 4, -5, 6, -7, 8};
  auto src = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 4},
                                      DataType::kFLOAT32, GetDevice());
  src->set_requires_grad(true);
  const float scales[]{2, 3};
  auto scale = std::make_shared<Tensor>(scales, std::vector<int64_t>{1, 2},
                                        DataType::kFLOAT32, GetDevice());
  scale->set_requires_grad(true);
  auto result = src->SliceView(-1, 1, 4, 2)->Mul(scale)->Neg();
  test::ExpectTensorFloatEqual(result->Detach(), {-4, -12, -12, -24});
  result->Sum(1)->Sum(0)->Backward();
  ASSERT_NE(src->grad(), nullptr);
  ASSERT_NE(scale->grad(), nullptr);
  test::ExpectTensorFloatEqual(src->grad(), {0, -2, 0, -3, 0, -2, 0, -3});
  test::ExpectTensorFloatEqual(scale->grad(), {-8, -12});
}

TEST_P(TensorOpTest, ExpandUsesZeroStrideAndReducesBroadcastGradient) {
  const float data[]{1, 2};
  auto base = std::make_shared<Tensor>(data, std::vector<int64_t>{1, 2},
                                       DataType::kFLOAT32, GetDevice());
  base->set_requires_grad(true);
  auto expanded = base->Expand({3, -1});
  EXPECT_EQ(expanded->DataPtr(), base->DataPtr());
  EXPECT_EQ(expanded->Strides(), (std::vector<int64_t>{0, 1}));
  test::ExpectTensorFloatEqual(expanded->Detach()->Contiguous(),
                               {1, 2, 1, 2, 1, 2});
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  expanded->Fill(3.f);
  test::ExpectTensorFloatEqual(base, {3, 3});
  auto src = std::make_shared<Tensor>(expanded->Dims(), expanded->Dtype(),
                                      GetDevice());
  EXPECT_DEATH(expanded->CopyFrom(src), "Cannot write");
  expanded->Sum(1)->Sum(0)->Backward();
  ASSERT_NE(base->grad(), nullptr);
  test::ExpectTensorFloatEqual(base->grad(), {3, 3});
}

TEST_P(TensorOpTest, StridedViewChainPreservesStorageAndGradientOrder) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 6},
                                    DataType::kFLOAT32, GetDevice(), true);
  x->Fill(0.f);
  auto odds = x->Slice(1, 1, 6, 2);
  auto flat = odds->Reshape({-1});
  auto expanded = flat->Unsqueeze(-2);
  auto squeezed = expanded->Squeeze(0);
  auto view = squeezed->View({3, -1});

  ASSERT_NE(flat->grad_fn(), nullptr);
  EXPECT_EQ(flat->grad_fn()->type(), "ReshapeFunction");
  EXPECT_EQ(expanded->Strides(), (std::vector<int64_t>{12, 2}));
  EXPECT_EQ(squeezed->Strides(), (std::vector<int64_t>{2}));
  EXPECT_EQ(view->Strides(), (std::vector<int64_t>{4, 2}));
  for (const auto &alias : {expanded, squeezed, view}) {
    ASSERT_NE(alias->grad_fn(), nullptr);
    EXPECT_EQ(alias->grad_fn()->type(), "ViewFunction");
    EXPECT_TRUE(alias->SharesStorageWith(*x));
    EXPECT_EQ(alias->StorageOffset(), 1u);
    EXPECT_EQ(alias->MutationCounter(), x->MutationCounter());
  }
  const auto version = x->MutationCounter()->load();
  view->Fill(7.f);
  EXPECT_GT(x->MutationCounter()->load(), version);
  test::ExpectTensorFloatEqual(x, {0, 7, 0, 7, 0, 7, 0, 7, 0, 7, 0, 7});

  // Restoring a flat gradient requires reading the transpose in logical order.
  const float data[]{1, 2, 3, 4, 5, 6};
  auto grad = std::make_shared<Tensor>(data, std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, GetDevice());
  view->Backward(grad->Transpose(0, 1));
  test::ExpectTensorFloatEqual(x->grad(), {0, 1, 0, 4, 0, 2, 0, 5, 0, 3, 0, 6});
}

TEST_P(TensorOpTest, TransposedReshapeCopiesOnlyAcrossStrideGaps) {
  const float data[]{1, 2, 3, 4, 5, 6};
  auto x = std::make_shared<Tensor>(data, std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice());
  x->set_requires_grad(true);
  auto t = x->Transpose(0, 1);
  auto alias = t->Reshape({3, 1, -1});
  EXPECT_TRUE(alias->SharesStorageWith(*x));
  auto view = t->View({3, 1, 2});
  EXPECT_TRUE(view->SharesStorageWith(*x));
  EXPECT_EQ(alias->Strides(), view->Strides());
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(t->View({2, -1}), "stride gap");

  auto packed = t->Reshape({2, -1});
  ASSERT_NE(packed->grad_fn(), nullptr);
  EXPECT_EQ(packed->grad_fn()->type(), "ReshapeFunction");
  EXPECT_EQ(packed->Dims(), x->Dims());
  EXPECT_TRUE(packed->IsContiguous());
  EXPECT_FALSE(packed->SharesStorageWith(*x));
  EXPECT_NE(packed->MutationCounter(), x->MutationCounter());
  test::ExpectTensorFloatEqual(packed, {1, 4, 2, 5, 3, 6});

  auto grad = std::make_shared<Tensor>(data, std::vector<int64_t>{3, 2},
                                       DataType::kFLOAT32, GetDevice());
  packed->Backward(grad->Transpose(0, 1));
  test::ExpectTensorFloatEqual(x->grad(), {1, 5, 4, 3, 2, 6});
}

TEST_P(TensorOpTest, ContiguousPreservesIdentityOrCopiesLogicalRows) {
  const float data[]{0, 1, 2, 3, 4, 5, 6, 7};
  auto x = std::make_shared<Tensor>(data, std::vector<int64_t>{2, 4},
                                    DataType::kFLOAT32, GetDevice());
  x->set_requires_grad(true);
  EXPECT_EQ(x->Contiguous().get(), x.get());
  EXPECT_EQ(x->grad_fn(), nullptr);
  auto rows = x->Narrow(1, 1, 2);
  auto flat = rows->Reshape({-1});
  EXPECT_FALSE(flat->SharesStorageWith(*x));
  test::ExpectTensorFloatEqual(flat, {1, 2, 5, 6});
  auto dense = rows->Contiguous();
  ASSERT_NE(dense->grad_fn(), nullptr);
  EXPECT_EQ(dense->grad_fn()->type(), "ContiguousFunction");
  const auto node = dense->grad_fn();
  EXPECT_EQ(dense->Contiguous().get(), dense.get());
  EXPECT_EQ(dense->grad_fn(), node);
  EXPECT_EQ(dense->Dims(), rows->Dims());
  EXPECT_EQ(dense->StorageOffset(), 0u);
  EXPECT_TRUE(dense->IsContiguous());
  EXPECT_FALSE(dense->SharesStorageWith(*x));
  EXPECT_NE(dense->MutationCounter(), x->MutationCounter());
  test::ExpectTensorFloatEqual(dense, {1, 2, 5, 6});

  auto grad = x->Detach()->Narrow(1, 2, 2)->Transpose(0, 1);
  ASSERT_FALSE(grad->IsContiguous());
  EXPECT_EQ(dense->grad_fn()->Backward({grad}).at(0).get(), grad.get());
  dense->Backward(grad);
  test::ExpectTensorFloatEqual(x->grad(), {0, 2, 6, 0, 0, 3, 7, 0});
}

TEST_P(TensorOpTest, CudaGatherCollapsesStackedViews) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) GTEST_SKIP() << "CUDA communication kernel";
  const float data[]{1, 2, 3, 4, 5, 6};
  auto x = std::make_shared<Tensor>(data, std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, device);
  const std::vector<std::shared_ptr<Tensor>> parts{x->Narrow(1, 0, 2),
                                                   x->Narrow(1, 1, 2)};
  const auto &kernel =
      Dispatcher::Instance().GetKernel({device.type(), "Gather"});
  auto gather = [&](int64_t dim) {
    return kernel
        .Call<std::shared_ptr<Tensor>,
              const std::vector<std::shared_ptr<Tensor>> &, Device, int64_t>(
            parts, device, dim);
  };
  auto gathered = gather(0);
  EXPECT_EQ(gathered->Dims(), (std::vector<int64_t>{4, 2}));
  EXPECT_TRUE(gathered->IsContiguous());
  EXPECT_EQ(gathered->grad_fn(), nullptr);
  test::ExpectTensorFloatEqual(gathered, {1, 2, 4, 5, 2, 3, 5, 6});
  test::ExpectTensorFloatEqual(gather(1), {1, 2, 2, 3, 4, 5, 5, 6});
}

TEST_P(TensorOpTest, ReshapeScalarAndEmptyInference) {
  auto scalar = std::make_shared<Tensor>(std::vector<int64_t>{},
                                         DataType::kFLOAT32, GetDevice(), true);
  auto result = scalar->View({1, -1})->Reshape({});
  EXPECT_TRUE(result->SharesStorageWith(*scalar));
  result->Backward();
  test::ExpectTensorFloatEqual(scalar->grad(), 1.f);

  auto empty = std::make_shared<Tensor>(std::vector<int64_t>{2, 0, 3},
                                        DataType::kFLOAT32, GetDevice());
  auto view = empty->View({-1, 6});
  EXPECT_EQ(view->Dims(), (std::vector<int64_t>{0, 6}));
  EXPECT_TRUE(view->SharesStorageWith(*empty));
  EXPECT_EQ(view->Contiguous().get(), view.get());
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(empty->Reshape({0, -1}), "Ambiguous");
  EXPECT_DEATH(scalar->View({-1, -1}), "Multiple inferred");
}

TEST_P(TensorOpTest, ReshapePacksWhenDimensionsCrossStrideGaps) {
  const float data[]{1, 2, 3, 4, 5, 6};
  auto base = std::make_shared<Tensor>(data, std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, GetDevice());
  auto flat = base->Permute({1, 0})->Reshape({6});
  EXPECT_NE(flat->DataPtr(), base->DataPtr());
  test::ExpectTensorFloatEqual(flat, {1, 4, 2, 5, 3, 6});
}

TEST_P(TensorOpTest, PublicViewsKeepOffsetsAndWriteThrough) {
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 4},
                                       DataType::kFLOAT32, GetDevice());
  base->Fill(1.f);
  auto odd = base->Slice(-1, 1, 4, 2);
  auto flat = odd->Flatten(1);
  EXPECT_EQ(flat->DataPtr(), static_cast<float *>(base->DataPtr()) + 1);
  EXPECT_EQ(flat->Strides(), (std::vector<int64_t>{12, 2}));
  EXPECT_EQ(flat->View({-1})->Strides(), (std::vector<int64_t>{2}));
  auto transposed = flat->Unsqueeze(0)->Squeeze(0)->Transpose(0, 1);
  auto chunks = transposed->Chunk(4);
  ASSERT_EQ(chunks.size(), 3u);
  EXPECT_EQ(chunks[2]->StorageOffset(), 9u);
  chunks[2]->Fill(7.f);
  test::ExpectTensorFloatEqual(base, {1, 1, 1, 1, 1, 1, 1, 1, 1, 7, 1, 7,
                                      1, 1, 1, 1, 1, 1, 1, 1, 1, 7, 1, 7});
  auto empty = base->Slice(0, 2, 2);
  EXPECT_EQ(empty->Chunk(3).size(), 3u);
  EXPECT_EQ(empty->Reshape({0, 24})->NumElements(), 0u);
}

TEST_P(TensorOpTest, SavedAliasDetectsMutation) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{1}, DataType::kFLOAT32,
                                    GetDevice(), true);
  x->Fill(2.f);
  auto squared = x->Pow(2.f)->Sum(0);
  x->Detach()->Fill(3.f);
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(squared->Backward(), "modified in place");
}

TEST_P(TensorOpTest, StridedReductionReadsLogicalRowsAndGradients) {
  const float a[]{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  auto x = std::make_shared<Tensor>(a, std::vector<int64_t>{2, 2, 3},
                                    DataType::kFLOAT32, GetDevice())
               ->RequiresGrad();
  const float g[]{1, 2, 3, 4};
  auto dy = std::make_shared<Tensor>(g, std::vector<int64_t>{2, 2}, x->Dtype(),
                                     GetDevice())
                ->Transpose(0, 1);
  auto y = x->Transpose(1, 2);
  test::ExpectTensorFloatEqual(y->Sum(1, true), {3, 12, 21, 30});
  test::ExpectTensorFloatEqual(y->Mean(1), {1, 4, 7, 10});
  test::ExpectTensorFloatEqual(y->Min(1), {0, 3, 6, 9});
  auto mx = y->Max(1);
  test::ExpectTensorFloatEqual(mx, {2, 5, 8, 11});
  mx->Backward(dy);
  test::ExpectTensorFloatEqual(x->grad(), {0, 0, 1, 0, 0, 3, 0, 0, 2, 0, 0, 4});
  auto singleton = std::make_shared<Tensor>(std::vector<int64_t>{1, 4},
                                            x->Dtype(), GetDevice());
  singleton->Fill(2.f);
  test::ExpectTensorFloatEqual(singleton->Expand({3, 4})->Sum(0), 6.f);
}

TEST_P(TensorOpTest, PublicViewsBackwardAndAdam) {
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                       DataType::kFLOAT32, GetDevice(), true);
  base->Fill(2.f);
  auto transposed = base->Slice(1, 1, 4, 2)->Transpose(0, 1);
  const float coeff[]{1, -2, 3, -4};
  auto weights = std::make_shared<Tensor>(coeff, transposed->Dims(),
                                          DataType::kFLOAT32, GetDevice());
  transposed->Mul(weights)->Sum(1)->Sum(0)->Backward();
  ASSERT_NE(base->grad(), nullptr);
  test::ExpectTensorFloatEqual(base->grad(), {0, 1, 0, 3, 0, -2, 0, -4});
  optimizers::Adam adam(std::vector<std::shared_ptr<Tensor>>{base}, 0.01f);
  adam.Step();
  test::ExpectTensorNear(base, {2, 1.99f, 2, 1.99f, 2, 2.01f, 2, 2.01f}, 2e-6f);
}

TEST_P(TensorOpTest, SplitAcceptsUnusedOutputsAndStridedGradients) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                    DataType::kFLOAT32, GetDevice(), true);
  auto parts = x->Split({1, 2, 1}, 1);
  const float data[]{1, 2, 3, 4};
  auto incoming = std::make_shared<Tensor>(data, std::vector<int64_t>{2, 2},
                                           DataType::kFLOAT32, GetDevice())
                      ->Transpose(0, 1);
  parts[1]->Backward(incoming);
  ASSERT_NE(x->grad(), nullptr);
  test::ExpectTensorFloatEqual(x->grad(), {0, 1, 3, 0, 0, 2, 4, 0});
}

TEST_P(TensorOpTest, BothOperandsBroadcastAcrossStridedAxes) {
  const float x[]{-9, 2, -9, 3};
  const float y[]{4, 5, 6};
  auto left = std::make_shared<Tensor>(x, std::vector<int64_t>{2, 2},
                                       DataType::kFLOAT32, GetDevice())
                  ->RequiresGrad();
  auto right = std::make_shared<Tensor>(y, std::vector<int64_t>{1, 3},
                                        DataType::kFLOAT32, GetDevice())
                   ->RequiresGrad();
  auto product = left->Narrow(1, 1, 1)->Mul(right);
  test::ExpectTensorFloatEqual(product, {8, 10, 12, 12, 15, 18});
  product->Sum(1)->Sum(0)->Backward();
  test::ExpectTensorFloatEqual(left->grad(), {0, 15, 0, 15});
  test::ExpectTensorFloatEqual(right->grad(), {5, 5, 5});
}

TEST_P(TensorOpTest, EmptyViewsRetainLogicalOffset) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{3, 4},
                                    DataType::kFLOAT32, GetDevice());
  auto empty = x->Slice({3, 4}, {3, 4}, {1, 1});
  EXPECT_EQ(empty->StorageOffset(), 16u);
  EXPECT_EQ(empty->DataPtr(), nullptr);
  EXPECT_EQ(empty->Reshape({0})->StorageOffset(), 16u);
  EXPECT_EQ(x->Split({4, 0}, 1)[1]->StorageOffset(), 4u);
  auto scalar = std::make_shared<Tensor>(std::vector<int64_t>{},
                                         DataType::kFLOAT32, GetDevice());
  EXPECT_EQ(scalar->Squeeze(-1)->DataPtr(), scalar->DataPtr());
}

TEST_P(TensorOpTest, ExplicitFloatingCastBackpropagatesToSource) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2}, DataType::kFLOAT32,
                                    GetDevice(), true);
  x->Fill(3.f);
  auto z = std::make_shared<Tensor>(x->Mul(2.f)->To(DataType::kBFLOAT16));
  ASSERT_NE(z->grad_fn(), nullptr);
  EXPECT_FALSE(z->is_leaf());
  auto one = std::make_shared<Tensor>(z->Dims(), z->Dtype(), GetDevice());
  one->Fill(1.f);
  z->Backward(one);
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_EQ(x->grad()->Dtype(), DataType::kFLOAT32);
  test::ExpectTensorFloatEqual(x->grad(), 2.f);
  optimizers::Adam adam(std::vector<std::shared_ptr<Tensor>>{x}, 0.01f);
  adam.Step();
  test::ExpectTensorNear(x, 2.99f, 2e-6f);
}

TEST_P(TensorOpTest, ExpandAccumulatesLowPrecisionInFloat) {
  for (int64_t n : {1, 4, 256, 512, 1024}) {
    auto x = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                      DataType::kBFLOAT16, GetDevice(), true);
    auto dy = std::make_shared<Tensor>(std::vector<int64_t>{n}, x->Dtype(),
                                       GetDevice());
    dy->Fill(1.f);
    x->Expand({n})->Backward(dy);
    ASSERT_NE(x->grad(), nullptr);
    EXPECT_EQ(x->grad()->Dtype(), x->Dtype());
    test::ExpectTensorFloatEqual(
        std::make_shared<Tensor>(x->grad()->To(DataType::kFLOAT32)),
        static_cast<float>(n));
  }
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{1, 2, 1},
                                    DataType::kBFLOAT16, GetDevice(), true);
  auto dy = std::make_shared<Tensor>(std::vector<int64_t>{513, 2, 3},
                                     x->Dtype(), GetDevice());
  dy->Fill(1.f);
  x->Expand({3, 2, 513})->Backward(dy->Transpose(0, 2));
  test::ExpectTensorFloatEqual(
      std::make_shared<Tensor>(x->grad()->To(DataType::kFLOAT32)), 1536.f);
}

TEST_P(TensorOpTest, CastBranchesPreserveViewsAndDetachIntegers) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{3, 4},
                                    DataType::kFLOAT32, GetDevice(), true);
  x->Fill(2.f);
  auto part = x->Slice(1, 1, 4, 2);
  auto low = std::make_shared<Tensor>(part->To(DataType::kBFLOAT16));
  auto a = std::make_shared<Tensor>(low->To(DataType::kFLOAT32));
  auto b = std::make_shared<Tensor>(low->To(DataType::kFLOAT32));
  (a + b)->Sum(1)->Sum(0)->Backward();
  test::ExpectTensorFloatEqual(x->grad(), {0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2});
  auto integer = part->To(DataType::kINT64);
  EXPECT_FALSE(integer.requires_grad());
  EXPECT_EQ(integer.grad_fn(), nullptr);
  autograd::NoGradGuard no_grad;
  auto detached = part->To(DataType::kBFLOAT16);
  EXPECT_FALSE(detached.requires_grad());
  EXPECT_EQ(detached.grad_fn(), nullptr);
}

TEST_P(TensorOpTest, CoalescedAndIrregularHighRanks) {
  const float data[]{1, 2, 3, 4, 5, 6, 7, 8};
  const std::vector<int64_t> shape{1, 1, 1, 1, 2, 1, 2, 1, 1, 2};
  auto x =
      std::make_shared<Tensor>(data, shape, DataType::kFLOAT32, GetDevice());
  auto v = x->Transpose(4, 9);
  const std::vector<float> want{1, 5, 3, 7, 2, 6, 4, 8};
  test::ExpectTensorFloatEqual(v->Contiguous(), want);
  auto low = v->ToData(DataType::kBFLOAT16);
  test::ExpectTensorFloatEqual(
      std::make_shared<Tensor>(low.ToData(DataType::kFLOAT32)), want);
  v->Fill(4.f);
  test::ExpectTensorFloatEqual(x, 4.f);

  std::vector<int64_t> dims(9, 2);
  std::vector<float> values(512), expected(512);
  for (int i = 0; i < 512; ++i) {
    values[i] = static_cast<float>(i);
    int offset = 0;
    for (int j = 0; j < 9; ++j) offset = offset * 2 + ((i >> j) & 1);
    expected[i] = static_cast<float>(offset);
  }
  auto y = std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  test::ExpectTensorFloatEqual(
      y->Permute({8, 7, 6, 5, 4, 3, 2, 1, 0})->Contiguous(), expected);
}

TEST_P(TensorOpTest, BroadcastReductionAcrossThreeNonAdjacentAxes) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{1, 2, 1, 3, 1},
                                    DataType::kFLOAT32, GetDevice(), true);
  auto y = std::make_shared<Tensor>(std::vector<int64_t>{2, 1, 4, 1, 5},
                                    DataType::kFLOAT32, GetDevice(), true);
  x->Fill(2.f);
  y->Fill(3.f);
  auto z = x->Mul(y);
  test::ExpectTensorFloatEqual(z, 6.f);
  auto dy = std::make_shared<Tensor>(std::vector<int64_t>{5, 2, 4, 3, 2},
                                     DataType::kFLOAT32, GetDevice());
  dy->Fill(1.f);
  z->Backward(dy->Transpose(0, 4));
  test::ExpectTensorFloatEqual(x->grad(), 120.f);
  test::ExpectTensorFloatEqual(y->grad(), 12.f);
}

TEST_P(TensorOpTest, LayoutQueriesAndSingletonStrides) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{3, 4},
                                    DataType::kFLOAT32, GetDevice());
  auto tr = x->Transpose(0, 1);
  auto gap = x->Narrow(1, 0, 2);
  EXPECT_TRUE(tr->IsNonOverlappingAndDense());
  EXPECT_TRUE(gap->IsNonOverlapping());
  EXPECT_FALSE(gap->IsNonOverlappingAndDense());
  auto singleton = tr->Unsqueeze(0);
  EXPECT_EQ(singleton->Strides(), (std::vector<int64_t>{4, 1, 4}));
  EXPECT_TRUE(singleton->SharesStorageWith(*x));
  EXPECT_EQ(x->Expand({1, 3, 4})->Strides(), (std::vector<int64_t>{12, 4, 1}));
}

TEST_P(TensorOpTest, BatchedMatrixVectorAccumulatesBroadcastGradient) {
  const float values[]{1, 2, 3, 4, 5, 6, 7, 8};
  auto x = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 2, 2},
                                    DataType::kFLOAT32, GetDevice())
               ->RequiresGrad();
  const float vector[]{2, 3};
  auto v = std::make_shared<Tensor>(vector, std::vector<int64_t>{2},
                                    DataType::kFLOAT32, GetDevice())
               ->RequiresGrad();
  auto y = x->Matmul(v);
  test::ExpectTensorFloatEqual(y, {8, 18, 28, 38});
  y->Sum(1)->Sum(0)->Backward();
  test::ExpectTensorFloatEqual(v->grad(), {16, 20});
}

TEST_P(TensorOpTest, RebindingAndOverlappingCopiesShareWriteVersion) {
  const float values[]{0, 1, 2, 3, 4, 5};
  auto x = std::make_shared<Tensor>(values, std::vector<int64_t>{6},
                                    DataType::kFLOAT32, GetDevice());
  x->Narrow(0, 1, 4)->CopyFrom(x->Narrow(0, 0, 4));
  test::ExpectTensorFloatEqual(x, {0, 0, 1, 2, 3, 5});
  x->Narrow(0, 4, 2)->CopyFrom(x->Narrow(0, 1, 2));
  test::ExpectTensorFloatEqual(x, {0, 0, 1, 2, 0, 1});
  auto bound = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                        DataType::kFLOAT32, GetDevice(), true);
  bound->SetData(*x, sizeof(float));
  auto loss = bound->Pow(2.f)->Sum(0);
  {
    autograd::NoGradGuard no_grad;
    x->Fill(2.f);
  }
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(loss->Backward(), "modified in place");
}

TEST_P(TensorOpTest, InterleavedCopiesPreserveOrderAndVersion) {
  const float values[]{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 6},
                                       DataType::kFLOAT32, GetDevice());
  auto version = base->MutationCounter();
  auto before = version->load();
  base->Slice(1, 1, 6, 2)->CopyFrom(base->Slice(1, 0, 6, 2));
  test::ExpectTensorFloatEqual(base, {0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10});
  EXPECT_EQ(version->load(), before + 1);
  base->Narrow(1, 0, 2)->CopyFrom(base->Narrow(1, 4, 2));
  test::ExpectTensorFloatEqual(base, {4, 4, 2, 2, 4, 4, 10, 10, 8, 8, 10, 10});
  base->Narrow(1, 1, 4)->CopyFrom(base->Narrow(1, 0, 4));
  test::ExpectTensorFloatEqual(base, {4, 4, 4, 2, 2, 4, 10, 10, 10, 8, 8, 10});
  EXPECT_EQ(version->load(), before + 3);
  base->CopyFrom(*base);
  EXPECT_EQ(version->load(), before + 3);
}

TEST_P(TensorOpTest, StridedTransfersKeepPaddingAndOffsets) {
  const float values[]{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  auto h = std::make_shared<Tensor>(values, std::vector<int64_t>{3, 4},
                                    DataType::kFLOAT32, Device());
  auto d = std::make_shared<Tensor>(h->Dims(), h->Dtype(), GetDevice());
  d->Fill(-1.f);
  d->Narrow(1, 2, 2)->CopyFrom(h->Narrow(1, 1, 2));
  test::ExpectTensorFloatEqual(d, {-1, -1, 1, 2, -1, -1, 5, 6, -1, -1, 9, 10});
  h->Narrow(1, 0, 2)->CopyFrom(d->Narrow(1, 2, 2));
  test::ExpectTensorFloatEqual(h, {1, 2, 2, 3, 5, 6, 6, 7, 9, 10, 10, 11});
  d->Slice(1, 1, 4, 2)
      ->Transpose(0, 1)
      ->CopyFrom(h->Slice(1, 0, 4, 2)->Transpose(0, 1));
  test::ExpectTensorFloatEqual(d, {-1, 1, 1, 2, -1, 5, 5, 6, -1, 9, 9, 10});
  h->Fill(0.f);
  h->Slice(1, 0, 4, 2)->CopyFrom(d->Slice(1, 1, 4, 2));
  test::ExpectTensorFloatEqual(h, {1, 0, 2, 0, 5, 0, 6, 0, 9, 0, 10, 0});
  auto packed = d->Transpose(0, 1)->ToData(Device());
  test::ExpectTensorFloatEqual(std::make_shared<Tensor>(packed),
                               {-1, -1, -1, 1, 5, 9, 1, 5, 9, 2, 6, 10});
}

TEST_P(TensorOpTest, ExtremaPreserveSavedDtypeWithMixedGradients) {
  if (!GetDevice().IsCUDA()) GTEST_SKIP();
  const float data[]{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  const float grad[]{1, 2, 3, 4};
  auto fp = std::make_shared<Tensor>(data, std::vector<int64_t>{2, 2, 3},
                                     DataType::kFLOAT32, GetDevice());
  auto dy = std::make_shared<Tensor>(grad, std::vector<int64_t>{2, 2},
                                     DataType::kFLOAT32, GetDevice())
                ->Transpose(0, 1);
  auto residual =
      std::make_shared<Tensor>(dy->Dims(), dy->Dtype(), GetDevice());
  residual->Fill(1.f);
  for (bool maximum : {false, true}) {
    auto x = std::make_shared<Tensor>(fp->ToData(DataType::kBFLOAT16))
                 ->RequiresGrad();
    auto y = x->Transpose(1, 2);
    auto z = maximum ? y->Max(1) : y->Min(1);
    z->Add(residual)->Backward(dy);
    ASSERT_NE(x->grad(), nullptr);
    test::ExpectTensorFloatEqual(
        std::make_shared<Tensor>(x->grad()->ToData(DataType::kFLOAT32)),
        maximum ? std::vector<float>{0, 0, 1, 0, 0, 3, 0, 0, 2, 0, 0, 4}
                : std::vector<float>{1, 0, 0, 3, 0, 0, 2, 0, 0, 4, 0, 0});
  }
}

TEST_P(TensorOpTest, LeafStateCopyKeepsIndependentSlots) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{4}, DataType::kFLOAT32,
                                    GetDevice());
  x->set_requires_grad(true);
  auto first = x->grad_accumulator();
  auto y = std::make_shared<Tensor>(*x);
  EXPECT_EQ(y->grad_accumulator(), first);
  y->ResetAccumulator();
  EXPECT_NE(y->grad_accumulator(), first);
  EXPECT_EQ(x->grad_accumulator(), first);
  x->ResetAccumulator();
  y->ResetAccumulator();
}

TEST_P(TensorOpTest, ScratchOutlivesGuardAndChecksViewLifetime) {
  if (!GetDevice().IsCUDA()) GTEST_SKIP();
  auto make = [&](int n) {
    return std::make_shared<Tensor>(std::vector<int64_t>{n}, DataType::kFLOAT32,
                                    GetDevice());
  };
  std::shared_ptr<Tensor> keep;
  {
    BufferReuseGuard guard(true, GetDevice(), 4096, 2048);
    auto a = make(1024), b = make(512);
    auto view = a->Detach();
    auto old = view->DataPtr();
    a.reset();
    auto c = make(512);
    EXPECT_NE(c->DataPtr(), old);
    view.reset();
    keep = make(512);
    EXPECT_EQ(keep->DataPtr(), old);
    EXPECT_EQ(keep->SizeInBytes(), 2048);
    EXPECT_EQ(keep->MutationCounter()->load(), 0);
  }
  keep->Fill(3.f);
  auto dst = keep->To(Device());
  EXPECT_EQ(*static_cast<const float *>(dst.DataPtr()), 3.f);
}

INFINI_TRAIN_REGISTER_TEST(TensorOpTest);
