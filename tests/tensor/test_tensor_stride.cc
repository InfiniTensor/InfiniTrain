#include <stdint.h>

#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class TensorStrideTest : public infini_train::test::InfiniTrainTest {};

TEST_P(TensorStrideTest, RowMajorStridesForMatrix) {
  auto tensor = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                         DataType::kFLOAT32, GetDevice());
  EXPECT_EQ(tensor->Strides(), (std::vector<int64_t>{3, 1}));
}

TEST_P(TensorStrideTest, RowMajorStridesForThreeDim) {
  auto tensor = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 4},
                                         DataType::kFLOAT32, GetDevice());
  EXPECT_EQ(tensor->Strides(), (std::vector<int64_t>{12, 4, 1}));
}

TEST_P(TensorStrideTest, FreshTensorIsContiguous) {
  auto tensor = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                         DataType::kFLOAT32, GetDevice());
  EXPECT_TRUE(tensor->IsContiguous());
}

TEST_P(TensorStrideTest, SizeOneDimsDoNotAffectContiguity) {
  auto tensor = std::make_shared<Tensor>(std::vector<int64_t>{1, 3, 1},
                                         DataType::kFLOAT32, GetDevice());
  EXPECT_EQ(tensor->Strides(), (std::vector<int64_t>{3, 1, 1}));
  EXPECT_TRUE(tensor->IsContiguous());
}

TEST_P(TensorStrideTest, ViewInheritsStridesAndSharesStorage) {
  auto tensor = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                         DataType::kFLOAT32, GetDevice());
  Tensor view(*tensor, 0, tensor->Dims());
  EXPECT_EQ(view.Strides(), tensor->Strides());
  EXPECT_EQ(view.DataPtr(), tensor->DataPtr());
  EXPECT_EQ(view.NumElements(), tensor->NumElements());
  EXPECT_TRUE(view.IsContiguous());
}

TEST_P(TensorStrideTest, TransposedLayoutIsNotContiguous) {
  auto tensor = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                         DataType::kFLOAT32, GetDevice());
  // Same storage, but the layout of a (3, 2) transpose of a (2, 3) tensor.
  Tensor view(*tensor, 0, std::vector<int64_t>{3, 2},
              std::vector<int64_t>{1, 3});
  EXPECT_FALSE(view.IsContiguous());
  EXPECT_EQ(view.DataPtr(), tensor->DataPtr());
  EXPECT_EQ(view.NumElements(), 6);
}

TEST_P(TensorStrideTest, ContiguousReturnsSelfWhenAlreadyDense) {
  auto tensor = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                         DataType::kFLOAT32, GetDevice());
  EXPECT_EQ(tensor->Contiguous().get(), tensor.get());
}

TEST_P(TensorStrideTest, ContiguousMaterializesStridedView) {
  std::vector<float> values(6);
  std::iota(values.begin(), values.end(), 0.0f);
  auto base =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{2, 3},
                               DataType::kFLOAT32, GetDevice());
  // Logical (3, 2) transpose of the dense (2, 3) base.
  auto view = std::make_shared<Tensor>(*base, 0, std::vector<int64_t>{3, 2},
                                       std::vector<int64_t>{1, 3});
  ASSERT_FALSE(view->IsContiguous());

  auto dense = view->Contiguous();
  EXPECT_TRUE(dense->IsContiguous());
  EXPECT_EQ(dense->Dims(), (std::vector<int64_t>{3, 2}));
  EXPECT_NE(dense->DataPtr(), view->DataPtr());
  test::ExpectTensorFloatEqual(dense, {0.0f, 3.0f, 1.0f, 4.0f, 2.0f, 5.0f});
}

TEST_P(TensorStrideTest, TransposeForwardReturnsZeroCopyView) {
  std::vector<float> values(6);
  std::iota(values.begin(), values.end(), 0.0f);
  auto base =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{2, 3},
                               DataType::kFLOAT32, GetDevice());

  auto fn = std::make_shared<autograd::Transpose>(0, 1);
  auto out = fn->Apply({base})[0];

  EXPECT_EQ(out->Dims(), (std::vector<int64_t>{3, 2}));
  EXPECT_EQ(out->Strides(), (std::vector<int64_t>{1, 3}));
  EXPECT_FALSE(out->IsContiguous());
  EXPECT_EQ(out->DataPtr(), base->DataPtr());
  test::ExpectTensorFloatEqual(out->Contiguous(),
                               {0.0f, 3.0f, 1.0f, 4.0f, 2.0f, 5.0f});
}

TEST_P(TensorStrideTest, TransposeBackwardReturnsZeroCopyView) {
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{3, 2},
                                       DataType::kFLOAT32, GetDevice());
  grad->Fill(1.0f);

  auto fn = std::make_shared<autograd::Transpose>(0, 1);
  auto grad_input = fn->Backward({grad})[0];

  EXPECT_EQ(grad_input->Dims(), (std::vector<int64_t>{2, 3}));
  EXPECT_EQ(grad_input->Strides(), (std::vector<int64_t>{1, 2}));
  EXPECT_EQ(grad_input->DataPtr(), grad->DataPtr());
}

TEST_P(TensorStrideTest, SliceForwardReturnsZeroCopyView) {
  std::vector<float> values(16);
  std::iota(values.begin(), values.end(), 0.0f);
  auto base =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{4, 4},
                               DataType::kFLOAT32, GetDevice());

  auto fn = std::make_shared<autograd::Slice>(std::vector<int64_t>{1, 1},
                                              std::vector<int64_t>{3, 3},
                                              std::vector<int64_t>{1, 1});
  auto out = fn->Apply({base})[0];

  EXPECT_EQ(out->Dims(), (std::vector<int64_t>{2, 2}));
  EXPECT_EQ(out->Strides(), (std::vector<int64_t>{4, 1}));
  EXPECT_FALSE(out->IsContiguous());
  EXPECT_EQ(out->DataPtr(),
            static_cast<uint8_t *>(base->DataPtr()) + 5 * sizeof(float));
  test::ExpectTensorFloatEqual(out->Contiguous(), {5.0f, 6.0f, 9.0f, 10.0f});
}

TEST_P(TensorStrideTest, SliceWithStepScalesStrides) {
  std::vector<float> values(16);
  std::iota(values.begin(), values.end(), 0.0f);
  auto base =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{4, 4},
                               DataType::kFLOAT32, GetDevice());

  auto fn = std::make_shared<autograd::Slice>(std::vector<int64_t>{0, 0},
                                              std::vector<int64_t>{4, 4},
                                              std::vector<int64_t>{2, 2});
  auto out = fn->Apply({base})[0];

  EXPECT_EQ(out->Dims(), (std::vector<int64_t>{2, 2}));
  EXPECT_EQ(out->Strides(), (std::vector<int64_t>{8, 2}));
  EXPECT_EQ(out->DataPtr(), base->DataPtr());
  test::ExpectTensorFloatEqual(out->Contiguous(), {0.0f, 2.0f, 8.0f, 10.0f});
}

TEST_P(TensorStrideTest, NarrowReturnsZeroCopyView) {
  std::vector<float> values(12);
  std::iota(values.begin(), values.end(), 0.0f);
  auto base =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{3, 4},
                               DataType::kFLOAT32, GetDevice());

  auto out = base->Narrow(1, 1, 2);

  EXPECT_EQ(out->Dims(), (std::vector<int64_t>{3, 2}));
  EXPECT_EQ(out->Strides(), (std::vector<int64_t>{4, 1}));
  EXPECT_FALSE(out->IsContiguous());
  EXPECT_EQ(out->DataPtr(),
            static_cast<uint8_t *>(base->DataPtr()) + sizeof(float));
  test::ExpectTensorFloatEqual(out->Contiguous(),
                               {1.0f, 2.0f, 5.0f, 6.0f, 9.0f, 10.0f});
}

TEST_P(TensorStrideTest, PermuteReturnsZeroCopyView) {
  std::vector<float> values(6);
  std::iota(values.begin(), values.end(), 0.0f);
  auto base =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{2, 3},
                               DataType::kFLOAT32, GetDevice());

  auto out = base->Permute({1, 0});

  EXPECT_EQ(out->Dims(), (std::vector<int64_t>{3, 2}));
  EXPECT_EQ(out->Strides(), (std::vector<int64_t>{1, 3}));
  EXPECT_EQ(out->DataPtr(), base->DataPtr());
  test::ExpectTensorFloatEqual(out->Contiguous(),
                               {0.0f, 3.0f, 1.0f, 4.0f, 2.0f, 5.0f});
}

TEST_P(TensorStrideTest, PermuteBackwardUsesInversePermutation) {
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{3, 2},
                                       DataType::kFLOAT32, GetDevice());
  grad->Fill(1.0f);

  auto fn = std::make_shared<autograd::Permute>(std::vector<int64_t>{1, 0});
  auto grad_input = fn->Backward({grad})[0];

  EXPECT_EQ(grad_input->Dims(), (std::vector<int64_t>{2, 3}));
  EXPECT_EQ(grad_input->Strides(), (std::vector<int64_t>{1, 2}));
  EXPECT_EQ(grad_input->DataPtr(), grad->DataPtr());
}

TEST_P(TensorStrideTest, ExpandUsesZeroStrideForBroadcastDim) {
  std::vector<float> values(3);
  std::iota(values.begin(), values.end(), 0.0f);
  auto base =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{1, 3},
                               DataType::kFLOAT32, GetDevice());

  auto out = base->Expand({2, 3});

  EXPECT_EQ(out->Dims(), (std::vector<int64_t>{2, 3}));
  EXPECT_EQ(out->Strides(), (std::vector<int64_t>{0, 1}));
  EXPECT_EQ(out->DataPtr(), base->DataPtr());
  test::ExpectTensorFloatEqual(out->Contiguous(),
                               {0.0f, 1.0f, 2.0f, 0.0f, 1.0f, 2.0f});
}

TEST_P(TensorStrideTest, ExpandBackwardAccumulatesBroadcastGradient) {
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{1, 3},
                                       DataType::kFLOAT32, GetDevice());
  base->Fill(0.0f);

  auto fn = std::make_shared<autograd::Expand>(std::vector<int64_t>{2, 3});
  fn->Apply({base});

  std::vector<float> grad_values{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  auto grad =
      std::make_shared<Tensor>(grad_values.data(), std::vector<int64_t>{2, 3},
                               DataType::kFLOAT32, GetDevice());

  auto grad_input = fn->Backward({grad})[0];

  EXPECT_EQ(grad_input->Dims(), (std::vector<int64_t>{1, 3}));
  test::ExpectTensorFloatEqual(grad_input, {5.0f, 7.0f, 9.0f});
}

TEST_P(TensorStrideTest, ChunkReturnsZeroCopyViews) {
  std::vector<float> values(6);
  std::iota(values.begin(), values.end(), 0.0f);
  auto base = std::make_shared<Tensor>(values.data(), std::vector<int64_t>{6},
                                       DataType::kFLOAT32, GetDevice());

  auto chunks = base->Chunk(3, 0);

  ASSERT_EQ(chunks.size(), 3);
  EXPECT_EQ(chunks[0]->DataPtr(), base->DataPtr());
  test::ExpectTensorFloatEqual(chunks[0]->Contiguous(), {0.0f, 1.0f});
  test::ExpectTensorFloatEqual(chunks[1]->Contiguous(), {2.0f, 3.0f});
  test::ExpectTensorFloatEqual(chunks[2]->Contiguous(), {4.0f, 5.0f});
}

TEST_P(TensorStrideTest, SplitReturnsZeroCopyViews) {
  std::vector<float> values(6);
  std::iota(values.begin(), values.end(), 0.0f);
  auto base = std::make_shared<Tensor>(values.data(), std::vector<int64_t>{6},
                                       DataType::kFLOAT32, GetDevice());

  auto parts = base->Split(2, 0);

  ASSERT_EQ(parts.size(), 3);
  EXPECT_EQ(parts[0]->DataPtr(), base->DataPtr());
  test::ExpectTensorFloatEqual(parts[1]->Contiguous(), {2.0f, 3.0f});
  test::ExpectTensorFloatEqual(parts[2]->Contiguous(), {4.0f, 5.0f});
}

TEST_P(TensorStrideTest, ReshapeCopiesWhenStrided) {
  std::vector<float> values(6);
  std::iota(values.begin(), values.end(), 0.0f);
  auto base =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{2, 3},
                               DataType::kFLOAT32, GetDevice());

  auto view = base->Transpose(0, 1);
  ASSERT_FALSE(view->IsContiguous());
  auto reshaped = view->Reshape({6});

  EXPECT_TRUE(reshaped->IsContiguous());
  EXPECT_NE(reshaped->DataPtr(), view->DataPtr());
  test::ExpectTensorFloatEqual(reshaped, {0.0f, 3.0f, 1.0f, 4.0f, 2.0f, 5.0f});
}

TEST_P(TensorStrideTest, DetachPreservesStrides) {
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, GetDevice());
  auto view = base->Transpose(0, 1);
  ASSERT_FALSE(view->IsContiguous());

  auto detached = view->Detach();

  EXPECT_EQ(detached->Dims(), view->Dims());
  EXPECT_EQ(detached->Strides(), view->Strides());
  EXPECT_EQ(detached->DataPtr(), view->DataPtr());
  EXPECT_FALSE(detached->requires_grad());
}

INFINI_TRAIN_REGISTER_TEST(TensorStrideTest);