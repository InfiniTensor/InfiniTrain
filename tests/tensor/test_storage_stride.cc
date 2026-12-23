#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class TensorStorageStrideTest : public infini_train::test::InfiniTrainTest {};

TEST_P(TensorStorageStrideTest, DefaultContiguousStridesAndOffsets) {
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    auto t = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 4}, dtype,
                                      GetDevice());
    EXPECT_EQ(t->Dims(), (std::vector<int64_t>{2, 3, 4}));
    EXPECT_EQ(t->Strides(), (std::vector<int64_t>{12, 4, 1}));
    EXPECT_EQ(t->Stride(0), 12);
    EXPECT_EQ(t->Stride(1), 4);
    EXPECT_EQ(t->Stride(-1), 1);
    EXPECT_EQ(t->StorageOffset(), 0);
    EXPECT_EQ(t->ByteOffset(), 0U);
    EXPECT_TRUE(t->IsContiguous());
    EXPECT_FALSE(t->HasInternalOverlap());
    ASSERT_NE(t->storage(), nullptr);
    EXPECT_EQ(t->storage()->Size(), t->SizeInBytes());
    EXPECT_EQ(t->storage()->nbytes(), t->SizeInBytes());
  }
}

TEST_P(TensorStorageStrideTest, ScalarEmptyAndSizeOneContiguity) {
  // 0D scalar
  auto scalar = std::make_shared<Tensor>(std::vector<int64_t>{},
                                         DataType::kFLOAT32, GetDevice());
  EXPECT_EQ(scalar->NumElements(), 1U);
  EXPECT_TRUE(scalar->Dims().empty());
  EXPECT_TRUE(scalar->Strides().empty());
  EXPECT_TRUE(scalar->IsContiguous());
  EXPECT_FALSE(scalar->HasInternalOverlap());

  // Empty tensors: {0} and {2, 0, 3}
  auto empty1 = std::make_shared<Tensor>(std::vector<int64_t>{0},
                                         DataType::kFLOAT32, GetDevice());
  EXPECT_EQ(empty1->NumElements(), 0U);
  EXPECT_EQ(empty1->Strides(), (std::vector<int64_t>{1}));
  EXPECT_TRUE(empty1->IsContiguous());
  EXPECT_FALSE(empty1->HasInternalOverlap());
  EXPECT_EQ(empty1->DataPtr(), nullptr);

  auto empty3 = std::make_shared<Tensor>(std::vector<int64_t>{2, 0, 3},
                                         DataType::kBFLOAT16, GetDevice());
  EXPECT_EQ(empty3->NumElements(), 0U);
  EXPECT_EQ(empty3->Strides(), (std::vector<int64_t>{3, 3, 1}));
  EXPECT_TRUE(empty3->IsContiguous());
  EXPECT_FALSE(empty3->HasInternalOverlap());

  // Size-1 dimension with arbitrary stride remains contiguous (PyTorch rule).
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{32},
                                       DataType::kFLOAT32, GetDevice());
  auto size1_view =
      Tensor::MakeStridedView(base, {4, 1, 8}, {8, 999, 1}, /*offset=*/0);
  EXPECT_TRUE(size1_view->IsContiguous());
  EXPECT_TRUE(size1_view->SharesStorage(*base));
  EXPECT_FALSE(size1_view->HasInternalOverlap());
}

TEST_P(TensorStorageStrideTest, NonContiguousStridesOffsetAndOverlap) {
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{24},
                                       DataType::kFLOAT32, GetDevice());

  // Transposed 2D view [3, 4] -> [4, 3] with strides {1, 4} at element offset 2
  auto transposed =
      Tensor::MakeStridedView(base, {4, 3}, {1, 4}, /*offset=*/2);
  EXPECT_FALSE(transposed->IsContiguous());
  EXPECT_FALSE(transposed->HasInternalOverlap());
  EXPECT_TRUE(transposed->SharesStorage(*base));
  EXPECT_EQ(transposed->StorageOffset(), 2);
  EXPECT_EQ(transposed->ByteOffset(), 2 * sizeof(float));
  EXPECT_EQ(transposed->DataPtr(),
            reinterpret_cast<uint8_t *>(base->DataPtr()) + 2 * sizeof(float));

  // Strided slice with step=2 on last dim: [2, 3] with strides {6, 2}
  auto stepped = Tensor::MakeStridedView(base, {2, 3}, {6, 2}, /*offset=*/1);
  EXPECT_FALSE(stepped->IsContiguous());
  EXPECT_FALSE(stepped->HasInternalOverlap());
  EXPECT_EQ(stepped->StorageOffset(), 1);

  // Zero-stride broadcast (expand) view: larger logical numel than buffer!
  auto expanded =
      Tensor::MakeStridedView(base, {10, 4}, {0, 1}, /*offset=*/4);
  EXPECT_EQ(expanded->NumElements(), 40U);  // > 24 elements in base storage!
  EXPECT_FALSE(expanded->IsContiguous());
  EXPECT_TRUE(expanded->HasInternalOverlap());
  EXPECT_TRUE(expanded->SharesStorage(*base));

  // Overlapping positive strides: [3, 3] with strides {1, 1}
  auto overlap = Tensor::MakeStridedView(base, {3, 3}, {1, 1}, /*offset=*/0);
  EXPECT_FALSE(overlap->IsContiguous());
  EXPECT_TRUE(overlap->HasInternalOverlap());
}

TEST_P(TensorStorageStrideTest, SharedStorageLifetimeAndDetachToSameDevice) {
  std::shared_ptr<Tensor> view;
  const void *expected_ptr = nullptr;
  {
    auto base = std::make_shared<Tensor>(std::vector<int64_t>{16},
                                         DataType::kFLOAT32, GetDevice());
    base->Fill(3.5f);
    expected_ptr =
        reinterpret_cast<const uint8_t *>(base->DataPtr()) + 4 * sizeof(float);
    view = Tensor::MakeStridedView(base, {2, 4}, {4, 1}, /*offset=*/4);
    EXPECT_TRUE(view->IsContiguous());
    EXPECT_TRUE(view->SharesStorage(*base));
  }
  // Base is destroyed; view must keep TensorBuffer alive and valid.
  EXPECT_EQ(view->DataPtr(), expected_ptr);
  EXPECT_EQ(view->StorageOffset(), 4);
  infini_train::test::ExpectTensorFloatEqual(view, 3.5f);

  // Detach and same-device / same-dtype To() must preserve non-contiguous
  // layout metadata.
  auto non_contig =
      Tensor::MakeStridedView(view, {4, 2}, {1, 4}, /*offset=*/4);
  EXPECT_FALSE(non_contig->IsContiguous());

  auto detached = non_contig->Detach();
  EXPECT_TRUE(detached->SharesStorage(*non_contig));
  EXPECT_EQ(detached->Dims(), non_contig->Dims());
  EXPECT_EQ(detached->Strides(), non_contig->Strides());
  EXPECT_EQ(detached->StorageOffset(), non_contig->StorageOffset());
  EXPECT_FALSE(detached->IsContiguous());

  Tensor same_dev = non_contig->To(GetDevice());
  EXPECT_TRUE(same_dev.SharesStorage(*non_contig));
  EXPECT_EQ(same_dev.Strides(), non_contig->Strides());
  EXPECT_EQ(same_dev.StorageOffset(), non_contig->StorageOffset());
  EXPECT_FALSE(same_dev.IsContiguous());

  Tensor same_dt = non_contig->To(DataType::kFLOAT32);
  EXPECT_TRUE(same_dt.SharesStorage(*non_contig));
  EXPECT_EQ(same_dt.Strides(), non_contig->Strides());
  EXPECT_EQ(same_dt.StorageOffset(), non_contig->StorageOffset());
  EXPECT_FALSE(same_dt.IsContiguous());
}

TEST_P(TensorStorageStrideTest, SetDataUpdatesOffsetAndContiguityCache) {
  auto pool = std::make_shared<Tensor>(std::vector<int64_t>{16},
                                       DataType::kFLOAT32, GetDevice());
  pool->Fill(0.0f);
  auto param = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice());
  param->Fill(7.25f);

  param->SetData(*pool, 4 * sizeof(float), /*preserve_data=*/true);
  EXPECT_TRUE(param->SharesStorage(*pool));
  EXPECT_EQ(param->StorageOffset(), 4);
  EXPECT_EQ(param->ByteOffset(), 4 * sizeof(float));
  EXPECT_EQ(param->Strides(), (std::vector<int64_t>{3, 1}));
  EXPECT_TRUE(param->IsContiguous());
  infini_train::test::ExpectTensorFloatEqual(param, 7.25f);
}

TEST_P(TensorStorageStrideTest,
       RejectsInvalidBoundsOverflowNegativeAndOverlapWrite) {
  // Death tests use fork(), which is unsafe after GPU runtime spawns worker
  // threads and exceeds CTest's per-suite timeout. All layout/bounds/overflow
  // and overlap checks execute identically in host Tensor code before any
  // device kernel launch, so run the death checks on CPU.
  ONLY_CPU();
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{16},
                                       DataType::kFLOAT32, GetDevice());

  // Negative stride rejected
  EXPECT_DEATH(Tensor::MakeStridedView(base, {4}, {-1}, 4), "Negative strides");
  // Negative dimension rejected
  EXPECT_DEATH(Tensor({-2, 4}, DataType::kFLOAT32, GetDevice()),
               "non-negative");
  // Out-of-bounds view rejected
  EXPECT_DEATH(Tensor::MakeStridedView(base, {4, 5}, {5, 1}, 0), "exceeds");
  // Unaligned byte offset rejected
  EXPECT_DEATH(Tensor(*base, 2, {4}, {1}), "aligned");
  // 64-bit num_elements overflow rejected
  const int64_t huge = std::numeric_limits<int64_t>::max() / 2;
  EXPECT_DEATH(Tensor({huge, 4}, DataType::kFLOAT32, GetDevice()), "overflow");
  // Stride span overflow rejected
  EXPECT_DEATH(Tensor::MakeStridedView(base, {4, 4}, {huge, 1}, 0), "overflow");
  // Writing to zero-stride overlapping view rejected
  auto expanded = Tensor::MakeStridedView(base, {4, 4}, {0, 1}, 0);
  EXPECT_DEATH(expanded->Fill(1.0f), "overlap");
}

INFINI_TRAIN_REGISTER_TEST(TensorStorageStrideTest);
