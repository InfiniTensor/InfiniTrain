#include <cstdint>
#include <initializer_list>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/parallel/tensor_parallel.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class SequenceChunkTest : public ::testing::Test {
 private:
  test::StrideFeedbackGuard feedback_guard_;
};

TEST_F(SequenceChunkTest, WritesThroughInBothViewModes) {
  auto storage = std::make_shared<Tensor>(std::vector<int64_t>{6, 2},
                                          DataType::kFLOAT32, Device());
  auto parent = std::make_shared<Tensor>(*storage, 2 * sizeof(float),
                                         std::vector<int64_t>{4, 2});
  auto payload = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                          DataType::kFLOAT32, Device());
  payload->Fill(3.0f);
  for (bool legacy : {false, true}) {
    SCOPED_TRACE(legacy);
    StrideFeedback::SetLegacyViews(legacy);
    storage->Fill(-1.0f);
    auto shard = nn::parallel::SequenceChunk(parent, 1, 2);
    ASSERT_EQ(shard->Storage(), storage->Storage());
    EXPECT_EQ(shard->StorageOffset(), 6u);
    shard->CopyFrom(payload);
    test::ExpectTensorFloatEqual(storage,
                                 {-1, -1, -1, -1, -1, -1, 3, 3, 3, 3, -1, -1});
  }
}

TEST_F(SequenceChunkTest, EmptyShardPreservesLogicalOffset) {
  StrideFeedback::SetLegacyViews(false);
  for (const auto& dims :
       std::vector<std::vector<int64_t>>{{4, 0, 2}, {0, 2, 2}}) {
    auto storage = std::make_shared<Tensor>(dims, DataType::kFLOAT32, Device());
    auto parent = storage->Narrow(2, 1, 1);
    ASSERT_EQ(parent->StorageOffset(), 1u);
    auto shard = nn::parallel::SequenceChunk(parent, 1, 2);
    EXPECT_EQ(shard->Dims(), (std::vector<int64_t>{dims[0] / 2, dims[1], 1}));
    EXPECT_EQ(shard->Storage(), storage->Storage());
    EXPECT_EQ(shard->StorageOffset(), parent->StorageOffset());
    EXPECT_EQ(shard->DataPtr(), nullptr);
  }
}

TEST_F(SequenceChunkTest, ReadsTransposedSequenceMajorInput) {
  StrideFeedback::SetLegacyViews(false);
  const std::vector<float> values{0, 1, 2, 3, 4, 5, 6, 7};
  auto batch_major = std::make_shared<Tensor>(
      values.data(), std::vector<int64_t>{2, 4}, DataType::kFLOAT32, Device());
  auto sequence_major = batch_major->Transpose(0, 1);
  ASSERT_FALSE(sequence_major->IsContiguous());
  auto shard = nn::parallel::SequenceChunk(sequence_major, 1, 2);
  EXPECT_EQ(shard->Storage(), batch_major->Storage());
  EXPECT_EQ(shard->Dims(), (std::vector<int64_t>{2, 2}));
  test::ExpectTensorFloatEqual(shard, {2, 6, 3, 7});
}

TEST_F(SequenceChunkTest, TensorParallelIdentityDoesNotCopyGradientState) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                        DataType::kFLOAT32, Device(), true);
  input->set_grad(input->Detach());
  auto copy = nn::parallel::CopyToTPRegionFunc(input)[0];
  EXPECT_EQ(copy->Storage(), input->Storage());
  EXPECT_EQ(copy->grad(), nullptr);
  auto reduced = nn::parallel::ReduceFromTPRegionFunc(copy)[0];
  auto grad = reduced->grad_fn()->Backward({input})[0];
  EXPECT_EQ(grad->Storage(), input->Storage());
  EXPECT_EQ(grad->grad(), nullptr);
  EXPECT_FALSE(grad->requires_grad());
}
