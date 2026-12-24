#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/stride_feedback.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class TensorViewStrideTest : public infini_train::test::InfiniTrainTest {};

TEST_P(TensorViewStrideTest, ContiguityEdgeCases) {
  auto scalar = std::make_shared<Tensor>(std::vector<int64_t>{},
                                         DataType::kFLOAT32, GetDevice());
  EXPECT_TRUE(scalar->IsContiguous());
  EXPECT_TRUE(scalar->Strides().empty());
  EXPECT_EQ(scalar->StorageOffset(), 0);

  auto empty = std::make_shared<Tensor>(std::vector<int64_t>{2, 0, 4},
                                        DataType::kFLOAT32, GetDevice());
  EXPECT_EQ(empty->NumElements(), 0u);
  EXPECT_TRUE(empty->IsContiguous());

  auto base = std::make_shared<Tensor>(std::vector<int64_t>{2, 1, 4},
                                       DataType::kFLOAT32, GetDevice());
  EXPECT_TRUE(base->IsContiguous());
  auto unsqueezed = base->Unsqueeze(1);
  EXPECT_TRUE(unsqueezed->IsContiguous());
  EXPECT_EQ(unsqueezed->Storage(), base->Storage());
  auto squeezed = unsqueezed->Squeeze(1);
  EXPECT_TRUE(squeezed->IsContiguous());
  EXPECT_EQ(squeezed->Storage(), base->Storage());
}

TEST_P(TensorViewStrideTest, LlamaQkvSliceNonContiguousViewZeroCopy) {
  std::vector<float> vals(2 * 4 * 12);
  std::iota(vals.begin(), vals.end(), 0.0f);
  auto qkv = std::make_shared<Tensor>(
      vals.data(), std::vector<int64_t>{2, 4, 12}, DataType::kFLOAT32,
      GetDevice());

  auto q_slice = qkv->Slice(2, 0, 4, 1);
  EXPECT_EQ(q_slice->Storage(), qkv->Storage());
  EXPECT_FALSE(q_slice->IsContiguous());
  EXPECT_EQ(q_slice->Dims(), (std::vector<int64_t>{2, 4, 4}));
  EXPECT_EQ(q_slice->Strides(), (std::vector<int64_t>{48, 12, 1}));

  // Non-contiguous View splitting last contiguous dim into (H=2, D=2).
  auto q_view = q_slice->View({2, 4, 2, 2});
  EXPECT_EQ(q_view->Storage(), qkv->Storage());
  EXPECT_EQ(q_view->Dims(), (std::vector<int64_t>{2, 4, 2, 2}));
  EXPECT_EQ(q_view->Strides(), (std::vector<int64_t>{48, 12, 2, 1}));

  auto q_t = q_view->Transpose(1, 2);
  EXPECT_EQ(q_t->Storage(), qkv->Storage());
  EXPECT_EQ(q_t->Dims(), (std::vector<int64_t>{2, 2, 4, 2}));
  EXPECT_EQ(q_t->Strides(), (std::vector<int64_t>{48, 2, 12, 1}));

  // RepeatKVHeads pattern: unsqueeze via View on transposed non-contiguous view.
  auto q_rep_view = q_t->View({2, 2, 1, 4, 2});
  EXPECT_EQ(q_rep_view->Storage(), qkv->Storage());
  EXPECT_EQ(q_rep_view->Dims(), (std::vector<int64_t>{2, 2, 1, 4, 2}));
}

TEST_P(TensorViewStrideTest, IncompatibleViewThrowsAndReshapeFallsBack) {
  utils::StrideFeedback::Instance().Reset();
  std::vector<float> vals = {0, 1, 2, 3, 4, 5};
  auto t = std::make_shared<Tensor>(vals.data(), std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice());
  auto tr = t->Transpose(0, 1);
  EXPECT_FALSE(tr->IsContiguous());
  EXPECT_EQ(tr->Storage(), t->Storage());

  EXPECT_DEATH({ tr->View({6}); }, "not compatible");

  auto reshaped = tr->Reshape({6});
  EXPECT_TRUE(reshaped->IsContiguous());
  EXPECT_NE(reshaped->Storage(), t->Storage());
  test::ExpectTensorFloatEqual(reshaped, {0, 3, 1, 4, 2, 5});

  auto st = utils::StrideFeedback::Instance().GetStats(GetDevice().type(),
                                                       "ReshapeForward");
  EXPECT_GE(st.contiguous_fallbacks, 1u);
}

TEST_P(TensorViewStrideTest, ExpandAndOverlapGuard) {
  std::vector<float> vals = {10.0f, 20.0f, 30.0f};
  auto t = std::make_shared<Tensor>(vals.data(), std::vector<int64_t>{1, 3, 1},
                                    DataType::kFLOAT32, GetDevice());
  auto exp = t->Expand({2, -1, 2});
  EXPECT_EQ(exp->Storage(), t->Storage());
  EXPECT_EQ(exp->Dims(), (std::vector<int64_t>{2, 3, 2}));
  EXPECT_EQ(exp->Strides(), (std::vector<int64_t>{0, 1, 0}));
  EXPECT_FALSE(exp->IsContiguous());
  EXPECT_FALSE(exp->IsNonOverlappingAndDense());

  test::ExpectTensorFloatEqual(
      exp, {10, 10, 20, 20, 30, 30, 10, 10, 20, 20, 30, 30});

  // In-place Fill on expanded (stride==0) view must fail explicitly.
  EXPECT_DEATH({ exp->Fill(1.0f); }, "Unsupported in-place operation");
}

TEST_P(TensorViewStrideTest, NarrowPermuteChunkSplitDetachAndCopy) {
  std::vector<float> vals(12);
  std::iota(vals.begin(), vals.end(), 0.0f);
  auto t = std::make_shared<Tensor>(vals.data(), std::vector<int64_t>{2, 2, 3},
                                    DataType::kFLOAT32, GetDevice());

  auto p = t->Permute({2, 0, 1});
  EXPECT_EQ(p->Storage(), t->Storage());
  EXPECT_EQ(p->Dims(), (std::vector<int64_t>{3, 2, 2}));
  EXPECT_EQ(p->Strides(), (std::vector<int64_t>{1, 6, 3}));

  // Detach must preserve strides and storage offset.
  auto d = p->Detach();
  EXPECT_EQ(d->Storage(), t->Storage());
  EXPECT_EQ(d->Strides(), p->Strides());
  EXPECT_EQ(d->StorageOffset(), p->StorageOffset());

  // Narrow & Chunk (non-divisible: size 3 into 2 chunks -> sizes 2 and 1).
  auto chunks = t->Chunk(2, -1);
  ASSERT_EQ(chunks.size(), 2u);
  EXPECT_EQ(chunks[0]->Dims(), (std::vector<int64_t>{2, 2, 2}));
  EXPECT_EQ(chunks[1]->Dims(), (std::vector<int64_t>{2, 2, 1}));
  EXPECT_EQ(chunks[0]->Storage(), t->Storage());
  EXPECT_EQ(chunks[1]->Storage(), t->Storage());

  auto n = t->Narrow(2, 1, 2);
  EXPECT_EQ(n->Storage(), t->Storage());
  EXPECT_EQ(n->StorageOffset(), 1);
  test::ExpectTensorFloatEqual(n, {1, 2, 4, 5, 7, 8, 10, 11});

  // Strided CopyFrom & Fill on non-overlapping non-contiguous view.
  auto dst = std::make_shared<Tensor>(std::vector<int64_t>{2, 2, 2},
                                      DataType::kFLOAT32, GetDevice());
  dst->CopyFrom(*n);
  test::ExpectTensorFloatEqual(dst, {1, 2, 4, 5, 7, 8, 10, 11});

  auto dst_t = dst->Transpose(1, 2);
  dst_t->Fill(7.0f);
  test::ExpectTensorFloatEqual(dst, 7.0f);
}

TEST_P(TensorViewStrideTest, StrideModeGuardRollback) {
  utils::StrideFeedback::Instance().Reset();
  std::vector<float> vals = {0, 1, 2, 3, 4, 5};
  auto t = std::make_shared<Tensor>(vals.data(), std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice());
  {
    utils::StrideModeGuard guard(false);
    auto tr = t->Transpose(0, 1);
    EXPECT_TRUE(tr->IsContiguous());
    EXPECT_NE(tr->Storage(), t->Storage());
    test::ExpectTensorFloatEqual(tr, {0, 3, 1, 4, 2, 5});
  }
  auto st = utils::StrideFeedback::Instance().GetStats(GetDevice().type(),
                                                       "TransposeForward");
  EXPECT_GE(st.legacy_fallbacks, 1u);
}

INFINI_TRAIN_REGISTER_TEST(TensorViewStrideTest);
