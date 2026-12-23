#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class TensorContiguousTest : public infini_train::test::InfiniTrainTest {};

TEST_P(TensorContiguousTest, ContiguousFastPathAndIdempotence) {
  std::vector<float> host(24);
  std::iota(host.begin(), host.end(), 1.0f);
  auto t = std::make_shared<Tensor>(host.data(), std::vector<int64_t>{4, 6},
                                    DataType::kFLOAT32, GetDevice());
  auto c1 = t->Contiguous();
  EXPECT_EQ(c1.get(), t.get());
  EXPECT_TRUE(c1->SharesStorage(*t));
  EXPECT_EQ(c1->DataPtr(), t->DataPtr());

  // Contiguous slice with non-zero offset also takes zero-copy fast path
  auto sub = Tensor::MakeStridedView(t, {2, 6}, {6, 1}, /*offset=*/6);
  EXPECT_TRUE(sub->IsContiguous());
  auto c2 = sub->Contiguous();
  EXPECT_EQ(c2.get(), sub.get());
  EXPECT_TRUE(c2->SharesStorage(*t));
  EXPECT_EQ(c2->StorageOffset(), 6);
  infini_train::test::ExpectTensorFloatEqual(
      c2, std::vector<float>(host.begin() + 6, host.begin() + 18));
}

TEST_P(TensorContiguousTest, MaterializesTransposedSteppedExpandedAndOffsetFP32) {
  // Base 1D buffer [0, 1, ..., 23]
  std::vector<float> host(24);
  std::iota(host.begin(), host.end(), 0.0f);
  auto base = std::make_shared<Tensor>(host.data(), std::vector<int64_t>{24},
                                       DataType::kFLOAT32, GetDevice());

  // 1) Transposed [3, 4] at offset 2 -> logical [4, 3], strides {1, 4}
  //    element (r, c) = 2 + r * 1 + c * 4
  auto trans = Tensor::MakeStridedView(base, {4, 3}, {1, 4}, /*offset=*/2);
  EXPECT_FALSE(trans->IsContiguous());
  auto trans_c = trans->Contiguous();
  EXPECT_TRUE(trans_c->IsContiguous());
  EXPECT_FALSE(trans_c->SharesStorage(*base));
  EXPECT_EQ(trans_c->StorageOffset(), 0);
  EXPECT_EQ(trans_c->Dims(), (std::vector<int64_t>{4, 3}));
  EXPECT_EQ(trans_c->Strides(), (std::vector<int64_t>{3, 1}));
  // Repeated Contiguous() is zero-copy
  EXPECT_EQ(trans_c->Contiguous().get(), trans_c.get());

  std::vector<float> expected_trans;
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 3; ++c) {
      expected_trans.push_back(static_cast<float>(2 + r * 1 + c * 4));
    }
  }
  infini_train::test::ExpectTensorFloatEqual(trans_c, expected_trans);

  // 2) Stepped slice: [2, 3] with strides {8, 2} at offset 1
  auto stepped = Tensor::MakeStridedView(base, {2, 3}, {8, 2}, /*offset=*/1);
  auto stepped_c = stepped->Contiguous();
  EXPECT_TRUE(stepped_c->IsContiguous());
  infini_train::test::ExpectTensorFloatEqual(
      stepped_c, {1.f, 3.f, 5.f, 9.f, 11.f, 13.f});

  // 3) Zero-stride broadcast (expand): [3, 4] with strides {0, 1} at offset 5
  auto expanded = Tensor::MakeStridedView(base, {3, 4}, {0, 1}, /*offset=*/5);
  EXPECT_TRUE(expanded->HasInternalOverlap());
  auto expanded_c = expanded->Contiguous();
  EXPECT_TRUE(expanded_c->IsContiguous());
  EXPECT_FALSE(expanded_c->HasInternalOverlap());
  infini_train::test::ExpectTensorFloatEqual(
      expanded_c, {5.f, 6.f, 7.f, 8.f, 5.f, 6.f, 7.f, 8.f, 5.f, 6.f, 7.f, 8.f});
}

TEST_P(TensorContiguousTest, MaterializesBFloat16And4DTranspose) {
  // Simulate Attention [B=2, T=3, H=2, D=4] -> Transpose(1, 2) -> [2, 2, 3, 4]
  // strides: [24, 4, 8, 1]
  std::vector<float> host(48);
  for (size_t i = 0; i < host.size(); ++i) {
    host[i] = static_cast<float>(i) * 0.5f;
  }
  auto base_fp32 =
      std::make_shared<Tensor>(host.data(), std::vector<int64_t>{2, 3, 2, 4},
                               DataType::kFLOAT32, GetDevice());
  auto base_bf16 = std::make_shared<Tensor>(base_fp32->To(DataType::kBFLOAT16));
  auto view_bf16 =
      Tensor::MakeStridedView(base_bf16, {2, 2, 3, 4}, {24, 4, 8, 1}, 0);
  EXPECT_FALSE(view_bf16->IsContiguous());

  auto contig_bf16 = view_bf16->Contiguous();
  EXPECT_TRUE(contig_bf16->IsContiguous());
  EXPECT_EQ(contig_bf16->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(contig_bf16->Dims(), (std::vector<int64_t>{2, 2, 3, 4}));
  EXPECT_EQ(contig_bf16->Strides(), (std::vector<int64_t>{24, 12, 4, 1}));

  auto back_fp32 =
      std::make_shared<Tensor>(contig_bf16->To(DataType::kFLOAT32));
  std::vector<float> expected;
  for (int b = 0; b < 2; ++b) {
    for (int h = 0; h < 2; ++h) {
      for (int t = 0; t < 3; ++t) {
        for (int d = 0; d < 4; ++d) {
          expected.push_back(host[b * 24 + t * 8 + h * 4 + d]);
        }
      }
    }
  }
  infini_train::test::ExpectTensorNear(back_fp32, expected, 1e-2f);
}

TEST_P(TensorContiguousTest, CopyFromAndToDeviceHandleNonContiguousAndOverlap) {
  std::vector<float> host(12);
  std::iota(host.begin(), host.end(), 1.0f);  // 1..12
  auto base = std::make_shared<Tensor>(host.data(), std::vector<int64_t>{12},
                                       DataType::kFLOAT32, GetDevice());

  // Non-contiguous [3, 2] view with strides {1, 3} at offset 2
  auto nc_view = Tensor::MakeStridedView(base, {3, 2}, {1, 3}, /*offset=*/2);

  // CopyFrom non-contiguous source into contiguous destination
  auto dst = std::make_shared<Tensor>(std::vector<int64_t>{3, 2},
                                      DataType::kFLOAT32, GetDevice());
  dst->CopyFrom(nc_view);
  infini_train::test::ExpectTensorFloatEqual(dst, {3.f, 6.f, 4.f, 7.f, 5.f, 8.f});

  // Value-based ContiguousCopy() directly on stack-allocated non-contiguous
  // Tensor (no shared_from_this() required)
  Tensor value_view(*base, 2 * sizeof(float), {3, 2}, {1, 3});
  Tensor val_contig = value_view.ContiguousCopy();
  EXPECT_TRUE(val_contig.IsContiguous());
  Tensor val_contig_cpu = val_contig.To(Device());
  const float *vptr = static_cast<const float *>(val_contig_cpu.DataPtr());
  EXPECT_EQ((std::vector<float>(vptr, vptr + 6)),
            (std::vector<float>{3.f, 6.f, 4.f, 7.f, 5.f, 8.f}));

  // To(CPU): cross-device D2H materializes; same-device preserves view layout
  Tensor cpu_copy = value_view.To(Device());
  if (IsAccelerator()) {
    EXPECT_TRUE(cpu_copy.IsContiguous());
    const float *ptr = static_cast<const float *>(cpu_copy.DataPtr());
    EXPECT_EQ((std::vector<float>(ptr, ptr + 6)),
              (std::vector<float>{3.f, 6.f, 4.f, 7.f, 5.f, 8.f}));
  } else {
    EXPECT_FALSE(cpu_copy.IsContiguous());
    EXPECT_TRUE(cpu_copy.SharesStorage(value_view));
  }

  // Overlapping alias CopyFrom within the same Storage: copy [0..6) -> [2..8)
  auto src_overlap = Tensor::MakeStridedView(base, {6}, {1}, /*offset=*/0);
  auto dst_overlap = Tensor::MakeStridedView(base, {6}, {1}, /*offset=*/2);
  dst_overlap->CopyFrom(src_overlap);
  infini_train::test::ExpectTensorFloatEqual(
      dst_overlap, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f});
}

TEST_P(TensorContiguousTest, ContiguousPreservesAutogradBackward) {
  std::vector<float> host = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
  auto base = std::make_shared<Tensor>(host.data(), std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, GetDevice());
  base->RequiresGrad();
  // Create a contiguous Tensor with requires_grad=true -> Contiguous() is no-op
  auto c_same = base->Contiguous();
  EXPECT_EQ(c_same.get(), base.get());

  // Non-contiguous leaf view with requires_grad=true -> Contiguous() preserves
  // backward gradient flow
  auto nc_leaf = Tensor::MakeStridedView(base, {3, 2}, {1, 3}, 0);
  nc_leaf->RequiresGrad();
  auto y = nc_leaf->Contiguous();
  EXPECT_TRUE(y->requires_grad());
  EXPECT_NE(y->grad_fn(), nullptr);
  auto loss = y->Mul(2.0f)->Sum(0)->Sum(0);
  loss->Backward();
  ASSERT_NE(nc_leaf->grad(), nullptr);
  infini_train::test::ExpectTensorFloatEqual(nc_leaf->grad(), 2.0f);
}

TEST_P(TensorContiguousTest, CoalescesHighRankAndChecksRankCap) {
  // 10D tensor where size-1 dims and contiguous dims coalesce well below 8
  std::vector<float> host(16);
  std::iota(host.begin(), host.end(), 0.0f);
  auto base = std::make_shared<Tensor>(host.data(), std::vector<int64_t>{16},
                                       DataType::kFLOAT32, GetDevice());
  // Rank 10 with 2 non-collapsible dims ({2, 2, 1, 1, 1, 1, 1, 1, 2, 2}
  // transposed in last two)
  auto hi_rank = Tensor::MakeStridedView(
      base, {2, 2, 1, 1, 1, 1, 1, 1, 2, 2}, {8, 4, 4, 4, 4, 4, 4, 4, 1, 2}, 0);
  EXPECT_FALSE(hi_rank->IsContiguous());
  auto c = hi_rank->Contiguous();
  EXPECT_TRUE(c->IsContiguous());
  std::vector<float> expected = {0.f,  2.f,  1.f,  3.f,  4.f,  6.f,  5.f,  7.f,
                                 8.f,  10.f, 9.f,  11.f, 12.f, 14.f, 13.f, 15.f};
  infini_train::test::ExpectTensorFloatEqual(c, expected);

  // 9 genuinely non-collapsible dimensions on CPU work natively (no 8D cap on CPU)
  if (!IsAccelerator()) {
    std::vector<float> big(512);
    std::iota(big.begin(), big.end(), 0.0f);
    auto b9 = std::make_shared<Tensor>(big.data(), std::vector<int64_t>{512},
                                       DataType::kFLOAT32, GetDevice());
    // Reversed 9D strides: {1, 2, 4, 8, 16, 32, 64, 128, 256}
    auto nc9 = Tensor::MakeStridedView(b9, {2, 2, 2, 2, 2, 2, 2, 2, 2},
                                       {1, 2, 4, 8, 16, 32, 64, 128, 256}, 0);
    auto c9 = nc9->Contiguous();
    EXPECT_TRUE(c9->IsContiguous());
    EXPECT_EQ(c9->NumElements(), 512U);
  }
}

INFINI_TRAIN_REGISTER_TEST(TensorContiguousTest);
