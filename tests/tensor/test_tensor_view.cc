#include <stddef.h>

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/core/gemm_stride_helper.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/storage_impl.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_impl.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

namespace {

std::shared_ptr<Tensor> MakeTensor(const std::vector<float> &vals,
                                   const std::vector<int64_t> &dims,
                                   Device device, bool requires_grad = false) {
  auto t = std::make_shared<Tensor>(
      std::make_shared<Tensor>(vals.data(), dims, DataType::kFLOAT32)
          ->To(device));
  t->set_requires_grad(requires_grad);
  return t;
}

std::vector<float> ToHostVector(const std::shared_ptr<Tensor> &tensor) {
  auto cpu = std::make_shared<Tensor>(tensor->Contiguous()->To(Device()));
  if (cpu->Dtype() != DataType::kFLOAT32) {
    cpu = std::make_shared<Tensor>(cpu->To(DataType::kFLOAT32));
  }
  const float *ptr = static_cast<const float *>(cpu->DataPtr());
  return std::vector<float>(ptr, ptr + cpu->NumElements());
}

void ExpectVecNear(const std::shared_ptr<Tensor> &tensor,
                   const std::vector<float> &expected, float abs_err = 1e-4f) {
  auto actual = ToHostVector(tensor);
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(actual[i], expected[i], abs_err) << "mismatch at index " << i;
  }
}

}  // namespace

class TensorViewTest : public infini_train::test::InfiniTrainTest {
 protected:
  void TearDown() override {
    FeedbackManager::Instance().SetForceLegacyFallback(false);
  }
};

TEST_P(TensorViewTest, StorageAndStrideMetadata) {
  auto t = MakeTensor({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, {2, 2, 3},
                      GetDevice());
  EXPECT_TRUE(t->IsContiguous());
  EXPECT_EQ(t->Strides(), (std::vector<int64_t>{6, 3, 1}));
  EXPECT_EQ(t->StorageOffset(), 0);

  auto tr = t->Transpose(1, 2);
  EXPECT_FALSE(tr->IsContiguous());
  EXPECT_TRUE(t->IsSameStorage(*tr));
  EXPECT_EQ(tr->Dims(), (std::vector<int64_t>{2, 3, 2}));
  EXPECT_EQ(tr->Strides(), (std::vector<int64_t>{6, 1, 3}));

  auto perm = t->Permute({2, 0, 1});
  EXPECT_FALSE(perm->IsContiguous());
  EXPECT_TRUE(t->IsSameStorage(*perm));
  EXPECT_EQ(perm->Dims(), (std::vector<int64_t>{3, 2, 2}));
  EXPECT_EQ(perm->Strides(), (std::vector<int64_t>{1, 6, 3}));

  // Size-1 dimension stride indifference matches PyTorch semantics.
  auto single = t->Slice(1, 0, 1);
  EXPECT_EQ(single->Dims(), (std::vector<int64_t>{2, 1, 3}));
  // Slice on outer dim still shares storage cleanly; Contiguous materializes.
  auto sliced_col = t->Slice(2, 1, 3);
  EXPECT_FALSE(sliced_col->IsContiguous());
  EXPECT_EQ(sliced_col->StorageOffset(), 1);
  EXPECT_TRUE(t->IsSameStorage(*sliced_col));
  ExpectVecNear(sliced_col, {1, 2, 4, 5, 7, 8, 10, 11});

  auto contig = sliced_col->Contiguous();
  EXPECT_TRUE(contig->IsContiguous());
  EXPECT_FALSE(t->IsSameStorage(*contig));
  EXPECT_EQ(contig->StorageOffset(), 0);
  ExpectVecNear(contig, {1, 2, 4, 5, 7, 8, 10, 11});

  // Contiguous() on an already contiguous tensor shares storage without copy.
  auto alias = t->Contiguous();
  EXPECT_TRUE(t->IsSameStorage(*alias));
}

TEST_P(TensorViewTest, ZeroCopyViewsNarrowChunkSplitExpandAndErrors) {
  std::vector<float> vals(24);
  std::iota(vals.begin(), vals.end(), 0.0f);
  auto base = MakeTensor(vals, {2, 3, 4}, GetDevice());

  auto nar = base->Narrow(2, 1, 2);
  EXPECT_TRUE(base->IsSameStorage(*nar));
  EXPECT_EQ(nar->Dims(), (std::vector<int64_t>{2, 3, 2}));
  EXPECT_EQ(nar->StorageOffset(), 1);
  ExpectVecNear(nar, {1, 2, 5, 6, 9, 10, 13, 14, 17, 18, 21, 22});

  auto chunks = base->Chunk(2, 1);
  ASSERT_EQ(chunks.size(), 2);
  EXPECT_TRUE(base->IsSameStorage(*chunks[0]));
  EXPECT_TRUE(base->IsSameStorage(*chunks[1]));
  EXPECT_EQ(chunks[0]->Dims(), (std::vector<int64_t>{2, 2, 4}));
  EXPECT_EQ(chunks[1]->Dims(), (std::vector<int64_t>{2, 1, 4}));
  ExpectVecNear(chunks[1], {8, 9, 10, 11, 20, 21, 22, 23});

  auto splits = base->Split({1, 2}, 1);
  ASSERT_EQ(splits.size(), 2);
  EXPECT_TRUE(base->IsSameStorage(*splits[0]));
  EXPECT_EQ(splits[0]->Dims(), (std::vector<int64_t>{2, 1, 4}));
  EXPECT_EQ(splits[1]->Dims(), (std::vector<int64_t>{2, 2, 4}));

  // View works zero-copy when adding size-1 dims or merging contiguous blocks
  // even on a transposed tensor.
  auto tr = base->Transpose(1, 2);  // [2, 4, 3], strides [12, 1, 4]
  auto viewed = tr->View({2, 4, 1, 3});
  EXPECT_TRUE(base->IsSameStorage(*viewed));
  EXPECT_EQ(viewed->Dims(), (std::vector<int64_t>{2, 4, 1, 3}));

  // View must fail loudly on incompatible non-contiguous strides.
  EXPECT_DEATH({ (void)tr->View({2, 12}); }, "View size is not compatible");

  // Reshape copies when needed and produces exact logical values.
  auto reshaped = tr->Reshape({2, 12});
  EXPECT_FALSE(base->IsSameStorage(*reshaped));
  EXPECT_TRUE(reshaped->IsContiguous());
  ExpectVecNear(reshaped, {0,  4,  8,  1,  5,  9,  2,  6,  10, 3,  7,  11,
                           12, 16, 20, 13, 17, 21, 14, 18, 22, 15, 19, 23});

  // Expand produces zero-stride broadcast view sharing storage.
  auto small = MakeTensor({1.0f, 2.0f, 3.0f}, {1, 3}, GetDevice());
  auto expanded = small->Expand({4, 3});
  EXPECT_TRUE(small->IsSameStorage(*expanded));
  EXPECT_EQ(expanded->Strides(), (std::vector<int64_t>{0, 1}));
  ExpectVecNear(expanded, {1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3});
}

TEST_P(TensorViewTest, SharedStorageAliasingAndInPlaceFillCopy) {
  auto base = MakeTensor({0, 0, 0, 0, 0, 0}, {2, 3}, GetDevice());
  auto col_view = base->Slice(1, 1, 3);  // [2, 2], offset 1, stride [3, 1]
  col_view->Fill(7.0f);
  ExpectVecNear(base, {0, 7, 7, 0, 7, 7});

  auto src = MakeTensor({10, 20, 30, 40}, {2, 2}, GetDevice());
  auto tr_src = src->Transpose(0, 1);  // [[10, 30], [20, 40]]
  col_view->CopyFrom(*tr_src);
  ExpectVecNear(base, {0, 10, 30, 0, 20, 40});
}

TEST_P(TensorViewTest, StridedElementwiseReductionCastAndLayerNormAutograd) {
  // PyTorch reference for strided unary + binary + reduction + backward.
  auto base_a = MakeTensor({1, 2, 3, 4, 5, 6, 7, 8}, {2, 4}, GetDevice(), true);
  auto base_b = MakeTensor({1, 3, 2, 4}, {2, 2}, GetDevice(), true);

  auto slice_a = base_a->Slice(1, 1, 3);  // [[2, 3], [6, 7]]
  auto tr_b = base_b->Transpose(0, 1);    // [[1, 2], [3, 4]]
  auto neg_a = -slice_a;
  auto prod = neg_a * tr_b;             // [[-2, -6], [-18, -28]]
  auto reduced = prod->Sum(1, false);   // [-8, -46]
  auto loss = reduced->Mean(0, false);  // -27
  ExpectVecNear(loss, {-27.0f});

  loss->Backward();
  // d(loss)/d(prod) = 0.5 -> d(loss)/d(slice_a) = -0.5 * tr_b
  ExpectVecNear(base_a->grad(),
                {0.0f, -0.5f, -1.0f, 0.0f, 0.0f, -1.5f, -2.0f, 0.0f});
  // d(loss)/d(tr_b) = 0.5 * neg_a = [[-1, -1.5], [-3, -3.5]]
  // transposed back to base_b shape [[ -1, -3 ], [ -1.5, -3.5 ]]
  ExpectVecNear(base_b->grad(), {-1.0f, -3.0f, -1.5f, -3.5f});

  // Expand forward & backward broadcast gradient accumulation.
  auto vec = MakeTensor({2.0f, -1.0f, 3.0f}, {1, 3}, GetDevice(), true);
  auto scale = MakeTensor({1, 2, 3, 4, 5, 6}, {2, 3}, GetDevice(), true);
  auto out_exp = (vec->Expand({2, 3}) * scale)->Sum(0, false)->Sum(0, false);
  ExpectVecNear(out_exp, {5.0f * 2.0f + 7.0f * (-1.0f) + 9.0f * 3.0f});
  out_exp->Backward();
  ExpectVecNear(vec->grad(), {5.0f, 7.0f, 9.0f});

  // Cast on non-contiguous view.
  auto cast_bf16 = slice_a->To(DataType::kBFLOAT16);
  EXPECT_TRUE(cast_bf16.IsContiguous());
  ExpectVecNear(std::make_shared<Tensor>(cast_bf16.To(DataType::kFLOAT32)),
                {2.0f, 3.0f, 6.0f, 7.0f}, 1e-2f);

  // LayerNorm on non-contiguous sliced 3D input and strided 1D weight/bias.
  auto ln_raw = MakeTensor({1, 2, 3, 9, 4, 5, 6, 9, 7, 8, 9, 9, 10, 11, 12, 9},
                           {2, 2, 4}, GetDevice(), true);
  auto ln_in = ln_raw->Slice(2, 0, 3);  // [2, 2, 3], stride [8, 4, 1]
  auto wb_raw = MakeTensor({1.0f, 2.0f, 0.5f, 99.0f}, {4}, GetDevice(), true);
  auto ln_w = wb_raw->Slice(0, 0, 3);
  auto ln_b = wb_raw->Slice(0, 1, 4);  // shifted storage_offset = 1
  auto ln_out = std::make_shared<autograd::LayerNorm>(1e-5f)
                    ->Apply({ln_in, ln_w, ln_b})[0]
                    ->Sum(2, false)
                    ->Mean(0, false)
                    ->Mean(0, false);
  // PyTorch reference: norm({1,2,3})=[-sqrt(3/2),0,sqrt(3/2)], weighted by
  // {1.0,2.0,0.5} -> -0.5*sqrt(3/2), plus sum(bias)=2+0.5+99=101.5.
  ExpectVecNear(ln_out, {101.5f - 0.6123724f}, 1e-3f);
  ln_out->Backward();
  EXPECT_TRUE(ln_raw->grad() != nullptr);
  EXPECT_TRUE(wb_raw->grad() != nullptr);
}

TEST_P(TensorViewTest, StridedMatmulLinearAndGemmFastPath) {
  auto &fb = FeedbackManager::Instance();
  fb.Reset();

  // 1) Batched Matmul with transposed B: Q[2, 2, 3] @ K.T([2, 3, 2]) where
  // K was [2, 2, 3] (contiguous) -> K->Transpose(1, 2) has uniform batch
  // stride.
  auto q = MakeTensor({1, 2, 3, 4, 5, 6, 1, 0, -1, 2, 1, 0}, {2, 2, 3},
                      GetDevice(), true);
  auto k = MakeTensor({1, 0, 2, 0, 1, 1, 3, 1, 0, 1, 2, -1}, {2, 2, 3},
                      GetDevice(), true);
  auto k_t = k->Transpose(1, 2);
  auto scores = q->Matmul(k_t);
  // Batch 0: [[1*1+2*0+3*2=7, 1*0+2*1+3*1=5], [4*1+5*0+6*2=16, 4*0+5*1+6*1=11]]
  // Batch 1: [[3+0+0=3, 1+0+1=2], [6+1+0=7, 2+2+0=4]]
  ExpectVecNear(scores, {7, 5, 16, 11, 3, 2, 7, 4}, 1e-4f);
  scores->Sum(2, false)->Sum(1, false)->Sum(0, false)->Backward();
  EXPECT_TRUE(q->grad() != nullptr);
  EXPECT_TRUE(k->grad() != nullptr);
  // Row sum of d(scores)/dk for Batch 0 row 0 = [1+4, 2+5, 3+6] = [5, 7, 9]
  ExpectVecNear(k->grad(), {5, 7, 9, 5, 7, 9, 3, 1, -1, 3, 1, -1}, 1e-4f);

  if (!GetDevice().IsCPU()) {
    EXPECT_GT(fb.GetStatusCount(StrideSupportStatus::kGemmTransposedOrStrided,
                                "MatmulForward"),
              0U);
  }

  // 2) Batched Matmul with expanded batch dim ([1, 2, 2] -> [2, 2, 2]).
  auto a_exp =
      MakeTensor({1, 2, 3, 4}, {1, 2, 2}, GetDevice(), true)->Expand({2, 2, 2});
  auto b_batched = MakeTensor({1, 0, 0, 1, 2, 0, 0, 2}, {2, 2, 2}, GetDevice());
  auto out_b = a_exp->Matmul(b_batched);
  ExpectVecNear(out_b, {1, 2, 3, 4, 2, 4, 6, 8}, 1e-4f);

  // 3) Linear with sliced strided input [2, 2, 4]->Slice(2, 0, 2) and
  // transposed weight [2, 3]->Transpose(0, 1) -> [3, 2].
  auto x_raw = MakeTensor({1, 2, 9, 9, 3, 4, 9, 9, 0, 1, 9, 9, 2, 0, 9, 9},
                          {2, 2, 4}, GetDevice(), true);
  auto x_slice = x_raw->Slice(2, 0, 2);  // [[1,2],[3,4]], [[0,1],[2,0]]
  auto w_base = MakeTensor({1, 0, 2, 1, 1, 0}, {2, 3}, GetDevice(), true);
  auto w_t = w_base->Transpose(0, 1);  // [3, 2]
  auto bias = MakeTensor({0.5f, -0.5f, 1.0f}, {3}, GetDevice(), true);
  auto lin_out =
      std::make_shared<autograd::Linear>()->Apply({x_slice, w_t, bias})[0];
  // x[0,0]=[1,2] * w_t^T (=w_base=[[1,0,2],[1,1,0]]):
  // -> [1*1+2*1+0.5=3.5, 1*0+2*1-0.5=1.5, 1*2+2*0+1=3.0]
  ExpectVecNear(
      lin_out,
      {3.5f, 1.5f, 3.0f, 7.5f, 3.5f, 7.0f, 1.5f, 0.5f, 1.0f, 2.5f, -0.5f, 5.0f},
      1e-4f);
  lin_out->Sum(2, false)->Sum(1, false)->Sum(0, false)->Backward();
  EXPECT_TRUE(x_raw->grad() != nullptr);
  EXPECT_TRUE(w_base->grad() != nullptr);
  ExpectVecNear(bias->grad(), {4.0f, 4.0f, 4.0f}, 1e-4f);

  // Also test no-bias Linear fast path (used by LLaMA3).
  auto x_nb = MakeTensor({1, 2, 9, 9, 3, 4, 9, 9}, {1, 2, 4}, GetDevice(), true)
                  ->Slice(2, 0, 2);
  auto w_nb = MakeTensor({1, 0, 2, 1, 1, 0}, {2, 3}, GetDevice(), true)
                  ->Transpose(0, 1);  // [3, 2]
  auto nb_out = std::make_shared<autograd::Linear>()->Apply({x_nb, w_nb})[0];
  ExpectVecNear(nb_out, {3.0f, 2.0f, 2.0f, 7.0f, 4.0f, 6.0f}, 1e-4f);
  if (!GetDevice().IsCPU()) {
    EXPECT_GT(fb.GetStatusCount(StrideSupportStatus::kGemmTransposedOrStrided,
                                "LinearForward"),
              0U);
  }
}

TEST_P(TensorViewTest, MultiBranchNonContiguousAccumulateAndAdamStep) {
  auto param = MakeTensor({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2}, GetDevice(), true);
  auto optimizer = std::make_shared<optimizers::Adam>(
      std::vector<std::shared_ptr<Tensor>>{param}, 0.1f);
  optimizer->ZeroGrad();

  // Two transposed branches merge gradients at leaf `param`.
  auto t1 = param->Transpose(0, 1) * 2.0f;
  auto t2 = param->Transpose(0, 1) * 3.0f;
  auto loss = (t1 + t2)->Sum(1, false)->Sum(0, false);
  ExpectVecNear(loss, {50.0f}, 1e-4f);
  loss->Backward();

  // Both branches contribute 2 + 3 = 5 at every coordinate of param.
  ExpectVecNear(param->grad(), {5.0f, 5.0f, 5.0f, 5.0f}, 1e-4f);
  optimizer->Step();

  // After one Adam step with uniform positive gradient = 5.0 and lr = 0.1,
  // every parameter decreases strictly.
  auto after = ToHostVector(param);
  EXPECT_LT(after[0], 1.0f);
  EXPECT_LT(after[1], 2.0f);
  EXPECT_LT(after[2], 3.0f);
  EXPECT_LT(after[3], 4.0f);
}

TEST_P(TensorViewTest, FeedbackFallbackAndLegacyToggle) {
  auto &fb = FeedbackManager::Instance();
  fb.Reset();

  auto base = MakeTensor({1, 2, 3, 4, 5, 6, 7, 8}, {2, 2, 2}, GetDevice());
  auto sliced = base->Slice(2, 0, 1);
  EXPECT_GT(fb.GetStatusCount(StrideSupportStatus::kMetadataZeroCopy, "Slice"),
            0U);

  // Multi-batch-dim Permute({1, 0, 2, 3}) executes zero-copy via multi-batch
  // strided GEMM on accelerator, while strided inner-dim Slice(3, 0, 4, 2)
  // triggers GEMM fallback.
  std::vector<float> vals4d(16, 1.0f);
  auto perm =
      MakeTensor(vals4d, {2, 2, 2, 2}, GetDevice())->Permute({1, 0, 2, 3});
  if (!GetDevice().IsCPU()) {
    auto out_perm = perm->Matmul(perm);
    EXPECT_GT(fb.GetStatusCount(StrideSupportStatus::kGemmTransposedOrStrided,
                                "MatmulForward"),
              0U);
    EXPECT_EQ(out_perm->Dims(), (std::vector<int64_t>{2, 2, 2, 2}));

    std::vector<float> vals_step(32, 1.0f);
    auto strided_inner =
        MakeTensor(vals_step, {2, 2, 2, 4}, GetDevice())->Slice(3, 0, 4, 2);
    auto out_fallback = strided_inner->Matmul(strided_inner);
    EXPECT_GT(fb.GetStatusCount(StrideSupportStatus::kFallbackContiguous,
                                "MatmulForward"),
              0U);
    EXPECT_EQ(out_fallback->Dims(), (std::vector<int64_t>{2, 2, 2, 2}));
  }

  // Legacy toggle forces old contiguous copy path and produces identical
  // values.
  fb.SetForceLegacyFallback(true);
  auto legacy_slice = base->Slice(2, 0, 1);
  EXPECT_GT(fb.GetStatusCount(StrideSupportStatus::kLegacyKernelFallback,
                              "SliceForward"),
            0U);
  ExpectVecNear(legacy_slice, {1, 3, 5, 7});
  fb.SetForceLegacyFallback(false);
}

TEST_P(TensorViewTest, MultiBatchStridedMatmulAndGqaExpandAutograd) {
  auto &fb = FeedbackManager::Instance();
  fb.Reset();

  // Simulates attention [B=2, T=3, H=2, D=2] -> Transpose(1, 2) -> [2, 2, 3, 2]
  // with non-uniform batch strides across (B, H).
  std::vector<float> q_vals(24);
  std::vector<float> k_vals(12);
  for (size_t i = 0; i < q_vals.size(); ++i) {
    q_vals[i] = 0.1f * static_cast<float>(static_cast<int>(i % 7) - 3);
  }
  for (size_t i = 0; i < k_vals.size(); ++i) {
    k_vals[i] = 0.1f * static_cast<float>(static_cast<int>(i % 5) - 2);
  }
  auto q_raw = MakeTensor(q_vals, {2, 3, 2, 2}, GetDevice(), true);
  auto k_raw = MakeTensor(k_vals, {2, 3, 1, 2}, GetDevice(), true);

  auto q_tr = q_raw->Transpose(1, 2)->View({2, 1, 2, 3, 2});
  auto k_exp = k_raw->Transpose(1, 2)
                   ->Transpose(-2, -1)
                   ->View({2, 1, 1, 2, 3})
                   ->Expand({2, 1, 2, 2, 3});
  auto scores = q_tr->Matmul(k_exp);
  auto loss =
      scores->Sum(4, false)->Sum(3, false)->Sum(2, false)->Sum(1, false)->Sum(
          0, false);

  // Reference using contiguous tensors.
  auto q_ref = MakeTensor(q_vals, {2, 3, 2, 2}, GetDevice(), true);
  auto k_ref = MakeTensor(k_vals, {2, 3, 1, 2}, GetDevice(), true);
  auto k_ref_rep = k_ref->Transpose(1, 2)
                       ->View({2, 1, 1, 3, 2})
                       ->RepeatInterleave(2, 2)
                       ->Contiguous()
                       ->Transpose(-2, -1);
  auto scores_ref =
      q_ref->Transpose(1, 2)->View({2, 1, 2, 3, 2})->Matmul(k_ref_rep);
  auto loss_ref = scores_ref->Sum(4, false)
                      ->Sum(3, false)
                      ->Sum(2, false)
                      ->Sum(1, false)
                      ->Sum(0, false);

  ExpectVecNear(scores, ToHostVector(scores_ref), 1e-4f);
  ExpectVecNear(loss, ToHostVector(loss_ref), 1e-4f);

  loss->Backward();
  loss_ref->Backward();
  ExpectVecNear(q_raw->grad(), ToHostVector(q_ref->grad()), 1e-4f);
  ExpectVecNear(k_raw->grad(), ToHostVector(k_ref->grad()), 1e-4f);

  if (!GetDevice().IsCPU()) {
    EXPECT_EQ(fb.GetStatusCount(StrideSupportStatus::kFallbackContiguous,
                                "MatmulForward"),
              0U);
    EXPECT_GT(fb.GetStatusCount(StrideSupportStatus::kGemmTransposedOrStrided,
                                "MatmulForward"),
              0U);
  }
}

TEST_P(TensorViewTest, ViewReshapeContiguityBoundaries) {
  std::vector<float> vals(24);
  std::iota(vals.begin(), vals.end(), 0.0f);
  auto base = MakeTensor(vals, {2, 3, 4}, GetDevice());

  // Splitting a transposed dimension remains view-compatible (zero-copy).
  auto tr = base->Transpose(1, 2);  // [2, 4, 3], strides [12, 1, 4]
  auto split_view = tr->View({2, 2, 2, 3});
  EXPECT_TRUE(base->IsSameStorage(*split_view));
  EXPECT_EQ(split_view->Strides(), (std::vector<int64_t>{12, 2, 1, 4}));
  ExpectVecNear(split_view, ToHostVector(tr));

  // Folding a size-1 dim across non-contiguous axes also stays zero-copy.
  auto single = MakeTensor({1, 2, 3, 4, 5, 6}, {2, 1, 3}, GetDevice());
  auto folded = single->Transpose(0, 1)->View({2, 3});
  EXPECT_TRUE(single->IsSameStorage(*folded));
  ExpectVecNear(folded, {1, 2, 3, 4, 5, 6});

  // Merging non-contiguous dimensions requires Reshape copy fallback.
  auto reshaped = tr->Reshape({2, 12});
  EXPECT_FALSE(base->IsSameStorage(*reshaped));
  EXPECT_TRUE(reshaped->IsContiguous());
  ExpectVecNear(reshaped, ToHostVector(tr));
}

TEST_P(TensorViewTest, LowerRankAndInnerExpandAutograd) {
  auto low_rank = MakeTensor({1.5f, -2.0f, 3.0f}, {3}, GetDevice(), true);
  auto inner = MakeTensor({0.5f, -1.0f, 2.0f, 1.0f, 0.25f, -0.5f}, {2, 1, 3},
                          GetDevice(), true);
  auto weight = MakeTensor({1, 2, 3, 4,  5, 6, 7, 8, 9,  10,   11,   12,
                            2, 1, 0, -1, 3, 2, 1, 4, -2, 0.5f, 1.5f, -0.5f},
                           {2, 4, 3}, GetDevice(), false);

  auto low_exp = low_rank->Expand({2, 4, 3});
  auto inner_exp = inner->Expand({2, 4, 3});
  auto out = (low_exp + inner_exp) * weight;
  auto loss = out->Sum(2, false)->Sum(1, false)->Sum(0, false);
  loss->Backward();

  // d(loss)/d(low_rank[c]) = sum_{b,r} weight[b, r, c]
  // d(loss)/d(inner[b,0,c]) = sum_r weight[b, r, c]
  ExpectVecNear(low_rank->grad(), {24.5f, 35.5f, 29.5f});
  ExpectVecNear(inner->grad(), {22.0f, 26.0f, 30.0f, 2.5f, 9.5f, -0.5f});
}

TEST_P(TensorViewTest, SplitMixedDtypeBackward) {
  auto x =
      MakeTensor({1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, {2, 5}, GetDevice(), true);
  auto x_bf16 = std::make_shared<Tensor>(x->To(DataType::kBFLOAT16));
  auto split_fn =
      std::make_shared<autograd::Split>(std::vector<int64_t>{2, 3}, 1);
  auto chunks = split_fn->Apply({x_bf16});
  ASSERT_EQ(chunks.size(), 2U);

  auto g0_bf16 = std::make_shared<Tensor>(
      MakeTensor({1, 2, 3, 4}, {2, 2}, GetDevice())->To(DataType::kBFLOAT16));
  auto g1_fp32 = MakeTensor({5, 6, 7, 8, 9, 10}, {2, 3}, GetDevice());
  auto grads = split_fn->Backward({g0_bf16, g1_fp32});
  ASSERT_EQ(grads.size(), 1U);
  EXPECT_EQ(grads[0]->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(grads[0]->Dims(), (std::vector<int64_t>{2, 5}));
  ExpectVecNear(grads[0], {1, 2, 5, 6, 7, 3, 4, 8, 9, 10}, 5e-2f);
}

TEST_P(TensorViewTest, ElementwiseOneSidedRequiresGradAndBroadcastBackward) {
  // 1) a needs grad, b frozen (same shape) for Add, Sub, Mul
  auto a1 = MakeTensor({1, 2, 3, 4, 5, 6}, {2, 3}, GetDevice(), true);
  auto b1 = MakeTensor({2, 3, 4, 5, 6, 7}, {2, 3}, GetDevice(), false);
  auto y1 = ((a1 + b1) - b1) * b1;
  y1->Sum(1, false)->Sum(0, false)->Backward();
  ExpectVecNear(a1->grad(), {2, 3, 4, 5, 6, 7});
  EXPECT_EQ(b1->grad(), nullptr);

  // 2) a frozen, b needs grad (same shape for Sub & Mul)
  auto a2 = MakeTensor({2, -1, 4, 0.5f, -2, 3}, {2, 3}, GetDevice(), false);
  auto b2 = MakeTensor({1, 2, 3, 4, 5, 6}, {2, 3}, GetDevice(), true);
  auto y2 = (a2 - b2) * a2;
  y2->Sum(1, false)->Sum(0, false)->Backward();
  // d((a - b) * a)/db = -a
  ExpectVecNear(b2->grad(), {-2, 1, -4, -0.5f, 2, -3});
  EXPECT_EQ(a2->grad(), nullptr);

  // 3) Mul broadcast when only b (smaller) or a (larger) needs grad
  auto big = MakeTensor({1, 2, 3, 4, 5, 6}, {2, 3}, GetDevice(), false);
  auto small = MakeTensor({0.5f, 1.5f, 2.5f}, {1, 3}, GetDevice(), true);
  auto yb = (big * small)->Sum(1, false)->Sum(0, false);
  yb->Backward();
  ExpectVecNear(small->grad(), {5.0f, 7.0f, 9.0f});
  EXPECT_EQ(big->grad(), nullptr);

  // 4) Sibling multi-consumer Add safety check (x + x + frozen)
  auto x = MakeTensor({1, 2, 3, 4}, {2, 2}, GetDevice(), true);
  auto c = MakeTensor({10, 20, 30, 40}, {2, 2}, GetDevice(), false);
  auto z = (x + x) + c;
  z->Sum(1, false)->Sum(0, false)->Backward();
  ExpectVecNear(x->grad(), {2, 2, 2, 2});
}

TEST_P(TensorViewTest, ScaledDotProductAttentionGqaParity) {
  auto &fb = FeedbackManager::Instance();
  fb.Reset();

  // q: [B=2, H_q=4, T=5, D=8], k/v: [B=2, H_kv=2, T=5, D=8]
  std::vector<float> q_vals(2 * 4 * 5 * 8);
  std::vector<float> kv_vals(2 * 2 * 5 * 8);
  for (size_t i = 0; i < q_vals.size(); ++i) {
    q_vals[i] = 0.05f * static_cast<float>(static_cast<int>(i % 11) - 5);
  }
  for (size_t i = 0; i < kv_vals.size(); ++i) {
    kv_vals[i] = 0.06f * static_cast<float>(static_cast<int>(i % 9) - 4);
  }
  std::vector<float> mask_vals(5 * 5, 0.0f);
  for (int i = 0; i < 5; ++i) {
    for (int j = 0; j < 5; ++j) {
      if (j > i) {
        mask_vals[i * 5 + j] = 1.0f;
      }
    }
  }

  auto q = MakeTensor(q_vals, {2, 4, 5, 8}, GetDevice(), true);
  auto k = MakeTensor(kv_vals, {2, 2, 5, 8}, GetDevice(), true);
  auto v = MakeTensor(kv_vals, {2, 2, 5, 8}, GetDevice(), true);
  auto mask = MakeTensor(mask_vals, {1, 1, 5, 5}, GetDevice(), false);
  auto out = ScaledDotProductAttention(q, k, v, 2, mask);
  auto loss = out->Sum(3, false)->Sum(2, false)->Sum(1, false)->Sum(0, false);
  loss->Backward();

  // Reference using explicit RepeatKVHeads
  auto q_ref = MakeTensor(q_vals, {2, 4, 5, 8}, GetDevice(), true);
  auto k_ref = MakeTensor(kv_vals, {2, 2, 5, 8}, GetDevice(), true);
  auto v_ref = MakeTensor(kv_vals, {2, 2, 5, 8}, GetDevice(), true);
  auto k_rep = RepeatKVHeads(k_ref, 2);
  auto v_rep = RepeatKVHeads(v_ref, 2);
  auto scores_ref = q_ref->Matmul(k_rep->Transpose(-2, -1)) *
                    static_cast<float>(1.0 / std::sqrt(8.0));
  scores_ref =
      scores_ref->MaskedFill(mask, std::numeric_limits<float>::lowest());
  auto out_ref = nn::function::Softmax(scores_ref, -1)->Matmul(v_rep);
  auto loss_ref =
      out_ref->Sum(3, false)->Sum(2, false)->Sum(1, false)->Sum(0, false);
  loss_ref->Backward();

  {
    SCOPED_TRACE("out");
    ExpectVecNear(out, ToHostVector(out_ref), 1e-4f);
  }
  {
    SCOPED_TRACE("q_grad");
    ExpectVecNear(q->grad(), ToHostVector(q_ref->grad()), 1e-4f);
  }
  {
    SCOPED_TRACE("k_grad");
    ExpectVecNear(k->grad(), ToHostVector(k_ref->grad()), 1e-4f);
  }
  {
    SCOPED_TRACE("v_grad");
    ExpectVecNear(v->grad(), ToHostVector(v_ref->grad()), 1e-4f);
  }

  if (!GetDevice().IsCPU()) {
    EXPECT_EQ(fb.GetStatusCount(StrideSupportStatus::kFallbackContiguous,
                                "MatmulForward"),
              0U);
  }
}

TEST_P(TensorViewTest, StackBackwardStridedAndZeroCopy) {
  auto &fb = FeedbackManager::Instance();
  fb.Reset();

  auto a = MakeTensor({1, 2, 3, 4, 5, 6}, {2, 3}, GetDevice(), true);
  auto b = MakeTensor({10, 20, 30, 40, 50, 60}, {2, 3}, GetDevice(), true);
  auto weight = MakeTensor({1, -1, 2, -2, 0.5f, 1.5f, 3, 0, -1, 2, 1, -0.5f},
                           {3, 2, 2}, GetDevice(), false);
  // Transposing stacked [2, 3, 2] -> [3, 2, 2] exercises non-contiguous
  // grad_output flowing into Stack::Backward.
  auto stacked = nn::function::Stack({a, b}, -1)->Transpose(0, 1);
  auto loss = (stacked * weight)->Sum(2, false)->Sum(1, false)->Sum(0, false);
  loss->Backward();

  // weight[:, :, 0] ([3, 2]) transposed back to [2, 3]:
  // row0: [1, 0.5, -1], row1: [2, 3, 1]
  // weight[:, :, 1] ([3, 2]) transposed back to [2, 3]:
  // row0: [-1, 1.5, 2], row1: [-2, 0, -0.5]
  ExpectVecNear(a->grad(), {1.0f, 0.5f, -1.0f, 2.0f, 3.0f, 1.0f});
  ExpectVecNear(b->grad(), {-1.0f, 1.5f, 2.0f, -2.0f, 0.0f, -0.5f});

  if (GetDevice().IsCPU()) {
    EXPECT_GT(fb.GetStatusCount(StrideSupportStatus::kMetadataZeroCopy,
                                "StackBackward"),
              0U);
    EXPECT_EQ(fb.GetStatusCount(StrideSupportStatus::kFallbackContiguous,
                                "StackBackward"),
              0U);
  }
}

TEST_P(TensorViewTest, OutputLayoutAwareMatmulAndBroadcastReductionAutograd) {
  auto &fb = FeedbackManager::Instance();
  fb.Reset();

  // Shapes: B=2, KV=2, n_rep=2, T=4, D=6 (exercises broadcast-reducing
  // Output-Layout-Aware Matmul forward & backward).
  const int64_t B = 2, KV = 2, n_rep = 2, H = KV * n_rep, T = 4, D = 6;
  std::vector<float> a_vals(B * T * H * D);
  std::vector<float> b_vals(B * T * KV * D);
  std::vector<float> w_vals(B * T * H * T);
  for (size_t i = 0; i < a_vals.size(); ++i) {
    a_vals[i] = static_cast<float>((static_cast<int>(i * 7) % 13) - 6) * 0.1f;
  }
  for (size_t i = 0; i < b_vals.size(); ++i) {
    b_vals[i] = static_cast<float>((static_cast<int>(i * 5) % 11) - 5) * 0.1f;
  }
  for (size_t i = 0; i < w_vals.size(); ++i) {
    w_vals[i] = static_cast<float>((static_cast<int>(i * 3) % 9) - 4) * 0.1f;
  }

  // Broadcast Matmul with Output-Layout-Aware physical perm {0, 3, 1, 2, 4}
  auto q_phys = MakeTensor(a_vals, {B, T, H, D}, GetDevice(), true);
  auto k_phys = MakeTensor(b_vals, {B, T, KV, D}, GetDevice(), true);
  auto w = MakeTensor(w_vals, {B, T, H, T}, GetDevice(), false);

  auto q_5d = q_phys->Transpose(1, 2)->View({B, KV, n_rep, T, D});
  auto kt_5d = k_phys->Transpose(1, 2)->Transpose(-2, -1)->Unsqueeze(2);
  auto out_5d =
      std::make_shared<autograd::Matmul>(std::vector<int64_t>{0, 3, 1, 2, 4})
          ->Apply({q_5d, kt_5d})[0];
  auto out_bthd = out_5d->View({B, H, T, T})->Transpose(1, 2);
  auto loss = (out_bthd * w)
                  ->Sum(3, false)
                  ->Sum(2, false)
                  ->Sum(1, false)
                  ->Sum(0, false);
  loss->Backward();

  // Reference using explicit Expand
  auto q_ref = MakeTensor(a_vals, {B, T, H, D}, GetDevice(), true);
  auto k_ref = MakeTensor(b_vals, {B, T, KV, D}, GetDevice(), true);
  auto q_ref_5d = q_ref->Transpose(1, 2)->View({B, KV, n_rep, T, D});
  auto kt_ref_5d =
      k_ref->Transpose(1, 2)->Transpose(-2, -1)->Unsqueeze(2)->Expand(
          {B, KV, n_rep, D, T});
  auto out_ref =
      q_ref_5d->Matmul(kt_ref_5d)->View({B, H, T, T})->Transpose(1, 2);
  auto loss_ref =
      (out_ref * w)->Sum(3, false)->Sum(2, false)->Sum(1, false)->Sum(0, false);
  loss_ref->Backward();

  ExpectVecNear(out_bthd->Contiguous(), ToHostVector(out_ref->Contiguous()),
                1e-4f);
  ExpectVecNear(q_phys->grad(), ToHostVector(q_ref->grad()), 1e-4f);
  ExpectVecNear(k_phys->grad(), ToHostVector(k_ref->grad()), 1e-4f);
}

TEST_P(TensorViewTest, AdaptiveGemmPlannerAndLayoutPreservingCast) {
  // Adaptive planner crossover: small batch (BS=4) prefers folded path to
  // avoid launch overhead; large batch (BS=80) prefers direct strided output.
  EXPECT_FALSE(core::ShouldUseDirectStridedAttention(
      /*batch_size=*/4, /*num_kv_heads=*/8, /*n_rep=*/4, /*seq_q=*/64,
      /*seq_k=*/64, /*head_dim=*/64, DataType::kBFLOAT16));
  EXPECT_TRUE(core::ShouldUseDirectStridedAttention(
      /*batch_size=*/80, /*num_kv_heads=*/8, /*n_rep=*/4, /*seq_q=*/64,
      /*seq_k=*/64, /*head_dim=*/64, DataType::kBFLOAT16));
  EXPECT_TRUE(core::ShouldUseDirectStridedAttention(
      /*batch_size=*/80, /*num_kv_heads=*/12, /*n_rep=*/1, /*seq_q=*/64,
      /*seq_k=*/64, /*head_dim=*/64, DataType::kBFLOAT16));

  // Layout-preserving compact-permutation Cast on PrivateUse1
  auto &fb = FeedbackManager::Instance();
  fb.Reset();
  std::vector<float> vals(2 * 3 * 4);
  for (size_t i = 0; i < vals.size(); ++i) {
    vals[i] = static_cast<float>(i) * 0.25f - 2.0f;
  }
  auto base = MakeTensor(vals, {2, 3, 4}, GetDevice(), false);
  auto perm = base->Transpose(1, 2);  // [2, 4, 3], compact permutation
  ASSERT_FALSE(perm->IsContiguous());

  auto casted = std::make_shared<Tensor>(perm->To(DataType::kBFLOAT16));
  auto roundtrip = std::make_shared<Tensor>(casted->To(DataType::kFLOAT32));
  ExpectVecNear(roundtrip->Contiguous(), ToHostVector(perm->Contiguous()),
                1e-2f);
  if (GetDevice().type() == Device::DeviceType::kPrivateUse1) {
    EXPECT_EQ(casted->Strides(), perm->Strides());
    EXPECT_EQ(
        fb.GetStatusCount(StrideSupportStatus::kFallbackContiguous, "Cast"),
        0U);
  }
}

TEST_P(TensorViewTest, BroadcastCoalescingMulBackwardAndRotaryAutogradParity) {
  // 1. Trailing-broadcast MulBackward ([B, T, N] * [B, T, 1]) exercising 3D->2D
  // coalescing and GEMM-reduced backward on PrivateUse1.
  const int64_t B = 2, T = 4, N = 64;
  std::vector<float> x_vals(B * T * N);
  std::vector<float> r_vals(B * T);
  std::vector<float> w_vals(B * T * N);
  for (size_t i = 0; i < x_vals.size(); ++i) {
    x_vals[i] = static_cast<float>((static_cast<int>(i * 7) % 19) - 9) * 0.1f;
    w_vals[i] = static_cast<float>((static_cast<int>(i * 11) % 13) - 6) * 0.1f;
  }
  for (size_t i = 0; i < r_vals.size(); ++i) {
    r_vals[i] = 0.5f + 0.1f * static_cast<float>(i);
  }
  auto x = MakeTensor(x_vals, {B, T, N}, GetDevice(), true);
  auto r = MakeTensor(r_vals, {B, T, 1}, GetDevice(), true);
  auto w = MakeTensor(w_vals, {B, T, N}, GetDevice(), false);
  auto y = x * r;
  auto loss = (y * w)->Sum(2, false)->Sum(1, false)->Sum(0, false);
  loss->Backward();

  std::vector<float> exp_dx(B * T * N, 0.0f);
  std::vector<float> exp_dr(B * T, 0.0f);
  for (int64_t m = 0; m < B * T; ++m) {
    float acc = 0.0f;
    for (int64_t n = 0; n < N; ++n) {
      const size_t idx = static_cast<size_t>(m * N + n);
      exp_dx[idx] = w_vals[idx] * r_vals[m];
      acc += w_vals[idx] * x_vals[idx];
    }
    exp_dr[m] = acc;
  }
  ExpectVecNear(x->grad(), exp_dx, 1e-3f);
  ExpectVecNear(r->grad(), exp_dr, 1e-3f);

  // 2. ApplyRotaryEmbedding forward + backward parity (interleaved & split)
  const int64_t H = 4, KV = 2, D = 8;
  auto freqs = PrecomputeFreqsCis(D, T, 10000.0f, false, GetDevice());
  std::vector<float> q_vals(B * T * H * D);
  std::vector<float> k_vals(B * T * KV * D);
  std::vector<float> gq_vals(B * T * H * D);
  std::vector<float> gk_vals(B * T * KV * D);
  for (size_t i = 0; i < q_vals.size(); ++i) {
    q_vals[i] = static_cast<float>((static_cast<int>(i * 5) % 17) - 8) * 0.1f;
    gq_vals[i] = static_cast<float>((static_cast<int>(i * 3) % 11) - 5) * 0.1f;
  }
  for (size_t i = 0; i < k_vals.size(); ++i) {
    k_vals[i] = static_cast<float>((static_cast<int>(i * 7) % 15) - 7) * 0.1f;
    gk_vals[i] = static_cast<float>((static_cast<int>(i * 9) % 13) - 6) * 0.1f;
  }
  for (bool interleaved : {true, false}) {
    auto q = MakeTensor(q_vals, {B, T, H, D}, GetDevice(), true);
    auto k = MakeTensor(k_vals, {B, T, KV, D}, GetDevice(), true);
    auto gq = MakeTensor(gq_vals, {B, T, H, D}, GetDevice(), false);
    auto gk = MakeTensor(gk_vals, {B, T, KV, D}, GetDevice(), false);
    auto [rq, rk] = ApplyRotaryEmbedding(q, k, freqs, interleaved);
    auto rloss =
        (rq * gq)->Sum(3, false)->Sum(2, false)->Sum(1, false)->Sum(0, false) +
        (rk * gk)->Sum(3, false)->Sum(2, false)->Sum(1, false)->Sum(0, false);
    rloss->Backward();

    // CPU reference via explicit decomposed formula
    auto q_cpu = MakeTensor(q_vals, {B, T, H, D}, Device(), true);
    auto k_cpu = MakeTensor(k_vals, {B, T, KV, D}, Device(), true);
    auto gq_cpu = MakeTensor(gq_vals, {B, T, H, D}, Device(), false);
    auto gk_cpu = MakeTensor(gk_vals, {B, T, KV, D}, Device(), false);
    auto freqs_cpu = PrecomputeFreqsCis(D, T, 10000.0f, false, Device());
    auto [rq_ref, rk_ref] =
        ApplyRotaryEmbedding(q_cpu, k_cpu, freqs_cpu, interleaved);
    auto rloss_ref = (rq_ref * gq_cpu)
                         ->Sum(3, false)
                         ->Sum(2, false)
                         ->Sum(1, false)
                         ->Sum(0, false) +
                     (rk_ref * gk_cpu)
                         ->Sum(3, false)
                         ->Sum(2, false)
                         ->Sum(1, false)
                         ->Sum(0, false);
    rloss_ref->Backward();

    ExpectVecNear(rq, ToHostVector(rq_ref), 1e-4f);
    ExpectVecNear(rk, ToHostVector(rk_ref), 1e-4f);
    ExpectVecNear(q->grad(), ToHostVector(q_cpu->grad()), 1e-4f);
    ExpectVecNear(k->grad(), ToHostVector(k_cpu->grad()), 1e-4f);
  }
}

TEST_P(TensorViewTest, StorageVersionLazyZeroGradAndDestinationAwareSplit) {
  // 1. StorageImpl version increments on Fill, CopyFrom, and Adam::Step.
  auto p = MakeTensor({1.0f, -2.0f, 3.0f, -4.0f}, {2, 2}, GetDevice(), true);
  const uint64_t v0 = p->Storage()->Version();
  p->Fill(2.0f);
  EXPECT_GT(p->Storage()->Version(), v0);
  const uint64_t v1 = p->Storage()->Version();
  auto src = MakeTensor({0.5f, 1.5f, -0.5f, 2.5f}, {2, 2}, GetDevice(), false);
  p->CopyFrom(*src);
  EXPECT_GT(p->Storage()->Version(), v1);

  // 2. Lazy ZeroGrad(false) defers Fill(0), materializes on external grad()
  // read, and preserves pinned alias buffers when aliased externally.
  auto loss1 = (p * p)->Sum(1, false)->Sum(0, false);
  loss1->Backward();
  auto pinned_grad = p->grad();
  const void *pinned_ptr = pinned_grad->DataPtr();
  p->ZeroGrad(/*set_to_none=*/false);
  EXPECT_TRUE(p->IsGradZero());
  // External inspection materializes exact zeros in-place.
  ExpectVecNear(p->grad(), {0.0f, 0.0f, 0.0f, 0.0f}, 1e-6f);
  EXPECT_FALSE(p->IsGradZero());
  EXPECT_EQ(p->grad()->DataPtr(), pinned_ptr);

  // Second backward after lazy ZeroGrad with pinned alias keeps buffer address
  // and computes exact gradient 2*p.
  p->ZeroGrad(/*set_to_none=*/false);
  auto loss2 = (p * p)->Sum(1, false)->Sum(0, false);
  loss2->Backward();
  EXPECT_EQ(p->grad()->DataPtr(), pinned_ptr);
  ExpectVecNear(p->grad(), {1.0f, 3.0f, -1.0f, 5.0f}, 1e-5f);

  // Release external pin so lazy ZeroGrad + unique steal path executes cleanly.
  pinned_grad.reset();
  p->ZeroGrad(/*set_to_none=*/false);
  auto loss3 = (p * 3.0f)->Sum(1, false)->Sum(0, false);
  loss3->Backward();
  ExpectVecNear(p->grad(), {3.0f, 3.0f, 3.0f, 3.0f}, 1e-5f);

  const uint64_t v_before_adam = p->Storage()->Version();
  optimizers::Adam opt({p}, 1e-2f);
  opt.Step();
  EXPECT_GT(p->Storage()->Version(), v_before_adam);

  // 3. Destination-Aware Split::Backward (Part A: Split -> View -> Transpose ->
  // Matmul, all chunks direct-written into SharedGradDestination).
  const int64_t B = 2, T = 4, H = 2, D = 4;
  const int64_t C = H * D;
  std::vector<float> x_vals(B * T * C);
  std::vector<float> w_vals(3 * C * C);
  std::vector<float> gw_vals(B * T * C);
  for (size_t i = 0; i < x_vals.size(); ++i) {
    x_vals[i] = static_cast<float>((static_cast<int>(i * 7) % 13) - 6) * 0.1f;
    gw_vals[i] = static_cast<float>((static_cast<int>(i * 5) % 11) - 5) * 0.1f;
  }
  for (size_t i = 0; i < w_vals.size(); ++i) {
    w_vals[i] = static_cast<float>((static_cast<int>(i * 3) % 17) - 8) * 0.05f;
  }

  FeedbackManager::Instance().Reset();
  auto x = MakeTensor(x_vals, {B, T, C}, GetDevice(), true);
  auto w = MakeTensor(w_vals, {3 * C, C}, GetDevice(), true);
  auto gw = MakeTensor(gw_vals, {B, T, C}, GetDevice(), false);
  auto qkv = std::make_shared<autograd::Linear>()->Apply({x, w})[0];
  auto chunks = qkv->Split(std::vector<int64_t>{C, C, C}, 2);
  auto q = chunks[0]->View({B, T, H, D})->Transpose(1, 2);
  auto k = chunks[1]->View({B, T, H, D})->Transpose(1, 2);
  auto v = chunks[2]->View({B, T, H, D})->Transpose(1, 2);
  auto att = nn::function::Softmax(q->Matmul(k->Transpose(-2, -1)), -1);
  auto y = att->Matmul(v)->Transpose(1, 2)->Reshape({B, T, C});
  auto loss = (y * gw)->Sum(2, false)->Sum(1, false)->Sum(0, false);
  loss->Backward();
  if (GetDevice().type() != Device::DeviceType::kCPU) {
    EXPECT_GE(FeedbackManager::Instance().GetStatusCount(
                  StrideSupportStatus::kMetadataZeroCopy,
                  "SplitBackward(DestinationAware)"),
              1u);
  }

  // CPU reference
  auto x_ref = MakeTensor(x_vals, {B, T, C}, Device(), true);
  auto w_ref = MakeTensor(w_vals, {3 * C, C}, Device(), true);
  auto gw_ref = MakeTensor(gw_vals, {B, T, C}, Device(), false);
  auto qkv_ref = std::make_shared<autograd::Linear>()->Apply({x_ref, w_ref})[0];
  auto ch_ref = qkv_ref->Split(std::vector<int64_t>{C, C, C}, 2);
  auto q_ref = ch_ref[0]->Contiguous()->View({B, T, H, D})->Transpose(1, 2);
  auto k_ref = ch_ref[1]->Contiguous()->View({B, T, H, D})->Transpose(1, 2);
  auto v_ref = ch_ref[2]->Contiguous()->View({B, T, H, D})->Transpose(1, 2);
  auto att_ref =
      nn::function::Softmax(q_ref->Matmul(k_ref->Transpose(-2, -1)), -1);
  auto y_ref =
      att_ref->Matmul(v_ref)->Transpose(1, 2)->Contiguous()->View({B, T, C});
  auto loss_ref = (y_ref * gw_ref)->Sum(2, false)->Sum(1, false)->Sum(0, false);
  loss_ref->Backward();

  ExpectVecNear(y, ToHostVector(y_ref), 1e-4f);
  ExpectVecNear(x->grad(), ToHostVector(x_ref->grad()), 1e-4f);
  ExpectVecNear(w->grad(), ToHostVector(w_ref->grad()), 1e-4f);

  // 4. Part B: Split -> Linear fused chunked backward (no-dgrad input leaf ->
  // always profitable on accelerator).
  auto x_ng = MakeTensor(x_vals, {B, T, C}, GetDevice(), false);
  auto w_b = MakeTensor(w_vals, {3 * C, C}, GetDevice(), true);
  auto qkv_b = std::make_shared<autograd::Linear>()->Apply({x_ng, w_b})[0];
  auto ch_b = qkv_b->Split(std::vector<int64_t>{C, C, C}, 2);
  auto l_b =
      (ch_b[0] * gw)->Sum(2, false)->Sum(1, false)->Sum(0, false) +
      (ch_b[1] * gw * 2.0f)->Sum(2, false)->Sum(1, false)->Sum(0, false) +
      (ch_b[2] * gw * -0.5f)->Sum(2, false)->Sum(1, false)->Sum(0, false);
  l_b->Backward();

  auto x_ng_ref = MakeTensor(x_vals, {B, T, C}, Device(), false);
  auto w_b_ref = MakeTensor(w_vals, {3 * C, C}, Device(), true);
  auto qkv_b_ref =
      std::make_shared<autograd::Linear>()->Apply({x_ng_ref, w_b_ref})[0];
  auto ch_b_ref = qkv_b_ref->Split(std::vector<int64_t>{C, C, C}, 2);
  auto l_b_ref =
      (ch_b_ref[0] * gw_ref)->Sum(2, false)->Sum(1, false)->Sum(0, false) +
      (ch_b_ref[1] * gw_ref * 2.0f)
          ->Sum(2, false)
          ->Sum(1, false)
          ->Sum(0, false) +
      (ch_b_ref[2] * gw_ref * -0.5f)
          ->Sum(2, false)
          ->Sum(1, false)
          ->Sum(0, false);
  l_b_ref->Backward();
  ExpectVecNear(w_b->grad(), ToHostVector(w_b_ref->grad()), 1e-4f);
}

TEST_P(TensorViewTest, AnalyticBlasRMSNormAutogradParity) {
  const int64_t B = 2, T = 4, N = 64;
  std::vector<float> x_vals(B * T * N);
  std::vector<float> w_vals(N);
  std::vector<float> g_vals(B * T * N);
  for (size_t i = 0; i < x_vals.size(); ++i) {
    x_vals[i] = static_cast<float>((static_cast<int>(i * 11) % 23) - 11) * 0.1f;
    g_vals[i] = static_cast<float>((static_cast<int>(i * 7) % 19) - 9) * 0.1f;
  }
  for (size_t i = 0; i < w_vals.size(); ++i) {
    w_vals[i] = 0.8f + static_cast<float>(i % 7) * 0.05f;
  }

  auto x = MakeTensor(x_vals, {B, T, N}, GetDevice(), true);
  auto w = MakeTensor(w_vals, {N}, GetDevice(), true);
  auto g = MakeTensor(g_vals, {B, T, N}, GetDevice(), false);
  auto out = std::make_shared<autograd::RMSNorm>(1e-5f)->Apply({x, w})[0];
  auto loss = (out * g)->Sum(2, false)->Sum(1, false)->Sum(0, false);
  loss->Backward();

  // Reference via explicit decomposed autograd graph on CPU.
  auto x_ref = MakeTensor(x_vals, {B, T, N}, Device(), true);
  auto w_ref = MakeTensor(w_vals, {N}, Device(), true);
  auto g_ref = MakeTensor(g_vals, {B, T, N}, Device(), false);
  auto norm_ref =
      x_ref *
      nn::function::Rsqrt(
          nn::function::Mean(nn::function::Pow(x_ref, 2), -1, true) + 1e-5f);
  auto out_ref = norm_ref * w_ref;
  auto loss_ref =
      (out_ref * g_ref)->Sum(2, false)->Sum(1, false)->Sum(0, false);
  loss_ref->Backward();

  ExpectVecNear(out, ToHostVector(out_ref), 1e-4f);
  ExpectVecNear(x->grad(), ToHostVector(x_ref->grad()), 1e-4f);
  ExpectVecNear(w->grad(), ToHostVector(w_ref->grad()), 1e-4f);
}

TEST_P(TensorViewTest, CompactPermutationOpsGemmPlanCacheAndFeedbackV2) {
  std::vector<float> a_vals(24), b_vals(24);
  for (size_t i = 0; i < 24; ++i) {
    a_vals[i] = static_cast<float>(static_cast<int>(i) - 10) * 0.15f;
    b_vals[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.2f;
  }
  auto a = MakeTensor(a_vals, {2, 3, 4}, GetDevice(), false);
  auto b = MakeTensor(b_vals, {2, 3, 4}, GetDevice(), false);
  auto a_t =
      a->Transpose(0, 1);  // [3, 2, 4] compact permutation, inner stride 1
  auto b_t = b->Transpose(0, 1);
  EXPECT_TRUE(a_t->Impl()->IsCompactPermutation());
  EXPECT_TRUE(a_t->Impl()->IsInnerContiguousCompactPermutation(-1));
  EXPECT_FALSE(a_t->Impl()->IsInnerContiguousCompactPermutation(0));

  FeedbackManager::Instance().Reset();
  auto neg_t = -a_t;
  auto scaled_t = a_t * 2.5f;
  auto sum_bin_t = a_t + b_t;
  auto sm_t = nn::function::Softmax(a_t, -1);
  auto mean_t = nn::function::Mean(a_t, -1, false);
  auto sum_t = a_t->Sum(-1, true);
  // All compact-permutation ops must run with zero contiguous fallbacks!
  EXPECT_EQ(FeedbackManager::Instance().GetFallbackCount(), 0u);
  if (GetDevice().type() == Device::DeviceType::kPrivateUse1) {
    EXPECT_EQ(neg_t->Strides(), a_t->Strides());
    EXPECT_EQ(scaled_t->Strides(), a_t->Strides());
    EXPECT_EQ(sum_bin_t->Strides(), a_t->Strides());
    EXPECT_EQ(sm_t->Strides(), a_t->Strides());
  }

  auto a_ref = MakeTensor(a_vals, {2, 3, 4}, Device(), false)
                   ->Transpose(0, 1)
                   ->Contiguous();
  auto b_ref = MakeTensor(b_vals, {2, 3, 4}, Device(), false)
                   ->Transpose(0, 1)
                   ->Contiguous();
  ExpectVecNear(neg_t, ToHostVector(-a_ref), 1e-5f);
  ExpectVecNear(scaled_t, ToHostVector(a_ref * 2.5f), 1e-5f);
  ExpectVecNear(sum_bin_t, ToHostVector(a_ref + b_ref), 1e-5f);
  ExpectVecNear(sm_t, ToHostVector(nn::function::Softmax(a_ref, -1)), 1e-5f);
  ExpectVecNear(mean_t, ToHostVector(nn::function::Mean(a_ref, -1, false)),
                1e-5f);
  ExpectVecNear(sum_t, ToHostVector(a_ref->Sum(-1, true)), 1e-5f);

  // Verify GEMM plan cache & general PlanMatmulExecution.
  core::ClearGemmPlanCache();
  auto q = MakeTensor(std::vector<float>(2 * 4 * 2 * 4, 0.1f), {2, 4, 2, 4},
                      GetDevice(), false)
               ->Transpose(1, 2);
  auto k = MakeTensor(std::vector<float>(2 * 4 * 2 * 4, 0.1f), {2, 4, 2, 4},
                      GetDevice(), false)
               ->Transpose(1, 2)
               ->Transpose(-2, -1);
  const auto out_dims = std::vector<int64_t>{2, 2, 4, 4};
  const auto out_strides = TensorImpl::ComputeContiguousStrides(out_dims);
  auto dec1 = core::PlanMatmulExecution(*q, *k, out_dims, out_strides,
                                        DataType::kFLOAT32);
  auto dec2 = core::PlanMatmulExecution(*q, *k, out_dims, out_strides,
                                        DataType::kFLOAT32);
  EXPECT_EQ(dec1.strategy, dec2.strategy);
  EXPECT_GE(core::GetGemmPlanCacheStats().hits, 1u);

  // Verify FeedbackManager v2 byte tracking and version-guarded materialization
  // reuse cache (hit on repeat, invalidated on in-place mutation).
  if (GetDevice().type() != Device::DeviceType::kCPU) {
    FeedbackManager::Instance().Reset();
    auto slice_view = a->Slice(2, 0, 2, 1);  // non-contiguous non-compact view
    auto m1 = FeedbackManager::Instance().EnsureContiguous(
        slice_view, "TestMatCache", "input",
        FallbackReason::kBackendUnsupportedLayout, "first mat");
    EXPECT_EQ(FeedbackManager::Instance().GetFallbackCount("TestMatCache"), 1u);
    EXPECT_GT(FeedbackManager::Instance().GetTotalFallbackBytes(), 0u);
    auto m2 = FeedbackManager::Instance().EnsureContiguous(
        slice_view, "TestMatCache", "input",
        FallbackReason::kBackendUnsupportedLayout, "second mat");
    EXPECT_EQ(FeedbackManager::Instance().GetMaterializationCacheHits(), 1u);
    EXPECT_EQ(m1->DataPtr(), m2->DataPtr());

    // Mutate underlying storage -> version bumps -> cache must miss & refresh.
    a->Fill(5.0f);
    auto m3 = FeedbackManager::Instance().EnsureContiguous(
        slice_view, "TestMatCache", "input",
        FallbackReason::kBackendUnsupportedLayout, "post-mutation mat");
    EXPECT_EQ(FeedbackManager::Instance().GetFallbackCount("TestMatCache"), 2u);
    ExpectVecNear(m3, std::vector<float>(12, 5.0f), 1e-5f);
  }
}

INFINI_TRAIN_REGISTER_TEST(TensorViewTest);
