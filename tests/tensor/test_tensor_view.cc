#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/core/gemm_stride_helper.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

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
  ExpectVecNear(reshaped,
                {0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11,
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
  auto prod = neg_a * tr_b;               // [[-2, -6], [-18, -28]]
  auto reduced = prod->Sum(1, false);     // [-8, -46]
  auto loss = reduced->Mean(0, false);    // -27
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
  auto ln_raw = MakeTensor(
      {1, 2, 3, 9, 4, 5, 6, 9, 7, 8, 9, 9, 10, 11, 12, 9},
      {2, 2, 4}, GetDevice(), true);
  auto ln_in = ln_raw->Slice(2, 0, 3);  // [2, 2, 3], stride [8, 4, 1]
  auto wb_raw = MakeTensor({1.0f, 2.0f, 0.5f, 99.0f}, {4}, GetDevice(), true);
  auto ln_w = wb_raw->Slice(0, 0, 3);
  auto ln_b = wb_raw->Slice(0, 1, 4);   // shifted storage_offset = 1
  auto ln_out =
      std::make_shared<autograd::LayerNorm>(1e-5f)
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
  // K was [2, 2, 3] (contiguous) -> K->Transpose(1, 2) has uniform batch stride.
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
  auto a_exp = MakeTensor({1, 2, 3, 4}, {1, 2, 2}, GetDevice(), true)
                   ->Expand({2, 2, 2});
  auto b_batched = MakeTensor({1, 0, 0, 1, 2, 0, 0, 2}, {2, 2, 2}, GetDevice());
  auto out_b = a_exp->Matmul(b_batched);
  ExpectVecNear(out_b, {1, 2, 3, 4, 2, 4, 6, 8}, 1e-4f);

  // 3) Linear with sliced strided input [2, 2, 4]->Slice(2, 0, 2) and
  // transposed weight [2, 3]->Transpose(0, 1) -> [3, 2].
  auto x_raw = MakeTensor({1, 2, 9, 9, 3, 4, 9, 9, 0, 1, 9, 9, 2, 0, 9, 9},
                          {2, 2, 4}, GetDevice(), true);
  auto x_slice = x_raw->Slice(2, 0, 2);  // [[1,2],[3,4]], [[0,1],[2,0]]
  auto w_base = MakeTensor({1, 0, 2, 1, 1, 0}, {2, 3}, GetDevice(), true);
  auto w_t = w_base->Transpose(0, 1);    // [3, 2]
  auto bias = MakeTensor({0.5f, -0.5f, 1.0f}, {3}, GetDevice(), true);
  auto lin_out =
      std::make_shared<autograd::Linear>()->Apply({x_slice, w_t, bias})[0];
  // x[0,0]=[1,2] * w_t^T (=w_base=[[1,0,2],[1,1,0]]):
  // -> [1*1+2*1+0.5=3.5, 1*0+2*1-0.5=1.5, 1*2+2*0+1=3.0]
  ExpectVecNear(lin_out,
                {3.5f, 1.5f, 3.0f, 7.5f, 3.5f, 7.0f,
                 1.5f, 0.5f, 1.0f, 2.5f, -0.5f, 5.0f},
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

  // Non-uniform batch stride after Permute({1, 0, 2, 3}) on 4D tensor
  // triggers GEMM fallback.
  std::vector<float> vals4d(16, 1.0f);
  auto perm = MakeTensor(vals4d, {2, 2, 2, 2}, GetDevice())
                  ->Permute({1, 0, 2, 3});
  if (!GetDevice().IsCPU()) {
    auto out = perm->Matmul(perm);
    EXPECT_GT(fb.GetStatusCount(StrideSupportStatus::kFallbackContiguous,
                                "MatmulForward"),
              0U);
    EXPECT_EQ(out->Dims(), (std::vector<int64_t>{2, 2, 2, 2}));
  }

  // Legacy toggle forces old contiguous copy path and produces identical values.
  fb.SetForceLegacyFallback(true);
  auto legacy_slice = base->Slice(2, 0, 1);
  EXPECT_GT(fb.GetStatusCount(StrideSupportStatus::kLegacyKernelFallback,
                                "SliceForward"),
            0U);
  ExpectVecNear(legacy_slice, {1, 3, 5, 7});
  fb.SetForceLegacyFallback(false);
}

INFINI_TRAIN_REGISTER_TEST(TensorViewTest);
