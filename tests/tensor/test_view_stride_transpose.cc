#include <stddef.h>
#include <stdint.h>

#include <exception>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/strided_feedback.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

namespace {
void ExpectTensorsClose(const std::shared_ptr<Tensor> &lhs,
                        const std::shared_ptr<Tensor> &rhs, float abs_error) {
  ASSERT_NE(lhs, nullptr);
  ASSERT_NE(rhs, nullptr);
  ASSERT_EQ(lhs->NumElements(), rhs->NumElements());
  autograd::NoGradGuard no_grad;
  auto lhs_cpu = lhs->Contiguous()->To(Device());
  auto rhs_cpu = rhs->Contiguous()->To(Device());
  const auto *lp = static_cast<const float *>(lhs_cpu.DataPtr());
  const auto *rp = static_cast<const float *>(rhs_cpu.DataPtr());
  for (size_t i = 0; i < lhs_cpu.NumElements(); ++i) {
    EXPECT_NEAR(lp[i], rp[i], abs_error) << "Mismatch at index " << i;
  }
}
}  // namespace

class ViewStrideTransposeTest : public infini_train::test::InfiniTrainTest {};

TEST_P(ViewStrideTransposeTest, ContiguousAndNonContiguousMetadata) {
  std::vector<float> vals(12);
  std::iota(vals.begin(), vals.end(), 0.0f);
  auto x = std::make_shared<Tensor>(vals.data(), std::vector<int64_t>{3, 4},
                                    DataType::kFLOAT32, GetDevice());
  EXPECT_TRUE(x->IsContiguous());
  EXPECT_EQ(x->Strides(), (std::vector<int64_t>{4, 1}));
  EXPECT_EQ(x->StorageOffset(), 0);

  // Zero-copy 2D transpose
  auto xt = x->Transpose(0, 1);
  EXPECT_EQ(xt->Dims(), (std::vector<int64_t>{4, 3}));
  EXPECT_EQ(xt->Strides(), (std::vector<int64_t>{1, 4}));
  EXPECT_EQ(xt->StorageOffset(), 0);
  EXPECT_FALSE(xt->IsContiguous());
  EXPECT_EQ(xt->DataPtr(), x->DataPtr());  // true zero-copy!

  // Contiguous materializes a new contiguous buffer with transposed logical
  // order
  auto xtc = xt->Contiguous();
  EXPECT_TRUE(xtc->IsContiguous());
  EXPECT_EQ(xtc->Strides(), (std::vector<int64_t>{3, 1}));
  EXPECT_NE(xtc->DataPtr(), x->DataPtr());
  test::ExpectTensorFloatEqual(xtc, {0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11});
}

TEST_P(ViewStrideTransposeTest, Transpose2D3D4DAndNegativeDims) {
  // 3D transpose with negative dims (-3, -1)
  std::vector<float> vals3(24);
  std::iota(vals3.begin(), vals3.end(), 0.0f);
  auto x3 =
      std::make_shared<Tensor>(vals3.data(), std::vector<int64_t>{2, 3, 4},
                               DataType::kFLOAT32, GetDevice());
  auto y3 = x3->Transpose(-3, -1);
  EXPECT_EQ(y3->Dims(), (std::vector<int64_t>{4, 3, 2}));
  EXPECT_EQ(y3->Strides(), (std::vector<int64_t>{1, 4, 12}));
  EXPECT_EQ(y3->DataPtr(), x3->DataPtr());
  EXPECT_FALSE(y3->IsContiguous());

  // Self transpose is a contiguous zero-copy no-op
  auto y_self = x3->Transpose(1, 1);
  EXPECT_TRUE(y_self->IsContiguous());
  EXPECT_EQ(y_self->Dims(), x3->Dims());
  EXPECT_EQ(y_self->Strides(), x3->Strides());
  EXPECT_EQ(y_self->DataPtr(), x3->DataPtr());

  // 4D attention layout transpose(1, 2) + chained transpose
  std::vector<float> vals4(2 * 3 * 4 * 5);
  std::iota(vals4.begin(), vals4.end(), 0.0f);
  auto x4 =
      std::make_shared<Tensor>(vals4.data(), std::vector<int64_t>{2, 3, 4, 5},
                               DataType::kFLOAT32, GetDevice());
  auto y4 = x4->Transpose(0, 2)->Transpose(1, 3);
  EXPECT_EQ(y4->Dims(), (std::vector<int64_t>{4, 5, 2, 3}));
  EXPECT_EQ(y4->Strides(), (std::vector<int64_t>{5, 1, 60, 20}));
  EXPECT_EQ(y4->DataPtr(), x4->DataPtr());

  // Out-of-range dim throws explicitly
  EXPECT_THROW(x3->Transpose(0, 5), std::out_of_range);
}

TEST_P(ViewStrideTransposeTest, ViewReshapeAndInvalidViewError) {
  std::vector<float> vals(2 * 3 * 4 * 5);
  std::iota(vals.begin(), vals.end(), 0.0f);
  auto x =
      std::make_shared<Tensor>(vals.data(), std::vector<int64_t>{2, 3, 4, 5},
                               DataType::kFLOAT32, GetDevice());

  // Valid non-contiguous view: transpose(0,1) -> (3,2,4,5) strides (20,60,5,1),
  // merging last two contiguous dims (4,5) into 20 must succeed zero-copy!
  auto xt = x->Transpose(0, 1);
  auto xv = xt->View({3, 2, 20});
  EXPECT_EQ(xv->Dims(), (std::vector<int64_t>{3, 2, 20}));
  EXPECT_EQ(xv->Strides(), (std::vector<int64_t>{20, 60, 1}));
  EXPECT_EQ(xv->DataPtr(), x->DataPtr());
  EXPECT_FALSE(xv->IsContiguous());

  // Invalid non-contiguous view must throw std::runtime_error
  auto x_bad = x->Transpose(1, 2);  // (2,4,3,5) strides (60,5,20,1)
  EXPECT_THROW(x_bad->View({2, 60}), std::runtime_error);

  // Reshape on non-contiguous incompatible tensor falls back to contiguous copy
  auto x_res = x_bad->Reshape({2, 60});
  EXPECT_TRUE(x_res->IsContiguous());
  EXPECT_EQ(x_res->Dims(), (std::vector<int64_t>{2, 60}));
  EXPECT_NE(x_res->DataPtr(), x->DataPtr());

  // Invalid stride / out-of-bounds view must throw explicitly
  EXPECT_THROW(Tensor(*x, 0, {2, 3}, {1000, 1}), std::out_of_range);
  EXPECT_THROW(Tensor(*x, 0, {2, 3}, {1}), std::invalid_argument);
}

TEST_P(ViewStrideTransposeTest, ZeroCopySliceStorageOffsetAndErrors) {
  std::vector<float> vals(4 * 5);
  std::iota(vals.begin(), vals.end(), 0.0f);
  auto x = std::make_shared<Tensor>(vals.data(), std::vector<int64_t>{4, 5},
                                    DataType::kFLOAT32, GetDevice());

  // Slice [1:4:2, 1:5:2] -> shape (2, 2), strides (10, 2), storage_offset = 6
  auto s = x->Slice({1, 1}, {4, 5}, {2, 2});
  EXPECT_EQ(s->Dims(), (std::vector<int64_t>{2, 2}));
  EXPECT_EQ(s->Strides(), (std::vector<int64_t>{10, 2}));
  EXPECT_EQ(s->StorageOffset(), 6);
  EXPECT_FALSE(s->IsContiguous());
  test::ExpectTensorFloatEqual(s->Contiguous(), {6.0f, 8.0f, 16.0f, 18.0f});

  // Negative step and out-of-bounds slice must throw explicitly
  EXPECT_THROW(x->Slice({0, 0}, {4, 5}, {-1, 1}), std::invalid_argument);
  EXPECT_THROW(x->Slice({0, 0}, {5, 5}, {1, 1}), std::out_of_range);
}

TEST_P(ViewStrideTransposeTest, TransposeViewMatmulForwardBackward) {
  // a: (3, 2) -> transpose(0,1) -> (2, 3), b: (3, 2) -> matmul -> (2, 2)
  std::vector<float> a_vals = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::vector<float> b_vals = {1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f};
  auto a = std::make_shared<Tensor>(a_vals.data(), std::vector<int64_t>{3, 2},
                                    DataType::kFLOAT32, GetDevice());
  auto b = std::make_shared<Tensor>(b_vals.data(), std::vector<int64_t>{3, 2},
                                    DataType::kFLOAT32, GetDevice());
  a->RequiresGrad();
  b->RequiresGrad();

  auto a_t = a->Transpose(0, 1);
  EXPECT_EQ(a_t->DataPtr(), a->DataPtr());
  auto out = a_t->Matmul(b);
  EXPECT_EQ(out->Dims(), (std::vector<int64_t>{2, 2}));
  // a_t = [[1, 3, 5], [2, 4, 6]], b = [[1,0],[0,1],[1,1]]
  // out = [[6, 8], [8, 10]]
  test::ExpectTensorNear(out, {6.0f, 8.0f, 8.0f, 10.0f}, 1e-5f);

  // Backward with grad_out = [[1, 2], [3, 4]]
  std::vector<float> go_vals = {1.0f, 2.0f, 3.0f, 4.0f};
  auto grad_out =
      std::make_shared<Tensor>(go_vals.data(), std::vector<int64_t>{2, 2},
                               DataType::kFLOAT32, GetDevice());
  out->Backward(grad_out);

  ASSERT_NE(a->grad(), nullptr);
  ASSERT_NE(b->grad(), nullptr);
  // grad_a_t = grad_out @ b^T = [[1,2,3], [3,4,7]] -> grad_a =
  // [[1,3],[2,4],[3,7]]
  test::ExpectTensorNear(a->grad()->Contiguous(),
                         {1.0f, 3.0f, 2.0f, 4.0f, 3.0f, 7.0f}, 1e-5f);
  // grad_b = a_t^T @ grad_out = a @ grad_out = [[7,10],[15,22],[23,34]]
  test::ExpectTensorNear(b->grad()->Contiguous(),
                         {7.0f, 10.0f, 15.0f, 22.0f, 23.0f, 34.0f}, 1e-5f);
}

TEST_P(ViewStrideTransposeTest, ExpandZeroCopyAndGradientAccumulation) {
  // 1) 2D broadcast: (1,3) -> (2,3), broadcast dim stride == 0, shared storage
  std::vector<float> a_vals = {1.0f, 2.0f, 3.0f};
  auto a = std::make_shared<Tensor>(a_vals.data(), std::vector<int64_t>{1, 3},
                                    DataType::kFLOAT32, GetDevice());
  a->RequiresGrad();
  auto ab = a->Expand({2, 3});
  EXPECT_EQ(ab->Dims(), (std::vector<int64_t>{2, 3}));
  EXPECT_EQ(ab->Strides(), (std::vector<int64_t>{0, 1}));
  EXPECT_EQ(ab->DataPtr(), a->DataPtr());  // zero-copy
  EXPECT_FALSE(ab->IsContiguous());
  test::ExpectTensorFloatEqual(ab->Contiguous(), {1, 2, 3, 1, 2, 3});

  // Backward: sum grad over broadcast dim -> grad_a = row0 + row1
  std::vector<float> go = {1, 2, 3, 10, 20, 30};
  auto grad_out = std::make_shared<Tensor>(
      go.data(), std::vector<int64_t>{2, 3}, DataType::kFLOAT32, GetDevice());
  ab->Backward(grad_out);
  ASSERT_NE(a->grad(), nullptr);
  test::ExpectTensorNear(a->grad()->Contiguous(), {11, 22, 33}, 1e-5f);

  // 2) 3D + leading new dim: (3,1) -> (2,4,3)
  std::vector<float> b_vals = {1, 2, 3, 4, 5, 6};
  auto b = std::make_shared<Tensor>(b_vals.data(), std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice());
  b->RequiresGrad();
  auto bb = b->Expand({2, 2, 3});  // leading new dim
  EXPECT_EQ(bb->Dims(), (std::vector<int64_t>{2, 2, 3}));
  EXPECT_EQ(bb->Strides(), (std::vector<int64_t>{0, 3, 1}));
  EXPECT_EQ(bb->DataPtr(), b->DataPtr());
  test::ExpectTensorFloatEqual(bb->Contiguous(),
                               {1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6});

  std::vector<float> go2(12, 1.0f);
  auto grad_out2 =
      std::make_shared<Tensor>(go2.data(), std::vector<int64_t>{2, 2, 3},
                               DataType::kFLOAT32, GetDevice());
  bb->Backward(grad_out2);
  ASSERT_NE(b->grad(), nullptr);
  // Each of 6 elements received 2 contributions of 1.0
  test::ExpectTensorNear(b->grad()->Contiguous(), {2, 2, 2, 2, 2, 2}, 1e-5f);

  // 3) Expand -> Matmul: (1,4) -> (3,4) @ (4,2)
  std::vector<float> m_vals = {1, 2, 3, 4};
  std::vector<float> w_vals = {1, 0, 0, 1, 1, 1, 0, 0};
  auto m = std::make_shared<Tensor>(m_vals.data(), std::vector<int64_t>{1, 4},
                                    DataType::kFLOAT32, GetDevice());
  auto w = std::make_shared<Tensor>(w_vals.data(), std::vector<int64_t>{4, 2},
                                    DataType::kFLOAT32, GetDevice());
  m->RequiresGrad();
  auto me = m->Expand({3, 4});
  auto prod = me->Matmul(w);
  // [1,2,3,4] @ w = [4,5], repeated over 3 rows
  test::ExpectTensorNear(prod, {4, 5, 4, 5, 4, 5}, 1e-5f);
  std::vector<float> go3(6, 1.0f);
  auto grad_out3 = std::make_shared<Tensor>(
      go3.data(), std::vector<int64_t>{3, 2}, DataType::kFLOAT32, GetDevice());
  prod->Backward(grad_out3);
  ASSERT_NE(m->grad(), nullptr);
  // grad_me per row = [1,1] @ w^T = [1,1,2,0]; summed over 3 rows
  test::ExpectTensorNear(m->grad()->Contiguous(), {3, 3, 6, 0}, 1e-5f);

  // 4) Illegal broadcast must throw
  EXPECT_THROW(b->Expand({2, 2}), std::exception);
}

TEST_P(ViewStrideTransposeTest, MultiHeadAttentionTrainingStepLoop) {
  // End-to-end 3-step training loop exercising zero-copy View -> Transpose ->
  // Q @ K^T -> Matmul(V) -> Transpose -> Reshape -> Backward -> Grad check.
  const int64_t B = 2, S = 4, H = 2, D = 3;
  const int64_t numel = B * S * H * D;
  std::vector<float> q_init(numel), k_init(numel), v_init(numel),
      go_vals(numel);
  for (int64_t i = 0; i < numel; ++i) {
    q_init[i] = 0.05f * static_cast<float>((i % 7) - 3);
    k_init[i] = 0.04f * static_cast<float>(((i * 3) % 7) - 3);
    v_init[i] = 0.03f * static_cast<float>(((i * 5) % 7) - 3);
    go_vals[i] = 0.02f * static_cast<float>(((i * 2) % 5) - 2);
  }
  auto q =
      std::make_shared<Tensor>(q_init.data(), std::vector<int64_t>{B, S, H * D},
                               DataType::kFLOAT32, GetDevice());
  auto k =
      std::make_shared<Tensor>(k_init.data(), std::vector<int64_t>{B, S, H * D},
                               DataType::kFLOAT32, GetDevice());
  auto v =
      std::make_shared<Tensor>(v_init.data(), std::vector<int64_t>{B, S, H * D},
                               DataType::kFLOAT32, GetDevice());
  auto grad_out = std::make_shared<Tensor>(go_vals.data(),
                                           std::vector<int64_t>{B, S, H * D},
                                           DataType::kFLOAT32, GetDevice());
  q->RequiresGrad();
  k->RequiresGrad();
  v->RequiresGrad();

  for (int step = 0; step < 3; ++step) {
    q->ZeroGrad();
    k->ZeroGrad();
    v->ZeroGrad();

    // (B, S, H*D) -> View(B, S, H, D) -> Transpose(1, 2) -> (B, H, S, D)
    auto qh = q->View({B, S, H, D})->Transpose(1, 2);
    auto kh = k->View({B, S, H, D})->Transpose(1, 2);
    auto vh = v->View({B, S, H, D})->Transpose(1, 2);
    EXPECT_EQ(qh->DataPtr(), q->DataPtr());
    EXPECT_EQ(kh->DataPtr(), k->DataPtr());
    EXPECT_EQ(vh->DataPtr(), v->DataPtr());

    // Zero-copy K^T: (B, H, D, S)
    auto kt = kh->Transpose(-1, -2);
    EXPECT_EQ(kt->DataPtr(), k->DataPtr());

    // Attention scores & context: (B, H, S, S) @ (B, H, S, D) -> (B, H, S, D)
    auto scores = qh->Matmul(kt);
    auto ctx = scores->Matmul(vh);

    // Transpose(1, 2) -> (B, S, H, D) -> Reshape(B, S, H*D)
    auto out = ctx->Transpose(1, 2)->Reshape({B, S, H * D});
    EXPECT_EQ(out->Dims(), (std::vector<int64_t>{B, S, H * D}));
    EXPECT_TRUE(out->IsContiguous());

    out->Backward(grad_out);
    ASSERT_NE(q->grad(), nullptr);
    ASSERT_NE(k->grad(), nullptr);
    ASSERT_NE(v->grad(), nullptr);
    EXPECT_EQ(q->grad()->Dims(), q->Dims());
    EXPECT_EQ(k->grad()->Dims(), k->Dims());
    EXPECT_EQ(v->grad()->Dims(), v->Dims());
  }
}

TEST_P(ViewStrideTransposeTest, StridedFeedbackCountersAndFallbackSwitch) {
  using infini_train::utils::StridedFeedback;
  auto &fb = StridedFeedback::Instance();

  fb.ResetForTest();
  EXPECT_EQ(fb.TotalHits(), 0);
  EXPECT_EQ(fb.TotalFallbacks(), 0);

  std::vector<int64_t> dims = {2, 3};
  std::vector<int64_t> strides = {3, 1};
  fb.RecordHit("Matmul", dims, strides);
  fb.RecordHit("Matmul", dims, strides);
  fb.RecordFallback("Elementwise", "elementwise_non_contiguous", dims,
                    std::vector<int64_t>{1, 1});

  EXPECT_EQ(fb.TotalHits(), 2);
  EXPECT_EQ(fb.TotalFallbacks(), 1);
  const auto counters = fb.Counters();
  ASSERT_TRUE(counters.count("Matmul"));
  EXPECT_EQ(counters.at("Matmul").hits, 2);
  ASSERT_TRUE(counters.count("Elementwise"));
  EXPECT_EQ(counters.at("Elementwise").fallbacks, 1);

  // ShouldForceFallback reflects the environment (default off in CI).
  // Only assert type-stability here; the exact value depends on env.
  (void)fb.ShouldForceFallback();

  // DumpSummary must be safe to call and idempotent.
  fb.DumpSummary();
  fb.DumpSummary();
  fb.ResetForTest();
  EXPECT_EQ(fb.TotalHits(), 0);
}

TEST_P(ViewStrideTransposeTest, SharedStorageAndExpandOptimizerUpdate) {
  // Verify B4: shared-storage views (Transpose/View/Expand) + multi-step SGD
  // and Adam parameter updates reflect updated storage immediately and match
  // exact analytical gradient accumulation.
  const std::vector<float> x_vals = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  auto x = std::make_shared<Tensor>(x_vals.data(), std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice());

  // 1) SGD: 2 steps with shared-storage transposed weight and expanded bias.
  {
    const std::vector<float> w_init = {0.5f, -0.5f, 1.0f, 0.25f, 0.75f, -0.25f};
    const std::vector<float> b_init = {0.1f, -0.2f};
    auto w = std::make_shared<Tensor>(w_init.data(), std::vector<int64_t>{2, 3},
                                      DataType::kFLOAT32, GetDevice());
    auto b = std::make_shared<Tensor>(b_init.data(), std::vector<int64_t>{1, 2},
                                      DataType::kFLOAT32, GetDevice());
    // Persistent zero-copy view sharing storage with `w` (created before
    // RequiresGrad so it does not register a dangling autograd consumer).
    auto w_shared_view = w->Transpose(0, 1);
    EXPECT_EQ(w_shared_view->DataPtr(), w->DataPtr());

    w->RequiresGrad();
    b->RequiresGrad();

    optimizers::SGD sgd({w, b}, /*learning_rate=*/0.1f);
    const std::vector<float> go_vals = {1.0f, 1.0f, 1.0f, 1.0f};
    auto go =
        std::make_shared<Tensor>(go_vals.data(), std::vector<int64_t>{2, 2},
                                 DataType::kFLOAT32, GetDevice());

    for (int step = 0; step < 2; ++step) {
      sgd.ZeroGrad();
      auto wt = w->Transpose(0, 1);
      auto be = b->Expand({2, 2});
      EXPECT_EQ(wt->DataPtr(), w->DataPtr());
      EXPECT_EQ(be->DataPtr(), b->DataPtr());
      auto y = x->Matmul(wt) + be;
      y->Backward(go);
      sgd.Step();
    }

    // Analytical SGD update: grad_b = [2, 2] per step -> b -= 0.1 * 2 * 2 = 0.4
    test::ExpectTensorNear(b->Contiguous(), {-0.3f, -0.6f}, 1e-5f);
    // grad_w (2x3) = go^T @ x = [[5, 7, 9], [5, 7, 9]] per step
    // w_after = w_init - 0.2 * [[5,7,9],[5,7,9]]
    test::ExpectTensorNear(
        w->Contiguous(), {-0.5f, -1.9f, -0.8f, -0.75f, -0.65f, -2.05f}, 1e-5f);
    // Shared-storage view must observe the updated weights without copying.
    EXPECT_EQ(w_shared_view->DataPtr(), w->DataPtr());
    test::ExpectTensorNear(w_shared_view->Contiguous(),
                           {-0.5f, -0.75f, -1.9f, -0.65f, -0.8f, -2.05f},
                           1e-5f);
  }

  // 2) Adam: 3 steps with zero-copy Transpose + Expand, verify parameter motion
  // and shared-storage consistency.
  {
    const std::vector<float> w_init = {0.2f, 0.3f, 0.4f, -0.1f, 0.5f, -0.2f};
    const std::vector<float> b_init = {0.0f, 0.0f};
    auto w = std::make_shared<Tensor>(w_init.data(), std::vector<int64_t>{2, 3},
                                      DataType::kFLOAT32, GetDevice());
    auto b = std::make_shared<Tensor>(b_init.data(), std::vector<int64_t>{1, 2},
                                      DataType::kFLOAT32, GetDevice());
    auto w_view = w->Transpose(0, 1);
    w->RequiresGrad();
    b->RequiresGrad();

    optimizers::Adam adam({w, b}, /*learning_rate=*/0.05f);
    const std::vector<float> go_vals = {1.0f, -1.0f, 1.0f, -1.0f};
    auto go =
        std::make_shared<Tensor>(go_vals.data(), std::vector<int64_t>{2, 2},
                                 DataType::kFLOAT32, GetDevice());

    for (int step = 0; step < 3; ++step) {
      adam.ZeroGrad();
      auto y = x->Matmul(w->Transpose(0, 1)) + b->Expand({2, 2});
      y->Backward(go);
      adam.Step();
    }

    // With constant grad_b = [+2, -2], Adam moves b[0] < 0 and b[1] > 0 by
    // ~3*lr.
    auto b_cpu = b->To(Device());
    const auto *b_ptr = static_cast<const float *>(b_cpu.DataPtr());
    EXPECT_LT(b_ptr[0], -0.1f);
    EXPECT_GT(b_ptr[1], 0.1f);
    EXPECT_EQ(w_view->DataPtr(), w->DataPtr());
    // Transposed view must match explicit transpose of updated w.
    auto w_cpu = w->To(Device());
    auto wv_cpu = w_view->Contiguous()->To(Device());
    const auto *wp = static_cast<const float *>(w_cpu.DataPtr());
    const auto *wvp = static_cast<const float *>(wv_cpu.DataPtr());
    for (int r = 0; r < 2; ++r) {
      for (int c = 0; c < 3; ++c) {
        EXPECT_NEAR(wvp[c * 2 + r], wp[r * 3 + c], 1e-6f);
      }
    }
  }
}

TEST_P(ViewStrideTransposeTest,
       PackedQKVOuterBatchMatmulAndStridedElementwise) {
  // Verify 4D non-merged outer-batch Matmul (packed-QKV [B, T, 3*H*D] ->
  // Slice -> View -> Transpose(1,2) -> strides [T*3*H*D, D, 3*H*D, 1]),
  // non-contiguous Unary/Binary Elementwise (causal mask == 0, strided Mul),
  // and non-contiguous To(DataType) / Cast correctness.
  const int64_t B = 2, T = 4, H = 2, D = 3;
  const int64_t C3 = 3 * H * D;
  std::vector<float> qkv_vals(B * T * C3);
  for (size_t i = 0; i < qkv_vals.size(); ++i) {
    qkv_vals[i] = 0.05f * static_cast<float>(static_cast<int>(i % 11) - 5);
  }
  auto qkv =
      std::make_shared<Tensor>(qkv_vals.data(), std::vector<int64_t>{B, T, C3},
                               DataType::kFLOAT32, GetDevice());
  qkv->RequiresGrad();

  auto q = qkv->Slice(2, 0, H * D)->View({B, T, H, D})->Transpose(1, 2);
  auto k = qkv->Slice(2, H * D, 2 * H * D)->View({B, T, H, D});
  k = k->Transpose(1, 2);
  auto v = qkv->Slice(2, 2 * H * D, C3)->View({B, T, H, D})->Transpose(1, 2);

  EXPECT_EQ(q->Dims(), (std::vector<int64_t>{B, H, T, D}));
  EXPECT_EQ(q->Strides(), (std::vector<int64_t>{T * C3, D, C3, 1}));
  EXPECT_FALSE(q->IsContiguous());

  // Independent reference graph using explicit Contiguous copies so autograd
  // dependency counts on `q`/`k`/`v` are unaffected.
  auto qkv_ref =
      std::make_shared<Tensor>(qkv_vals.data(), std::vector<int64_t>{B, T, C3},
                               DataType::kFLOAT32, GetDevice());
  qkv_ref->RequiresGrad();
  auto q_ref = qkv_ref->Slice(2, 0, H * D)->View({B, T, H, D});
  q_ref = q_ref->Transpose(1, 2)->Contiguous();
  auto k_ref = qkv_ref->Slice(2, H * D, 2 * H * D)->View({B, T, H, D});
  k_ref = k_ref->Transpose(1, 2)->Contiguous();
  auto v_ref = qkv_ref->Slice(2, 2 * H * D, C3)->View({B, T, H, D});
  v_ref = v_ref->Transpose(1, 2)->Contiguous();

  auto att = q->Matmul(k->Transpose(-1, -2));
  auto att_ref = q_ref->Matmul(k_ref->Transpose(-1, -2)->Contiguous());

  // Strided causal mask [1, 1, 8, 8] -> Slice [1, 1, T, T] -> (== 0) -> * 2.0f
  std::vector<float> mask_vals(64, 0.0f);
  for (int r = 0; r < 8; ++r) {
    for (int c = 0; c <= r; ++c) {
      mask_vals[r * 8 + c] = 1.0f;
    }
  }
  auto big_mask = std::make_shared<Tensor>(mask_vals.data(),
                                           std::vector<int64_t>{1, 1, 8, 8},
                                           DataType::kFLOAT32, GetDevice());
  auto causal = big_mask->Slice({0, 0, 0, 0}, {1, 1, T, T}, {1, 1, 1, 1});
  EXPECT_FALSE(causal->IsContiguous());
  auto inverted_strided = (causal == 0.0f);
  auto inverted_ref = (causal->Contiguous() == 0.0f);
  ExpectTensorsClose(inverted_strided, inverted_ref, 1e-6f);

  // Strided To(same_dtype) & To(different_dtype) on non-contiguous Slice view.
  auto same_dtype_view = causal->To(DataType::kFLOAT32);
  EXPECT_EQ(same_dtype_view.Strides(), causal->Strides());
  auto cast_bf16 = causal->To(DataType::kBFLOAT16);
  EXPECT_EQ(cast_bf16.Dims(), causal->Dims());

  // Non-contiguous BinaryForward on (causal + att).
  auto masked_att = att + inverted_strided;
  auto y = masked_att->Matmul(v);
  auto y_ref = (att_ref + inverted_ref)->Matmul(v_ref);
  ExpectTensorsClose(y, y_ref, 1e-5f);

  // Backward parity through 4D packed-QKV Matmul.
  std::vector<float> go_vals(B * H * T * D, 0.25f);
  auto go = std::make_shared<Tensor>(go_vals.data(), y->Dims(),
                                     DataType::kFLOAT32, GetDevice());
  y->Backward(go);
  y_ref->Backward(go);
  ASSERT_NE(qkv->grad(), nullptr);
  ASSERT_NE(qkv_ref->grad(), nullptr);
  EXPECT_EQ(qkv->grad()->Dims(), qkv->Dims());
  ExpectTensorsClose(qkv->grad(), qkv_ref->grad(), 1e-4f);
}

TEST_P(ViewStrideTransposeTest, StridedFeedbackThreadSafety) {
  using infini_train::utils::StridedFeedback;
  auto &fb = StridedFeedback::Instance();
  fb.ResetForTest();

  constexpr int kThreads = 8;
  constexpr int kIters = 200;
  const std::vector<int64_t> dims = {2, 3};
  const std::vector<int64_t> strides = {3, 1};

  std::vector<std::thread> workers;
  workers.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t]() {
      const std::string hit_op = "ConcurrentOp_" + std::to_string(t);
      const std::string fb_op = "ConcurrentFallback_" + std::to_string(t);
      for (int i = 0; i < kIters; ++i) {
        fb.RecordHit("ConcurrentSharedOp", dims, strides);
        fb.RecordFallback("ConcurrentSharedOp", "non_contiguous", dims,
                          strides);
        fb.RecordHit(hit_op, dims, strides);
        fb.RecordFallback(fb_op, "fallback", dims, strides);
        if ((i % 25) == 0) {
          const auto snap = fb.Counters();
          (void)snap.size();
          (void)fb.TotalHits();
          (void)fb.TotalFallbacks();
        }
      }
    });
  }
  for (auto &worker : workers) {
    worker.join();
  }

  const int64_t expected_per_op = static_cast<int64_t>(kThreads) * kIters;
  EXPECT_EQ(fb.TotalHits(), expected_per_op * 2);
  EXPECT_EQ(fb.TotalFallbacks(), expected_per_op * 2);

  const auto counters = fb.Counters();
  ASSERT_TRUE(counters.count("ConcurrentSharedOp"));
  EXPECT_EQ(counters.at("ConcurrentSharedOp").hits, expected_per_op);
  EXPECT_EQ(counters.at("ConcurrentSharedOp").fallbacks, expected_per_op);
  for (int t = 0; t < kThreads; ++t) {
    const std::string hit_op = "ConcurrentOp_" + std::to_string(t);
    const std::string fb_op = "ConcurrentFallback_" + std::to_string(t);
    ASSERT_TRUE(counters.count(hit_op));
    EXPECT_EQ(counters.at(hit_op).hits, kIters);
    ASSERT_TRUE(counters.count(fb_op));
    EXPECT_EQ(counters.at(fb_op).fallbacks, kIters);
  }

  fb.ResetForTest();
  EXPECT_EQ(fb.TotalHits(), 0);
  EXPECT_EQ(fb.TotalFallbacks(), 0);
}

TEST_P(ViewStrideTransposeTest,
       ZeroCopyNarrowPermuteChunkSplitSqueezeUnsqueeze) {
  using Dims = std::vector<int64_t>;
  const auto dev = GetDevice();
  std::vector<float> vals(24);
  std::iota(vals.begin(), vals.end(), 0.0f);
  auto base = std::make_shared<Tensor>(vals.data(), Dims{2, 3, 4},
                                       DataType::kFLOAT32, dev);

  // Narrow: zero-copy + invalid bounds checks.
  auto narrowed = base->Narrow(2, 1, 2);
  EXPECT_EQ(narrowed->Dims(), (std::vector<int64_t>{2, 3, 2}));
  EXPECT_EQ(narrowed->Strides(), base->Strides());
  EXPECT_EQ(narrowed->StorageOffset(), 1);
  EXPECT_EQ(reinterpret_cast<const uint8_t *>(narrowed->DataPtr()),
            reinterpret_cast<const uint8_t *>(base->DataPtr()) + sizeof(float));
  EXPECT_THROW(base->Narrow(2, 3, 2), std::out_of_range);
  EXPECT_THROW(base->Narrow(2, 0, -1), std::invalid_argument);
  EXPECT_THROW(base->Narrow(5, 0, 1), std::out_of_range);

  // Permute: zero-copy multi-axis + inverse permutation backward parity.
  auto perm_in = std::make_shared<Tensor>(vals.data(), Dims{2, 3, 4},
                                          DataType::kFLOAT32, dev);
  perm_in->RequiresGrad();
  auto permuted = perm_in->Permute({2, 0, 1});
  EXPECT_EQ(permuted->Dims(), (std::vector<int64_t>{4, 2, 3}));
  EXPECT_EQ(permuted->Strides(), (std::vector<int64_t>{1, 12, 4}));
  EXPECT_EQ(permuted->DataPtr(), perm_in->DataPtr());
  EXPECT_THROW(base->Permute({0, 0, 1}), std::invalid_argument);
  EXPECT_THROW(base->Permute({0, 1}), std::invalid_argument);
  EXPECT_THROW(base->Permute({0, 1, 9}), std::out_of_range);

  auto go_perm = std::make_shared<Tensor>(permuted->Dims(), DataType::kFLOAT32,
                                          GetDevice());
  go_perm->Fill(2.0f);
  permuted->Backward(go_perm);
  ASSERT_NE(perm_in->grad(), nullptr);
  test::ExpectTensorFloatEqual(perm_in->grad(), std::vector<float>(24, 2.0f));

  // Zero-copy Split & Chunk along non-zero axis.
  auto split_chunks = base->Split(2, -1);
  ASSERT_EQ(split_chunks.size(), 2);
  EXPECT_EQ(split_chunks[0]->DataPtr(), base->DataPtr());
  EXPECT_EQ(split_chunks[1]->StorageOffset(), 2);
  EXPECT_EQ(split_chunks[0]->Strides(), base->Strides());
  EXPECT_FALSE(split_chunks[0]->IsContiguous());

  auto chunks = base->Chunk(3, 1);
  ASSERT_EQ(chunks.size(), 3);
  for (size_t i = 0; i < chunks.size(); ++i) {
    EXPECT_EQ(chunks[i]->Dims(), (std::vector<int64_t>{2, 1, 4}));
    EXPECT_EQ(chunks[i]->StorageOffset(), static_cast<int64_t>(i * 4));
  }
  EXPECT_THROW(base->Chunk(0, 0), std::invalid_argument);

  // Zero-copy Squeeze / Unsqueeze / Flatten on non-contiguous RoPE-like slice.
  auto rope_pair = base->View({1, 2, 1, 6, 2});
  auto sliced = rope_pair->Slice(-1, 0, 1, 1);
  auto squeezed = sliced->Squeeze(-1);
  EXPECT_EQ(squeezed->DataPtr(), rope_pair->DataPtr());
  EXPECT_EQ(squeezed->Strides(), (std::vector<int64_t>{24, 12, 12, 2}));
  auto unsqueezed = base->Permute({2, 0, 1})->Unsqueeze(1);
  EXPECT_EQ(unsqueezed->DataPtr(), base->DataPtr());
  EXPECT_EQ(unsqueezed->Dims(), (std::vector<int64_t>{4, 1, 2, 3}));
  auto flat = base->Permute({2, 0, 1})->Unsqueeze(0)->Flatten(0, 1);
  EXPECT_EQ(flat->DataPtr(), base->DataPtr());
}

TEST_P(ViewStrideTransposeTest, StridedFillAndCastZeroCorruption) {
  std::vector<float> vals(16);
  std::iota(vals.begin(), vals.end(), 0.0f);
  auto base = std::make_shared<Tensor>(vals.data(), std::vector<int64_t>{4, 4},
                                       DataType::kFLOAT32, GetDevice());

  // Strided Fill modifies only the 2x2 sub-window without touching neighbors.
  auto sub = base->Slice({1, 1}, {3, 3}, {1, 1});
  EXPECT_FALSE(sub->IsContiguous());
  sub->Fill(99.0f);
  test::ExpectTensorFloatEqual(
      base, {0, 1, 2, 3, 4, 99, 99, 7, 8, 99, 99, 11, 12, 13, 14, 15});

  // Broadcast Fill must fail cleanly rather than corrupting aliased slots.
  using Dims = std::vector<int64_t>;
  auto base21 =
      std::make_shared<Tensor>(Dims{2, 1}, DataType::kFLOAT32, GetDevice());
  auto expanded = base21->Expand({2, 4});
  EXPECT_THROW(expanded->Fill(1.0f), std::runtime_error);

  // Strided Cast parity against contiguous Cast.
  auto xt = base->Transpose(0, 1);
  auto xt_bf16 = std::make_shared<Tensor>(xt->To(DataType::kBFLOAT16));
  auto cast_strided = xt_bf16->To(DataType::kFLOAT32);
  auto ref_bf16 =
      std::make_shared<Tensor>(xt->Contiguous()->To(DataType::kBFLOAT16));
  auto cast_ref = ref_bf16->To(DataType::kFLOAT32);
  EXPECT_EQ(cast_strided.Dims(), cast_ref.Dims());
  ExpectTensorsClose(std::make_shared<Tensor>(cast_strided),
                     std::make_shared<Tensor>(cast_ref), 1e-6f);
}

TEST_P(ViewStrideTransposeTest, StridedLayerNormRMSNormAndLinearParity) {
  using Dims = std::vector<int64_t>;
  const auto dev = GetDevice();
  const auto f32 = DataType::kFLOAT32;
  auto make_t = [&](const std::vector<float> &d, const Dims &s) {
    auto t = std::make_shared<Tensor>(d.data(), s, f32, dev);
    t->RequiresGrad();
    return t;
  };
  const int64_t B = 2, T = 3, C = 4, C_full = 6;
  std::vector<float> vals(B * T * C_full);
  for (size_t i = 0; i < vals.size(); ++i) {
    vals[i] = 0.1f * static_cast<float>((i % 13) - 6);
  }
  // 1. LayerNorm forward & backward parity on 3D strided tensor.
  auto src_ln = make_t(vals, {B, T, C_full});
  auto src_ln_ref = make_t(vals, {B, T, C_full});
  auto x_ln = src_ln->Slice(2, 0, C);
  auto x_ln_ref = src_ln_ref->Slice(2, 0, C)->Contiguous();
  ASSERT_FALSE(x_ln->IsContiguous());

  auto ln = std::make_shared<nn::LayerNorm>(Dims{C}, 1e-5f, dev);
  auto ln_ref = std::make_shared<nn::LayerNorm>(Dims{C}, 1e-5f, dev);
  auto y_ln = (*ln)({x_ln})[0];
  auto y_ln_ref = (*ln_ref)({x_ln_ref})[0];
  ExpectTensorsClose(y_ln, y_ln_ref, 1e-5f);

  std::vector<float> go_vals(B * T * C, 0.5f);
  auto go = std::make_shared<Tensor>(go_vals.data(), y_ln->Dims(), f32, dev);
  y_ln->Backward(go);
  y_ln_ref->Backward(go);
  ExpectTensorsClose(src_ln->grad(), src_ln_ref->grad(), 1e-4f);
  auto ln_w = ln->parameter(nn::LayerNorm::kParamWeightName);
  auto ln_ref_w = ln_ref->parameter(nn::LayerNorm::kParamWeightName);
  ExpectTensorsClose(ln_w->grad(), ln_ref_w->grad(), 1e-4f);
  auto ln_b = ln->parameter(nn::LayerNorm::kParamBiasName);
  auto ln_ref_b = ln_ref->parameter(nn::LayerNorm::kParamBiasName);
  ExpectTensorsClose(ln_b->grad(), ln_ref_b->grad(), 1e-4f);

  // 2. RMSNorm forward & backward parity on 3D strided tensor.
  auto src_rms = make_t(vals, {B, T, C_full});
  auto src_rms_ref = make_t(vals, {B, T, C_full});
  auto x_rms = src_rms->Slice(2, 0, C);
  auto x_rms_ref = src_rms_ref->Slice(2, 0, C)->Contiguous();
  auto rms = std::make_shared<nn::RMSNorm>(C, 1e-6f, dev);
  auto rms_ref = std::make_shared<nn::RMSNorm>(C, 1e-6f, dev);
  auto y_rms = (*rms)({x_rms})[0];
  auto y_rms_ref = (*rms_ref)({x_rms_ref})[0];
  ExpectTensorsClose(y_rms, y_rms_ref, 1e-5f);
  y_rms->Backward(go);
  y_rms_ref->Backward(go);
  ExpectTensorsClose(src_rms->grad(), src_rms_ref->grad(), 1e-4f);
  ExpectTensorsClose(rms->parameter(nn::RMSNorm::kParamWeightName)->grad(),
                     rms_ref->parameter(nn::RMSNorm::kParamWeightName)->grad(),
                     1e-4f);

  // 3. Linear with both non-contiguous input and transposed weight.
  auto src_lin = make_t(vals, {B, T, C_full});
  auto src_lin_ref = make_t(vals, {B, T, C_full});
  auto x_lin = src_lin->Slice(2, 0, C);
  auto x_lin_ref = src_lin_ref->Slice(2, 0, C)->Contiguous();
  const int64_t O = 5;
  std::vector<float> w_vals(C * O);
  for (size_t i = 0; i < w_vals.size(); ++i) {
    w_vals[i] = 0.05f * static_cast<float>((i % 7) - 3);
  }
  auto w_base = make_t(w_vals, {C, O});
  auto w_base_ref = make_t(w_vals, {C, O});

  std::vector<float> b_vals(O, 0.25f);
  auto b = std::make_shared<Tensor>(b_vals.data(), std::vector<int64_t>{O},
                                    DataType::kFLOAT32, GetDevice());
  b->RequiresGrad();
  auto b_ref = std::make_shared<Tensor>(b_vals.data(), std::vector<int64_t>{O},
                                        DataType::kFLOAT32, GetDevice());
  b_ref->RequiresGrad();

  auto y_lin = std::make_shared<autograd::Linear>()->Apply(
      {x_lin, w_base->Transpose(0, 1), b})[0];
  auto y_lin_ref = std::make_shared<autograd::Linear>()->Apply(
      {x_lin_ref, w_base_ref->Transpose(0, 1)->Contiguous(), b_ref})[0];
  ExpectTensorsClose(y_lin, y_lin_ref, 1e-5f);

  std::vector<float> go_lin_vals(B * T * O, 0.2f);
  auto go_lin = std::make_shared<Tensor>(go_lin_vals.data(), y_lin->Dims(),
                                         DataType::kFLOAT32, GetDevice());
  y_lin->Backward(go_lin);
  y_lin_ref->Backward(go_lin);
  ExpectTensorsClose(src_lin->grad(), src_lin_ref->grad(), 1e-4f);
  ExpectTensorsClose(w_base->grad(), w_base_ref->grad(), 1e-4f);
  ExpectTensorsClose(b->grad(), b_ref->grad(), 1e-4f);
}

TEST_P(ViewStrideTransposeTest,
       NonContiguousRepeatInterleaveMaskSoftmaxAndReduce) {
  // Reproduces LLaMA-3 GQA pattern: Slice -> View -> Transpose(1,2) ->
  // View({B, H_kv, 1, T, D}) -> RepeatInterleave(n_rep, 2) -> Reshape.
  using Dims = std::vector<int64_t>;
  const auto dev = GetDevice();
  const auto f32 = DataType::kFLOAT32;
  auto make_t = [&](const std::vector<float> &d, const Dims &s) {
    auto t = std::make_shared<Tensor>(d.data(), s, f32, dev);
    t->RequiresGrad();
    return t;
  };
  const int64_t B = 2, T = 3, KV = 2, D = 4, n_rep = 2;
  std::vector<float> vals(B * T * KV * D);
  for (size_t i = 0; i < vals.size(); ++i) {
    vals[i] = 0.05f * static_cast<float>(static_cast<int>(i % 19) - 9);
  }
  auto k_src = make_t(vals, {B, T, KV, D});
  auto k_ref_src = make_t(vals, {B, T, KV, D});

  auto k_t = k_src->Transpose(1, 2);
  auto k_rep = k_t->View({B, KV, 1, T, D})
                   ->RepeatInterleave(n_rep, 2)
                   ->Reshape({B, KV * n_rep, T, D});
  auto k_t_ref = k_ref_src->Transpose(1, 2)->Contiguous();
  auto k_rep_ref = k_t_ref->View({B, KV, 1, T, D})
                       ->RepeatInterleave(n_rep, 2)
                       ->Reshape({B, KV * n_rep, T, D});
  ExpectTensorsClose(k_rep, k_rep_ref, 1e-5f);

  // Softmax, Mean, and MaskedFill on non-contiguous transposed tensor.
  auto k_fwd_src = make_t(vals, {B, T, KV, D});
  auto k_fwd = k_fwd_src->Transpose(1, 2);
  auto k_fwd_ref = k_fwd->Contiguous();
  auto sm = nn::function::Softmax(k_fwd, -1);
  auto sm_ref = nn::function::Softmax(k_fwd_ref, -1);
  ExpectTensorsClose(sm, sm_ref, 1e-5f);

  auto m = k_fwd->Mean(-1, true);
  auto m_ref = k_fwd_ref->Mean(-1, true);
  ExpectTensorsClose(m, m_ref, 1e-5f);

  std::vector<float> mk_vals(D * T, 0.0f);
  mk_vals[0] = 1.0f;
  mk_vals[5] = 1.0f;
  auto mk = std::make_shared<Tensor>(mk_vals.data(), std::vector<int64_t>{D, T},
                                     DataType::kFLOAT32, GetDevice())
                ->Transpose(0, 1);
  ASSERT_FALSE(mk->IsContiguous());
  auto masked = k_fwd->MaskedFill(mk, -100.0f);
  auto masked_ref = k_fwd_ref->MaskedFill(mk->Contiguous(), -100.0f);
  ExpectTensorsClose(masked, masked_ref, 1e-5f);

  auto total = (k_rep->Transpose(0, 1) * 1.0f);
  auto go = std::make_shared<Tensor>(total->Dims(), f32, dev);
  go->Fill(0.5f);
  total->Backward(go);
  auto go_ref = std::make_shared<Tensor>(k_rep_ref->Dims(), f32, dev);
  go_ref->Fill(0.5f);
  k_rep_ref->Backward(go_ref);
  ExpectTensorsClose(k_src->grad(), k_ref_src->grad(), 1e-4f);
}

TEST_P(ViewStrideTransposeTest, BroadcastStridedRoPEAndBackwardGradZeroCopy) {
  using Dims = std::vector<int64_t>;
  const auto dev = GetDevice();
  const auto f32 = DataType::kFLOAT32;
  const int64_t B = 2, T = 3, H = 2, D = 4;

  std::vector<float> x_vals(B * T * H * D);
  for (size_t i = 0; i < x_vals.size(); ++i) {
    x_vals[i] = 0.05f * static_cast<float>(static_cast<int>(i % 13) - 6);
  }
  std::vector<float> freq_vals(1 * T * 1 * D);
  for (size_t i = 0; i < freq_vals.size(); ++i) {
    freq_vals[i] = 0.1f * static_cast<float>((i % 9) + 1);
  }

  auto make_f32 = [&](const std::vector<float> &d, const Dims &s) {
    auto t = std::make_shared<Tensor>(d.data(), s, f32, dev);
    t->RequiresGrad();
    return t;
  };

  auto &fb = infini_train::utils::StridedFeedback::Instance();
  fb.ResetForTest();

  // Case 1: Same-dtype FP32 non-contiguous broadcast (RoPE interleaved slices
  // [B, T, H, D/2] with non-contiguous [1, T, 1, D/2] cos/sin and transposed
  // grad_output).
  auto x = make_f32(x_vals, {B, T, H, D});
  auto cos_src = make_f32(freq_vals, {1, T, 1, D});
  auto sin_src = make_f32(freq_vals, {1, T, 1, D});
  auto x_ref = make_f32(x_vals, {B, T, H, D});
  auto cos_src_ref = make_f32(freq_vals, {1, T, 1, D});
  auto sin_src_ref = make_f32(freq_vals, {1, T, 1, D});

  auto left = x->Slice(-1, 0, D, 2);
  auto right = x->Slice(-1, 1, D, 2);
  auto cos_v = cos_src->Slice(-1, 0, D, 2);
  auto sin_v = sin_src->Slice(-1, 1, D, 2);
  ASSERT_FALSE(left->IsContiguous());
  ASSERT_FALSE(cos_v->IsContiguous());
  auto out = (left * cos_v - right * sin_v)->Transpose(1, 2);

  auto left_ref = x_ref->Slice(-1, 0, D, 2)->Contiguous();
  auto right_ref = x_ref->Slice(-1, 1, D, 2)->Contiguous();
  auto cos_ref = cos_src_ref->Slice(-1, 0, D, 2)->Contiguous();
  auto sin_ref = sin_src_ref->Slice(-1, 1, D, 2)->Contiguous();
  auto out_ref = (left_ref * cos_ref - right_ref * sin_ref)->Transpose(1, 2);
  ExpectTensorsClose(out, out_ref, 1e-5f);

  std::vector<float> go_vals(B * T * H * (D / 2));
  for (size_t i = 0; i < go_vals.size(); ++i) {
    go_vals[i] = 0.03f * static_cast<float>(static_cast<int>(i % 7) - 3);
  }
  // Transposed non-contiguous grad_output flowing into TransposeBackward ->
  // BinaryBackward -> SliceBackward.
  auto go_base =
      std::make_shared<Tensor>(go_vals.data(), Dims{B, T, H, D / 2}, f32, dev);
  auto go = go_base->Transpose(1, 2);
  out->Backward(go);
  out_ref->Backward(go->Contiguous());
  ExpectTensorsClose(x->grad(), x_ref->grad(), 1e-4f);
  ExpectTensorsClose(cos_src->grad(), cos_src_ref->grad(), 1e-4f);
  ExpectTensorsClose(sin_src->grad(), sin_src_ref->grad(), 1e-4f);

  if (dev.IsCUDA() && !infini_train::utils::StridedForceFallback()) {
    EXPECT_EQ(fb.TotalFallbacks(), 0);
    EXPECT_GT(fb.TotalHits(), 0);
  }

  // Case 2A & 2B exercise BF16/Autocast CUDA paths (CPU elementwise only
  // supports FP32).
  if (dev.IsCUDA()) {
    // Case 2A: Same-dtype BF16 non-contiguous broadcast forward & backward.
    auto x_f32_2a = make_f32(x_vals, {B, T, H, D});
    auto cos_f32_2a = make_f32(freq_vals, {1, T, 1, D});
    auto x_bf16 = std::make_shared<Tensor>(x_f32_2a->To(DataType::kBFLOAT16));
    x_bf16->RequiresGrad();
    auto cos_bf16 =
        std::make_shared<Tensor>(cos_f32_2a->To(DataType::kBFLOAT16));
    cos_bf16->RequiresGrad();
    auto x_bf16_ref =
        std::make_shared<Tensor>(x_f32_2a->To(DataType::kBFLOAT16));
    x_bf16_ref->RequiresGrad();
    auto cos_bf16_ref =
        std::make_shared<Tensor>(cos_f32_2a->To(DataType::kBFLOAT16));
    cos_bf16_ref->RequiresGrad();

    auto prod_bf16 = (x_bf16->Slice(-1, 0, D, 2) * cos_bf16->Slice(-1, 0, D, 2))
                         ->Transpose(1, 2);
    auto prod_bf16_ref = (x_bf16_ref->Slice(-1, 0, D, 2)->Contiguous() *
                          cos_bf16_ref->Slice(-1, 0, D, 2)->Contiguous())
                             ->Transpose(1, 2);
    {
      autograd::NoGradGuard no_grad;
      ExpectTensorsClose(std::make_shared<Tensor>(prod_bf16->To(f32)),
                         std::make_shared<Tensor>(prod_bf16_ref->To(f32)),
                         1e-2f);
    }
    auto go_bf_base = std::make_shared<Tensor>(
        std::make_shared<Tensor>(go_vals.data(), Dims{B, T, H, D / 2}, f32, dev)
            ->To(DataType::kBFLOAT16));
    auto go_bf = go_bf_base->Transpose(1, 2);
    prod_bf16->Backward(go_bf);
    prod_bf16_ref->Backward(go_bf->Contiguous());
    {
      autograd::NoGradGuard no_grad;
      ExpectTensorsClose(std::make_shared<Tensor>(x_bf16->grad()->To(f32)),
                         std::make_shared<Tensor>(x_bf16_ref->grad()->To(f32)),
                         2e-2f);
      ExpectTensorsClose(
          std::make_shared<Tensor>(cos_bf16->grad()->To(f32)),
          std::make_shared<Tensor>(cos_bf16_ref->grad()->To(f32)), 5e-2f);
    }

    // Case 2B: Mixed BF16 activation slice (from Autocast Linear) * FP32 cos_v
    // broadcast (exact LLaMA RoPE pattern).
    auto x_lin = make_f32(x_vals, {B * T, H * D});
    std::vector<float> w_vals(H * D * H * D, 0.1f);
    auto w_lin = make_f32(w_vals, {H * D, H * D});
    auto cos_m = make_f32(freq_vals, {1, T, 1, D});

    auto x_lin_ref = make_f32(x_vals, {B * T, H * D});
    auto w_lin_ref = make_f32(w_vals, {H * D, H * D});
    auto cos_m_ref = make_f32(freq_vals, {1, T, 1, D});

    std::shared_ptr<Tensor> prod_mixed, prod_mixed_ref;
    {
      AutocastGuard autocast_guard(dev.type(), DataType::kBFLOAT16);
      auto q =
          std::make_shared<autograd::Linear>()->Apply({x_lin, w_lin})[0]->View(
              {B, T, H, D});
      prod_mixed = q->Slice(-1, 0, D, 2) * cos_m->Slice(-1, 0, D, 2);

      auto q_ref = std::make_shared<autograd::Linear>()
                       ->Apply({x_lin_ref, w_lin_ref})[0]
                       ->View({B, T, H, D});
      prod_mixed_ref = q_ref->Slice(-1, 0, D, 2)->Contiguous() *
                       cos_m_ref->Slice(-1, 0, D, 2)->Contiguous();
    }
    ExpectTensorsClose(prod_mixed, prod_mixed_ref, 5e-2f);

    auto go_m =
        std::make_shared<Tensor>(go_vals.data(), prod_mixed->Dims(), f32, dev);
    prod_mixed->Backward(go_m);
    prod_mixed_ref->Backward(go_m);
    ExpectTensorsClose(x_lin->grad(), x_lin_ref->grad(), 5e-2f);
    ExpectTensorsClose(w_lin->grad(), w_lin_ref->grad(), 5e-2f);
    ExpectTensorsClose(cos_m->grad(), cos_m_ref->grad(), 5e-2f);

    if (!infini_train::utils::StridedForceFallback()) {
      EXPECT_EQ(fb.TotalFallbacks(), 0);
    }
  }
}

TEST_P(ViewStrideTransposeTest, NonContiguousStackConcatAndSliceInline) {
  auto dev = GetDevice();
  if (!dev.IsCUDA()) {
    GTEST_SKIP() << "CPU Stack/ConcatBackward assumes contiguous grad_output.";
  }
  const auto f32 = DataType::kFLOAT32;
  const auto bf16 = DataType::kBFLOAT16;
  const int64_t B = 2, T = 4, H = 3, D = 4;

  auto make_f32 = [&](const std::vector<float> &vals,
                      const std::vector<int64_t> &dims) {
    auto t = std::make_shared<Tensor>(vals.data(), dims, f32, dev);
    t->set_requires_grad(true);
    return t;
  };

  std::vector<float> a_vals(B * T * H * D), b_vals(B * T * H * D);
  std::vector<float> go_s(B * H * T * D * 2), go_c(B * H * T * D * 2);
  std::iota(a_vals.begin(), a_vals.end(), 1.0f);
  for (size_t i = 0; i < b_vals.size(); ++i) {
    b_vals[i] = -0.5f * static_cast<float>(i + 1);
  }
  for (size_t i = 0; i < go_s.size(); ++i) {
    go_s[i] = static_cast<float>((static_cast<int>(i % 19) - 9)) * 0.25f;
    go_c[i] = static_cast<float>((static_cast<int>(i % 13) - 6)) * 0.5f;
  }

  auto &fb = infini_train::utils::StridedFeedback::Instance();

  // 1. Non-contiguous StackBackward (FP32) via Transpose(1, 2) view.
  {
    fb.ResetForTest();
    auto a = make_f32(a_vals, {B, T, H, D});
    auto b = make_f32(b_vals, {B, T, H, D});
    auto a_ref = make_f32(a_vals, {B, T, H, D});
    auto b_ref = make_f32(b_vals, {B, T, H, D});

    auto y = nn::function::Stack({a, b}, -1);
    auto y_ref = nn::function::Stack({a_ref, b_ref}, -1);
    auto go_base = std::make_shared<Tensor>(
        go_s.data(), std::vector<int64_t>{B, H, T, D, 2}, f32, dev);
    auto go_strided = go_base->Transpose(1, 2);
    ASSERT_FALSE(go_strided->IsContiguous());

    y->Backward(go_strided);
    y_ref->Backward(go_strided->Contiguous());
    ExpectTensorsClose(a->grad(), a_ref->grad(), 1e-5f);
    ExpectTensorsClose(b->grad(), b_ref->grad(), 1e-5f);
    if (!infini_train::utils::StridedForceFallback()) {
      EXPECT_EQ(fb.TotalFallbacks(), 0);
    }
  }

  // 2. Non-contiguous ConcatBackward (FP32 & BF16) via Transpose(1, 2) view.
  {
    fb.ResetForTest();
    auto a = make_f32(a_vals, {B, T, H, D});
    auto b = make_f32(b_vals, {B, T, H, D});
    auto a_ref = make_f32(a_vals, {B, T, H, D});
    auto b_ref = make_f32(b_vals, {B, T, H, D});

    auto y = nn::function::Concat({a, b}, -1);
    auto y_ref = nn::function::Concat({a_ref, b_ref}, -1);
    auto go_base = std::make_shared<Tensor>(
        go_c.data(), std::vector<int64_t>{B, H, T, 2 * D}, f32, dev);
    auto go_strided = go_base->Transpose(1, 2);
    ASSERT_FALSE(go_strided->IsContiguous());

    y->Backward(go_strided);
    y_ref->Backward(go_strided->Contiguous());
    ExpectTensorsClose(a->grad(), a_ref->grad(), 1e-5f);
    ExpectTensorsClose(b->grad(), b_ref->grad(), 1e-5f);
    if (!infini_train::utils::StridedForceFallback()) {
      EXPECT_EQ(fb.TotalFallbacks(), 0);
    }
  }
  {
    fb.ResetForTest();
    auto mk_bf16 = [&](const std::vector<float> &vals,
                       const std::vector<int64_t> &dims) {
      auto base = std::make_shared<Tensor>(vals.data(), dims, f32, dev);
      auto t = std::make_shared<Tensor>(base->To(bf16));
      t->set_requires_grad(true);
      return t;
    };
    auto a = mk_bf16(a_vals, {B, T, H, D});
    auto b = mk_bf16(b_vals, {B, T, H, D});
    auto a_ref = mk_bf16(a_vals, {B, T, H, D});
    auto b_ref = mk_bf16(b_vals, {B, T, H, D});

    auto y = nn::function::Stack({a, b}, -1);
    auto y_ref = nn::function::Stack({a_ref, b_ref}, -1);
    auto go_f32 = std::make_shared<Tensor>(
        go_s.data(), std::vector<int64_t>{B, H, T, D, 2}, f32, dev);
    auto go_bf16 = std::make_shared<Tensor>(go_f32->To(bf16));
    auto go_strided = go_bf16->Transpose(1, 2);

    y->Backward(go_strided);
    y_ref->Backward(go_strided->Contiguous());
    autograd::NoGradGuard no_grad;
    ExpectTensorsClose(std::make_shared<Tensor>(a->grad()->To(f32)),
                       std::make_shared<Tensor>(a_ref->grad()->To(f32)),
                       1e-2f);
    ExpectTensorsClose(std::make_shared<Tensor>(b->grad()->To(f32)),
                       std::make_shared<Tensor>(b_ref->grad()->To(f32)),
                       1e-2f);
    if (!infini_train::utils::StridedForceFallback()) {
      EXPECT_EQ(fb.TotalFallbacks(), 0);
    }
  }

  // 3. Rank-4 SliceBackward inline metadata (strided grad + step=2 + empty).
  {
    fb.ResetForTest();
    auto x = make_f32(a_vals, {B, T, H, D});
    auto x_ref = make_f32(a_vals, {B, T, H, D});
    auto s = x->Slice(-1, 0, D, 2);
    auto s_ref = x_ref->Slice(-1, 0, D, 2);
    std::vector<float> gs(B * H * T * (D / 2));
    std::iota(gs.begin(), gs.end(), 1.0f);
    auto go_base = std::make_shared<Tensor>(
        gs.data(), std::vector<int64_t>{B, H, T, D / 2}, f32, dev);
    auto go_strided = go_base->Transpose(1, 2);
    s->Backward(go_strided);
    s_ref->Backward(go_strided->Contiguous());
    ExpectTensorsClose(x->grad(), x_ref->grad(), 1e-5f);
    if (!infini_train::utils::StridedForceFallback()) {
      EXPECT_EQ(fb.TotalFallbacks(), 0);
    }
  }
  {
    auto x = make_f32(a_vals, {B, T, H, D});
    auto s_empty = x->Slice(-1, 2, 2, 1);
    EXPECT_EQ(s_empty->NumElements(), 0u);
    auto go_empty = std::make_shared<Tensor>(
        std::vector<int64_t>{B, T, H, 0}, f32, dev);
    s_empty->Backward(go_empty);
    test::ExpectTensorFloatEqual(x->grad(), 0.0f);
  }
}

INFINI_TRAIN_REGISTER_TEST(ViewStrideTransposeTest);
