#include <stddef.h>

#include <cmath>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/gemm_planner.h"
#include "infini_train/include/layout_feedback.h"
#include "infini_train/include/strided_copy.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"
#include "infini_train/include/view_mode.h"

#include "infini_train/src/kernels/common/gemm.h"
#include "tests/common/test_utils.h"
#include "tests/view/view_test_utils.h"

using namespace infini_train;
using infini_train::test::ExpectValues;
using infini_train::test::HostValues;
using infini_train::test::Iota;
using infini_train::test::MakeTensor;
using infini_train::test::ReferenceGather;

namespace {
using Shape = std::vector<int64_t>;
using Ptr = std::shared_ptr<Tensor>;

void ExpectZeros(const Ptr &tensor, const Shape &dims) {
  ASSERT_TRUE(tensor);
  EXPECT_EQ(tensor->Dims(), dims);
  EXPECT_TRUE(tensor->IsContiguous());
  if (tensor->NumElements() != 0) {
    ExpectValues(tensor, std::vector<float>(layout::NumElements(dims), 0.f));
  }
}

using ViewFn =
    std::function<std::shared_ptr<Tensor>(const std::shared_ptr<Tensor> &)>;

struct NamedView {
  std::string name;
  ViewFn make;
};

// A spread of layouts produced by chaining view operations on a [4,5,6]
// tensor: transposes, permutes, stepped slices, narrows and combinations.
std::vector<NamedView> LayoutZoo() {
  return {
      {"transpose01", [](auto x) { return x->Transpose(0, 1); }},
      {"transpose02", [](auto x) { return x->Transpose(0, 2); }},
      {"permute201",
       [](auto x) {
         return x->Permute({2, 0, 1});
       }},
      {"permute120",
       [](auto x) {
         return x->Permute({1, 2, 0});
       }},
      {"slice_step2_inner", [](auto x) { return x->Slice(2, 1, 6, 2); }},
      {"slice_step3_outer", [](auto x) { return x->Slice(0, 0, 4, 3); }},
      {"narrow_middle", [](auto x) { return x->Narrow(1, 1, 3); }},
      {"narrow_then_transpose",
       [](auto x) { return x->Narrow(2, 2, 3)->Transpose(1, 2); }},
      {"transpose_then_slice",
       [](auto x) { return x->Transpose(0, 2)->Slice(1, 1, 5, 2); }},
      {"permute_then_narrow",
       [](auto x) {
         return x->Permute({1, 0, 2})->Narrow(0, 2, 2);
       }},
      {"multi_slice",
       [](auto x) {
         return x->Slice({1, 0, 1}, {4, 5, 6}, {2, 2, 2});
       }},
      {"unbind_column", [](auto x) { return x->Unbind(2)[3]; }},
      {"expand_broadcast",
       [](auto x) {
         return x->Narrow(2, 0, 1)->Expand({4, 5, 3});
       }},
  };
}

void CheckZoo(const Device &device) {
  const auto data = Iota(120);
  auto x = MakeTensor(data, {4, 5, 6}, device);
  for (const auto &view : LayoutZoo()) {
    SCOPED_TRACE(view.name);
    auto v = view.make(x);
    const auto expected =
        ReferenceGather(data, v->Dims(), v->Strides(), v->StorageOffset());
    auto c = layout::CloneContiguous(v);
    EXPECT_TRUE(c->IsContiguous());
    EXPECT_FALSE(c->SharesStorage(*x));
    ExpectValues(c, expected);
  }
}
}  // namespace

class StridedOpsTest : public infini_train::test::InfiniTrainTest {
 protected:
  void SetUp() override { LayoutFeedback::Instance().Reset(); }
  ViewModeGuard mode_{ViewMode::kStrided};
};

TEST_P(StridedOpsTest, MaterializationMatchesReferenceForLayoutZoo) {
  // On accelerators this exercises the SliceForward/TransposeForward
  // decomposition through the backend's unmodified kernels.
  CheckZoo(GetDevice());
}

TEST_P(StridedOpsTest, KernelDecompositionAlgorithmOnCpu) {
  ONLY_CPU();
  layout::SetForceKernelDecomposition(true);
  CheckZoo(GetDevice());
  layout::SetForceKernelDecomposition(false);
}

TEST_P(StridedOpsTest, TransposeMaterializationUsesOneFrameworkDispatch) {
  SKIP_CPU();
  auto x = MakeTensor(Iota(64 * 32), {64, 32}, GetDevice());
  auto c = layout::CloneContiguous(x->Transpose(0, 1));
  EXPECT_EQ(LayoutFeedback::Instance().Dispatches(LayoutEvent::kContiguousCopy),
            1);
  EXPECT_EQ(LayoutFeedback::Instance().Count(LayoutEvent::kSpanCopyFallback),
            0);
  ExpectValues(c, ReferenceGather(Iota(64 * 32), {32, 64}, {1, 32}, 0));
}

TEST_P(StridedOpsTest, RankNineTransposeFallsBackSafelyToSpanCopy) {
  // MACA TransposeForward rejects rank > 8; materializer must fall back
  // to span copies instead of crashing.
  const Shape shape{2, 2, 2, 2, 2, 2, 2, 2, 2};
  const auto data = Iota(512);
  auto x = MakeTensor(data, shape, GetDevice());
  auto t = x->Transpose(0, 8);
  auto c = layout::CloneContiguous(t);
  EXPECT_TRUE(c->IsContiguous());
  ExpectValues(c, ReferenceGather(data, t->Dims(), t->Strides(), 0));
}

TEST_P(StridedOpsTest, ElementwiseOnStridedInputs) {
  const auto a_data = Iota(12);
  auto a = MakeTensor(a_data, {3, 4}, GetDevice());
  auto b = MakeTensor(Iota(12, 100.0f), {4, 3}, GetDevice());
  auto sum = a->Transpose(0, 1)->Add(b);  // strided + contiguous
  std::vector<float> expected;
  const auto at = ReferenceGather(a_data, {4, 3}, {1, 4}, 0);
  for (int i = 0; i < 12; ++i) {
    expected.push_back(at[i] + 100.0f + i);
  }
  ExpectValues(sum, expected);
}

TEST_P(StridedOpsTest, MatmulOnTransposedAndSlicedInputs) {
  // C = (X^T)[0:3] @ W with X [4,5] -> X^T [5,4] -> rows 0..2 -> [3,4].
  const auto x_data = Iota(20);
  auto x = MakeTensor(x_data, {4, 5}, GetDevice());
  const std::vector<float> w_data{1, 0, 2, -1, 0, 1, 1, 1};  // [4,2]
  auto w = MakeTensor(w_data, {4, 2}, GetDevice());
  auto lhs = x->Transpose(0, 1)->Narrow(0, 0, 3);
  auto c = lhs->Matmul(w);
  const auto l = ReferenceGather(x_data, {3, 4}, {1, 5}, 0);
  std::vector<float> expected(6, 0.0f);
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 2; ++j) {
      for (int k = 0; k < 4; ++k) {
        expected[i * 2 + j] += l[i * 4 + k] * w_data[k * 2 + j];
      }
    }
  }
  ExpectValues(c, expected);
}

TEST_P(StridedOpsTest, Bfloat16TransposeRoundTripIsExact) {
  auto x32 = MakeTensor(Iota(24, -12.0f), {4, 6}, GetDevice());
  auto x16 = std::make_shared<Tensor>(x32->To(DataType::kBFLOAT16));
  auto t16 = layout::CloneContiguous(x16->Transpose(0, 1));
  auto back = std::make_shared<Tensor>(t16->To(DataType::kFLOAT32));
  ExpectValues(back, ReferenceGather(Iota(24, -12.0f), {6, 4}, {1, 6}, 0));
}

TEST_P(StridedOpsTest, GemmPlannerClassifiesOperands) {
  using layout::ClassifyMatrix;
  using layout::MatrixLayout;
  auto rm = ClassifyMatrix({3, 4}, {4, 1});
  EXPECT_EQ(rm.layout, MatrixLayout::kRowMajor);
  EXPECT_EQ(rm.ld, 4);
  auto cm = ClassifyMatrix({4, 3}, {1, 4});  // transposed view
  EXPECT_EQ(cm.layout, MatrixLayout::kColMajor);
  EXPECT_EQ(cm.ld, 4);
  auto sliced = ClassifyMatrix({3, 2}, {6, 1});  // column narrow: large ld
  EXPECT_EQ(sliced.layout, MatrixLayout::kRowMajor);
  EXPECT_EQ(sliced.ld, 6);
  EXPECT_EQ(ClassifyMatrix({3, 4}, {8, 2}).layout, MatrixLayout::kNeedPack);
  // [T,B,D] -> [B,T,D] transposed view: batch stride D, ld B*D (interleaved).
  auto inter = ClassifyMatrix({80, 64, 64}, {64, 80 * 64, 1});
  EXPECT_EQ(inter.layout, MatrixLayout::kRowMajor);
  EXPECT_EQ(inter.batch, 80);
  EXPECT_EQ(inter.batch_stride, 64);
  EXPECT_EQ(inter.ld, 80 * 64);
  // [B,H,T,D] with H,B not collapsible into one uniform batch stride.
  EXPECT_EQ(ClassifyMatrix({2, 3, 4, 5}, {60, 5, 15, 1}).layout,
            MatrixLayout::kNeedPack);
}

TEST_P(StridedOpsTest, ZeroCopyGemmOnStridedViewsViaBackendGemm) {
  // Drives the backend's registered "Gemm" kernel (on MetaX C550 the
  // unmodified {kPrivateUse1, "Gemm"} -> mcblasGemm(StridedBatched)Ex) on
  // strided views without materializing them.
  if (!Dispatcher::Instance().HasKernel({GetDevice().type(), "Gemm"})) {
    GTEST_SKIP() << "no Gemm kernel registered for this device";
  }
  constexpr int64_t T = 5, B = 3, D = 4, N = 2;
  const auto x_data = Iota(T * B * D, -7.0f);  // [T,B,D] sequence-major
  const std::vector<float> w_data{1, -1, 0.5f, 2, -2, 0, 1, 1};  // [D,N]
  auto x = MakeTensor(x_data, {T, B, D}, GetDevice());
  auto w = MakeTensor(w_data, {D, N}, GetDevice());
  // A = X viewed as [B,T,D]: batch stride D, row stride (ld) B*D.
  auto a = x->Transpose(0, 1);
  // B operand as a transposed view of W^T to also exercise op = T.
  auto wt = MakeTensor(HostValues(w->Transpose(0, 1)), {N, D}, GetDevice());
  auto b = wt->Transpose(0, 1)->Unsqueeze(0)->Expand({B, D, N});
  // Expand gives batch stride 0, which batched mcBLAS rejects: the planner
  // must refuse it rather than emit stride 0.
  auto c =
      std::make_shared<Tensor>(Shape{B, T, N}, DataType::kFLOAT32, GetDevice());
  EXPECT_FALSE(layout::PlanGemm(*a, *b, *c, 1.0f, 0.0f).ok);

  // Per-batch weights: materialize W^T batched as [B,N,D] and view as
  // [B,D,N] (column-major operand, positive batch stride).
  std::vector<float> wt_batched;
  for (int64_t i = 0; i < B; ++i) {
    const auto wt_host = HostValues(wt);
    wt_batched.insert(wt_batched.end(), wt_host.begin(), wt_host.end());
  }
  auto wtb = MakeTensor(wt_batched, {B, N, D}, GetDevice());
  auto bb = wtb->Transpose(1, 2);  // [B,D,N], strides [N*D, 1, D]
  const auto launches_before = LayoutFeedback::Instance().TotalCount();
  auto plan = layout::PlanGemm(*a, *bb, *c, 1.0f, 0.0f);
  ASSERT_TRUE(plan.ok) << plan.reason;
  EXPECT_EQ(plan.params.batch_count, B);
  EXPECT_EQ(plan.params.ldb, B * D);  // interleaved large leading dimension
  EXPECT_EQ(plan.params.stride_b, D);
  EXPECT_EQ(plan.params.trans_a, kernels::GemmTranspose::kTranspose);
  const auto version = c->Version();
  ASSERT_TRUE(layout::ExecuteGemm(*a, *bb, *c, 1.0f, 0.0f));
  EXPECT_EQ(c->Version(), version + 1);
  EXPECT_EQ(LayoutFeedback::Instance().TotalCount(), launches_before);

  std::vector<float> expected(B * T * N, 0.0f);
  for (int64_t bi = 0; bi < B; ++bi) {
    for (int64_t t = 0; t < T; ++t) {
      for (int64_t n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (int64_t d = 0; d < D; ++d) {
          acc += x_data[(t * B + bi) * D + d] * w_data[d * N + n];
        }
        expected[(bi * T + t) * N + n] = acc;
      }
    }
  }
  const auto actual = HostValues(c);
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(actual[i], expected[i], 1e-4f) << "at " << i;
  }
}

TEST_P(StridedOpsTest, PathAUltraInterleavedGqaZeroCopyAttentionViaGemm) {
  // Exercises Path A-Ultra's interleaved large-LD GQA attention GEMMs
  // (Group 3: S_r = alpha * Q_r @ K^T, Group 4: Y_r = P_r @ V written directly
  // into [T,B,H,D] with zero transposes/copies) through Tensor views +
  // layout::PlanGemm + unmodified {kPrivateUse1, "Gemm"} on rectangular T!=D.
  if (!Dispatcher::Instance().HasKernel({GetDevice().type(), "Gemm"})) {
    GTEST_SKIP() << "no Gemm kernel registered for this device";
  }
  constexpr int64_t T = 5, B = 2, G = 2, R = 3, H = G * R, D = 4;
  constexpr int64_t U = B * G;
  constexpr int64_t L_Q = B * H * D;   // interleaved Q/Y row stride
  constexpr int64_t L_KV = B * G * D;  // interleaved K/V row stride
  constexpr int64_t s_Q = R * D;
  constexpr int64_t s_KV = D;
  constexpr float alpha = 0.5f;

  // Deterministic small values in [T, B, H, D] and [T, B, G, D].
  std::vector<float> q_data(T * L_Q), k_data(T * L_KV), v_data(T * L_KV);
  for (size_t i = 0; i < q_data.size(); ++i) {
    q_data[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.25f;
  }
  for (size_t i = 0; i < k_data.size(); ++i) {
    k_data[i] =
        static_cast<float>(static_cast<int>((i * 3 + 1) % 5) - 2) * 0.5f;
    v_data[i] =
        static_cast<float>(static_cast<int>((i * 5 + 2) % 7) - 3) * 0.25f;
  }

  auto Q = MakeTensor(q_data, {T, B, H, D}, GetDevice());
  auto K = MakeTensor(k_data, {T, B, G, D}, GetDevice());
  auto V = MakeTensor(v_data, {T, B, G, D}, GetDevice());
  auto S = std::make_shared<Tensor>(Shape{R, U, T, T}, DataType::kFLOAT32,
                                    GetDevice());
  auto Y = std::make_shared<Tensor>(Shape{T, B, H, D}, DataType::kFLOAT32,
                                    GetDevice());
  Y->Fill(-999.0f);  // sentinel: every replica r writes disjointly into Y

  // K^T viewed as [U, D, T] with batch stride D and col-major strides (1, L_KV)
  auto Kt_view = K->AsStridedInternal({U, D, T}, {s_KV, 1, L_KV}, 0);
  auto V_view = V->AsStridedInternal({U, T, D}, {s_KV, L_KV, 1}, 0);

  const auto fb_before = LayoutFeedback::Instance().TotalCount();
  for (int64_t r = 0; r < R; ++r) {
    auto Q_r = Q->AsStridedInternal({U, T, D}, {s_Q, L_Q, 1}, r * D);
    auto S_r = S->AsStridedInternal({U, T, T}, {T * T, T, 1}, r * U * T * T);
    auto Y_r = Y->AsStridedInternal({U, T, D}, {s_Q, L_Q, 1}, r * D);

    // Group 3: S_r[U, T, T] = alpha * Q_r[U, T, D] @ K^T[U, D, T]
    auto plan_s = layout::PlanGemm(*Q_r, *Kt_view, *S_r, alpha, 0.0f);
    ASSERT_TRUE(plan_s.ok) << plan_s.reason;
    EXPECT_EQ(plan_s.params.batch_count, U);
    EXPECT_EQ(plan_s.params.ldb, L_Q);
    EXPECT_EQ(plan_s.params.lda, L_KV);
    Dispatcher::Instance().Call<void>({GetDevice().type(), "Gemm"}, GetDevice(),
                                      plan_s.params);

    // Group 4: Y_r[U, T, D] = S_r[U, T, T] @ V[U, T, D] (interleaved large-LD
    // write!)
    auto plan_y = layout::PlanGemm(*S_r, *V_view, *Y_r, 1.0f, 0.0f);
    ASSERT_TRUE(plan_y.ok) << plan_y.reason;
    EXPECT_EQ(plan_y.params.ldc, L_Q);
    EXPECT_EQ(plan_y.params.stride_c, s_Q);
    Dispatcher::Instance().Call<void>({GetDevice().type(), "Gemm"}, GetDevice(),
                                      plan_y.params);
  }
  // Zero materializations / copies across all 2*R strided batched GEMMs!
  EXPECT_EQ(LayoutFeedback::Instance().TotalCount(), fb_before);

  // Independent FP64 host reference for Y[t, b, g*R + r, d].
  std::vector<float> expected(T * L_Q, 0.0f);
  for (int64_t u = 0; u < U; ++u) {
    for (int64_t r = 0; r < R; ++r) {
      std::vector<double> scores(T * T, 0.0);
      for (int64_t ti = 0; ti < T; ++ti) {
        for (int64_t tj = 0; tj < T; ++tj) {
          double acc = 0.0;
          for (int64_t d = 0; d < D; ++d) {
            const double qv = q_data[ti * L_Q + u * s_Q + r * D + d];
            const double kv = k_data[tj * L_KV + u * s_KV + d];
            acc += qv * kv;
          }
          scores[ti * T + tj] = static_cast<double>(alpha) * acc;
        }
      }
      for (int64_t ti = 0; ti < T; ++ti) {
        for (int64_t d = 0; d < D; ++d) {
          double acc = 0.0;
          for (int64_t tj = 0; tj < T; ++tj) {
            acc += scores[ti * T + tj] * v_data[tj * L_KV + u * s_KV + d];
          }
          expected[ti * L_Q + u * s_Q + r * D + d] = static_cast<float>(acc);
        }
      }
    }
  }
  const auto actual = HostValues(Y);
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(actual[i], expected[i], 1e-4f) << "at " << i;
  }
}

TEST_P(StridedOpsTest, GemmPlannerRejectsOverlappingOutputBatches) {
  // Counterexample: C.sizes=[2,2,2], C.strides=[1,2,1] over 5 elements
  // has overlapping output batches and must be rejected.
  auto a = MakeTensor(Iota(8), {2, 2, 2}, GetDevice());
  auto b = MakeTensor(Iota(8), {2, 2, 2}, GetDevice());
  auto backing = MakeTensor(std::vector<float>(5, 0.0f), {5}, GetDevice());
  auto overlapping_c = backing->AsStridedInternal({2, 2, 2}, {1, 2, 1}, 0);
  auto plan = layout::PlanGemm(*a, *b, *overlapping_c, 1.0f, 0.0f);
  EXPECT_FALSE(plan.ok);
  EXPECT_NE(plan.reason.find("overlapping"), std::string::npos);

  // Empty batch must succeed as a safe no-op without invoking BLAS.
  auto empty_a = MakeTensor({}, {0, 2, 2}, GetDevice());
  auto empty_b = MakeTensor({}, {0, 2, 2}, GetDevice());
  auto empty_c = MakeTensor({}, {0, 2, 2}, GetDevice());
  auto empty_plan = layout::PlanGemm(*empty_a, *empty_b, *empty_c, 1.0f, 0.0f);
  EXPECT_TRUE(empty_plan.ok);
  EXPECT_TRUE(empty_plan.is_noop);

  // K==0 on nonempty C with beta==0 must zero C (C = 0*C) rather than no-op.
  auto k0_a = MakeTensor({}, {2, 0}, GetDevice());
  auto k0_b = MakeTensor({}, {0, 3}, GetDevice());
  auto k0_c = MakeTensor(std::vector<float>(6, 7.0f), {2, 3}, GetDevice());
  auto k0_plan = layout::PlanGemm(*k0_a, *k0_b, *k0_c, 1.0f, 0.0f);
  EXPECT_TRUE(k0_plan.ok);
  EXPECT_FALSE(k0_plan.is_noop);
  EXPECT_TRUE(k0_plan.zero_output_only);
  EXPECT_TRUE(layout::ExecuteGemm(*k0_a, *k0_b, *k0_c, 1.0f, 0.0f));
  ExpectValues(k0_c, std::vector<float>(6, 0.0f));
}

TEST_P(StridedOpsTest, NoncontiguousHostTransferSurvivesHostBufferReuse) {
  SKIP_CPU();
  constexpr int rows = 64, cols = 128;
  std::vector<std::shared_ptr<Tensor>> copies;
  for (int i = 0; i < 16; ++i) {
    auto src = MakeTensor(Iota(rows * cols, i), {rows, cols}, Device());
    auto view = src->Transpose(0, 1);
    ASSERT_FALSE(view->IsContiguous());
    copies.push_back(std::make_shared<Tensor>(view->To(GetDevice())));
    // Reuse the staging allocation size before synchronizing or reading back.
    src->Fill(-1.0f);
    auto reuse =
        std::make_shared<Tensor>(Shape{cols, rows}, DataType::kFLOAT32);
    reuse->Fill(-2.0f);
  }
  for (size_t i = 0; i < copies.size(); ++i) {
    EXPECT_EQ(copies[i]->GetDevice(), GetDevice());
    ExpectValues(copies[i], ReferenceGather(Iota(rows * cols, i), {cols, rows},
                                            {1, cols}, 0));
  }
}

TEST_P(StridedOpsTest, ZeroKGemmStackOutputWritesOnlyWhenRequired) {
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    Tensor a({2, 0}, dtype, GetDevice());
    Tensor b({0, 2}, dtype, GetDevice());
    for (float beta : {0.0f, 1.0f, 0.5f}) {
      SCOPED_TRACE(beta);
      Tensor c({2, 2}, dtype, GetDevice());
      auto initial = MakeTensor({-4, 2, 8, 6}, {2, 2}, GetDevice());
      c.CopyFrom(initial->To(dtype));
      const auto version = c.Version();
      const auto plan = layout::PlanGemm(a, b, c, 1.0f, beta);
      ASSERT_TRUE(plan.ok) << plan.reason;
      EXPECT_EQ(plan.zero_output_only, beta == 0.0f);
      EXPECT_EQ(plan.scale_output_only, beta == 0.5f);
      EXPECT_EQ(plan.is_noop, beta == 1.0f);
      ASSERT_TRUE(layout::ExecuteGemm(a, b, c, 1.0f, beta));
      EXPECT_EQ(c.Version(), version + (beta != 1.0f));
      auto out = std::make_shared<Tensor>(c.Detach()->To(DataType::kFLOAT32));
      ExpectValues(out, {-4 * beta, 2 * beta, 8 * beta, 6 * beta});
    }
  }
}

TEST_P(StridedOpsTest, ZeroKGemmPreservesPaddingAndAliases) {
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    Tensor a({2, 0}, dtype, GetDevice());
    Tensor b({0, 2}, dtype, GetDevice());
    auto base = std::make_shared<Tensor>(
        MakeTensor({9, 2, 4, 9, 6, 8}, {2, 3}, GetDevice())->To(dtype));
    auto view = base->Narrow(1, 1, 2);
    ASSERT_FALSE(view->IsContiguous());
    const auto before = base->Version();
    ASSERT_TRUE(layout::ExecuteGemm(a, b, *view, 1.0f, 0.5f));
    EXPECT_EQ(base->Version(), before + 1);
    ExpectValues(std::make_shared<Tensor>(base->To(DataType::kFLOAT32)),
                 {9, 1, 2, 9, 3, 4});
    ASSERT_TRUE(layout::ExecuteGemm(a, b, *view, 1.0f, 0.0f));
    EXPECT_EQ(base->Version(), before + 2);
    ExpectValues(std::make_shared<Tensor>(base->To(DataType::kFLOAT32)),
                 {9, 0, 0, 9, 0, 0});
  }
}

TEST_P(StridedOpsTest, EmptyGemmDoesNotWriteOrBumpVersion) {
  for (const auto &shape : {Shape{0, 2, 3}, Shape{2, 0, 3}, Shape{2, 3, 0}}) {
    Tensor a({shape[0], shape[1], 4}, DataType::kFLOAT32, GetDevice());
    Tensor b({shape[0], 4, shape[2]}, DataType::kFLOAT32, GetDevice());
    Tensor c(shape, DataType::kFLOAT32, GetDevice());
    const auto version = c.Version();
    ASSERT_TRUE(layout::ExecuteGemm(a, b, c, 1.0f, 0.0f));
    EXPECT_EQ(c.Version(), version);
  }
}

TEST_P(StridedOpsTest, UnavailableGemmReturnsErrorWithoutWriting) {
  if (Dispatcher::Instance().HasKernel({GetDevice().type(), "Gemm"})) {
    GTEST_SKIP() << "Gemm is registered on this device";
  }
  auto a = MakeTensor({1}, {1, 1}, GetDevice());
  auto c = MakeTensor({3}, {1, 1}, GetDevice());
  const auto version = c->Version();
  std::string error;
  EXPECT_FALSE(layout::ExecuteGemm(*a, *a, *c, 1.0f, 0.0f, &error));
  EXPECT_NE(error.find("Gemm kernel"), std::string::npos);
  EXPECT_EQ(c->Version(), version);
  ExpectValues(c, {3});
}

TEST_P(StridedOpsTest, ZeroKGemmBf16UsesFp32ComputeForNonBf16Beta) {
  Tensor a({2, 0}, DataType::kBFLOAT16, GetDevice());
  Tensor b({0, 2}, DataType::kBFLOAT16, GetDevice());
  auto init_f32 = MakeTensor({1.5f, -2.0f, 3.0f, 4.0f}, {2, 2}, GetDevice());
  for (float beta : {1.003f, 0.1f, -0.3f}) {
    SCOPED_TRACE(beta);
    Tensor c({2, 2}, DataType::kBFLOAT16, GetDevice());
    c.CopyFrom(init_f32->To(DataType::kBFLOAT16));
    ASSERT_TRUE(layout::ExecuteGemm(a, b, c, 1.0f, beta));
    auto got = std::make_shared<Tensor>(c.Detach()->To(DataType::kFLOAT32));
    // Single-rounding FP32 reference: cast_bf16(float(c_bf16) * beta).
    auto ref_f32 =
        MakeTensor({1.5f * beta, -2.0f * beta, 3.0f * beta, 4.0f * beta},
                   {2, 2}, GetDevice());
    auto ref_bf16 = std::make_shared<Tensor>(ref_f32->To(DataType::kBFLOAT16));
    auto ref_bf16_f32 =
        std::make_shared<Tensor>(ref_bf16->To(DataType::kFLOAT32));
    auto expected = HostValues(ref_bf16_f32);
    ExpectValues(got, expected);
  }
}

TEST_P(StridedOpsTest, StridedLinearZeroCopyForwardAndBackward) {
  const bool has_gemm =
      Dispatcher::Instance().HasKernel({GetDevice().type(), "Gemm"});
  auto scaled = [](int n, float bias) {
    std::vector<float> v(n);
    for (int i = 0; i < n; ++i) {
      v[i] = (((i * 7 + 3) % 13) - 6) * 0.1f + bias;
    }
    return v;
  };
  auto run_case = [&](bool with_bias, DataType dtype) {
    SCOPED_TRACE(with_bias ? "with_bias" : "no_bias");
    // Transposed input [5, 4] and transposed weight [3, 4].
    auto x_raw_f32 = MakeTensor(scaled(20, 0.05f), {4, 5}, GetDevice());
    auto w_raw_f32 = MakeTensor(scaled(12, -0.05f), {4, 3}, GetDevice());
    auto b_f32 = MakeTensor({0.25f, -0.5f, 0.75f}, {3}, GetDevice());
    auto go_f32 = MakeTensor(scaled(15, 0.1f), {5, 3}, GetDevice());

    auto make_leaf = [&](const std::shared_ptr<Tensor> &src) {
      auto t = std::make_shared<Tensor>(src->To(dtype));
      t->RequiresGrad();
      return t;
    };

    // Contiguous reference.
    auto x_ref = make_leaf(x_raw_f32->Transpose(0, 1)->Contiguous());
    auto w_ref = make_leaf(w_raw_f32->Transpose(0, 1)->Contiguous());
    auto b_ref = make_leaf(b_f32);
    auto y_ref =
        with_bias
            ? std::make_shared<autograd::Linear>()->Apply(
                  {x_ref, w_ref, b_ref})[0]
            : std::make_shared<autograd::Linear>()->Apply({x_ref, w_ref})[0];
    y_ref->Backward(std::make_shared<Tensor>(go_f32->To(dtype)));

    // Strided zero-copy path.
    auto x_base = make_leaf(x_raw_f32);
    auto w_base = make_leaf(w_raw_f32);
    auto b_str = make_leaf(b_f32);
    auto x_view = x_base->Transpose(0, 1);
    auto w_view = w_base->Transpose(0, 1);
    ASSERT_FALSE(x_view->IsContiguous());
    ASSERT_FALSE(w_view->IsContiguous());

    LayoutFeedback::Instance().Reset();
    auto y_str =
        with_bias
            ? std::make_shared<autograd::Linear>()->Apply(
                  {x_view, w_view, b_str})[0]
            : std::make_shared<autograd::Linear>()->Apply({x_view, w_view})[0];
    if (has_gemm) {
      EXPECT_EQ(LayoutFeedback::Instance().TotalCount(), 0);
    }
    y_str->Backward(std::make_shared<Tensor>(go_f32->To(dtype)));
    if (has_gemm && dtype == DataType::kFLOAT32) {
      EXPECT_EQ(LayoutFeedback::Instance().TotalCount(), 0);
    }

    const float tol = dtype == DataType::kBFLOAT16 ? 5e-2f : 1e-4f;
    auto check_near = [&](const std::shared_ptr<Tensor> &actual_t,
                          const std::shared_ptr<Tensor> &expected_t) {
      const auto actual = HostValues(
          std::make_shared<Tensor>(actual_t->To(DataType::kFLOAT32)));
      const auto expected = HostValues(
          std::make_shared<Tensor>(expected_t->To(DataType::kFLOAT32)));
      ASSERT_EQ(actual.size(), expected.size());
      for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], tol) << "at " << i;
      }
    };
    check_near(y_str, y_ref);
    check_near(x_base->grad()->Transpose(0, 1)->Contiguous(), x_ref->grad());
    check_near(w_base->grad()->Transpose(0, 1)->Contiguous(), w_ref->grad());
    if (with_bias) {
      check_near(b_str->grad(), b_ref->grad());
    }
  };

  run_case(false, DataType::kFLOAT32);
  run_case(true, DataType::kFLOAT32);
  if (has_gemm) {
    run_case(false, DataType::kBFLOAT16);
    run_case(true, DataType::kBFLOAT16);
  }
}

TEST_P(StridedOpsTest, StridedBf16LinearAccumulatesBiasBeforeRounding) {
  const auto device = GetDevice();
  if (!Dispatcher::Instance().HasKernel({device.type(), "Gemm"})) {
    GTEST_SKIP() << "No BF16 Gemm kernel registered";
  }
  auto bf16 = [&](const std::vector<float> &values, const Shape &shape) {
    return std::make_shared<Tensor>(
        MakeTensor(values, shape, device)->To(DataType::kBFLOAT16));
  };
  auto x = bf16({0, 1, 1, 0, 1, 1}, {2, 3})->Narrow(1, 1, 2);
  auto w = bf16({256, 1}, {1, 2});
  auto b = bf16({-256}, {1});
  ASSERT_FALSE(x->IsContiguous());
  auto y = std::make_shared<autograd::Linear>()->Apply({x, w, b})[0];
  EXPECT_EQ(LayoutFeedback::Instance().TotalCount(), 0);
  EXPECT_EQ(y->Dtype(), DataType::kBFLOAT16);
  ExpectValues(std::make_shared<Tensor>(y->To(DataType::kFLOAT32)), {1, 1});
}

TEST_P(StridedOpsTest, RankNineLinearBroadcastsBiasAcrossFlattenedRows) {
  const auto device = GetDevice();
  auto x = MakeTensor(Iota(12), {2, 1, 1, 1, 1, 1, 1, 2, 3}, device)
               ->Narrow(8, 0, 2);
  ASSERT_FALSE(x->IsContiguous());
  auto w = MakeTensor({1, 0, 0, 1}, {2, 2}, device);
  auto b = MakeTensor({3, -1}, {2}, device);
  auto y = std::make_shared<autograd::Linear>()->Apply({x, w, b})[0];
  EXPECT_EQ(y->Dims(), x->Dims());
  if (Dispatcher::Instance().HasKernel({device.type(), "Gemm"})) {
    EXPECT_EQ(LayoutFeedback::Instance().TotalCount(), 0);
  }
  ExpectValues(y, {3, 0, 6, 3, 9, 6, 12, 9});
}

TEST_P(StridedOpsTest, LinearWithSlicedBiasForwardAndBackward) {
  const auto device = GetDevice();
  auto x = MakeTensor({1, 2, 3, 4}, {2, 2}, device)->RequiresGrad();
  auto w = MakeTensor({1, 0, 0, 1}, {2, 2}, device)->RequiresGrad();
  auto b = MakeTensor({0, 5, 0, -2}, {4}, device)->RequiresGrad();
  auto bias = b->Slice(0, 1, 4, 2);
  ASSERT_FALSE(bias->IsContiguous());
  auto y = std::make_shared<autograd::Linear>()->Apply(
      {x->Transpose(0, 1), w, bias})[0];
  ExpectValues(y, {6, 1, 7, 2});
  y->Backward(MakeTensor({1, 2, 3, 4}, {2, 2}, device));
  ExpectValues(x->grad(), {1, 3, 2, 4});
  ExpectValues(w->grad(), {7, 15, 10, 22});
  ExpectValues(b->grad(), {0, 4, 0, 6});
}

TEST_P(StridedOpsTest, EmptyMatmulAndBatchedMatmulForwardAndBackward) {
  const auto device = GetDevice();
  auto run = [&](const Shape &lhs, const Shape &rhs, const Shape &out) {
    auto a =
        MakeTensor(Iota(layout::NumElements(lhs)), lhs, device)->RequiresGrad();
    auto b =
        MakeTensor(Iota(layout::NumElements(rhs)), rhs, device)->RequiresGrad();
    auto y = a->Matmul(b);
    ExpectZeros(y, out);
    y->Backward(MakeTensor(Iota(y->NumElements(), 1.f), out, device));
    ExpectZeros(a->grad(), lhs);
    ExpectZeros(b->grad(), rhs);
  };
  run({0, 3}, {3, 4}, {0, 4});
  run({2, 3}, {3, 0}, {2, 0});
  run({2, 0}, {0, 4}, {2, 4});
  run({0, 2, 3}, {0, 3, 4}, {0, 2, 4});
  run({2, 0, 3}, {2, 3, 4}, {2, 0, 4});
  run({2, 2, 3}, {2, 3, 0}, {2, 2, 0});
  run({2, 2, 0}, {2, 0, 4}, {2, 2, 4});
}

TEST_P(StridedOpsTest, EmptyLinearForwardAndBackward) {
  const auto device = GetDevice();
  auto run = [&](Shape dims, int64_t features, bool with_bias) {
    const Shape weight_dims{features, dims.back()};
    auto x = MakeTensor(Iota(layout::NumElements(dims)), dims, device)
                 ->RequiresGrad();
    auto w =
        MakeTensor(Iota(layout::NumElements(weight_dims)), weight_dims, device)
            ->RequiresGrad();
    std::vector<Ptr> inputs{x, w};
    if (with_bias) {
      inputs.push_back(
          MakeTensor(Iota(features, 3.f), {features}, device)->RequiresGrad());
    }
    auto y = std::make_shared<autograd::Linear>()->Apply(inputs)[0];
    dims.back() = features;
    EXPECT_EQ(y->Dims(), dims);
    EXPECT_TRUE(y->IsContiguous());
    if (with_bias && y->NumElements() != 0) {
      ExpectValues(y, {3, 4, 3, 4});
    } else {
      ExpectZeros(y, dims);
    }
    y->Backward(MakeTensor(Iota(y->NumElements(), 1.f), dims, device));
    ExpectZeros(x->grad(), x->Dims());
    ExpectZeros(w->grad(), weight_dims);
    if (with_bias) {
      if (y->NumElements() != 0) {
        ExpectValues(inputs[2]->grad(), {4, 6});
      } else {
        ExpectZeros(inputs[2]->grad(), {features});
      }
    }
  };
  for (bool bias : {false, true}) {
    run({2, 0, 3}, 2, bias);
    run({2, 3}, 0, bias);
    run({1, 1, 1, 1, 1, 1, 1, 2, 0}, 2, bias);
  }
}

TEST_P(StridedOpsTest, EmptyOperandsStillRequireCompatibleShapes) {
  ONLY_CPU();
  auto a = MakeTensor({}, {2, 0, 3}, GetDevice());
  auto b = MakeTensor({}, {1, 3, 0}, GetDevice());
  EXPECT_DEATH(a->Matmul(b), "matching batch dimensions");
  auto w = MakeTensor({}, {0, 2}, GetDevice());
  EXPECT_DEATH(std::make_shared<autograd::Linear>()->Apply({a, w}),
               "in_features");
}

namespace {
Ptr Reduce(const std::string &op, const Ptr &x, int64_t dim,
           bool keep_dim = false) {
  return Dispatcher::Instance().Call<Ptr>(
      {x->GetDevice().type(), op + "Forward"}, x, dim, keep_dim);
}

Ptr ReduceGrad(const std::string &op, const Ptr &dy, const Ptr &x, const Ptr &y,
               int64_t dim, bool keep_dim = false) {
  const Dispatcher::KeyT key{x->GetDevice().type(), op + "Backward"};
  if (op == "Sum" || op == "Mean") {
    return Dispatcher::Instance().Call<Ptr>(key, dy, x->Dims(), dim, keep_dim);
  }
  return Dispatcher::Instance().Call<Ptr>(key, dy, x, y, dim, keep_dim);
}
}  // namespace

TEST_P(StridedOpsTest, CpuReductionsAcrossAxesAndScalars) {
  ONLY_CPU();
  auto x = MakeTensor(Iota(8, 1.f), {2, 2, 2}, GetDevice());
  auto scalar = MakeTensor({3}, {}, GetDevice());
  auto tied = MakeTensor({3, 3}, {2}, GetDevice());
  for (const std::string op : {"Sum", "Mean", "Max", "Min"}) {
    SCOPED_TRACE(op);
    for (int64_t axis : {0, 1, 2}) {
      SCOPED_TRACE(axis);
      const int64_t stride = 4 >> axis;
      const bool keep_dim = axis == 1;
      const int64_t dim = axis == 2 ? -1 : axis;
      auto y = Reduce(op, x, dim, keep_dim);
      EXPECT_EQ(y->Dims(), keep_dim ? Shape({2, 1, 2}) : Shape({2, 2}));
      auto dy = MakeTensor({2, 4, 6, 8}, y->Dims(), GetDevice());
      std::vector<float> values, grads(8, 0.f);
      for (int64_t i = 0; i < 4; ++i) {
        const auto lo = (i / stride) * 2 * stride + i % stride;
        const auto hi = lo + stride;
        const float a = lo + 1, b = hi + 1;
        const float g = (i + 1) * 2;
        if (op == "Sum" || op == "Mean") {
          const float scale = op == "Mean" ? 0.5f : 1.f;
          values.push_back((a + b) * scale);
          grads[lo] = grads[hi] = g * scale;
        } else {
          values.push_back(op == "Max" ? b : a);
          grads[op == "Max" ? hi : lo] = g;
        }
      }
      ExpectValues(y, values);
      ExpectValues(ReduceGrad(op, dy, x, y, dim, keep_dim), grads);
    }
    auto y = Reduce(op, tied, 0);
    EXPECT_TRUE(y->Dims().empty());
    ExpectValues(y, {op == "Sum" ? 6.f : 3.f});
    const float g = op == "Mean" ? 1.5f : 3.f;
    ExpectValues(ReduceGrad(op, scalar, tied, y, 0), {g, g});
    auto result = Reduce(op, scalar, -1, true);
    EXPECT_TRUE(result->Dims().empty());
    ExpectValues(result, {3});
    ExpectValues(ReduceGrad(op, scalar, scalar, result, -1, true), {3});
  }
}

TEST_P(StridedOpsTest, CpuReductionsHandleEmptyDimensions) {
  ONLY_CPU();
  auto x = MakeTensor({}, {2, 0, 3}, GetDevice());
  auto dy = MakeTensor(Iota(6), {2, 3}, GetDevice());
  for (const std::string op : {"Sum", "Mean", "Max", "Min"}) {
    SCOPED_TRACE(op);
    for (int64_t dim : {0, 2}) {
      auto y = Reduce(op, x, dim);
      EXPECT_EQ(y->NumElements(), 0);
      ExpectZeros(ReduceGrad(op, y, x, y, dim), x->Dims());
    }
    ExpectZeros(ReduceGrad(op, dy, x, dy, 1), x->Dims());
    if (op == "Sum") {
      ExpectZeros(Reduce(op, x, 1), {2, 3});
    } else if (op == "Mean") {
      auto mean = Reduce(op, x, 1);
      ASSERT_EQ(mean->Dims(), (Shape{2, 3}));
      for (float value : HostValues(mean)) {
        EXPECT_TRUE(std::isnan(value));
      }
    } else {
      EXPECT_DEATH(Reduce(op, x, 1), "reduction over empty dimension");
    }
  }
}

TEST_P(StridedOpsTest, CpuReductionsRejectBf16AndInvalidAxes) {
  ONLY_CPU();
  auto x = MakeTensor({1, 2}, {2}, GetDevice());
  auto y = MakeTensor({2}, {}, GetDevice());
  auto bf16 = std::make_shared<Tensor>(x->To(DataType::kBFLOAT16));
  auto grad = std::make_shared<Tensor>(y->To(DataType::kBFLOAT16));
  for (const std::string op : {"Sum", "Mean", "Max", "Min"}) {
    SCOPED_TRACE(op);
    EXPECT_DEATH(Reduce(op, bf16, 0), "CPU kernel supports FLOAT32 only");
    EXPECT_DEATH(ReduceGrad(op, grad, bf16, grad, 0),
                 "CPU kernel supports FLOAT32 only");
    EXPECT_DEATH(ReduceGrad(op, y, x, y, -2), "dimension out of range");
  }
}

TEST_P(StridedOpsTest, DirectBinaryBackwardRejectsInvalidOperandShapes) {
  using Grads = std::pair<Ptr, Ptr>;
  auto dy = MakeTensor(Iota(6), {2, 3}, GetDevice());
  for (const std::string op : {"AddBackward", "SubBackward"}) {
    SCOPED_TRACE(op);
    auto kernel = Dispatcher::Instance().GetKernel({GetDevice().type(), op});
    EXPECT_DEATH(kernel.Call<Grads>(dy, Shape({2, 3}), Shape{-1}),
                 "negative operand dimension");
    EXPECT_DEATH(kernel.Call<Grads>(dy, Shape({1, 3}), Shape{3}),
                 "first operand must match");
    EXPECT_DEATH(kernel.Call<Grads>(dy, Shape({2, 3}), Shape{2}),
                 "cannot broadcast second operand");
    EXPECT_DEATH(kernel.Call<Grads>(dy, Shape({2, 3}), Shape{0}),
                 IsAccelerator() ? "empty operand shape" : "cannot broadcast");
  }
}

TEST_P(StridedOpsTest, MaskHandlesBroadcastEmptyAndCpuBf16Rejection) {
  const auto device = GetDevice();
  // Row-wise broadcast [2, 1] -> [2, 3]: row 0 unmasked, row 1 masked.
  auto x = MakeTensor({1, 2, 3, 4, 5, 6}, {2, 3}, device)->RequiresGrad();
  auto mask = MakeTensor({0, 1}, {2, 1}, device);
  auto y = x->MaskedFill(mask, -9.f);
  ExpectValues(y, {1, 2, 3, -9, -9, -9});
  y->Sum(1)->Sum(0)->Backward();
  ASSERT_NE(x->grad(), nullptr);
  ExpectValues(x->grad(), {1, 1, 1, 0, 0, 0});

  // Empty input with compatible empty mask must not divide by zero.
  auto empty_x =
      std::make_shared<Tensor>(Shape{0, 3}, DataType::kFLOAT32, device)
          ->RequiresGrad();
  auto empty_mask =
      std::make_shared<Tensor>(Shape{0, 1}, DataType::kFLOAT32, device);
  auto empty_y = empty_x->MaskedFill(empty_mask, -1.f);
  EXPECT_EQ(empty_y->Dims(), (Shape{0, 3}));
  auto empty_dy =
      std::make_shared<Tensor>(Shape{0, 3}, DataType::kFLOAT32, device);
  empty_y->Backward(empty_dy);
  ASSERT_NE(empty_x->grad(), nullptr);
  EXPECT_EQ(empty_x->grad()->Dims(), (Shape{0, 3}));

  if (device.IsCPU()) {
    auto bf16_x =
        std::make_shared<Tensor>(x->Detach()->To(DataType::kBFLOAT16));
    auto bf16_m =
        std::make_shared<Tensor>(mask->Detach()->To(DataType::kBFLOAT16));
    EXPECT_DEATH(bf16_x->MaskedFill(bf16_m, 0.f), "FLOAT32 only");
    EXPECT_DEATH(Dispatcher::Instance().Call<Ptr>(
                     {device.type(), "TriuForward"}, bf16_x, int64_t{0}),
                 "FLOAT32 only");
    EXPECT_DEATH(Dispatcher::Instance().Call<Ptr>(
                     {device.type(), "TrilForward"}, bf16_x, int64_t{0}),
                 "FLOAT32 only");
    auto bad_empty_m =
        std::make_shared<Tensor>(Shape{2, 0}, DataType::kFLOAT32, device);
    EXPECT_DEATH(x->Detach()->MaskedFill(bad_empty_m, 0.f), "broadcast");
  }
}

TEST_P(StridedOpsTest, SplitAndUnbindBackwardHandleEmptyAndMixedDtypes) {
  const auto device = GetDevice();
  // Empty [2, 0] split and unbind backward must not launch zero-block kernels.
  auto empty = std::make_shared<Tensor>(Shape{2, 0}, DataType::kFLOAT32, device)
                   ->RequiresGrad();
  auto unbound = empty->Unbind(0);
  ASSERT_EQ(unbound.size(), 2u);
  auto dy0 = std::make_shared<Tensor>(Shape{0}, DataType::kFLOAT32, device);
  unbound[0]->Backward(dy0);
  ASSERT_NE(empty->grad(), nullptr);
  EXPECT_EQ(empty->grad()->Dims(), (Shape{2, 0}));

  auto empty2 =
      std::make_shared<Tensor>(Shape{2, 0}, DataType::kFLOAT32, device)
          ->RequiresGrad();
  auto parts = empty2->SplitWithSizes({1, 1}, 0);
  ASSERT_EQ(parts.size(), 2u);
  auto dy_part =
      std::make_shared<Tensor>(Shape{1, 0}, DataType::kFLOAT32, device);
  parts[0]->Backward(dy_part);
  ASSERT_NE(empty2->grad(), nullptr);
  EXPECT_EQ(empty2->grad()->Dims(), (Shape{2, 0}));

  // CPU BF16 Unbind backward must not hit FP32-only StackForward crash.
  if (device.IsCPU()) {
    auto bf16 =
        std::make_shared<Tensor>(
            MakeTensor({1, 2, 3, 4}, {2, 2}, device)->To(DataType::kBFLOAT16))
            ->RequiresGrad();
    auto slices = bf16->Unbind(0);
    // Direct backward with mixed BF16/FP32 grads promotes rather than narrows.
    auto g0 = std::make_shared<Tensor>(
        MakeTensor({1, 2}, {2}, device)->To(DataType::kBFLOAT16));
    auto g1 = MakeTensor({3, 4}, {2}, device);  // FP32 promotes over BF16
    auto fn = slices[0]->grad_fn();
    ASSERT_NE(fn, nullptr);
    auto dx = fn->Backward({g0, g1})[0];
    EXPECT_EQ(dx->Dtype(), DataType::kFLOAT32);
    ExpectValues(dx, {1, 2, 3, 4});
    // Pure BF16 gradients also reconstruct cleanly on CPU without crashing.
    auto g1_bf16 = std::make_shared<Tensor>(
        MakeTensor({3, 4}, {2}, device)->To(DataType::kBFLOAT16));
    auto dx_bf16 = fn->Backward({g0, g1_bf16})[0];
    EXPECT_EQ(dx_bf16->Dtype(), DataType::kBFLOAT16);
    ExpectValues(std::make_shared<Tensor>(dx_bf16->To(DataType::kFLOAT32)),
                 {1, 2, 3, 4});
  }
}

TEST_P(StridedOpsTest, IrregularBatchMatmulMaterializesOnceAndChecksVersion) {
  ViewModeGuard guard(ViewMode::kStrided);
  // Build irregular-batch 4D leaf views [B=2, H=2, T=3, D=4] sliced from a
  // packed [B=2, T=3, 3*H*D] buffer, matching non-Ultra attention geometry
  // where PlanGemm rejects the irregular batch stride and falls back to
  // MatmulForward.
  auto qkv = MakeTensor(Iota(2 * 3 * 24), {2, 3, 24}, GetDevice());
  auto q = qkv->Slice(2, 0, 8)
               ->View({2, 3, 2, 4})
               ->Transpose(1, 2)
               ->Detach()
               ->RequiresGrad();
  auto kt = qkv->Slice(2, 8, 16)
                ->View({2, 3, 2, 4})
                ->Transpose(1, 2)
                ->Transpose(-2, -1)
                ->Detach()
                ->RequiresGrad();
  ASSERT_FALSE(q->IsContiguous());
  ASSERT_FALSE(kt->IsContiguous());

  auto &fb = LayoutFeedback::Instance();
  fb.Reset();
  auto out = q->Matmul(kt);
  const int64_t fwd_mats = fb.Count(LayoutEvent::kGateMaterialize);
  EXPECT_EQ(fwd_mats, 2);

  // Backward must reuse the cached dense operands without re-materializing
  // q or kt, while still producing exact gradients matching the contiguous
  // reference path.
  out->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1)->Backward();
  EXPECT_EQ(fb.Count(LayoutEvent::kGateMaterialize), fwd_mats);
  ASSERT_NE(q->grad(), nullptr);
  ASSERT_NE(kt->grad(), nullptr);

  auto q_ref = q->Contiguous()->Detach()->RequiresGrad();
  auto kt_ref = kt->Contiguous()->Detach()->RequiresGrad();
  auto out_ref = q_ref->Matmul(kt_ref);
  out_ref->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1)->Backward();
  infini_train::test::ExpectTensorNear(out, HostValues(out_ref), 1e-4f);
  infini_train::test::ExpectTensorNear(q->grad(), HostValues(q_ref->grad()),
                                       1e-4f);
  infini_train::test::ExpectTensorNear(kt->grad(), HostValues(kt_ref->grad()),
                                       1e-4f);

  // Saved tensor version checks must remain enforced even when dense copies
  // are cached for fallback backward.
  if (GetDevice().IsCPU()) {
    auto qkv2 =
        MakeTensor(Iota(2 * 3 * 24), {2, 3, 24}, GetDevice())->RequiresGrad();
    auto q2 = qkv2->Slice(2, 0, 8)->View({2, 3, 2, 4})->Transpose(1, 2);
    auto k2 = qkv2->Slice(2, 8, 16)->View({2, 3, 2, 4})->Transpose(1, 2);
    auto out2 = q2->Matmul(k2->Transpose(-2, -1));
    {
      autograd::NoGradGuard no_grad;
      qkv2->Fill(0.0f);
    }
    EXPECT_DEATH(out2->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1)->Backward(),
                 "modified by an inplace operation");
  }
}

INFINI_TRAIN_REGISTER_TEST(StridedOpsTest);
