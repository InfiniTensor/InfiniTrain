#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/common/strided_gemm.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/stride_feedback.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train::test {

class TensorStridedMatmulLinearTest : public InfiniTrainTest {};

namespace {

std::vector<float> ReadFloatValues(const std::shared_ptr<Tensor> &t) {
  auto dev = t->GetDevice();
  core::GetDeviceGuardImpl(dev.type())->SynchronizeDevice(dev);
  Tensor host = (dev.type() == Device::DeviceType::kCPU)
                    ? t->ContiguousCopy()
                    : t->To(Device()).ContiguousCopy();
  if (host.Dtype() != DataType::kFLOAT32) {
    host = host.To(DataType::kFLOAT32);
  }
  const auto *ptr = static_cast<const float *>(host.DataPtr());
  return std::vector<float>(ptr, ptr + host.NumElements());
}

std::shared_ptr<Tensor> MakePattern(const std::vector<int64_t> &dims,
                                    double scale, double phase, DataType dtype,
                                    const Device &dev,
                                    bool requires_grad = false,
                                    double offset = 0.0) {
  int64_t n = 1;
  for (auto d : dims) n *= d;
  std::vector<float> vals(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) {
    vals[static_cast<size_t>(i)] = static_cast<float>(
        offset + std::sin(static_cast<double>(i) * scale + phase) * 0.45 +
        0.08 * std::cos(static_cast<double>(i) * 0.23));
  }
  auto cpu = std::make_shared<Tensor>(dims, DataType::kFLOAT32, Device());
  if (!vals.empty()) {
    std::copy(vals.begin(), vals.end(), static_cast<float *>(cpu->DataPtr()));
  }
  Tensor tmp = (dtype == DataType::kFLOAT32) ? *cpu : cpu->To(dtype);
  if (dev.type() != Device::DeviceType::kCPU) {
    tmp = tmp.To(dev);
  }
  auto out = std::make_shared<Tensor>(std::move(tmp));
  if (requires_grad) {
    out->RequiresGrad();
  }
  return out;
}

void ExpectVecNear(const std::vector<float> &got, const std::vector<float> &ref,
                   float tol) {
  ASSERT_EQ(got.size(), ref.size());
  for (size_t i = 0; i < got.size(); ++i) {
    EXPECT_NEAR(got[i], ref[i], tol) << "index=" << i;
  }
}

}  // namespace

TEST_P(TensorStridedMatmulLinearTest, LayoutResolverClassifiesAll7Categories) {
  using common::BatchLayoutKind;
  using common::Matrix2DLayoutKind;
  using common::PlanMultiDimBatchedGemm;
  using common::Resolve2DMatrixLayout;
  using common::ResolveBatchLayout;
  using common::ResolveLinearMatrix2D;

  // Cat 1: contiguous row-major [4, 6] strides [6, 1]
  auto c1 = Resolve2DMatrixLayout(4, 6, 6, 1);
  EXPECT_EQ(c1.kind, Matrix2DLayoutKind::kContiguous);
  EXPECT_FALSE(c1.is_col_major);
  EXPECT_EQ(c1.ld, 6);

  // Cat 2: transposed last-2 dims [4, 6] strides [1, 4]
  auto c2 = Resolve2DMatrixLayout(4, 6, 1, 4);
  EXPECT_EQ(c2.kind, Matrix2DLayoutKind::kTransposed);
  EXPECT_TRUE(c2.is_col_major);
  EXPECT_EQ(c2.ld, 4);

  // Cat 3: sliced/padded leading dimension [4, 6] strides [16, 1] and [1, 12]
  auto c3a = Resolve2DMatrixLayout(4, 6, 16, 1);
  EXPECT_EQ(c3a.kind, Matrix2DLayoutKind::kStridedLD);
  EXPECT_FALSE(c3a.is_col_major);
  EXPECT_EQ(c3a.ld, 16);

  auto c3b = Resolve2DMatrixLayout(4, 6, 1, 12);
  EXPECT_EQ(c3b.kind, Matrix2DLayoutKind::kStridedLD);
  EXPECT_TRUE(c3b.is_col_major);
  EXPECT_EQ(c3b.ld, 12);

  // Cat 4: regular 3D batch stride
  auto b4 = ResolveBatchLayout({5, 4, 6}, {64, 6, 1});
  EXPECT_EQ(b4.kind, BatchLayoutKind::kRegularBatched);
  EXPECT_EQ(b4.total_batches, 5);
  EXPECT_EQ(b4.batch_stride, 64);

  // Cat 5: broadcast batch stride (0)
  auto b5 = ResolveBatchLayout({5, 4, 6}, {0, 6, 1});
  EXPECT_EQ(b5.kind, BatchLayoutKind::kBroadcastBatched);
  EXPECT_EQ(b5.batch_stride, 0);

  // Cat 6: non-collapsible 4D batch dims (Llama Attention [80, 32, 64, 64])
  auto b6 = ResolveBatchLayout({80, 32, 64, 64}, {131072, 64, 2048, 1});
  EXPECT_EQ(b6.kind, BatchLayoutKind::kMultiDimBatched);
  auto plan_large = PlanMultiDimBatchedGemm({80, 32}, 40ULL * 1024 * 1024);
  EXPECT_TRUE(plan_large.use_outer_loop);
  EXPECT_EQ(plan_large.batched_dim, 0);
  EXPECT_EQ(plan_large.inner_batch_count, 80);
  EXPECT_EQ(plan_large.outer_iters, 32);
  auto plan_small = PlanMultiDimBatchedGemm({16, 32}, 4ULL * 1024 * 1024);
  EXPECT_FALSE(plan_small.use_outer_loop);

  // Cat 7: non-expressible layouts
  EXPECT_FALSE(Resolve2DMatrixLayout(4, 6, 12, 2).Expressible());
  EXPECT_FALSE(Resolve2DMatrixLayout(4, 6, 0, 1).Expressible());
  EXPECT_FALSE(Resolve2DMatrixLayout(4, 6, 1, 0).Expressible());
  EXPECT_FALSE(Resolve2DMatrixLayout(4, 6, 3, 1).Expressible());
  EXPECT_FALSE(Resolve2DMatrixLayout(4, 6, -6, 1).Expressible());
  EXPECT_FALSE(
      Resolve2DMatrixLayout(4, 6, int64_t{std::numeric_limits<int>::max()} + 1,
                            1)
          .Expressible());

  // Linear leading dims: collapsible slice vs non-collapsible transpose
  auto lin_ok = ResolveLinearMatrix2D({2, 4, 8}, {96, 24, 1});
  EXPECT_EQ(lin_ok.kind, Matrix2DLayoutKind::kStridedLD);
  EXPECT_EQ(lin_ok.ld, 24);
  auto lin_bad = ResolveLinearMatrix2D({2, 4, 8}, {8, 16, 1});
  EXPECT_FALSE(lin_bad.Expressible());
}

TEST_P(TensorStridedMatmulLinearTest, MatmulStrided2D3D4DAndFallback) {
  const auto dev = GetDevice();
  const bool legacy_ops = core::ForceLegacyStridedOps();

  std::vector<DataType> dtypes = {DataType::kFLOAT32};
  if (dev.type() != Device::DeviceType::kCPU) {
    dtypes.push_back(DataType::kBFLOAT16);
  }

  for (DataType dt : dtypes) {
    const float tol = (dt == DataType::kBFLOAT16) ? 6e-2f : 1e-4f;

    // 1. 2D transposed + sliced padded ld + non-zero offset
    auto a_raw = MakePattern({8, 10}, 0.17, 0.2, dt, dev, true);
    auto b_raw = MakePattern({12, 8}, 0.19, 0.5, dt, dev, true);
    auto a_ref = MakePattern({8, 10}, 0.17, 0.2, dt, dev, true);
    auto b_ref = MakePattern({12, 8}, 0.19, 0.5, dt, dev, true);

    auto a_v = a_raw->Slice({1, 2}, {5, 8}, {1, 1});
    auto b_v = b_raw->Slice({2, 1}, {7, 7}, {1, 1})->Transpose(0, 1);
    auto a_c = a_ref->Slice({1, 2}, {5, 8}, {1, 1})->Contiguous();
    auto b_c =
        b_ref->Slice({2, 1}, {7, 7}, {1, 1})->Transpose(0, 1)->Contiguous();

    auto mm_fn = std::make_shared<autograd::Matmul>();
    auto mm_ref_fn = std::make_shared<autograd::Matmul>();

    core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kSummary);
    core::StrideFeedback::Instance().Reset();
    auto out = mm_fn->Apply({a_v, b_v})[0];
    const auto fb1 = core::StrideFeedback::Instance().GetStats();
    core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kOff);

    if (!legacy_ops) {
      EXPECT_EQ(fb1.materialized_events, 0U);
    }

    auto out_ref = mm_ref_fn->Apply({a_c, b_c})[0];
    ExpectVecNear(ReadFloatValues(out), ReadFloatValues(out_ref), tol);

    auto go_raw = MakePattern({5, 4}, 0.23, 0.3, dt, dev, false);
    auto go_nc = go_raw->Transpose(0, 1);  // [4, 5], non-contiguous
    if (dt == DataType::kFLOAT32) {
      out->Backward(go_nc);
      out_ref->Backward(go_nc->Contiguous());
      ASSERT_NE(a_raw->grad(), nullptr);
      ASSERT_NE(b_raw->grad(), nullptr);
      ExpectVecNear(ReadFloatValues(a_raw->grad()),
                    ReadFloatValues(a_ref->grad()), tol);
      ExpectVecNear(ReadFloatValues(b_raw->grad()),
                    ReadFloatValues(b_ref->grad()), tol);
    } else {
      // BF16 Matmul backward promotes grad outputs to FP32 by upstream design;
      // invoke Backward directly on non-contiguous BF16 grad_output & saved
      // inputs to verify strided BF16 GEMM backward without autocast casting.
      auto grads = mm_fn->Backward({go_nc});
      auto grads_ref = mm_ref_fn->Backward({go_nc->Contiguous()});
      ExpectVecNear(ReadFloatValues(grads[0]), ReadFloatValues(grads_ref[0]),
                    tol);
      ExpectVecNear(ReadFloatValues(grads[1]), ReadFloatValues(grads_ref[1]),
                    tol);
    }

    // 2. 3D BMM with regular batch stride + broadcast batch stride (Expand 0)
    auto x3 = MakePattern({1, 6, 4}, 0.13, 0.1, dt, dev, true);
    auto y3 = MakePattern({3, 5, 6}, 0.21, 0.4, dt, dev, true);
    auto x3_ref = MakePattern({1, 6, 4}, 0.13, 0.1, dt, dev, true);
    auto y3_ref = MakePattern({3, 5, 6}, 0.21, 0.4, dt, dev, true);

    auto x3v = x3->Transpose(1, 2)->Expand({3, 4, 6});
    auto y3v = y3->Transpose(1, 2);
    auto x3c = x3_ref->Transpose(1, 2)->Expand({3, 4, 6})->Contiguous();
    auto y3c = y3_ref->Transpose(1, 2)->Contiguous();

    auto fn3 = std::make_shared<autograd::Matmul>();
    auto fn3_ref = std::make_shared<autograd::Matmul>();

    core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kSummary);
    core::StrideFeedback::Instance().Reset();
    auto o3 = fn3->Apply({x3v, y3v})[0];
    const auto fb3 = core::StrideFeedback::Instance().GetStats();
    core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kOff);
    if (!legacy_ops) {
      EXPECT_EQ(fb3.materialized_events, 0U);
    }

    auto o3_ref = fn3_ref->Apply({x3c, y3c})[0];
    ExpectVecNear(ReadFloatValues(o3), ReadFloatValues(o3_ref), tol);

    auto w3 = MakePattern({3, 4, 5}, 0.29, 0.7, dt, dev, false);
    if (dt == DataType::kFLOAT32) {
      o3->Mul(w3)->Sum(2)->Sum(1)->Sum(0)->Backward();
      o3_ref->Mul(w3)->Sum(2)->Sum(1)->Sum(0)->Backward();
      ExpectVecNear(ReadFloatValues(x3->grad()),
                    ReadFloatValues(x3_ref->grad()), tol);
      ExpectVecNear(ReadFloatValues(y3->grad()),
                    ReadFloatValues(y3_ref->grad()), tol);
    } else {
      auto g3 = fn3->Backward({w3});
      auto g3_ref = fn3_ref->Backward({w3});
      ExpectVecNear(ReadFloatValues(g3[0]), ReadFloatValues(g3_ref[0]), tol);
      ExpectVecNear(ReadFloatValues(g3[1]), ReadFloatValues(g3_ref[1]), tol);
    }

    // 3. 4D Attention exact Llama/GPT-2 layout: [B, T, H, D].Transpose(1, 2)
    for (int64_t B : {1, 2}) {
      auto qb = MakePattern({B, 6, 4, 8}, 0.11, 0.2, dt, dev, true);
      auto kb = MakePattern({B, 6, 4, 8}, 0.15, 0.6, dt, dev, true);
      auto qb_ref = MakePattern({B, 6, 4, 8}, 0.11, 0.2, dt, dev, true);
      auto kb_ref = MakePattern({B, 6, 4, 8}, 0.15, 0.6, dt, dev, true);

      auto qv = qb->Transpose(1, 2);
      auto ktv = kb->Transpose(1, 2)->Transpose(2, 3);
      auto qc = qb_ref->Transpose(1, 2)->Contiguous();
      auto ktc = kb_ref->Transpose(1, 2)->Transpose(2, 3)->Contiguous();

      auto fn4 = std::make_shared<autograd::Matmul>();
      auto fn4_ref = std::make_shared<autograd::Matmul>();
      auto att = fn4->Apply({qv, ktv})[0];
      auto att_ref = fn4_ref->Apply({qc, ktc})[0];
      ExpectVecNear(ReadFloatValues(att), ReadFloatValues(att_ref), tol);

      auto wa = MakePattern({B, 4, 6, 6}, 0.31, 0.2, dt, dev, false);
      if (dt == DataType::kFLOAT32) {
        att->Mul(wa)->Sum(3)->Sum(2)->Sum(1)->Sum(0)->Backward();
        att_ref->Mul(wa)->Sum(3)->Sum(2)->Sum(1)->Sum(0)->Backward();
        ExpectVecNear(ReadFloatValues(qb->grad()),
                      ReadFloatValues(qb_ref->grad()), tol);
        ExpectVecNear(ReadFloatValues(kb->grad()),
                      ReadFloatValues(kb_ref->grad()), tol);
      } else {
        auto g4 = fn4->Backward({wa});
        auto g4_ref = fn4_ref->Backward({wa});
        ExpectVecNear(ReadFloatValues(g4[0]), ReadFloatValues(g4_ref[0]), tol);
        ExpectVecNear(ReadFloatValues(g4[1]), ReadFloatValues(g4_ref[1]), tol);
      }
    }

    // 4. Category 7 non-expressible layout (step=2 on both matrix dims) ->
    //    must cleanly fall back and match reference Forward + Backward.
    auto s_a = MakePattern({8, 8}, 0.17, 0.1, dt, dev, true);
    auto s_b = MakePattern({8, 6}, 0.19, 0.3, dt, dev, true);
    auto s_a_ref = MakePattern({8, 8}, 0.17, 0.1, dt, dev, true);
    auto s_b_ref = MakePattern({8, 6}, 0.19, 0.3, dt, dev, true);

    auto sa_v = s_a->Slice({0, 1}, {8, 8}, {2, 2});
    auto sb_v = s_b->Slice({0, 0}, {8, 6}, {2, 1});
    auto sa_c = s_a_ref->Slice({0, 1}, {8, 8}, {2, 2})->Contiguous();
    auto sb_c = s_b_ref->Slice({0, 0}, {8, 6}, {2, 1})->Contiguous();

    auto fn7 = std::make_shared<autograd::Matmul>();
    auto fn7_ref = std::make_shared<autograd::Matmul>();
    core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kSummary);
    core::StrideFeedback::Instance().Reset();
    auto so = fn7->Apply({sa_v, sb_v})[0];
    const auto fb7 = core::StrideFeedback::Instance().GetStats();
    core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kOff);
    if (!legacy_ops && dev.IsCUDA()) {
      EXPECT_EQ(fb7.materialized_events, 1U);
    }

    auto so_ref = fn7_ref->Apply({sa_c, sb_c})[0];
    ExpectVecNear(ReadFloatValues(so), ReadFloatValues(so_ref), tol);
    auto ws = MakePattern({4, 6}, 0.27, 0.5, dt, dev, false);
    if (dt == DataType::kFLOAT32) {
      so->Mul(ws)->Sum(1)->Sum(0)->Backward();
      so_ref->Mul(ws)->Sum(1)->Sum(0)->Backward();
      ExpectVecNear(ReadFloatValues(s_a->grad()),
                    ReadFloatValues(s_a_ref->grad()), tol);
      ExpectVecNear(ReadFloatValues(s_b->grad()),
                    ReadFloatValues(s_b_ref->grad()), tol);
    } else {
      auto g7 = fn7->Backward({ws});
      auto g7_ref = fn7_ref->Backward({ws});
      ExpectVecNear(ReadFloatValues(g7[0]), ReadFloatValues(g7_ref[0]), tol);
      ExpectVecNear(ReadFloatValues(g7[1]), ReadFloatValues(g7_ref[1]), tol);
    }
  }
}

TEST_P(TensorStridedMatmulLinearTest, LinearStridedInputsWeightsBiasAndGradOut) {
  const auto dev = GetDevice();
  const bool legacy_ops = core::ForceLegacyStridedOps();

  std::vector<DataType> dtypes = {DataType::kFLOAT32};
  if (dev.type() != Device::DeviceType::kCPU) {
    dtypes.push_back(DataType::kBFLOAT16);
  }

  for (DataType dt : dtypes) {
    const float tol = (dt == DataType::kBFLOAT16) ? 6e-2f : 1e-4f;

    // 1. 3D sliced input (ld = 3*C, non-zero offset), transposed weight,
    //    strided 1D bias (step=2, non-zero offset), non-contiguous grad_output
    auto in_raw = MakePattern({2, 4, 18}, 0.13, 0.2, dt, dev, true);
    auto w_raw = MakePattern({6, 5}, 0.19, 0.4, dt, dev, true);
    auto b_raw = MakePattern({12}, 0.23, 0.1, dt, dev, true);

    auto in_ref = MakePattern({2, 4, 18}, 0.13, 0.2, dt, dev, true);
    auto w_ref = MakePattern({6, 5}, 0.19, 0.4, dt, dev, true);
    auto b_ref = MakePattern({12}, 0.23, 0.1, dt, dev, true);

    auto in_v = in_raw->Slice(2, 6, 12, 1);
    auto w_v = w_raw->Transpose(0, 1);
    auto b_v = b_raw->Slice(0, 1, 11, 2);

    auto in_c = in_ref->Slice(2, 6, 12, 1)->Contiguous();
    auto w_c = w_ref->Transpose(0, 1)->Contiguous();
    auto b_c = b_ref->Slice(0, 1, 11, 2)->Contiguous();

    auto lin_fn = std::make_shared<autograd::Linear>();
    auto lin_ref_fn = std::make_shared<autograd::Linear>();

    core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kSummary);
    core::StrideFeedback::Instance().Reset();
    auto y = lin_fn->Apply({in_v, w_v, b_v})[0];
    const auto fb_fwd = core::StrideFeedback::Instance().GetStats();
    core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kOff);

    if (!legacy_ops) {
      EXPECT_EQ(fb_fwd.materialized_events, 0U);
    }

    auto y_ref = lin_ref_fn->Apply({in_c, w_c, b_c})[0];
    ExpectVecNear(ReadFloatValues(y), ReadFloatValues(y_ref), tol);

    auto go_base = MakePattern({2, 4, 10}, 0.29, 0.3, dt, dev, false);
    auto go_nc = go_base->Slice(2, 3, 8, 1);
    ASSERT_FALSE(go_nc->IsContiguous());

    core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kSummary);
    core::StrideFeedback::Instance().Reset();
    if (dt == DataType::kFLOAT32) {
      y->Backward(go_nc);
    }
    auto bwd_grads = (dt == DataType::kBFLOAT16)
                         ? lin_fn->Backward({go_nc})
                         : std::vector<std::shared_ptr<Tensor>>{};
    const auto fb_bwd = core::StrideFeedback::Instance().GetStats();
    core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kOff);

    if (!legacy_ops) {
      EXPECT_EQ(fb_bwd.op_materializations.count("LinearFunction"), 0U);
      EXPECT_EQ(fb_bwd.op_materializations.count("LinearBackwardInput"), 0U);
      EXPECT_EQ(fb_bwd.op_materializations.count("LinearBackwardWeight"), 0U);
      EXPECT_EQ(fb_bwd.op_materializations.count("LinearBackwardBias"), 0U);
    }

    if (dt == DataType::kFLOAT32) {
      y_ref->Backward(go_nc->Contiguous());
      ExpectVecNear(ReadFloatValues(in_raw->grad()),
                    ReadFloatValues(in_ref->grad()), tol);
      ExpectVecNear(ReadFloatValues(w_raw->grad()),
                    ReadFloatValues(w_ref->grad()), tol);
      ExpectVecNear(ReadFloatValues(b_raw->grad()),
                    ReadFloatValues(b_ref->grad()), tol);
    } else {
      auto bwd_ref = lin_ref_fn->Backward({go_nc->Contiguous()});
      ExpectVecNear(ReadFloatValues(bwd_grads[0]), ReadFloatValues(bwd_ref[0]),
                    tol);
      ExpectVecNear(ReadFloatValues(bwd_grads[1]), ReadFloatValues(bwd_ref[1]),
                    tol);
      ExpectVecNear(ReadFloatValues(bwd_grads[2]), ReadFloatValues(bwd_ref[2]),
                    tol);
    }

    // 2. bs == 1 with non-contiguous input & weight (guards SgemvCuda on FP32)
    auto x1_raw = MakePattern({1, 12}, 0.17, 0.3, dt, dev, true);
    auto x1_ref = MakePattern({1, 12}, 0.17, 0.3, dt, dev, true);
    auto w1_raw = MakePattern({6, 4}, 0.21, 0.5, dt, dev, true);
    auto w1_ref = MakePattern({6, 4}, 0.21, 0.5, dt, dev, true);
    auto x1_v = x1_raw->Slice(1, 0, 12, 2);
    auto w1_v = w1_raw->Transpose(0, 1);
    auto x1_c = x1_ref->Slice(1, 0, 12, 2)->Contiguous();
    auto w1_c = w1_ref->Transpose(0, 1)->Contiguous();
    auto f1 = std::make_shared<autograd::Linear>();
    auto f1_ref = std::make_shared<autograd::Linear>();
    auto o1 = f1->Apply({x1_v, w1_v})[0];
    auto o1_ref = f1_ref->Apply({x1_c, w1_c})[0];
    ExpectVecNear(ReadFloatValues(o1), ReadFloatValues(o1_ref), tol);
    auto g1 = MakePattern({1, 4}, 0.31, 0.2, dt, dev, false);
    if (dt == DataType::kFLOAT32) {
      o1->Backward(g1);
      o1_ref->Backward(g1);
      ExpectVecNear(ReadFloatValues(x1_raw->grad()),
                    ReadFloatValues(x1_ref->grad()), tol);
      ExpectVecNear(ReadFloatValues(w1_raw->grad()),
                    ReadFloatValues(w1_ref->grad()), tol);
    } else {
      auto gr1 = f1->Backward({g1});
      auto gr1_ref = f1_ref->Backward({g1});
      ExpectVecNear(ReadFloatValues(gr1[0]), ReadFloatValues(gr1_ref[0]), tol);
      ExpectVecNear(ReadFloatValues(gr1[1]), ReadFloatValues(gr1_ref[1]), tol);
    }

    // 3. Non-collapsible leading batch dims in Linear ([3, 2, 6].Transpose(0,1))
    auto nc_raw = MakePattern({3, 2, 6}, 0.14, 0.2, dt, dev, true);
    auto nc_ref = MakePattern({3, 2, 6}, 0.14, 0.2, dt, dev, true);
    auto wn = MakePattern({4, 6}, 0.22, 0.6, dt, dev, true);
    auto wn_ref = MakePattern({4, 6}, 0.22, 0.6, dt, dev, true);
    auto nc_v = nc_raw->Transpose(0, 1);
    auto nc_c = nc_ref->Transpose(0, 1)->Contiguous();
    auto fn_nc = std::make_shared<autograd::Linear>();
    auto fn_nc_ref = std::make_shared<autograd::Linear>();
    auto on = fn_nc->Apply({nc_v, wn})[0];
    auto on_ref = fn_nc_ref->Apply({nc_c, wn_ref})[0];
    ExpectVecNear(ReadFloatValues(on), ReadFloatValues(on_ref), tol);
    auto gn = MakePattern({2, 3, 4}, 0.25, 0.1, dt, dev, false);
    if (dt == DataType::kFLOAT32) {
      on->Backward(gn);
      on_ref->Backward(gn);
      ExpectVecNear(ReadFloatValues(nc_raw->grad()),
                    ReadFloatValues(nc_ref->grad()), tol);
      ExpectVecNear(ReadFloatValues(wn->grad()), ReadFloatValues(wn_ref->grad()),
                    tol);
    } else {
      auto grn = fn_nc->Backward({gn});
      auto grn_ref = fn_nc_ref->Backward({gn});
      ExpectVecNear(ReadFloatValues(grn[0]), ReadFloatValues(grn_ref[0]), tol);
      ExpectVecNear(ReadFloatValues(grn[1]), ReadFloatValues(grn_ref[1]), tol);
    }
  }
}

INFINI_TRAIN_REGISTER_TEST(TensorStridedMatmulLinearTest);

}  // namespace infini_train::test
