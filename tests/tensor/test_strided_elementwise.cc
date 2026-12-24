#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/stride_feedback.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train::test {

class TensorStridedElementwiseTest : public InfiniTrainTest {};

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
        offset + std::sin(static_cast<double>(i) * scale + phase) * 0.8 +
        0.1 * std::cos(static_cast<double>(i) * 0.29));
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

TEST_P(TensorStridedElementwiseTest, UnaryStridedForwardAndBackward) {
  const auto dev = GetDevice();
  const bool legacy_ops = core::ForceLegacyStridedOps();

  // Positive values (>1.2) so Log / Rsqrt / Reciprocal / Pow are all well-defined
  auto base = MakePattern({4, 6}, 0.19, 0.3, DataType::kFLOAT32, dev, true, 2.5);
  auto base_ref =
      MakePattern({4, 6}, 0.19, 0.3, DataType::kFLOAT32, dev, true, 2.5);

  // Non-contiguous slice(step=2, nonzero offset) + transpose -> [3, 3]
  auto view = base->Slice({1, 1}, {4, 6}, {1, 2})->Transpose(0, 1);
  auto view_ref =
      base_ref->Slice({1, 1}, {4, 6}, {1, 2})->Transpose(0, 1)->Contiguous();
  ASSERT_FALSE(view->IsContiguous());

  core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kSummary);
  core::StrideFeedback::Instance().Reset();
  auto y = view->Neg()
               ->Add(10.0f)
               ->Mul(0.5f)
               ->Sin()
               ->Add(2.5f)
               ->Cos()
               ->Add(3.0f)
               ->Tanh()
               ->Add(2.0f)
               ->Log()
               ->Exp()
               ->Rsqrt()
               ->Reciprocal()
               ->Pow(1.5f);
  // Also test non-contiguous comparison ops (EqualsScalar / GtScalar) on
  // detached view so non-differentiable branches don't add pending backward
  // dependencies on `view->grad_fn()`.
  auto eq_m = view->Detach()->Equals(2.5f);
  auto gt_m = view->Detach()->Gt(2.5f);
  const auto fwd_stats = core::StrideFeedback::Instance().GetStats();
  core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kOff);

  if (!legacy_ops) {
    EXPECT_EQ(fwd_stats.materialized_events, 0u);
    EXPECT_EQ(fwd_stats.total_copied_bytes, 0u);
  }

  auto y_ref = view_ref->Neg()
                   ->Add(10.0f)
                   ->Mul(0.5f)
                   ->Sin()
                   ->Add(2.5f)
                   ->Cos()
                   ->Add(3.0f)
                   ->Tanh()
                   ->Add(2.0f)
                   ->Log()
                   ->Exp()
                   ->Rsqrt()
                   ->Reciprocal()
                   ->Pow(1.5f);
  ExpectVecNear(ReadFloatValues(y), ReadFloatValues(y_ref), 1e-4f);
  ExpectVecNear(ReadFloatValues(eq_m),
                ReadFloatValues(view_ref->Detach()->Equals(2.5f)), 1e-6f);
  ExpectVecNear(ReadFloatValues(gt_m),
                ReadFloatValues(view_ref->Detach()->Gt(2.5f)), 1e-6f);

  // Backward with non-contiguous grad_output (transposed)
  auto go_base =
      MakePattern({3, 3}, 0.27, 0.5, DataType::kFLOAT32, dev, false, 0.2);
  auto go_nc = go_base->Transpose(0, 1);
  ASSERT_FALSE(go_nc->IsContiguous());

  core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kSummary);
  core::StrideFeedback::Instance().Reset();
  y->Backward(go_nc);
  const auto bwd_stats = core::StrideFeedback::Instance().GetStats();
  core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kOff);

  y_ref->Backward(go_nc->Contiguous());
  ASSERT_NE(base->grad(), nullptr);
  ASSERT_NE(base_ref->grad(), nullptr);
  ExpectVecNear(ReadFloatValues(base->grad()), ReadFloatValues(base_ref->grad()),
                1e-4f);
  if (!legacy_ops) {
    // Only SliceBackward may require contiguous grad; unary backward itself
    // materialized 0 times!
    EXPECT_EQ(bwd_stats.op_materializations.count("PowFunction"), 0u);
    EXPECT_EQ(bwd_stats.op_materializations.count("SinFunction"), 0u);
    EXPECT_EQ(bwd_stats.op_materializations.count("NegFunction"), 0u);
  }
}

TEST_P(TensorStridedElementwiseTest,
       BinaryStridedLlamaRoPEAndTwoNonContigAndBroadcast) {
  const auto dev = GetDevice();
  const bool legacy_ops = core::ForceLegacyStridedOps();

  std::vector<DataType> dtypes = {DataType::kFLOAT32};
  if (dev.type() != Device::DeviceType::kCPU) {
    dtypes.push_back(DataType::kBFLOAT16);
  }

  for (DataType dt : dtypes) {
    const float tol = (dt == DataType::kBFLOAT16) ? 5e-2f : 1e-4f;

    // 1. Exact Llama RoPE pattern:
    //    qkv [2, 6, 48] -> q slice [2, 6, 32] -> View [2, 6, 4, 8] ->
    //    xq_r = Slice(-1, 0, 8, 2) [2, 6, 4, 4] (strides=[288, 48, 8, 2])
    //    freqs [1, 6, 1, 8] -> cos = Slice(-1, 0, 8, 2) [1, 6, 1, 4] (step=2)
    //    out = xq_r * cos - xq_i * sin
    auto qkv = MakePattern({2, 6, 48}, 0.13, 0.1, dt, dev, true, 0.2);
    auto freqs = MakePattern({1, 6, 1, 8}, 0.17, 0.4, dt, dev, true, 0.3);
    auto qkv_ref = MakePattern({2, 6, 48}, 0.13, 0.1, dt, dev, true, 0.2);
    auto freqs_ref = MakePattern({1, 6, 1, 8}, 0.17, 0.4, dt, dev, true, 0.3);

    core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kSummary);
    core::StrideFeedback::Instance().Reset();
    auto q = qkv->Slice(2, 0, 32, 1)->View({2, 6, 4, 8});
    auto xq_r = q->Slice(-1, 0, 8, 2);
    auto xq_i = q->Slice(-1, 1, 8, 2);
    auto cos_v = freqs->Slice(-1, 0, 8, 2);
    auto sin_v = freqs->Slice(-1, 1, 8, 2);
    auto rope_r = xq_r->Mul(cos_v)->Sub(xq_i->Mul(sin_v));
    auto rope_i = xq_r->Mul(sin_v)->Add(xq_i->Mul(cos_v));
    auto out = rope_r->Add(rope_i);
    const auto rope_fwd_stats = core::StrideFeedback::Instance().GetStats();
    core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kOff);

    if (!legacy_ops) {
      EXPECT_EQ(rope_fwd_stats.materialized_events, 0u);
      EXPECT_EQ(rope_fwd_stats.total_copied_bytes, 0u);
    }

    auto q_ref = qkv_ref->Slice(2, 0, 32, 1)->View({2, 6, 4, 8});
    auto xr_c = q_ref->Slice(-1, 0, 8, 2)->Contiguous();
    auto xi_c = q_ref->Slice(-1, 1, 8, 2)->Contiguous();
    auto c_c = freqs_ref->Slice(-1, 0, 8, 2)->Contiguous();
    auto s_c = freqs_ref->Slice(-1, 1, 8, 2)->Contiguous();
    auto out_ref = xr_c->Mul(c_c)->Sub(xi_c->Mul(s_c))
                       ->Add(xr_c->Mul(s_c)->Add(xi_c->Mul(c_c)));

    ExpectVecNear(ReadFloatValues(out), ReadFloatValues(out_ref), tol);

    auto w = MakePattern({2, 6, 4, 4}, 0.23, 0.7, dt, dev, false, 0.1);
    out->Mul(w)->Sum(3, false)->Sum(2, false)->Sum(1, false)->Sum(0, false)->Backward();
    out_ref->Mul(w)->Sum(3, false)->Sum(2, false)->Sum(1, false)->Sum(0, false)->Backward();

    ExpectVecNear(ReadFloatValues(qkv->grad()), ReadFloatValues(qkv_ref->grad()),
                  tol);
    ExpectVecNear(ReadFloatValues(freqs->grad()),
                  ReadFloatValues(freqs_ref->grad()), tol);

    // 2. Bidirectional + different-rank broadcast with TWO non-contiguous inputs
    //    a: [4, 3, 1] (transposed from [3, 4, 1]), b: [1, 5] (sliced col)
    //    out: [4, 3, 5]
    auto a_raw = MakePattern({3, 4, 1}, 0.21, 0.2, dt, dev, true, 1.5);
    auto b_raw = MakePattern({1, 10}, 0.19, 0.5, dt, dev, true, 1.5);
    auto a_ref = MakePattern({3, 4, 1}, 0.21, 0.2, dt, dev, true, 1.5);
    auto b_ref = MakePattern({1, 10}, 0.19, 0.5, dt, dev, true, 1.5);

    auto a_v = a_raw->Transpose(0, 1);         // [4, 3, 1], non-contiguous
    auto b_v = b_raw->Slice(1, 1, 10, 2);      // [1, 5], non-zero offset, step=2
    auto a_c = a_ref->Transpose(0, 1)->Contiguous();
    auto b_c = b_ref->Slice(1, 1, 10, 2)->Contiguous();

    core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kSummary);
    core::StrideFeedback::Instance().Reset();
    auto y_bi = a_v->Mul(b_v)->Add(a_v->Div(b_v));
    const auto bi_stats = core::StrideFeedback::Instance().GetStats();
    core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kOff);

    if (!legacy_ops) {
      EXPECT_EQ(bi_stats.materialized_events, 0u);
    }

    auto y_bi_ref = a_c->Mul(b_c)->Add(a_c->Div(b_c));
    ExpectVecNear(ReadFloatValues(y_bi), ReadFloatValues(y_bi_ref), tol);

    auto wb = MakePattern({4, 3, 5}, 0.29, 0.3, dt, dev, false, 0.1);
    y_bi->Mul(wb)->Sum(2, false)->Sum(1, false)->Sum(0, false)->Backward();
    y_bi_ref->Mul(wb)->Sum(2, false)->Sum(1, false)->Sum(0, false)->Backward();
    ExpectVecNear(ReadFloatValues(a_raw->grad()),
                  ReadFloatValues(a_ref->grad()), tol);
    ExpectVecNear(ReadFloatValues(b_raw->grad()),
                  ReadFloatValues(b_ref->grad()), tol);
  }
}

TEST_P(TensorStridedElementwiseTest, ExpandZeroStrideAndEmptyAndHighRankSafe) {
  const auto dev = GetDevice();

  // 1. Expand zero-stride inputs -> Add & Mul forward + backward
  auto a = MakePattern({1, 4}, 0.31, 0.2, DataType::kFLOAT32, dev, true, 0.5);
  auto b = MakePattern({3, 1}, 0.37, 0.6, DataType::kFLOAT32, dev, true, 0.5);
  auto a_ref =
      MakePattern({1, 4}, 0.31, 0.2, DataType::kFLOAT32, dev, true, 0.5);
  auto b_ref =
      MakePattern({3, 1}, 0.37, 0.6, DataType::kFLOAT32, dev, true, 0.5);

  auto y = a->Expand({3, 4})->Mul(b->Expand({3, 4}));
  auto y_ref =
      a_ref->Expand({3, 4})->Contiguous()->Mul(b_ref->Expand({3, 4})->Contiguous());
  ExpectVecNear(ReadFloatValues(y), ReadFloatValues(y_ref), 1e-5f);

  auto w = MakePattern({3, 4}, 0.11, 0.1, DataType::kFLOAT32, dev, false, 0.2);
  y->Mul(w)->Sum(1, false)->Sum(0, false)->Backward();
  y_ref->Mul(w)->Sum(1, false)->Sum(0, false)->Backward();
  ExpectVecNear(ReadFloatValues(a->grad()), ReadFloatValues(a_ref->grad()),
                1e-4f);
  ExpectVecNear(ReadFloatValues(b->grad()), ReadFloatValues(b_ref->grad()),
                1e-4f);

  // 2. Empty tensor elementwise safety
  auto emp1 = std::make_shared<Tensor>(std::vector<int64_t>{0, 4},
                                       DataType::kFLOAT32, dev);
  auto emp2 = std::make_shared<Tensor>(std::vector<int64_t>{1, 4},
                                       DataType::kFLOAT32, dev);
  auto emp_out = emp1->Add(emp2);
  EXPECT_EQ(emp_out->Dims(), (std::vector<int64_t>{0, 4}));
  EXPECT_EQ(emp_out->NumElements(), 0u);

  // 3. High-rank (>8D non-collapsible) safe fallback (must not crash!)
  std::vector<int64_t> dims9(9, 2);
  auto t9 = MakePattern(dims9, 0.13, 0.1, DataType::kFLOAT32, dev, false, 1.0);
  auto p9 = t9->Permute({8, 7, 6, 5, 4, 3, 2, 1, 0});
  auto out9 = p9->Mul(p9);
  auto ref9 = p9->Contiguous()->Mul(p9->Contiguous());
  ExpectVecNear(ReadFloatValues(out9), ReadFloatValues(ref9), 1e-5f);
}

INFINI_TRAIN_REGISTER_TEST(TensorStridedElementwiseTest);

}  // namespace infini_train::test
