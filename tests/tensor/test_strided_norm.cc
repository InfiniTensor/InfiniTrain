#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/stride_feedback.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train::test {

class TensorStridedNormTest : public InfiniTrainTest {};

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
        offset + std::sin(static_cast<double>(i) * scale + phase) * 0.6 +
        0.15 * std::cos(static_cast<double>(i) * 0.31));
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

TEST_P(TensorStridedNormTest, LayerNormStridedForwardAndBackward) {
  const auto dev = GetDevice();
  const bool legacy_ops = core::ForceLegacyStridedOps();

  std::vector<DataType> dtypes = {DataType::kFLOAT32};
  if (dev.type() != Device::DeviceType::kCPU) {
    dtypes.push_back(DataType::kBFLOAT16);
  }

  for (DataType dt : dtypes) {
    const float tol = (dt == DataType::kBFLOAT16) ? 6e-2f : 1e-4f;

    // Input from transposed + sliced (step=2, non-zero offset) -> [2, 3, 8]
    auto x_raw = MakePattern({3, 2, 18}, 0.13, 0.2, dt, dev, true, 0.5);
    auto w_raw = MakePattern({16}, 0.17, 0.4, dt, dev, true, 1.0);
    auto b_raw = MakePattern({16}, 0.19, 0.1, dt, dev, true, 0.1);

    auto x_ref = MakePattern({3, 2, 18}, 0.13, 0.2, dt, dev, true, 0.5);
    auto w_ref = MakePattern({16}, 0.17, 0.4, dt, dev, true, 1.0);
    auto b_ref = MakePattern({16}, 0.19, 0.1, dt, dev, true, 0.1);

    auto x_v = x_raw->Transpose(0, 1)->Slice(2, 1, 17, 2);
    auto w_v = w_raw->Slice(0, 0, 16, 2);
    auto b_v = b_raw->Slice(0, 1, 17, 2);
    ASSERT_FALSE(x_v->IsContiguous());

    auto x_c = x_ref->Transpose(0, 1)->Slice(2, 1, 17, 2)->Contiguous();
    auto w_c = w_ref->Slice(0, 0, 16, 2)->Contiguous();
    auto b_c = b_ref->Slice(0, 1, 17, 2)->Contiguous();

    core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kSummary);
    core::StrideFeedback::Instance().Reset();
    auto y = std::make_shared<autograd::LayerNorm>(1e-5f)
                 ->Apply({x_v, w_v, b_v})[0];
    const auto fb_fwd = core::StrideFeedback::Instance().GetStats();
    core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kOff);

    if (!legacy_ops) {
      EXPECT_EQ(fb_fwd.materialized_events, 0U);
      EXPECT_EQ(fb_fwd.total_copied_bytes, 0U);
    }

    auto y_ref = std::make_shared<autograd::LayerNorm>(1e-5f)
                     ->Apply({x_c, w_c, b_c})[0];
    ExpectVecNear(ReadFloatValues(y), ReadFloatValues(y_ref), tol);

    // Non-contiguous grad_output via transpose + slice
    auto go_raw = MakePattern({3, 2, 16}, 0.23, 0.6, dt, dev, false, 0.1);
    auto go_nc = go_raw->Transpose(0, 1)->Slice(2, 2, 10, 1);
    ASSERT_FALSE(go_nc->IsContiguous());

    core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kSummary);
    core::StrideFeedback::Instance().Reset();
    y->Backward(go_nc);
    const auto fb_bwd = core::StrideFeedback::Instance().GetStats();
    core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kOff);

    if (!legacy_ops) {
      EXPECT_EQ(fb_bwd.op_materializations.count("LayerNormFunction"), 0U);
    }

    y_ref->Backward(go_nc->Contiguous());
    ASSERT_NE(x_raw->grad(), nullptr);
    ASSERT_NE(w_raw->grad(), nullptr);
    ASSERT_NE(b_raw->grad(), nullptr);
    ExpectVecNear(ReadFloatValues(x_raw->grad()),
                  ReadFloatValues(x_ref->grad()), tol);
    ExpectVecNear(ReadFloatValues(w_raw->grad()),
                  ReadFloatValues(w_ref->grad()), tol);
    ExpectVecNear(ReadFloatValues(b_raw->grad()),
                  ReadFloatValues(b_ref->grad()), tol);
  }
}

TEST_P(TensorStridedNormTest, RMSNormCompositeAndReductionStrided) {
  const auto dev = GetDevice();
  const bool legacy_ops = core::ForceLegacyStridedOps();

  std::vector<DataType> dtypes = {DataType::kFLOAT32};
  if (dev.type() != Device::DeviceType::kCPU) {
    dtypes.push_back(DataType::kBFLOAT16);
  }

  for (DataType dt : dtypes) {
    const float tol = (dt == DataType::kBFLOAT16) ? 8e-2f : 1e-4f;

    // 1. RMSNorm composite formula: x * Rsqrt(Mean(Pow(x, 2), -1, true) + eps) * w
    auto x_raw = MakePattern({4, 3, 16}, 0.15, 0.3, dt, dev, true, 0.8);
    auto w_raw = MakePattern({16}, 0.19, 0.2, dt, dev, true, 1.0);
    auto x_ref = MakePattern({4, 3, 16}, 0.15, 0.3, dt, dev, true, 0.8);
    auto w_ref = MakePattern({16}, 0.19, 0.2, dt, dev, true, 1.0);

    auto x_v = x_raw->Transpose(0, 1)->Slice(2, 1, 17, 2);  // [3, 4, 8]
    auto w_v = w_raw->Slice(0, 0, 16, 2);                   // [8]
    auto x_c = x_ref->Transpose(0, 1)->Slice(2, 1, 17, 2)->Contiguous();
    auto w_c = w_ref->Slice(0, 0, 16, 2)->Contiguous();

    auto rms_norm = [](const std::shared_ptr<Tensor> &x,
                       const std::shared_ptr<Tensor> &w) {
      auto rms = x->Pow(2.0f)->Mean(-1, true)->Add(1e-5f)->Rsqrt();
      return x->Mul(rms)->Mul(w);
    };

    core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kSummary);
    core::StrideFeedback::Instance().Reset();
    auto out = rms_norm(x_v, w_v);
    const auto fb_fwd = core::StrideFeedback::Instance().GetStats();
    core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kOff);

    if (!legacy_ops) {
      EXPECT_EQ(fb_fwd.materialized_events, 0U);
      EXPECT_EQ(fb_fwd.total_copied_bytes, 0U);
    }

    auto out_ref = rms_norm(x_c, w_c);
    ExpectVecNear(ReadFloatValues(out), ReadFloatValues(out_ref), tol);

    auto go_raw = MakePattern({4, 3, 8}, 0.27, 0.4, dt, dev, false, 0.2);
    auto go_nc = go_raw->Transpose(0, 1);  // [3, 4, 8], non-contiguous
    out->Backward(go_nc);
    out_ref->Backward(go_nc->Contiguous());
    ExpectVecNear(ReadFloatValues(x_raw->grad()),
                  ReadFloatValues(x_ref->grad()), tol);
    ExpectVecNear(ReadFloatValues(w_raw->grad()),
                  ReadFloatValues(w_ref->grad()), tol);

    // 2. Reductions (Sum / Mean / Max / Min) on non-contiguous + expanded input
    //    with non-contiguous grad_output (keep_dim=false and keep_dim=true).
    auto r_raw = MakePattern({3, 1, 10}, 0.21, 0.5, dt, dev, true, 0.4);
    auto r_ref = MakePattern({3, 1, 10}, 0.21, 0.5, dt, dev, true, 0.4);
    auto r_v = r_raw->Expand({3, 4, 10})->Slice(2, 1, 10, 2)->Transpose(0, 1);
    auto r_c = r_ref->Expand({3, 4, 10})
                   ->Slice(2, 1, 10, 2)
                   ->Transpose(0, 1)
                   ->Contiguous();
    // Shape [4, 3, 5] -> reduce dim=1 -> [4, 5]
    core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kSummary);
    core::StrideFeedback::Instance().Reset();
    auto s_v = r_v->Sum(1, false);
    auto mx_v = r_v->Max(1, true);
    auto mn_v = r_v->Min(1, false);
    const auto fb_red = core::StrideFeedback::Instance().GetStats();
    core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kOff);

    if (!legacy_ops) {
      EXPECT_EQ(fb_red.materialized_events, 0U);
    }

    auto s_c = r_c->Sum(1, false);
    auto mx_c = r_c->Max(1, true);
    auto mn_c = r_c->Min(1, false);
    ExpectVecNear(ReadFloatValues(s_v), ReadFloatValues(s_c), tol);
    ExpectVecNear(ReadFloatValues(mx_v), ReadFloatValues(mx_c), tol);
    ExpectVecNear(ReadFloatValues(mn_v), ReadFloatValues(mn_c), tol);

    // Combine all three reduction outputs with non-contiguous weights for
    // Backward verification.
    auto g_sum = MakePattern({5, 4}, 0.11, 0.1, dt, dev, false)->Transpose(0, 1);
    auto g_mx = MakePattern({5, 1, 4}, 0.13, 0.2, dt, dev, false)->Transpose(0, 2);
    auto g_mn = MakePattern({5, 4}, 0.17, 0.3, dt, dev, false)->Transpose(0, 1);
    auto loss = s_v->Mul(g_sum)->Sum(1)->Sum(0)
                    ->Add(mx_v->Mul(g_mx)->Sum(2)->Sum(1)->Sum(0))
                    ->Add(mn_v->Mul(g_mn)->Sum(1)->Sum(0));
    auto loss_ref = s_c->Mul(g_sum->Contiguous())->Sum(1)->Sum(0)
                        ->Add(mx_c->Mul(g_mx->Contiguous())->Sum(2)->Sum(1)->Sum(0))
                        ->Add(mn_c->Mul(g_mn->Contiguous())->Sum(1)->Sum(0));
    loss->Backward();
    loss_ref->Backward();
    ExpectVecNear(ReadFloatValues(r_raw->grad()),
                  ReadFloatValues(r_ref->grad()), tol);
  }
}

INFINI_TRAIN_REGISTER_TEST(TensorStridedNormTest);

}  // namespace infini_train::test
