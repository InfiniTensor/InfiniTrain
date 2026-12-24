#include <cmath>
#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/stride_feedback.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train::test {

class TensorStridedCastFillTest : public InfiniTrainTest {};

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

std::shared_ptr<Tensor> MakeFloatTensor(const std::vector<int64_t> &dims,
                                        const std::vector<float> &vals,
                                        DataType dtype, const Device &dev,
                                        bool requires_grad = false) {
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

}  // namespace

TEST_P(TensorStridedCastFillTest, StridedCastLayoutsAndZeroMaterialization) {
  const auto dev = GetDevice();
  const bool legacy_ops = core::ForceLegacyStridedOps();

  // [4, 6] base tensor with fractional values
  std::vector<float> vals(24);
  for (int i = 0; i < 24; ++i) {
    vals[i] = static_cast<float>(i) * 0.5f - 3.25f;
  }
  auto base = MakeFloatTensor({4, 6}, vals, DataType::kFLOAT32, dev);

  // 1. Transposed + non-zero offset + step=2 slice: [3, 3] -> BF16
  auto sl = base->Slice({1, 1}, {4, 6}, {1, 2});  // [3, 3], offset=7, strides={6,2}
  auto tr = sl->Transpose(0, 1);                  // [3, 3], offset=7, strides={2,6}
  ASSERT_FALSE(tr->IsContiguous());

  core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kSummary);
  core::StrideFeedback::Instance().Reset();
  auto cast_bf16 = std::make_shared<Tensor>(tr->To(DataType::kBFLOAT16));
  const auto stats_after_cast = core::StrideFeedback::Instance().GetStats();
  core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kOff);

  EXPECT_TRUE(cast_bf16->IsContiguous());
  EXPECT_EQ(cast_bf16->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(cast_bf16->Dims(), tr->Dims());
  if (!legacy_ops) {
    EXPECT_EQ(stats_after_cast.materialized_events, 0u);
    EXPECT_EQ(stats_after_cast.total_copied_bytes, 0u);
    EXPECT_GE(stats_after_cast.total_events, 1u);
  } else {
    EXPECT_EQ(stats_after_cast.materialized_events, 1u);
  }

  auto got = ReadFloatValues(cast_bf16);
  auto ref = ReadFloatValues(tr);
  ASSERT_EQ(got.size(), ref.size());
  for (size_t i = 0; i < got.size(); ++i) {
    EXPECT_NEAR(got[i], ref[i], 2e-2f);
  }

  // 2. Zero-stride Expand -> Cast (BF16 -> FP32 and FP32 -> INT32)
  auto small = MakeFloatTensor({1, 3}, {1.5f, -2.5f, 4.0f}, DataType::kBFLOAT16,
                               dev);
  auto exp = small->Expand({2, 4, 3});
  ASSERT_FALSE(exp->IsContiguous());
  core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kSummary);
  core::StrideFeedback::Instance().Reset();
  auto exp_f32 = std::make_shared<Tensor>(exp->To(DataType::kFLOAT32));
  auto exp_i32 = std::make_shared<Tensor>(exp_f32->To(DataType::kINT32));
  const auto exp_stats = core::StrideFeedback::Instance().GetStats();
  core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kOff);
  if (!legacy_ops) {
    EXPECT_EQ(exp_stats.materialized_events, 0u);
  }
  auto exp_f32_vals = ReadFloatValues(exp_f32);
  ASSERT_EQ(exp_f32_vals.size(), 24u);
  for (size_t i = 0; i < 24u; ++i) {
    float expected = (i % 3 == 0) ? 1.5f : ((i % 3 == 1) ? -2.5f : 4.0f);
    EXPECT_FLOAT_EQ(exp_f32_vals[i], expected);
  }
  auto exp_i32_vals = ReadFloatValues(exp_i32);
  ASSERT_EQ(exp_i32_vals.size(), 24u);
  for (size_t i = 0; i < 24u; ++i) {
    float expected = (i % 3 == 0) ? 1.0f : ((i % 3 == 1) ? -2.0f : 4.0f);
    EXPECT_FLOAT_EQ(exp_i32_vals[i], expected);
  }

  // 3. Same-dtype To() preserves Storage sharing (alias view)
  auto same = std::make_shared<Tensor>(tr->To(DataType::kFLOAT32));
  EXPECT_TRUE(same->SharesStorage(*tr));
  EXPECT_EQ(same->Strides(), tr->Strides());
  EXPECT_EQ(same->StorageOffset(), tr->StorageOffset());

  // 4. Empty tensor & 0-D scalar Cast
  auto emp = std::make_shared<Tensor>(std::vector<int64_t>{0, 4},
                                      DataType::kFLOAT32, dev);
  auto emp_bf16 = emp->To(DataType::kBFLOAT16);
  EXPECT_EQ(emp_bf16.Dims(), (std::vector<int64_t>{0, 4}));
  EXPECT_EQ(emp_bf16.NumElements(), 0u);

  auto scalar = MakeFloatTensor({}, {3.5f}, DataType::kFLOAT32, dev);
  auto scalar_bf16 = std::make_shared<Tensor>(scalar->To(DataType::kBFLOAT16));
  EXPECT_TRUE(scalar_bf16->Dims().empty());
  EXPECT_NEAR(ReadFloatValues(scalar_bf16)[0], 3.5f, 1e-2f);

  // 5. High-rank (>8D non-collapsible) strided Cast (exercises CUDA
  //    CastHighRankKernel fallback)
  std::vector<int64_t> dims9(9, 2);
  std::vector<float> vals9(512);
  for (int i = 0; i < 512; ++i) vals9[i] = static_cast<float>(i % 17) - 8.0f;
  auto t9 = MakeFloatTensor(dims9, vals9, DataType::kFLOAT32, dev);
  auto p9 = t9->Permute({8, 7, 6, 5, 4, 3, 2, 1, 0});  // strictly increasing strides
  ASSERT_FALSE(p9->IsContiguous());
  auto p9_bf16 = std::make_shared<Tensor>(p9->To(DataType::kBFLOAT16));
  EXPECT_TRUE(p9_bf16->IsContiguous());
  auto p9_got = ReadFloatValues(p9_bf16);
  auto p9_ref = ReadFloatValues(p9);
  ASSERT_EQ(p9_got.size(), p9_ref.size());
  for (size_t i = 0; i < p9_got.size(); ++i) {
    EXPECT_FLOAT_EQ(p9_got[i], p9_ref[i]);
  }
}

TEST_P(TensorStridedCastFillTest, AutocastMatmulWithTransposedFP32Inputs) {
  const auto dev = GetDevice();
  if (dev.type() == Device::DeviceType::kCPU) {
    GTEST_SKIP() << "BF16 autocast Matmul test targets accelerator backend.";
  }
  const bool legacy_ops = core::ForceLegacyStridedOps();

  // Mimics Llama Attention: FP32 [2, 4, 3, 4] -> Transpose(1, 2) -> Autocast
  // Matmul in BF16 (must zero-materialize Cast on both q and k^T).
  std::vector<float> qv(96), kv(96);
  for (int i = 0; i < 96; ++i) {
    qv[i] = std::sin(i * 0.13f) * 0.5f;
    kv[i] = std::cos(i * 0.17f) * 0.5f;
  }
  auto q = MakeFloatTensor({2, 4, 3, 4}, qv, DataType::kFLOAT32, dev, true);
  auto k = MakeFloatTensor({2, 4, 3, 4}, kv, DataType::kFLOAT32, dev, true);
  auto q_ref = MakeFloatTensor({2, 4, 3, 4}, qv, DataType::kFLOAT32, dev, true);
  auto k_ref = MakeFloatTensor({2, 4, 3, 4}, kv, DataType::kFLOAT32, dev, true);

  core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kSummary);
  core::StrideFeedback::Instance().Reset();
  std::shared_ptr<Tensor> out;
  {
    AutocastGuard guard(dev.type(), DataType::kBFLOAT16);
    auto qt = q->Transpose(1, 2);                    // [2, 3, 4, 4]
    auto kt = k->Transpose(1, 2)->Transpose(-2, -1); // [2, 3, 4, 4]
    out = qt->Matmul(kt);
  }
  const auto fwd_stats = core::StrideFeedback::Instance().GetStats();
  core::StrideFeedback::Instance().SetMode(core::StrideFeedbackMode::kOff);

  if (!legacy_ops) {
    // Both FP32->BF16 casts in Autocast are strided: zero Cast materialization!
    EXPECT_EQ(fwd_stats.op_materializations.count("Tensor::To(DataType)"), 0u);
  }

  out->Sum(3, false)->Sum(2, false)->Sum(1, false)->Sum(0, false)->Backward();

  // Compare against explicit Contiguous reference under same Autocast
  std::shared_ptr<Tensor> out_ref;
  {
    AutocastGuard guard(dev.type(), DataType::kBFLOAT16);
    auto qt = q_ref->Transpose(1, 2)->Contiguous();
    auto kt = k_ref->Transpose(1, 2)->Transpose(-2, -1)->Contiguous();
    out_ref = qt->Matmul(kt);
  }
  out_ref->Sum(3, false)->Sum(2, false)->Sum(1, false)->Sum(0, false)->Backward();

  auto o_got = ReadFloatValues(out);
  auto o_exp = ReadFloatValues(out_ref);
  ASSERT_EQ(o_got.size(), o_exp.size());
  for (size_t i = 0; i < o_got.size(); ++i) {
    EXPECT_NEAR(o_got[i], o_exp[i], 1e-4f);
  }
  auto gq_got = ReadFloatValues(q->grad());
  auto gq_exp = ReadFloatValues(q_ref->grad());
  auto gk_got = ReadFloatValues(k->grad());
  auto gk_exp = ReadFloatValues(k_ref->grad());
  for (size_t i = 0; i < gq_got.size(); ++i) {
    EXPECT_NEAR(gq_got[i], gq_exp[i], 1e-4f);
    EXPECT_NEAR(gk_got[i], gk_exp[i], 1e-4f);
  }
}

TEST_P(TensorStridedCastFillTest, StridedFillInPlaceSharedStorageAndIsolation) {
  const auto dev = GetDevice();
  if (core::ForceLegacyStridedOps()) {
    GTEST_SKIP() << "Non-contiguous Fill is disabled under "
                    "INFINITRAIN_FORCE_LEGACY_STRIDED_OPS=1.";
  }

  // [4, 6] base tensor initialized to 0..23
  std::vector<float> init(24);
  for (int i = 0; i < 24; ++i) init[i] = static_cast<float>(i);
  auto base = MakeFloatTensor({4, 6}, init, DataType::kFLOAT32, dev);
  const uint64_t v0 = base->StorageVersion();

  // Fill a non-contiguous, non-overlapping slice with non-zero offset & step=2:
  // rows [1, 3), cols [1, 6, step=2] -> cols 1, 3, 5 of rows 1 and 2
  auto sub = base->Slice({1, 1}, {3, 6}, {1, 2})->Transpose(0, 1);  // [3, 2]
  ASSERT_FALSE(sub->IsContiguous());
  ASSERT_FALSE(sub->HasInternalOverlap());
  ASSERT_TRUE(sub->SharesStorage(*base));

  sub->Fill(-9.5f);
  EXPECT_GT(base->StorageVersion(), v0);

  // Verify base Storage was modified in-place ONLY at targeted coordinates!
  auto after = ReadFloatValues(base);
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 6; ++c) {
      const bool targeted = (r == 1 || r == 2) && (c == 1 || c == 3 || c == 5);
      const float expected = targeted ? -9.5f : static_cast<float>(r * 6 + c);
      EXPECT_FLOAT_EQ(after[static_cast<size_t>(r * 6 + c)], expected)
          << "Mismatch at (" << r << ", " << c << ")";
    }
  }

  // Verify BF16 strided Fill on a column slice
  auto b_bf16 = MakeFloatTensor({3, 4}, std::vector<float>(12, 1.0f),
                                DataType::kBFLOAT16, dev);
  auto col = b_bf16->Slice(1, 2, 3, 1);  // [3, 1], offset=2, strides={4, 1}
  col->Fill(5.0f);
  auto bf_after = ReadFloatValues(b_bf16);
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 4; ++c) {
      EXPECT_NEAR(bf_after[static_cast<size_t>(r * 4 + c)],
                  (c == 2) ? 5.0f : 1.0f, 1e-2f);
    }
  }

  // High-rank (>8D non-collapsible) strided Fill (exercises FillHighRankKernel)
  std::vector<int64_t> dims9(9, 2);
  auto t9 = MakeFloatTensor(dims9, std::vector<float>(512, 0.0f),
                            DataType::kFLOAT32, dev);
  auto p9 = t9->Permute({8, 7, 6, 5, 4, 3, 2, 1, 0});
  p9->Fill(3.25f);
  auto t9_vals = ReadFloatValues(t9);
  for (float v : t9_vals) {
    EXPECT_FLOAT_EQ(v, 3.25f);
  }
}

TEST_P(TensorStridedCastFillTest, StridedFillSafetyGuards) {
  ONLY_CPU();
  const auto dev = GetDevice();

  // 1. Overlapping Expand view MUST be rejected
  auto s = MakeFloatTensor({1, 4}, {1, 2, 3, 4}, DataType::kFLOAT32, dev);
  auto exp = s->Expand({3, 4});
  EXPECT_DEATH(exp->Fill(0.0f), "overlap");

  // 2. Non-leaf requires_grad View MUST be rejected
  auto x = MakeFloatTensor({3, 4}, std::vector<float>(12, 1.0f),
                           DataType::kFLOAT32, dev, true);
  auto xt = x->Transpose(0, 1);
  EXPECT_DEATH(xt->Fill(0.0f), "non-leaf");

  // 3. Alias in-place strided Fill on a Detached view sharing Storage with a
  //    saved tensor MUST be caught by StorageVersion check during backward
  //    (or rejected directly under INFINITRAIN_FORCE_LEGACY_STRIDED_OPS=1).
  auto a = MakeFloatTensor({2, 3}, {1, 2, 3, 4, 5, 6}, DataType::kFLOAT32, dev,
                           true);
  auto b = a->Mul(a);  // saves `a` for backward
  auto alias_slice = a->Detach()->Slice(1, 1, 3, 1);  // non-contiguous alias
  if (!core::ForceLegacyStridedOps()) {
    alias_slice->Fill(7.0f);  // bumps shared TensorBuffer version_
    EXPECT_DEATH(b->Sum(1, false)->Sum(0, false)->Backward(),
                 "modified by an inplace operation");
  } else {
    EXPECT_DEATH(alias_slice->Fill(7.0f), "does not support non-contiguous");
  }
}

INFINI_TRAIN_REGISTER_TEST(TensorStridedCastFillTest);

}  // namespace infini_train::test
