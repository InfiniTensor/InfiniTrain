#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/stride_feedback.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train::test {

class TensorAutogradAliasSafetyTest : public InfiniTrainTest {};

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

std::shared_ptr<Tensor> MakeTensorFromFloats(const std::vector<float> &vals,
                                             const std::vector<int64_t> &dims,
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

TEST_P(TensorAutogradAliasSafetyTest, LeafGradIsolationFromCallerHeldGrad) {
  const auto dev = GetDevice();
  std::vector<float> x_vals = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::vector<float> g_vals = {0.5f, -1.0f, 2.0f, 0.25f, -0.75f, 1.5f};

  auto x = MakeTensorFromFloats(x_vals, {2, 3}, DataType::kFLOAT32, dev, true);
  auto ext_grad =
      MakeTensorFromFloats(g_vals, {3, 2}, DataType::kFLOAT32, dev, false);

  // Pass 1: y is a zero-copy View of leaf x; caller retains ext_grad.
  auto y1 = x->View({3, 2});
  y1->Backward(ext_grad);

  ASSERT_NE(x->grad(), nullptr);
  EXPECT_FALSE(x->grad()->SharesStorage(*ext_grad))
      << "Leaf grad must not alias caller-retained ext_grad Storage.";

  // Second backward accumulates into x->grad(); ext_grad must stay intact.
  auto y2 = x->View({3, 2});
  y2->Backward(ext_grad);

  auto got_ext = ReadFloatValues(ext_grad);
  auto got_xgrad = ReadFloatValues(x->grad());
  ASSERT_EQ(got_ext.size(), g_vals.size());
  ASSERT_EQ(got_xgrad.size(), g_vals.size());
  for (size_t i = 0; i < g_vals.size(); ++i) {
    EXPECT_NEAR(got_ext[i], g_vals[i], 1e-6f);
    EXPECT_NEAR(got_xgrad[i], 2.0f * g_vals[i], 1e-5f);
  }

  // ZeroGrad(false) fills x->grad() with 0 in-place; ext_grad must stay intact.
  x->ZeroGrad(false);
  got_ext = ReadFloatValues(ext_grad);
  got_xgrad = ReadFloatValues(x->grad());
  for (size_t i = 0; i < g_vals.size(); ++i) {
    EXPECT_NEAR(got_ext[i], g_vals[i], 1e-6f);
    EXPECT_NEAR(got_xgrad[i], 0.0f, 1e-6f);
  }
}

TEST_P(TensorAutogradAliasSafetyTest,
       BackwardPartialMultiBranchSharedGradSafety) {
  const auto dev = GetDevice();
  // z = x * 2; two branches consume z:
  //   branch A: View -> returns contiguous grad view sharing parent_buf[0..5]
  //   branch B: Mul(3) -> adds into z's grad_outputs_[0]
  // parent_buf[0..5] must NOT be mutated in-place during branch B accumulation.
  std::vector<float> x_vals = {1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f};
  std::vector<float> p_vals = {
      1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 10.0f, 20.0f, 30.0f, 40.0f, 50.0f,
      60.0f};

  auto x = MakeTensorFromFloats(x_vals, {2, 3}, DataType::kFLOAT32, dev, true);
  auto parent_buf =
      MakeTensorFromFloats(p_vals, {4, 3}, DataType::kFLOAT32, dev, false);
  // Contiguous slice sharing Storage with parent_buf (StorageUseCount() == 2).
  auto shared_g = parent_buf->Slice(0, 0, 2, 1)->Detach();
  ASSERT_TRUE(shared_g->IsContiguous());
  ASSERT_TRUE(shared_g->SharesStorage(*parent_buf));
  ASSERT_GT(shared_g->StorageUseCount(), 1);

  auto two =
      MakeTensorFromFloats(std::vector<float>(6, 2.0f), {2, 3},
                           DataType::kFLOAT32, dev, false);
  auto three =
      MakeTensorFromFloats(std::vector<float>(6, 3.0f), {2, 3},
                           DataType::kFLOAT32, dev, false);
  auto z = x->Mul(two);
  auto b1 = z->View({2, 3});
  auto b2 = z->Mul(three);
  auto loss = b1->Mul(shared_g)->Sum(0, false)->Sum(0, false);
  // Also connect b2 so z has 2 dependencies, where first incoming grad can be
  // a shared-storage view via direct BackwardPartial simulation.
  auto loss2 = b2->Sum(0, false)->Sum(0, false);
  auto total = loss->Add(loss2);
  total->Backward();

  // Verify parent_buf is untouched and x->grad() == 2 * (shared_g + 3).
  auto got_parent = ReadFloatValues(parent_buf);
  for (size_t i = 0; i < p_vals.size(); ++i) {
    EXPECT_NEAR(got_parent[i], p_vals[i], 1e-6f);
  }
  auto got_xgrad = ReadFloatValues(x->grad());
  for (size_t i = 0; i < 6; ++i) {
    EXPECT_NEAR(got_xgrad[i], 2.0f * (p_vals[i] + 3.0f), 1e-5f);
  }

  // Direct test of BackwardPartial copy-on-write when first grad shares
  // Storage with a live sibling tensor.
  auto x2 = MakeTensorFromFloats(x_vals, {2, 3}, DataType::kFLOAT32, dev, true);
  auto z2 = x2->Mul(two);
  auto v1 = z2->View({2, 3});
  auto v2 = z2->View({2, 3});
  auto ones = MakeTensorFromFloats(std::vector<float>(6, 1.0f), {2, 3},
                                   DataType::kFLOAT32, dev, false);
  v1->Backward(shared_g);
  v2->Backward(ones);

  // parent_buf[0..5] MUST still equal p_vals[0..5] (NOT p_vals + 1)!
  got_parent = ReadFloatValues(parent_buf);
  for (size_t i = 0; i < p_vals.size(); ++i) {
    EXPECT_NEAR(got_parent[i], p_vals[i], 1e-6f) << "index=" << i;
  }
  auto got_x2grad = ReadFloatValues(x2->grad());
  for (size_t i = 0; i < 6; ++i) {
    EXPECT_NEAR(got_x2grad[i], 2.0f * (p_vals[i] + 1.0f), 1e-5f);
  }
}

TEST_P(TensorAutogradAliasSafetyTest, MultiStepOptimizerAndStorageVersionBump) {
  const auto dev = GetDevice();
  auto w = MakeTensorFromFloats({1.0f, -2.0f, 3.0f, -4.0f}, {2, 2},
                                DataType::kFLOAT32, dev, true);
  auto target = MakeTensorFromFloats({0.5f, 0.5f, 0.5f, 0.5f}, {2, 2},
                                     DataType::kFLOAT32, dev, false);

  optimizers::Adam opt(std::vector<std::shared_ptr<Tensor>>{w}, 1e-2f);
  uint64_t prev_ver = w->StorageVersion();
  auto prev_w = ReadFloatValues(w);

  for (int step = 0; step < 3; ++step) {
    opt.ZeroGrad(false);
    // Use transposed view to exercise strided forward/backward -> leaf grad.
    auto diff = w->Transpose(0, 1)->Sub(target->Transpose(0, 1));
    auto loss = diff->Mul(diff)->Sum(0, false)->Sum(0, false);
    loss->Backward();
    ASSERT_NE(w->grad(), nullptr);
    EXPECT_EQ(w->grad()->StorageUseCount(), 1);
    opt.Step();

    EXPECT_GT(w->StorageVersion(), prev_ver);
    prev_ver = w->StorageVersion();
    auto cur_w = ReadFloatValues(w);
    bool changed = false;
    for (size_t i = 0; i < cur_w.size(); ++i) {
      if (std::abs(cur_w[i] - prev_w[i]) > 1e-6f) {
        changed = true;
      }
    }
    EXPECT_TRUE(changed) << "Optimizer step " << step << " must update weights";
    prev_w = std::move(cur_w);
  }
}

TEST_P(TensorAutogradAliasSafetyTest, ExpandNonContiguousGradOutput) {
  const auto dev = GetDevice();
  std::vector<float> a_vals = {1.0f, 2.0f, 3.0f};
  std::vector<float> g_vals(12);
  for (int i = 0; i < 12; ++i) {
    g_vals[static_cast<size_t>(i)] = static_cast<float>(i + 1) * 0.25f;
  }

  auto a = MakeTensorFromFloats(a_vals, {1, 3}, DataType::kFLOAT32, dev, true);
  auto g_raw =
      MakeTensorFromFloats(g_vals, {3, 4}, DataType::kFLOAT32, dev, false);
  // Non-contiguous grad_output of shape [4, 3] (transposed from [3, 4]).
  auto g_nc = g_raw->Transpose(0, 1)->Detach();
  ASSERT_FALSE(g_nc->IsContiguous());

  auto &fb = core::StrideFeedback::Instance();
  auto saved_mode = fb.GetMode();
  fb.SetMode(core::StrideFeedbackMode::kSummary);
  fb.Reset();

  auto expanded = a->Expand({4, 3});
  expanded->Backward(g_nc);

  auto stats = fb.GetStats();
  fb.SetMode(saved_mode);

  if (!core::ForceLegacyStridedOps()) {
    EXPECT_EQ(stats.op_materializations["ExpandFunction"], 0u);
  }

  auto got = ReadFloatValues(a->grad());
  ASSERT_EQ(got.size(), 3u);
  for (int j = 0; j < 3; ++j) {
    float expected = 0.0f;
    for (int i = 0; i < 4; ++i) {
      // g_nc[i, j] == g_raw[j, i]
      expected += g_vals[static_cast<size_t>(j * 4 + i)];
    }
    EXPECT_NEAR(got[static_cast<size_t>(j)], expected, 1e-5f);
  }
}

TEST_P(TensorAutogradAliasSafetyTest, StrideFeedbackExtendedMetricsSeparation) {
  const auto dev = GetDevice();
  auto &fb = core::StrideFeedback::Instance();
  auto saved_mode = fb.GetMode();
  fb.SetMode(core::StrideFeedbackMode::kSummary);
  fb.Reset();

  auto src = MakeTensorFromFloats({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2},
                                  DataType::kFLOAT32, dev, false);
  auto dst = MakeTensorFromFloats({0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                   0.0f},
                                  {2, 4}, DataType::kFLOAT32, dev, false);

  core::RecordMaterialization(*src, "TestMat", "test_reason");
  core::RecordNativeStridedHit(*src, "TestNative", "test_native");
  core::RecordGradientScatter(*src, *dst, "TestScatter", true, 64, "scatter");
  core::RecordGradientAccum(*src, "TestAccum", false, "accum");

  auto stats = fb.GetStats();
  fb.SetMode(saved_mode);
  fb.Reset();

  EXPECT_EQ(stats.total_events, 4u);
  EXPECT_EQ(stats.materialized_events, 1u);
  EXPECT_EQ(stats.native_strided_hits, 1u);
  EXPECT_EQ(stats.gradient_scatter_events, 1u);
  EXPECT_EQ(stats.gradient_accum_events, 1u);
  // Materialization logical copy bytes only count TestMat (16 B), NOT scatter
  // or accum traffic.
  EXPECT_EQ(stats.total_copied_bytes, 16u);
  EXPECT_EQ(stats.total_device_transfer_bytes, 64u);
  // Scatter traffic: 2*16 + 32 (alloc dst) = 64; Accum traffic: 3*16 = 48 ->
  // total 112 B.
  EXPECT_EQ(stats.total_grad_traffic_bytes, 112u);
}

INFINI_TRAIN_REGISTER_TEST(TensorAutogradAliasSafetyTest);

}  // namespace infini_train::test
