#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/stride_feedback.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train::test {

class TensorStridedStackBackwardTest : public InfiniTrainTest {};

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
                                    bool requires_grad = false) {
  int64_t n = 1;
  for (auto d : dims) n *= d;
  std::vector<float> vals(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) {
    vals[static_cast<size_t>(i)] =
        static_cast<float>(std::sin(static_cast<double>(i) * scale + phase) *
                               0.8 +
                           0.2 * std::cos(static_cast<double>(i) * 0.27));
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

TEST_P(TensorStridedStackBackwardTest, ZeroCopyAndNonContiguousGradOutput) {
  const auto dev = GetDevice();
  const bool expect_zero_copy =
      core::CanUseZeroCopyView(dev.type()) &&
      core::BackendSupportsStridedOp(dev.type(),
                                     core::StridedOp::kStackBackward);

  std::vector<DataType> dtypes = {DataType::kFLOAT32};
  if (dev.type() != Device::DeviceType::kCPU) {
    dtypes.push_back(DataType::kBFLOAT16);
  }

  for (DataType dt : dtypes) {
    const float tol = (dt == DataType::kBFLOAT16) ? 2e-2f : 1e-5f;

    // Simulate Llama RoPE Stack({left, right}, -1)->Flatten(-2)->Transpose(1,2)
    // Shape: left/right = [2, 3, 4, 8] -> stacked = [2, 3, 4, 8, 2]
    // -> flattened = [2, 3, 4, 16] -> transposed = [2, 4, 3, 16].
    auto a = MakePattern({2, 3, 4, 8}, 0.13, 0.1, dt, dev, true);
    auto b = MakePattern({2, 3, 4, 8}, 0.17, 0.5, dt, dev, true);
    auto c_w = MakePattern({2, 4, 3, 16}, 0.11, 0.2, dt, dev, false);

    auto &fb = core::StrideFeedback::Instance();
    auto saved_mode = fb.GetMode();
    fb.SetMode(core::StrideFeedbackMode::kSummary);
    fb.Reset();

    auto stacked =
        nn::function::Stack(std::vector<std::shared_ptr<Tensor>>{a, b}, -1);
    auto flat = stacked->Flatten(-2);
    auto tr = flat->Transpose(1, 2);
    auto loss = tr->Mul(c_w)->Sum(3)->Sum(2)->Sum(1)->Sum(0);
    loss->Backward();

    auto stats = fb.GetStats();
    fb.SetMode(saved_mode);

    if (expect_zero_copy) {
      EXPECT_EQ(stats.op_materializations["StackFunction"], 0u)
          << "Zero-copy StackBackward must not materialize grad_output";
    }

    // Verify numerical correctness against contiguous reference:
    // tr[b, h, t, 2*k]   = a[b, t, h, k] -> grad_a[b,t,h,k] = c_w[b,h,t,2*k]
    // tr[b, h, t, 2*k+1] = b[b, t, h, k] -> grad_b[b,t,h,k] = c_w[b,h,t,2*k+1]
    auto got_a = ReadFloatValues(a->grad());
    auto got_b = ReadFloatValues(b->grad());
    auto w_vals = ReadFloatValues(c_w);
    std::vector<float> ref_a(got_a.size()), ref_b(got_b.size());
    for (int bi = 0; bi < 2; ++bi) {
      for (int ti = 0; ti < 3; ++ti) {
        for (int hi = 0; hi < 4; ++hi) {
          for (int ki = 0; ki < 8; ++ki) {
            size_t dst_idx = static_cast<size_t>(((bi * 3 + ti) * 4 + hi) * 8 + ki);
            size_t w_base = static_cast<size_t>(((bi * 4 + hi) * 3 + ti) * 16 + 2 * ki);
            ref_a[dst_idx] = w_vals[w_base];
            ref_b[dst_idx] = w_vals[w_base + 1];
          }
        }
      }
    }
    ExpectVecNear(got_a, ref_a, tol);
    ExpectVecNear(got_b, ref_b, tol);

    // Direct Stack::Backward API check: outputs share grad_output Storage when
    // zero-copy is enabled.
    auto fn = std::make_shared<autograd::Stack>(-1);
    auto out_direct = fn->Apply({a->Detach()->RequiresGrad(),
                                 b->Detach()->RequiresGrad()});
    auto g_raw = MakePattern({2, 4, 3, 8, 2}, 0.19, 0.3, dt, dev, false);
    auto g_nc = g_raw->Transpose(1, 2)->Detach();
    ASSERT_FALSE(g_nc->IsContiguous());
    auto direct_grads = fn->Backward({g_nc});
    ASSERT_EQ(direct_grads.size(), 2u);
    if (expect_zero_copy) {
      EXPECT_TRUE(direct_grads[0]->SharesStorage(*g_nc));
      EXPECT_TRUE(direct_grads[1]->SharesStorage(*g_nc));
      EXPECT_EQ(direct_grads[0]->StorageOffset(), g_nc->StorageOffset());
      EXPECT_EQ(direct_grads[1]->StorageOffset(),
                g_nc->StorageOffset() + g_nc->Stride(4));
    }
  }
}

TEST_P(TensorStridedStackBackwardTest, SameTensorStackedMultipleTimesAndBranches) {
  const auto dev = GetDevice();
  // Stack({x, x, y}, dim=0):
  // - dim=0 produces CONTIGUOUS sibling views sharing grad_output Storage!
  // - x appears TWICE, so BackwardPartial / AccumulateGrad must safely
  //   accumulate BOTH contributions without corrupting y's sibling view or
  //   caller's grad_output!
  auto x = MakePattern({2, 3}, 0.13, 0.2, DataType::kFLOAT32, dev, true);
  auto y = MakePattern({2, 3}, 0.21, 0.7, DataType::kFLOAT32, dev, true);
  auto g_ext = MakePattern({3, 2, 3}, 0.29, 0.4, DataType::kFLOAT32, dev, false);
  auto g_ext_orig = ReadFloatValues(g_ext);

  // Branch 1: Stack({x, x, y}, 0)
  // Branch 2: x * b2_w (multi-branch consumer of x)
  auto s = nn::function::Stack(std::vector<std::shared_ptr<Tensor>>{x, x, y}, 0);
  auto b2_w = MakePattern({2, 3}, 0.37, 0.1, DataType::kFLOAT32, dev, false);
  auto loss = s->Mul(g_ext)->Sum(2)->Sum(1)->Sum(0)->Add(
      x->Mul(b2_w)->Sum(1)->Sum(0));
  loss->Backward();

  // Verify g_ext was never mutated.
  ExpectVecNear(ReadFloatValues(g_ext), g_ext_orig, 1e-6f);

  auto b2_vals = ReadFloatValues(b2_w);
  auto got_x = ReadFloatValues(x->grad());
  auto got_y = ReadFloatValues(y->grad());
  ASSERT_EQ(got_x.size(), 6u);
  ASSERT_EQ(got_y.size(), 6u);
  for (size_t i = 0; i < 6; ++i) {
    // grad_x = g_ext[0, i] + g_ext[1, i] + b2_w[i]
    EXPECT_NEAR(got_x[i], g_ext_orig[i] + g_ext_orig[6 + i] + b2_vals[i], 1e-5f)
        << "x index=" << i;
    // grad_y = g_ext[2, i]
    EXPECT_NEAR(got_y[i], g_ext_orig[12 + i], 1e-5f) << "y index=" << i;
  }

  // Also test direct Backward(g_ext) on Stack({x2, x2, y2}, 0) where caller
  // retains g_ext, followed by ZeroGrad(false) on x2.
  auto x2 = MakePattern({2, 3}, 0.13, 0.2, DataType::kFLOAT32, dev, true);
  auto y2 = MakePattern({2, 3}, 0.21, 0.7, DataType::kFLOAT32, dev, true);
  auto s2 =
      nn::function::Stack(std::vector<std::shared_ptr<Tensor>>{x2, x2, y2}, 0);
  s2->Backward(g_ext);
  EXPECT_FALSE(x2->grad()->SharesStorage(*g_ext));
  EXPECT_FALSE(y2->grad()->SharesStorage(*g_ext));
  x2->ZeroGrad(false);
  ExpectVecNear(ReadFloatValues(g_ext), g_ext_orig, 1e-6f);
  ExpectVecNear(ReadFloatValues(y2->grad()),
                std::vector<float>(g_ext_orig.begin() + 12, g_ext_orig.end()),
                1e-6f);
}

TEST_P(TensorStridedStackBackwardTest, PartialRequiresGradNegDimAndOffset) {
  const auto dev = GetDevice();
  // Mix requires_grad=true and requires_grad=false inputs with negative dim=-2
  // and non-zero StorageOffset grad_output.
  auto a = MakePattern({2, 3}, 0.11, 0.1, DataType::kFLOAT32, dev, true);
  auto b = MakePattern({2, 3}, 0.23, 0.2, DataType::kFLOAT32, dev, false);
  auto c = MakePattern({2, 3}, 0.31, 0.3, DataType::kFLOAT32, dev, true);

  auto stacked =
      nn::function::Stack(std::vector<std::shared_ptr<Tensor>>{a, b, c}, -2);
  // Output shape is [2, 3, 3] (dim=-2 inserts 3 at axis 1).
  ASSERT_EQ(stacked->Dims(), (std::vector<int64_t>{2, 3, 3}));

  // Build non-zero offset + transposed grad_output of shape [2, 3, 3].
  auto g_big = MakePattern({5, 3, 3}, 0.19, 0.5, DataType::kFLOAT32, dev, false);
  auto g_off = g_big->Slice(0, 2, 4, 1)->Transpose(1, 2)->Detach();
  ASSERT_GT(g_off->StorageOffset(), 0);
  ASSERT_FALSE(g_off->IsContiguous());

  stacked->Backward(g_off);
  EXPECT_NE(a->grad(), nullptr);
  EXPECT_EQ(b->grad(), nullptr);
  EXPECT_NE(c->grad(), nullptr);

  auto g_vals = ReadFloatValues(g_off);
  auto got_a = ReadFloatValues(a->grad());
  auto got_c = ReadFloatValues(c->grad());
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_NEAR(got_a[static_cast<size_t>(i * 3 + j)],
                  g_vals[static_cast<size_t>((i * 3 + 0) * 3 + j)], 1e-5f);
      EXPECT_NEAR(got_c[static_cast<size_t>(i * 3 + j)],
                  g_vals[static_cast<size_t>((i * 3 + 2) * 3 + j)], 1e-5f);
    }
  }
}

TEST_P(TensorStridedStackBackwardTest, EmptyAndScalarInputs) {
  const auto dev = GetDevice();

  // 1. Empty tensors: [0, 3] stacked along dim=1 -> [0, 2, 3].
  auto e1 = std::make_shared<Tensor>(std::vector<int64_t>{0, 3},
                                     DataType::kFLOAT32, dev, true);
  auto e2 = std::make_shared<Tensor>(std::vector<int64_t>{0, 3},
                                     DataType::kFLOAT32, dev, true);
  auto e_out =
      nn::function::Stack(std::vector<std::shared_ptr<Tensor>>{e1, e2}, 1);
  ASSERT_EQ(e_out->Dims(), (std::vector<int64_t>{0, 2, 3}));
  auto e_g = std::make_shared<Tensor>(std::vector<int64_t>{0, 2, 3},
                                      DataType::kFLOAT32, dev, false);
  e_out->Backward(e_g);
  ASSERT_NE(e1->grad(), nullptr);
  ASSERT_NE(e2->grad(), nullptr);
  EXPECT_EQ(e1->grad()->Dims(), (std::vector<int64_t>{0, 3}));
  EXPECT_EQ(e2->grad()->Dims(), (std::vector<int64_t>{0, 3}));

  // 2. 0-D scalar tensors stacked along dim=0 -> [2].
  auto s1 = MakePattern({}, 0.1, 0.2, DataType::kFLOAT32, dev, true);
  auto s2 = MakePattern({}, 0.2, 0.4, DataType::kFLOAT32, dev, true);
  auto s_out =
      nn::function::Stack(std::vector<std::shared_ptr<Tensor>>{s1, s2}, 0);
  ASSERT_EQ(s_out->Dims(), (std::vector<int64_t>{2}));
  auto s_g = MakePattern({2}, 0.5, 0.3, DataType::kFLOAT32, dev, false);
  auto s_g_vals = ReadFloatValues(s_g);
  s_out->Backward(s_g);
  ExpectVecNear(ReadFloatValues(s1->grad()), {s_g_vals[0]}, 1e-6f);
  ExpectVecNear(ReadFloatValues(s2->grad()), {s_g_vals[1]}, 1e-6f);
}

INFINI_TRAIN_REGISTER_TEST(TensorStridedStackBackwardTest);

}  // namespace infini_train::test
