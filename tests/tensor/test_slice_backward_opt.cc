#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/stride_feedback.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train::test {

class TensorSliceBackwardOptTest : public InfiniTrainTest {};

namespace {

class ScopedEnvVar {
 public:
  ScopedEnvVar(const char *name, const char *val) : name_(name) {
    const char *prev = std::getenv(name);
    if (prev != nullptr) {
      had_prev_ = true;
      prev_val_ = prev;
    }
    if (val != nullptr) {
      setenv(name_.c_str(), val, 1);
    } else {
      unsetenv(name_.c_str());
    }
  }
  ~ScopedEnvVar() {
    if (had_prev_) {
      setenv(name_.c_str(), prev_val_.c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }

 private:
  std::string name_;
  bool had_prev_ = false;
  std::string prev_val_;
};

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
                               0.7 +
                           0.2 * std::cos(static_cast<double>(i) * 0.23));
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

TEST_P(TensorSliceBackwardOptTest, DisjointQKVPartitionAllFourModesMatch) {
  const auto dev = GetDevice();
  std::vector<DataType> dtypes = {DataType::kFLOAT32};
  if (dev.type() != Device::DeviceType::kCPU) {
    dtypes.push_back(DataType::kBFLOAT16);
  }

  for (DataType dt : dtypes) {
    const float tol = (dt == DataType::kBFLOAT16) ? 3e-2f : 1e-5f;
    // Simulate QKV parent [2, 4, 48] -> q[0..32), k[32..40), v[40..48)
    // (16-byte aligned for vec16 path on GPU!).
    auto run_mode = [&](const char *mode_str) {
      ScopedEnvVar env("INFINITRAIN_SLICE_BWD_MODE", mode_str);
      auto x = MakePattern({2, 4, 48}, 0.11, 0.2, dt, dev, true);
      auto scale = MakePattern({2, 4, 48}, 0.07, 0.9, dt, dev, false);
      // Non-leaf parent node (Mul) so Layer 2/3 direct parent delivery engages.
      auto parent = x->Mul(scale);
      auto q = parent->Slice(2, 0, 32);
      auto k = parent->Slice(2, 32, 40);
      auto v = parent->Slice(2, 40, 48);

      auto wq = MakePattern({2, 4, 32}, 0.13, 0.1, dt, dev, false);
      auto wk = MakePattern({2, 4, 8}, 0.17, 0.3, dt, dev, false);
      auto wv = MakePattern({2, 4, 8}, 0.19, 0.5, dt, dev, false);

      auto lq = q->Mul(wq)->Sum(2)->Sum(1)->Sum(0);
      auto lk = k->Mul(wk)->Sum(2)->Sum(1)->Sum(0);
      auto lv = v->Mul(wv)->Sum(2)->Sum(1)->Sum(0);
      auto loss = lq->Add(lk)->Add(lv);
      loss->Backward();
      return ReadFloatValues(x->grad());
    };

    auto ref_a = run_mode("legacy");
    auto res_b = run_mode("pod");
    auto res_c = run_mode("shared");
    auto res_d = run_mode("fused");

    ExpectVecNear(res_b, ref_a, tol);
    ExpectVecNear(res_c, ref_a, tol);
    ExpectVecNear(res_d, ref_a, tol);
  }
}

TEST_P(TensorSliceBackwardOptTest,
       InterleavedRoPEPartitionAndNonContiguousGradOut) {
  const auto dev = GetDevice();
  std::vector<DataType> dtypes = {DataType::kFLOAT32};
  if (dev.type() != Device::DeviceType::kCPU) {
    dtypes.push_back(DataType::kBFLOAT16);
  }

  for (DataType dt : dtypes) {
    const float tol = (dt == DataType::kBFLOAT16) ? 3e-2f : 1e-5f;
    auto run_mode = [&](const char *mode_str) {
      ScopedEnvVar env("INFINITRAIN_SLICE_BWD_MODE", mode_str);
      auto x = MakePattern({2, 3, 4, 16}, 0.13, 0.1, dt, dev, true);
      auto parent = x->View({2, 3, 4, 16});
      // RoPE even/odd slices along last dim with step=2.
      auto even = parent->Slice(-1, 0, 16, 2);
      auto odd = parent->Slice(-1, 1, 16, 2);

      // Transpose outputs so backward delivers NON-CONTIGUOUS grad_outputs
      // directly into SliceBackward!
      auto w_even = MakePattern({2, 4, 3, 8}, 0.17, 0.2, dt, dev, false);
      auto w_odd = MakePattern({2, 4, 3, 8}, 0.23, 0.4, dt, dev, false);
      auto l1 = even->Transpose(1, 2)->Mul(w_even)->Sum(3)->Sum(2)->Sum(1)->Sum(0);
      auto l2 = odd->Transpose(1, 2)->Mul(w_odd)->Sum(3)->Sum(2)->Sum(1)->Sum(0);

      auto &fb = core::StrideFeedback::Instance();
      auto saved_mode = fb.GetMode();
      fb.SetMode(core::StrideFeedbackMode::kSummary);
      fb.Reset();

      l1->Add(l2)->Backward();

      auto stats = fb.GetStats();
      fb.SetMode(saved_mode);
      if (std::string(mode_str) != "legacy" && !core::ForceLegacyBackwardOpt() &&
          !core::ForceLegacyStridedOps()) {
        EXPECT_EQ(stats.op_materializations["SliceFunction"], 0u)
            << "mode=" << mode_str;
      }
      return ReadFloatValues(x->grad());
    };

    auto ref_a = run_mode("legacy");
    auto res_b = run_mode("pod");
    auto res_c = run_mode("shared");
    auto res_d = run_mode("fused");

    ExpectVecNear(res_b, ref_a, tol);
    ExpectVecNear(res_c, ref_a, tol);
    ExpectVecNear(res_d, ref_a, tol);
  }
}

TEST_P(TensorSliceBackwardOptTest,
       OverlappingSlicesAndParentSharedWithOtherOps) {
  const auto dev = GetDevice();
  std::vector<DataType> dtypes = {DataType::kFLOAT32};
  if (dev.type() != Device::DeviceType::kCPU) {
    dtypes.push_back(DataType::kBFLOAT16);
  }

  for (DataType dt : dtypes) {
    const float tol = (dt == DataType::kBFLOAT16) ? 4e-2f : 1e-5f;
    // Partial overlap + full overlap + non-Slice sibling branch + single slice
    // consumed by 2 downstream branches!
    auto run_mode = [&](const char *mode_str) {
      ScopedEnvVar env("INFINITRAIN_SLICE_BWD_MODE", mode_str);
      auto x = MakePattern({2, 3, 12}, 0.11, 0.3, dt, dev, true);
      auto s = MakePattern({2, 3, 12}, 0.09, 0.7, dt, dev, false);
      auto parent = x->Mul(s);

      // s1: [0..8), s2: [4..12) (overlap on [4..8)), s3: [4..12) (full overlap
      // with s2!), plus direct non-slice branch on parent!
      auto s1 = parent->Slice(2, 0, 8);
      auto s2 = parent->Slice(2, 4, 12);
      auto s3 = parent->Slice(2, 4, 12);

      auto w1a = MakePattern({2, 3, 8}, 0.13, 0.1, dt, dev, false);
      auto w1b = MakePattern({2, 3, 8}, 0.19, 0.2, dt, dev, false);
      auto w2 = MakePattern({2, 3, 8}, 0.23, 0.4, dt, dev, false);
      auto w3 = MakePattern({2, 3, 8}, 0.29, 0.6, dt, dev, false);
      auto wp = MakePattern({2, 3, 12}, 0.31, 0.8, dt, dev, false);

      // s1 used by TWO downstream branches.
      auto loss = s1->Mul(w1a)->Sum(2)->Sum(1)->Sum(0)
                      ->Add(s1->Mul(w1b)->Sum(2)->Sum(1)->Sum(0))
                      ->Add(s2->Mul(w2)->Sum(2)->Sum(1)->Sum(0))
                      ->Add(s3->Mul(w3)->Sum(2)->Sum(1)->Sum(0))
                      ->Add(parent->Mul(wp)->Sum(2)->Sum(1)->Sum(0));
      loss->Backward();
      return ReadFloatValues(x->grad());
    };

    auto ref_a = run_mode("legacy");
    auto res_c = run_mode("shared");
    auto res_d = run_mode("fused");

    ExpectVecNear(res_c, ref_a, tol);
    ExpectVecNear(res_d, ref_a, tol);
  }
}

TEST_P(TensorSliceBackwardOptTest,
       ChainedSlicesExpandSliceEmptyAndHighRankGt8D) {
  const auto dev = GetDevice();

  // 1. Chained slices + Expand -> Slice + Slice -> Expand.
  auto run_complex = [&](const char *mode_str) {
    ScopedEnvVar env("INFINITRAIN_SLICE_BWD_MODE", mode_str);
    auto x = MakePattern({1, 6, 8}, 0.15, 0.2, DataType::kFLOAT32, dev, true);
    auto exp_x = x->Expand({3, 6, 8});
    // Disjoint + partial slices on expanded tensor.
    auto a = exp_x->Slice(1, 0, 4)->Slice(2, 0, 8, 2);
    auto b = exp_x->Slice(1, 2, 6)->Slice(2, 1, 8, 2);
    // Slice -> Expand
    auto c = exp_x->Slice(1, 0, 1)->Expand({3, 2, 8});

    auto wa = MakePattern({3, 4, 4}, 0.11, 0.1, DataType::kFLOAT32, dev, false);
    auto wb = MakePattern({3, 4, 4}, 0.17, 0.3, DataType::kFLOAT32, dev, false);
    auto wc = MakePattern({3, 2, 8}, 0.21, 0.5, DataType::kFLOAT32, dev, false);

    auto loss = a->Mul(wa)->Sum(2)->Sum(1)->Sum(0)
                    ->Add(b->Mul(wb)->Sum(2)->Sum(1)->Sum(0))
                    ->Add(c->Mul(wc)->Sum(2)->Sum(1)->Sum(0));
    loss->Backward();
    return ReadFloatValues(x->grad());
  };

  auto ref_complex = run_complex("legacy");
  ExpectVecNear(run_complex("shared"), ref_complex, 1e-4f);
  ExpectVecNear(run_complex("fused"), ref_complex, 1e-4f);

  // 2. Empty slice + non-empty sibling slice on same parent.
  {
    auto x = MakePattern({2, 6}, 0.13, 0.2, DataType::kFLOAT32, dev, true);
    auto p = x->View({2, 6});
    auto empty_s = p->Slice(1, 3, 3);
    auto valid_s = p->Slice(1, 0, 4);
    auto w = MakePattern({2, 4}, 0.17, 0.1, DataType::kFLOAT32, dev, false);
    auto l = valid_s->Mul(w)->Sum(1)->Sum(0);
    // Empty slice produces 0 grad; send empty grad directly alongside valid_s.
    auto empty_g = std::make_shared<Tensor>(std::vector<int64_t>{2, 0},
                                            DataType::kFLOAT32, dev, false);
    l->Backward();
    empty_s->Backward(empty_g);
    auto got = ReadFloatValues(x->grad());
    auto w_vals = ReadFloatValues(w);
    ASSERT_EQ(got.size(), 12u);
    for (int r = 0; r < 2; ++r) {
      for (int c = 0; c < 6; ++c) {
        float exp_v = (c < 4) ? w_vals[static_cast<size_t>(r * 4 + c)] : 0.0f;
        EXPECT_NEAR(got[static_cast<size_t>(r * 6 + c)], exp_v, 1e-5f);
      }
    }
  }

  // 3. >8D (9D) slice backward exercises heap metadata fallback safely.
  {
    std::vector<int64_t> dims9 = {2, 2, 1, 2, 1, 2, 1, 2, 4};
    auto x = MakePattern(dims9, 0.11, 0.3, DataType::kFLOAT32, dev, true);
    auto p = x->View(dims9);
    auto s = p->Slice(8, 1, 4, 2);  // last dim size 2 (indices 1, 3)
    auto w = MakePattern({2, 2, 1, 2, 1, 2, 1, 2, 2}, 0.19, 0.1,
                         DataType::kFLOAT32, dev, false);
    auto loss = s->Mul(w);
    for (int d = 8; d >= 0; --d) {
      loss = loss->Sum(d, false);
    }
    loss->Backward();
    auto got = ReadFloatValues(x->grad());
    auto w_vals = ReadFloatValues(w);
    ASSERT_EQ(got.size(), 128u);
    for (size_t row = 0; row < 32; ++row) {
      EXPECT_NEAR(got[row * 4 + 0], 0.0f, 1e-6f);
      EXPECT_NEAR(got[row * 4 + 1], w_vals[row * 2 + 0], 1e-5f);
      EXPECT_NEAR(got[row * 4 + 2], 0.0f, 1e-6f);
      EXPECT_NEAR(got[row * 4 + 3], w_vals[row * 2 + 1], 1e-5f);
    }
  }
}

INFINI_TRAIN_REGISTER_TEST(TensorSliceBackwardOptTest);

}  // namespace infini_train::test
