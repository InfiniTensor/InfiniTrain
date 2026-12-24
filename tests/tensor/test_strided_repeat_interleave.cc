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

class TensorStridedRepeatInterleaveTest : public InfiniTrainTest {};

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
                               0.7 +
                           0.2 * std::cos(static_cast<double>(i) * 0.29));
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

TEST_P(TensorStridedRepeatInterleaveTest,
       LlamaGQAStridedForwardAndBackwardZeroMat) {
  const auto dev = GetDevice();
  const bool expect_native = core::BackendSupportsStridedOp(
      dev.type(), core::StridedOp::kRepeatInterleave);

  std::vector<DataType> dtypes = {DataType::kFLOAT32};
  if (dev.type() != Device::DeviceType::kCPU) {
    dtypes.push_back(DataType::kBFLOAT16);
  }

  for (DataType dt : dtypes) {
    const float tol = (dt == DataType::kBFLOAT16) ? 3e-2f : 1e-5f;

    // Simulate exact Llama GQA V path:
    // qkv: [2, 3, 24] -> slice V [2, 3, 16..24] (non-contiguous!)
    // -> View({2, 3, 2, 1, 4}) -> RepeatInterleave(4, 3) -> View({2, 3, 8, 4})
    // -> Transpose(1, 2) -> [2, 8, 3, 4]
    // Backward delivers non-contiguous grad_output [2, 3, 2, 4, 4] directly
    // into RepeatInterleaveBackward!
    auto qkv_v = MakePattern({2, 3, 24}, 0.13, 0.2, dt, dev, true);
    auto qkv_r = MakePattern({2, 3, 24}, 0.13, 0.2, dt, dev, true);
    auto w = MakePattern({2, 8, 3, 4}, 0.17, 0.5, dt, dev, false);

    auto &fb = core::StrideFeedback::Instance();
    auto saved_mode = fb.GetMode();
    fb.SetMode(core::StrideFeedbackMode::kSummary);
    fb.Reset();

    auto v_nc = qkv_v->Slice(2, 16, 24)->View({2, 3, 2, 1, 4});
    ASSERT_FALSE(v_nc->IsContiguous());
    auto rep_v = v_nc->RepeatInterleave(4, 3)->View({2, 3, 8, 4})->Transpose(1, 2);
    auto loss_v = rep_v->Mul(w)->Sum(3)->Sum(2)->Sum(1)->Sum(0);
    loss_v->Backward();

    auto stats = fb.GetStats();
    fb.SetMode(saved_mode);

    if (expect_native) {
      EXPECT_EQ(stats.op_materializations["RepeatInterleaveFunction"], 0u)
          << "RepeatInterleave must handle strided input and grad_output natively";
    }

    // Reference with explicit Contiguous before RepeatInterleave and Transpose.
    auto v_c = qkv_r->Slice(2, 16, 24)->Contiguous()->View({2, 3, 2, 1, 4});
    auto rep_r = v_c->RepeatInterleave(4, 3)->View({2, 3, 8, 4})->Transpose(1, 2);
    auto loss_r = rep_r->Mul(w)->Sum(3)->Sum(2)->Sum(1)->Sum(0);
    loss_r->Backward();

    ExpectVecNear(ReadFloatValues(rep_v), ReadFloatValues(rep_r), tol);
    ExpectVecNear(ReadFloatValues(qkv_v->grad()),
                  ReadFloatValues(qkv_r->grad()), tol);
  }
}

TEST_P(TensorStridedRepeatInterleaveTest,
       TransposedExpandedOffsetAndNegDim) {
  const auto dev = GetDevice();

  // 1. Transposed + sliced (step=2, non-zero offset) input with negative dim=-2
  auto raw = MakePattern({4, 6, 3}, 0.11, 0.4, DataType::kFLOAT32, dev, true);
  auto x_nc = raw->Slice(1, 1, 6, 2)->Transpose(0, 2);  // [3, 3, 4]
  ASSERT_FALSE(x_nc->IsContiguous());
  ASSERT_GT(x_nc->StorageOffset(), 0);

  auto raw_ref =
      MakePattern({4, 6, 3}, 0.11, 0.4, DataType::kFLOAT32, dev, true);
  auto x_ref = raw_ref->Slice(1, 1, 6, 2)->Transpose(0, 2)->Contiguous();

  auto out_nc = x_nc->RepeatInterleave(3, -2);  // [3, 9, 4]
  auto out_ref = x_ref->RepeatInterleave(3, 1);

  auto g_raw = MakePattern({4, 9, 3}, 0.19, 0.1, DataType::kFLOAT32, dev, false);
  auto g_nc = g_raw->Transpose(0, 2)->Detach();  // non-contiguous [3, 9, 4]
  ASSERT_FALSE(g_nc->IsContiguous());

  out_nc->Backward(g_nc);
  out_ref->Backward(g_nc->Contiguous());

  ExpectVecNear(ReadFloatValues(out_nc), ReadFloatValues(out_ref), 1e-5f);
  ExpectVecNear(ReadFloatValues(raw->grad()), ReadFloatValues(raw_ref->grad()),
                1e-4f);

  // 2. Expanded (zero-stride) input into RepeatInterleave.
  auto base = MakePattern({1, 3}, 0.21, 0.3, DataType::kFLOAT32, dev, true);
  auto base_ref = MakePattern({1, 3}, 0.21, 0.3, DataType::kFLOAT32, dev, true);
  auto exp_in = base->Expand({4, 3});
  auto exp_ref = base_ref->Expand({4, 3})->Contiguous();
  auto w = MakePattern({4, 6}, 0.27, 0.2, DataType::kFLOAT32, dev, false);
  exp_in->RepeatInterleave(2, 1)->Mul(w)->Sum(1)->Sum(0)->Backward();
  exp_ref->RepeatInterleave(2, 1)->Mul(w)->Sum(1)->Sum(0)->Backward();
  ExpectVecNear(ReadFloatValues(base->grad()),
                ReadFloatValues(base_ref->grad()), 1e-4f);

  // 3. Empty tensor safety.
  auto empty_in = std::make_shared<Tensor>(std::vector<int64_t>{2, 0, 3},
                                           DataType::kFLOAT32, dev, true);
  auto empty_out = empty_in->RepeatInterleave(4, 1);
  EXPECT_EQ(empty_out->Dims(), (std::vector<int64_t>{2, 0, 3}));
  auto empty_g = std::make_shared<Tensor>(std::vector<int64_t>{2, 0, 3},
                                          DataType::kFLOAT32, dev, false);
  empty_out->Backward(empty_g);
  ASSERT_NE(empty_in->grad(), nullptr);
  EXPECT_EQ(empty_in->grad()->Dims(), (std::vector<int64_t>{2, 0, 3}));
}

INFINI_TRAIN_REGISTER_TEST(TensorStridedRepeatInterleaveTest);

}  // namespace infini_train::test
