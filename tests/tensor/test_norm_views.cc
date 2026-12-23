#include <stddef.h>
#include <stdint.h>

#include <cmath>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/autograd/reduction.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
class NormViewsTest : public test::InfiniTrainTest {
 protected:
  using Ptr = std::shared_ptr<Tensor>;
  using Shape = std::vector<int64_t>;
  using Values = std::vector<float>;
  static constexpr auto kFloat = DataType::kFLOAT32;

  Ptr Make(const Shape &dims, const Values &values, DataType dtype = kFloat) {
    return std::make_shared<Tensor>(values.data(), dims, kFloat, GetDevice())
        ->Cast(dtype);
  }

  void Check(const Ptr &value, const Values &ref, DataType dtype) {
    ASSERT_TRUE(value);
    EXPECT_EQ(value->Dtype(), dtype);
    EXPECT_TRUE(value->IsContiguous());
    const auto host = value->Detach()->Cast(kFloat)->To(Device());
    ASSERT_EQ(host.NumElements(), ref.size());
    const auto *data = static_cast<const float *>(host.DataPtr());
    const float tol = dtype == kFloat               ? 2e-5f
                      : dtype == DataType::kFLOAT16 ? 2e-3f
                                                    : 2e-2f;
    for (size_t i = 0; i < ref.size(); ++i) {
      ASSERT_TRUE(std::isfinite(data[i]));
      ASSERT_NEAR(data[i], ref[i], tol * (1 + std::abs(ref[i]))) << i;
    }
  }

  void Run(bool layer, int n, bool strided, bool force, DataType dtype) {
    SCOPED_TRACE(::testing::Message()
                 << layer << " " << n << " " << strided << " " << force << " "
                 << static_cast<int>(dtype));
    LayoutGuard shared({true, false, nullptr, true});
    const int pitch = strided ? 2 * n + 1 : n;
    const auto col = [=](int j) { return strided ? 2 * j + 1 : j; };
    const auto index = [=](int row, int j) {
      return (strided ? (row % 3) * 2 + row / 3 : row) * pitch + col(j);
    };
    Values x(6 * pitch, -91), seed(6 * pitch, -93), w(pitch, -95),
        b(pitch, -97);
    for (int j = 0; j < n; ++j) {
      w[col(j)] = (j % 5 - 2) * 0.5f;
      b[col(j)] = (j % 7 - 3) * 0.25f;
      for (int r = 0; r < 6; ++r) {
        x[index(r, j)] = ((r * 7 + j * 3) % 13 - 6) * 0.25f;
        seed[r * pitch + col(j)] = ((r + j * 5) % 9 - 4) * 0.125f;
      }
    }
    auto xb = Make({strided ? 3 : 2, strided ? 2 : 3, pitch}, x, dtype)
                  ->RequiresGrad();
    auto wb = Make({pitch}, w, dtype)->RequiresGrad();
    auto bb = Make({pitch}, b, dtype)->RequiresGrad();
    auto dy = Make({2, 3, pitch}, seed, dtype);
    auto input = xb, weight = wb, bias = bb;
    if (strided) {
      input = xb->Transpose(0, 1)->Slice(2, 1, pitch, 2);
      dy = dy->Slice(2, 1, pitch, 2);
      weight = wb->Slice(0, 1, pitch, 2);
      bias = bb->Slice(0, 1, pitch, 2);
      ASSERT_EQ(input->StorageOffset(), 1);
      ASSERT_FALSE(input->IsContiguous());
    }
    constexpr float eps = 0.03125f;
    nn::RMSNorm rms(n, eps, GetDevice());
    *rms.mutable_parameter(nn::RMSNorm::kParamWeightName) = weight;
    auto log = std::make_shared<Feedback>(128);
    std::vector<Ptr> out;
    {
      LayoutGuard guard({true, force, log, true});
      out = layer ? std::make_shared<autograd::LayerNorm>(eps)->Apply(
                        {input, weight, bias})
                  : rms.Forward({input});
    }
    ASSERT_EQ(out.front()->Dims(), (Shape{2, 3, n}));
    out.front()->Backward(dy);

    // FP64 population moments and the two row projections. Scatter directly
    // into the original allocations, including all skipped padding.
    Values y(6 * n), mean(6), inv(6), dx(x.size()), dw(pitch), db(pitch);
    for (int r = 0; r < 6; ++r) {
      double m = 0, v = 0, sum = 0, dot = 0;
      if (layer)
        for (int j = 0; j < n; ++j) m += x[index(r, j)];
      m /= n;
      for (int j = 0; j < n; ++j) {
        double z = x[index(r, j)] - m;
        v += z * z;
      }
      const double s = 1 / std::sqrt(v / n + eps);
      mean[r] = m;
      inv[r] = s;
      for (int j = 0; j < n; ++j) {
        const int c = col(j);
        double z = (x[index(r, j)] - m) * s;
        double g = seed[r * pitch + c];
        y[r * n + j] = z * w[c] + (layer ? b[c] : 0);
        dw[c] += g * z;
        db[c] += g;
        if (layer) sum += g * w[c];
        dot += g * w[c] * z;
      }
      for (int j = 0; j < n; ++j) {
        const int i = index(r, j), c = col(j);
        dx[i] =
            s * (seed[r * pitch + c] * w[c] - (sum + (x[i] - m) * s * dot) / n);
      }
    }
    Check(out[0], y, dtype);
    Check(xb->grad(), dx, dtype);
    Check(wb->grad(), dw, dtype);
    if (layer) {
      ASSERT_EQ(out.size(), 3);
      EXPECT_EQ(out[1]->Dims(), (Shape{2, 3}));
      EXPECT_EQ(out[2]->Dims(), (Shape{2, 3}));
      Check(out[1], mean, kFloat);
      Check(out[2], inv, kFloat);
      Check(bb->grad(), db, dtype);
    }
    EXPECT_EQ(log->dropped, 0);
    int events = 0;
    for (const auto &record : log->records) {
      if (record.op != (layer ? "LayerNorm" : "Mean")) continue;
      EXPECT_EQ(record.backward, events++ != 0);
      if (layer && force) {
        EXPECT_EQ(record.path, LayoutPath::kLegacy);
        EXPECT_EQ(record.reason, "forced_legacy");
        ASSERT_EQ(record.copies.size(), 3);
        for (size_t i = 0; i < 3; ++i) {
          EXPECT_EQ(record.copies[i].kind, CopyKind::kGather);
          EXPECT_EQ(record.copies[i].argument, i);
          const bool full = i == 0 || (i == 2 && record.backward);
          EXPECT_EQ(record.copies[i].bytes, (full ? 6 : 1) * n * sizeof(float));
        }
      } else {
        EXPECT_EQ(record.path, LayoutPath::kDirect);
        EXPECT_TRUE(record.copies.empty());
      }
    }
    EXPECT_EQ(events, 2);
  }
};

TEST_P(NormViewsTest, LayerNorm) {
  Run(true, 1, false, false, kFloat);
  Run(true, 7, true, false, kFloat);
  Run(true, 7, true, true, kFloat);
  if (IsAccelerator()) {
    Run(true, 257, true, false, DataType::kFLOAT16);
    Run(true, 32, true, false, DataType::kBFLOAT16);
  }
}

TEST_P(NormViewsTest, RMSNorm) {
  Run(false, 1, false, false, kFloat);
  Run(false, 7, true, false, kFloat);
  Run(false, 7, true, true, kFloat);
  if (IsAccelerator()) {
    Run(false, 257, true, false, DataType::kFLOAT16);
    Run(false, 32, true, false, DataType::kBFLOAT16);
  }
}

TEST_P(NormViewsTest, LayerNormCudaBFloatBoundary) {
  // At GPT-2 width each of 256 CUDA lanes sums 1, 6e-5, -1 in FP32.
  // The resulting mean (~1.9987425e-5) puts each middle output above
  // the BF16 midpoint 205.5 * 2^-22. An FP64 sum puts it below.
  Values row(768, 6e-5f);
  for (int i = 0; i < 256; ++i) {
    row[i] = 1;
    row[512 + i] = -1;
  }
  for (bool shared : {false, true}) {
    LayoutGuard guard({true, false, nullptr, shared});
    auto x = Make({1, 1, 768}, row);
    auto w = Make({768}, Values(768, 1));
    auto b = Make({768}, Values(768, 0));
    auto out = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply({x, w, b});
    auto y = out[0]->Cast(DataType::kBFLOAT16)->Cast(kFloat);
    auto middle = y->Slice(2, 256, 512);
    ASSERT_EQ(middle->NumElements(), 256);
    const float expected = GetDevice().IsCUDA() ? 206.f : 205.f;
    test::ExpectTensorFloatEqual(middle, expected * 0x1p-22f);
  }
}

TEST_P(NormViewsTest, CancellationDoesNotEraseSmallMean) {
  Values row(768, 1.f);
  for (int i = 0; i < 256; ++i) {
    row[i] = 0x1p24f;
    row[512 + i] = -0x1p24f;
  }
  auto x = Make({1, 1, 768}, row);
  auto w = Make({768}, Values(768, 1));
  auto b = Make({768}, Values(768, 0));
  auto out = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply({x, w, b});
  test::ExpectTensorNear(out[1], 1.f / 3, 1e-6f);
}

TEST_P(NormViewsTest, ConstantOddLengthPreservesMean) {
  LayoutGuard shared({true, false, nullptr, true});
  // This FP32 value is exact, but seven times the value rounds in FP32.
  constexpr float value = 2048.f - 1.f / 2048;
  auto x = Make({1, 1, 7}, Values(7, value))->RequiresGrad();
  auto w = Make({7}, Values(7, 1))->RequiresGrad();
  auto b = Make({7}, Values(7, 0))->RequiresGrad();
  auto out = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply({x, w, b});
  out[0]->Backward(Make({1, 1, 7}, Values(7, 1)));
  test::ExpectTensorNear(out[1], value, 0.f);
  test::ExpectTensorNear(out[0], 0.f, 0.f);
  test::ExpectTensorNear(x->grad(), 0.f, 0.f);
  test::ExpectTensorNear(w->grad(), 0.f, 0.f);
  test::ExpectTensorNear(b->grad(), 1.f, 0.f);
}

TEST_P(NormViewsTest, NearConstantAndSavedStatistics) {
  auto x = Make({1, 1, 4}, {1024, 1024.125f, 1024, 1023.875f})->RequiresGrad();
  auto w = Make({4}, {1, 1, 1, 1});
  auto b = Make({4}, {0, 0, 0, 0});
  for (bool shared : {false, true}) {
    LayoutGuard guard({true, false, nullptr, shared});
    auto out =
        std::make_shared<autograd::LayerNorm>(1.f / 128)->Apply({x, w, b});
    Check(out[0], {0, 1, 0, -1}, kFloat);
    Check(out[1], {1024}, kFloat);
    Check(out[2], {8}, kFloat);
    if (shared) {
      out[2]->Detach()->Fill(1);
      EXPECT_THROW(out[0]->Backward(w->View({1, 1, 4})), std::logic_error);
      EXPECT_FALSE(x->grad());
    }
  }
}

TEST_P(NormViewsTest, NonLastReductionAxis) {
  LayoutGuard legacy({.shared_views = false});
  auto x = Make({2, 3}, {4, 2, 6, 1, 5, 3});
  Check(std::make_shared<autograd::Mean>(0)->Apply({x})[0], {2.5f, 3.5f, 4.5f},
        kFloat);
  Check(std::make_shared<autograd::Sum>(0)->Apply({x})[0], {5, 7, 9}, kFloat);
  Check(std::make_shared<autograd::Min>(0)->Apply({x})[0], {1, 2, 3}, kFloat);
  Check(std::make_shared<autograd::Max>(0)->Apply({x})[0], {4, 5, 6}, kFloat);
}

TEST_P(NormViewsTest, MeanPacksOnlyStridedReads) {
  auto log = std::make_shared<Feedback>(32);
  LayoutGuard shared({true, false, log, true});
  auto x = Make({2, 3}, {1, 2, 3, 4, 5, 6})->RequiresGrad();
  auto dy = Make({6}, {0, 2, 0, 4, 0, 6})->Slice(0, 1, 6, 2);
  auto fn = std::make_shared<autograd::Mean>(-1);
  auto y = fn->Apply({x->Transpose(0, 1)})[0];
  y->Backward(dy);
  Check(y, {2.5f, 3.5f, 4.5f}, kFloat);
  Check(x->grad(), {1, 2, 3, 1, 2, 3}, kFloat);
  int calls = 0;
  for (const auto &record : log->records) {
    if (record.op != "Mean") continue;
    EXPECT_EQ(record.backward, calls++ != 0);
    EXPECT_EQ(record.path, LayoutPath::kMaterialize);
    ASSERT_EQ(record.copies.size(), 1);
    EXPECT_EQ(record.copies[0].kind, CopyKind::kGather);
    EXPECT_EQ(record.copies[0].bytes,
              (record.backward ? 3 : 6) * sizeof(float));
  }
  EXPECT_EQ(calls, 2);
}

TEST_P(NormViewsTest, ModuleDeviceAndTwoDimensionalRMS) {
  LayoutGuard shared({true, false, nullptr, true});
  nn::RMSNorm rms(2, 1.f, GetDevice());
  rms.To(Device());
  EXPECT_EQ(rms.parameter("weight")->GetDevice(), Device());
  rms.To(GetDevice());
  auto x = Make({2, 3}, {0, 1, -1, 0, -1, 1})->RequiresGrad();
  const float s = 1 / std::sqrt(2.f);
  auto y = rms.Forward({x->Transpose(0, 1)})[0];
  y->Backward(Make({3, 2}, {1, 1, 1, 1, 1, 1}));
  Check(y, {0, 0, s, -s, -s, s}, kFloat);
  Check(x->grad(), {1, s, s, 1, s, s}, kFloat);
  Check(rms.parameter("weight")->grad(), {0, 0}, kFloat);
}

TEST_P(NormViewsTest, RejectInvalidFeatureShapeAndType) {
  LayoutGuard shared({true, false, nullptr, true});
  auto x = Make({1, 1, 2}, {1, 2});
  auto w = Make({2}, {1, 1});
  auto fn = std::make_shared<autograd::LayerNorm>(1e-5f);
  EXPECT_THROW(fn->Apply({x, w, w->Cast(DataType::kBFLOAT16)}),
               std::logic_error);
  EXPECT_THROW(fn->Apply({x, w, Make({3}, {1, 1, 1})}), std::logic_error);
  EXPECT_THROW(fn->Apply({x, w->View({1, 2}), w}), std::logic_error);
  EXPECT_THROW(fn->Apply({x->View({1, 2}), w, w}), std::logic_error);
  nn::RMSNorm rms(1, 1e-6f, GetDevice());
  EXPECT_THROW(rms.Forward({x}), std::invalid_argument);
}

TEST_P(NormViewsTest, EmptyBatchAndZeroFeatures) {
  LayoutGuard shared({true, false, nullptr, true});
  auto x = std::make_shared<Tensor>(Shape{0, 3, 2}, kFloat, GetDevice(), true);
  auto w = Make({2}, {1, 1})->RequiresGrad();
  auto b = Make({2}, {1, 1})->RequiresGrad();
  auto fn = std::make_shared<autograd::LayerNorm>(1e-5f);
  auto out = fn->Apply({x, w, b});
  EXPECT_EQ(out[1]->Dims(), (Shape{0, 3}));
  out[0]->Backward(x->Detach());
  ASSERT_TRUE(x->grad());
  EXPECT_EQ(x->grad()->Dims(), x->Dims());
  Check(w->grad(), {0, 0}, kFloat);
  Check(b->grad(), {0, 0}, kFloat);
  auto empty = std::make_shared<Tensor>(Shape{0}, kFloat, GetDevice());
  EXPECT_THROW(fn->Apply({x->Transpose(0, 2), empty, empty}), std::logic_error);
}

TEST_P(NormViewsTest, ModuleAutocastAndNonContiguousSeed) {
  LayoutGuard shared({true, false, nullptr, true});
  auto dtype = DataType::kBFLOAT16;
  for (bool layer : {true, false}) {
    auto x = Make({1, 1, 4}, {-1, 9, 1, 9}, dtype)->RequiresGrad();
    auto v = x->Slice(2, 0, 4, 2);
    auto seed = Make({1, 1, 4}, {1, 9, -1, 9})->Slice(2, 0, 4, 2);
    nn::LayerNorm ln({2}, 3.f, GetDevice());
    nn::RMSNorm rms(2, 3.f, GetDevice());
    Ptr y;
    {
      AutocastGuard guard(GetDevice().type(), dtype);
      y = layer ? ln.Forward({v})[0] : rms.Forward({v})[0];
    }
    Check(y, {-0.5f, 0.5f}, kFloat);
    y->Backward(seed);
    Check(x->grad(), {0.375f, 0, -0.375f, 0}, dtype);
    Check(layer ? ln.parameter("weight")->grad()
                : rms.parameter("weight")->grad(),
          {-0.5f, -0.5f}, kFloat);
    if (layer) Check(ln.parameter("bias")->grad(), {1, -1}, kFloat);
  }
}

INFINI_TRAIN_REGISTER_TEST(NormViewsTest);
}  // namespace infini_train
