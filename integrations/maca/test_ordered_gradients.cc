#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/gemm.h"
#include "tests/common/test_utils.h"

namespace infini_train {
namespace {
using Ptr = std::shared_ptr<Tensor>;
using Shape = std::vector<int64_t>;
class OrderedGradientTest : public test::InfiniTrainTest {};

TEST_P(OrderedGradientTest, CenteredStatisticsMatchAcrossLayouts) {
  auto device = GetDevice();
  constexpr float eps = 1e-5f;
  for (int n : {16, 768}) {
    const Shape shape{1, 2, n};
    std::vector<float> v(4 * n, -1.f), dy(2 * n), y(2 * n), dx(2 * n), dw(n),
        db(n);
    auto w = std::make_shared<Tensor>(Shape{n}, DataType::kFLOAT32, device);
    auto b = std::make_shared<Tensor>(Shape{n}, DataType::kFLOAT32, device);
    w->Fill(1.f);
    b->Fill(0.f);
    for (float offset : {4096.f, 1.e8f}) {
      const float spread = offset == 4096.f ? .25f : 8.f;
      const float inv = 1.f / std::sqrt(spread * spread + eps);
      // This gradient is orthogonal to both the constant and centered rows.
      for (int i = 0; i < 2 * n; ++i) {
        const float delta = i % 2 ? spread : -spread;
        v[i * 2 + 1] = offset + delta;
        dy[i] = i % 4 < 2 ? 1.f : -1.f;
        y[i] = delta * inv;
        dx[i] = dy[i] * inv;
        dw[i % n] = 2.f * dy[i] * y[i];
        db[i % n] = 2.f * dy[i];
      }
      auto raw = std::make_shared<Tensor>(v.data(), Shape{4 * n},
                                          DataType::kFLOAT32, device);
      auto grad = std::make_shared<Tensor>(dy.data(), shape, DataType::kFLOAT32,
                                           device);
      auto x = raw->Alias(shape, {4 * n, 2 * n, 2}, 1);
      ASSERT_FALSE(x->IsContiguous());
      for (auto input : {x, x->Contiguous()}) {
        auto fn = std::make_shared<autograd::LayerNorm>(eps);
        const auto out = fn->Apply({input, w, b});
        test::ExpectTensorNear(out[0], y, 1e-5f);
        test::ExpectTensorNear(out[1], offset, 0.f);
        test::ExpectTensorNear(out[2], inv, 1e-5f);
        const auto grads = fn->Backward({grad});
        test::ExpectTensorNear(grads[0], dx, 1e-5f);
        test::ExpectTensorNear(grads[1], dw, 1e-5f);
        test::ExpectTensorNear(grads[2], db, 1e-5f);
      }
    }
  }
}

TEST_P(OrderedGradientTest, LayerNormRetainsFractionOfLargeMean) {
  // The true mean is base + 8/3. FP32 can only store base on this interval.
  const auto device = GetDevice();
  const Shape shape{2, 1, 3};
  const float base = 1.e8f;
  auto make = [&](std::vector<float> values) {
    return std::make_shared<Tensor>(values.data(),
                                    Shape{static_cast<int64_t>(values.size())},
                                    DataType::kFLOAT32, device);
  };
  auto x =
      make({-1, base, -1, base, -1, base + 8, -1, base, -1, base, -1, base + 8})
          ->Alias(shape, {6, 32, 2}, 1);
  auto dense = x->Contiguous()->Alias(shape, {3, 32, 1}, 0);
  auto g = make({-1, 1, -1, -2, -1, 1})->Alias(shape, {0, 7, 2}, 1);
  auto w = make({1, 1, 1}), b = make({0, 0, 0});
  constexpr float eps = 1.e-5f;
  const double inv = 1. / std::sqrt(128. / 9. + eps);
  const double dot = 8. * inv / 3.;
  std::vector<float> y, dx, dw(3), db{2, -4, 2};
  for (int i = 0; i < 6; ++i) {
    const double z = ((i % 3 == 2 ? 8. : 0.) - 8. / 3.) * inv;
    const double grad = i % 3 == 1 ? -2. : 1.;
    y.push_back(z);
    dx.push_back((grad - z * dot) * inv);
    dw[i % 3] = 2. * grad * z;
  }
  ASSERT_TRUE(dense->IsContiguous());
  ASSERT_FALSE(g->IsContiguous());
  for (auto input : {x, dense}) {
    for (auto gradient : {g, g->Contiguous()}) {
      auto fn = std::make_shared<autograd::LayerNorm>(eps);
      const auto out = fn->Apply({input, w, b});
      test::ExpectTensorNear(out[0], y, 1e-5f);
      test::ExpectTensorNear(out[1], base, 0.f);
      test::ExpectTensorNear(out[2], static_cast<float>(inv), 1e-5f);
      const auto grads = fn->Backward({gradient});
      test::ExpectTensorNear(grads[0], dx, 1e-5f);
      test::ExpectTensorNear(grads[1], dw, 1e-5f);
      test::ExpectTensorNear(grads[2], db, 1e-5f);
    }
  }
}

TEST_P(OrderedGradientTest, EmptyLayerNormHasZeroParameterGradients) {
  for (const Shape &shape : {Shape{0, 3, 4}, Shape{2, 3, 0}}) {
    auto make = [&](const Shape &s) {
      return std::make_shared<Tensor>(s, DataType::kFLOAT32, GetDevice());
    };
    auto fn = std::make_shared<autograd::LayerNorm>(1.e-5f);
    auto out =
        fn->Apply({make(shape), make({shape.back()}), make({shape.back()})});
    ASSERT_EQ(out[0]->Dims(), shape);
    if (shape.back() == 0) {
      test::ExpectTensorNear(out[1], 0.f, 0.f);
      auto h = out[2]->To(Device());
      ASSERT_EQ(h.NumElements(), 6);
      for (size_t i = 0; i < h.NumElements(); ++i)
        EXPECT_TRUE(std::isnan(static_cast<const float *>(h.DataPtr())[i]));
    }
    const auto grads = fn->Backward({make(shape)});
    EXPECT_EQ(grads[0]->Dims(), shape);
    for (int i : {1, 2}) {
      ASSERT_EQ(grads[i]->Dims(), Shape{shape.back()});
      if (shape.back()) test::ExpectTensorNear(grads[i], 0.f, 0.f);
    }
  }
}

TEST_P(OrderedGradientTest, DenseAndStridedLayerNormPreserveAffineOrder) {
  const auto device = GetDevice();
  constexpr int rows = 257, width = 516, count = rows * width;
  const Shape dims{1, rows, width};
  std::vector<float> v(count + 1), g(2 * count + 1, -100.f);
  for (int i = 0; i < count; ++i) {
    // Mix ordinary rows with rows requiring mean correction.
    const float offset = (i / width) % 3 == 0 ? 4096.f : 0.f;
    v[i + 1] = offset + ((i * 13) % 41 - 20) * .03125f;
    g[2 * i + 1] = ((i * 5) % 29 - 14) * .0143f;
  }
  Tensor storage(v.data(), {count + 1}, DataType::kFLOAT32, device);
  Tensor grad(g.data(), {2 * count + 1}, DataType::kFLOAT32, device);
  auto x = storage.Alias(dims, {count, width, 1}, 1);
  auto dy = grad.Alias(dims, {2 * count, 2 * width, 2}, 1);
  ASSERT_TRUE(x->IsContiguous());
  ASSERT_FALSE(dy->IsContiguous());
  auto w = std::make_shared<Tensor>(Shape{width}, DataType::kFLOAT32, device);
  auto b = std::make_shared<Tensor>(Shape{width}, DataType::kFLOAT32, device);
  w->Fill(1.f);
  b->Fill(0.f);
  auto evaluate = [&](const Ptr &upstream) {
    auto fn = std::make_shared<autograd::LayerNorm>(1.e-5f);
    auto out = fn->Apply({x, w, b});
    return fn->Backward({upstream});
  };
  auto dense = evaluate(dy->Contiguous());
  auto strided = evaluate(dy);
  ASSERT_EQ(dense.size(), 3);
  ASSERT_EQ(strided.size(), 3);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(dense[i]->Dims(), strided[i]->Dims());
    auto a = dense[i]->To(Device()), b_host = strided[i]->To(Device());
    EXPECT_EQ(std::memcmp(a.DataPtr(), b_host.DataPtr(),
                          a.NumElements() * sizeof(float)),
              0);
  }
}

TEST_P(OrderedGradientTest,
       RMSNormInputUsesBroadcastTreeAndRecoversExtremeRows) {
  const auto device = GetDevice();
  for (int width : {3, 255, 256, 257, 513, 2048}) {
    constexpr int rows = 4;
    const Shape shape{1, rows, width}, dense{rows * width, width, 1};
    const int pitch = 2 * width + 1;
    const Shape strided{rows * pitch, pitch, 2};
    std::vector<float> input(rows * pitch, -1.f), grad(rows * width);
    for (int i = 0; i < width; ++i) {
      for (int r = 0; r < rows; ++r) input[r * pitch + i * 2] = 1.f;
      grad[i] = (i % 11 + 1) * 0.013f;
      grad[width + i] = 0x1p126f;
    }
    grad[2 * width] = 0x1p90f;
    grad[2 * width + 1] = 1.f;
    grad[2 * width + 2] = -0x1p90f;
    auto dy = std::make_shared<Tensor>(grad.data(), shape, DataType::kFLOAT32,
                                       device);
    auto ones = std::make_shared<Tensor>(shape, DataType::kFLOAT32, device);
    auto scale =
        std::make_shared<Tensor>(Shape{1, rows, 1}, DataType::kFLOAT32, device);
    ones->Fill(1.f);
    scale->Fill(1.f);
    const auto product = Dispatcher::Instance().Call<std::pair<Ptr, Ptr>>(
        {device.type(), "MulBackward"}, dy, ones, scale);
    const auto row_sums = product.second->To(Device());
    const float first = static_cast<const float *>(row_sums.DataPtr())[0];
    const float expected[]{-first / width, -0x1p126f, -1.f / width, 0.f};
    Tensor x(input.data(), {rows * pitch}, DataType::kFLOAT32, device);
    Tensor w({width}, DataType::kFLOAT32, device);
    Tensor direct(shape, DataType::kFLOAT32, device);
    Tensor correction(shape, DataType::kFLOAT32, device);
    w.Fill(1.f);
    void *no_weight_grad = nullptr;
    for (int repeat = 0; repeat < 2; ++repeat) {
      Dispatcher::Instance().Call<void>(
          {device.type(), "RMSNormViewSplitBackward"}, device, shape.data(),
          strided.data(), dense.data(), int64_t{1},
          static_cast<const void *>(x.DataPtr()),
          static_cast<const void *>(w.DataPtr()),
          static_cast<const void *>(scale->DataPtr()),
          static_cast<const void *>(dy->DataPtr()), direct.DataPtr(),
          no_weight_grad, correction.DataPtr());
      auto a = direct.To(Device()), b = correction.To(Device());
      for (int i = 0; i < rows * width; ++i) {
        ASSERT_EQ(static_cast<const float *>(a.DataPtr())[i], grad[i]);
        ASSERT_EQ(static_cast<const float *>(b.DataPtr())[i],
                  expected[i / width]);
      }
    }
  }
}

TEST_P(OrderedGradientTest, RMSNormWeightGradientMatchesSerialRoundoff) {
  const auto device = GetDevice();
  constexpr int width = 17, pitch = 2 * width + 1;
  constexpr float values[]{0x1p90f,  1.f, -0x1p90f, 0x1p-24f,
                           0x1p-50f, 0.f, 0.f,      0.f};
  for (int rows : {31, 32, 127, 128, 129, 256, 1024, 1025, 5120}) {
    const Shape shape{1, rows, width}, strides{rows * pitch, pitch, 2};
    std::vector<float> data(rows * pitch, -1.f);
    std::vector<double> serial(width);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < width; ++c) {
        const float g = c % 2 ? values[r % 8] : float((r + c) % 7 - 3) / 8.f;
        data[r * pitch + 2 * c] = g;
        serial[c] += g;
      }
    }
    Tensor x({rows * pitch}, DataType::kFLOAT32, device);
    Tensor dy(data.data(), {rows * pitch}, DataType::kFLOAT32, device);
    Tensor means({rows}, DataType::kFLOAT32, device);
    Tensor dw({width}, DataType::kFLOAT32, device);
    x.Fill(1.f);
    means.Fill(1.f);
    const void *unused = nullptr;
    void *no_grad = nullptr;
    Dispatcher::Instance().Call<void>(
        {device.type(), "RMSNormViewSplitBackward"}, device, shape.data(),
        strides.data(), strides.data(), int64_t{1},
        static_cast<const void *>(x.DataPtr()), unused,
        static_cast<const void *>(means.DataPtr()),
        static_cast<const void *>(dy.DataPtr()), no_grad, dw.DataPtr(),
        no_grad);
    auto host = dw.To(Device());
    for (int c = 0; c < width; ++c)
      EXPECT_EQ(static_cast<const float *>(host.DataPtr())[c],
                static_cast<float>(serial[c]));
  }
}

TEST_P(OrderedGradientTest, TokenCollisionsAndMissingRows) {
  auto device = GetDevice();
  for (int n : {0, 17, 6001}) {
    constexpr int width = 9, vocab = 17;
    std::vector<int64_t> ids(n);
    std::vector<float> dy(n * width), expected(vocab * width, 0.f);
    for (int i = 0; i < n; ++i) {
      ids[i] = (i * 7) % 13 - 1;
      if (i % 31 == 0) {
        ids[i] = vocab;
      }
      for (int j = 0; j < width; ++j) {
        auto g = static_cast<float>((i * 17 + j * 3) % 89 - 44) * .037f;
        dy[i * width + j] = g;
        if (ids[i] >= 0 && ids[i] < vocab) {
          expected[ids[i] * width + j] += g;
        }
      }
    }
    auto gi =
        std::make_shared<Tensor>(Shape{n, width}, DataType::kFLOAT32, device);
    auto ii = std::make_shared<Tensor>(Shape{n}, DataType::kINT64, device);
    if (n) {
      Tensor host(Shape{n}, DataType::kINT64);
      std::memcpy(host.DataPtr(), ids.data(), n * sizeof(int64_t));
      ii = std::make_shared<Tensor>(host.To(device));
      gi = std::make_shared<Tensor>(dy.data(), Shape{n, width},
                                    DataType::kFLOAT32, device);
    }
    for (int rep = 0; rep < 2; ++rep) {
      auto out = Dispatcher::Instance().Call<Ptr>(
          {device.type(), "EmbeddingBackward"}, ii, Shape{vocab, width}, gi);
      auto cpu = out->To(Device());
      ASSERT_EQ(std::memcmp(cpu.DataPtr(), expected.data(),
                            expected.size() * sizeof(float)),
                0);
    }
  }
}
TEST_P(OrderedGradientTest, BiasGradientIgnoresLeadingOnesAndOperandOrder) {
  const auto device = GetDevice();
  const auto dtype = DataType::kFLOAT32;
  float raw[]{0x1p100f, 1.f, -0x1p100f, -0x1p25f, -1.f, 0x1p25f};
  auto dy = std::make_shared<Tensor>(raw, Shape{2, 1, 3}, dtype, device)
                ->Transpose(0, 2);
  ASSERT_FALSE(dy->IsContiguous());
  for (const Shape &s : {Shape{2}, Shape{1, 2}, Shape{1, 1, 2}}) {
    for (bool reverse : {false, true}) {
      auto x =
          std::make_shared<Tensor>(dy->Dims(), dtype, device)->RequiresGrad();
      auto bias = std::make_shared<Tensor>(s, dtype, device)->RequiresGrad();
      x->Fill(0.f);
      bias->Fill(0.f);
      auto y = reverse ? bias->Add(x) : x->Add(bias);
      y->Backward(dy);
      ASSERT_NE(bias->grad(), nullptr);
      EXPECT_EQ(bias->grad()->Dims(), s);
      test::ExpectTensorFloatEqual(bias->grad(), {1.f, -1.f});
      test::ExpectTensorFloatEqual(
          x->grad(), {raw[0], raw[3], raw[1], raw[4], raw[2], raw[5]});
    }
  }
}

TEST_P(OrderedGradientTest, BroadcastGradientMatchesSerialSum) {
  auto device = GetDevice();
  Shape shape{5, 11, 7};
  std::vector<float> dy(5 * 11 * 7);
  for (int i = 0; i < dy.size(); ++i) {
    dy[i] = ((i * 13) % 53 - 26) * .019f;
  }
  auto g =
      std::make_shared<Tensor>(dy.data(), shape, DataType::kFLOAT32, device);
  for (Shape b : {Shape{}, Shape{7}, Shape{1, 11, 7}, Shape{1, 1, 1}}) {
    int k = 1;
    for (auto n : b) {
      k *= n;
    }
    std::vector<float> ref(k, 0.f);
    for (int i = 0; i < dy.size(); ++i) {
      ref[i % k] += dy[i];
    }
    auto [left, right] = Dispatcher::Instance().Call<std::pair<Ptr, Ptr>>(
        {device.type(), "AddBackward"}, g, shape, b);
    auto a = left->To(Device()), c = right->To(Device());
    ASSERT_EQ(std::memcmp(a.DataPtr(), dy.data(), dy.size() * sizeof(float)),
              0);
    ASSERT_EQ(std::memcmp(c.DataPtr(), ref.data(), ref.size() * sizeof(float)),
              0);
  }
}
// The specialized bias gradient may change accumulation order. Check exact
// representable sums, including cancellation and transient FP32 overflow.
TEST_P(OrderedGradientTest, DenseBiasPreservesSmallResiduals) {
  const auto device = GetDevice();
  constexpr int width = 259;
  constexpr float large = std::numeric_limits<float>::max();
  for (int rows : {5, 16, 17, 32, 256, 257, 513, 4097}) {
    Shape shape{1, rows, width}, bias{width};
    std::vector<float> dy(rows * width), expected(width);
    for (int col = 0; col < width; ++col) {
      const float scale = (col % 13 - 6) * .25f;
      if (col % 4 == 0) {
        dy[col] = 0x1p80f;
        dy[width + col] = scale;
        dy[2 * width + col] = -0x1p80f;
        expected[col] = scale;
      } else if (col % 4 == 1) {
        dy[col] = dy[width + col] = large;
        dy[2 * width + col] = dy[3 * width + col] = -large;
        dy[4 * width + col] = scale;
        expected[col] = scale;
      } else if (col % 4 == 2) {
        dy[col] = 0x1p80f;
        dy[width + col] = scale;
        dy[2 * width + col] = -0x1p80f;
        dy[3 * width + col] = 0.125f;
        expected[col] = scale + 0.125f;
      } else {
        for (int i = 0; i < rows; ++i) dy[i * width + col] = scale;
        expected[col] = rows * scale;
      }
    }
    auto grad =
        std::make_shared<Tensor>(dy.data(), shape, DataType::kFLOAT32, device);
    for (int repeat = 0; repeat < 2; ++repeat) {
      auto [left, right] = Dispatcher::Instance().Call<std::pair<Ptr, Ptr>>(
          {device.type(), "AddBiasBackwardWide"}, grad, shape, bias);
      ASSERT_EQ(left->Dims(), shape);
      ASSERT_EQ(right->Dims(), bias);
      test::ExpectTensorFloatEqual(left, dy);
      test::ExpectTensorFloatEqual(right, expected);
    }
  }
}

TEST_P(OrderedGradientTest, BiasRecoversTermsLostInAllFloatOrders) {
  // All FP32 sweeps can agree on a nonzero result after dropping the
  // second term. The exact sum still fits in FP32.
  const auto device = GetDevice();
  constexpr int width = 17;
  for (int rows : {4, 15, 16, 17, 31, 32, 65, 255, 256, 257, 513}) {
    const Shape shape{1, rows, width}, bias{width};
    std::vector<float> dy(rows * width), expected(width);
    for (int col = 0; col < width; ++col) {
      const float large = std::ldexp(1.f, 18 + col);
      const float residual = std::ldexp(large, -25) * (col % 2 ? -1.f : 1.f);
      dy[col] = large;
      dy[width + col] = residual;
      dy[2 * width + col] = -large;
      dy[3 * width + col] = std::ldexp(large, -14);
      expected[col] = dy[3 * width + col] + residual;
    }
    auto grad =
        std::make_shared<Tensor>(dy.data(), shape, DataType::kFLOAT32, device);
    auto [left, right] = Dispatcher::Instance().Call<std::pair<Ptr, Ptr>>(
        {device.type(), "AddBiasBackwardWide"}, grad, shape, bias);
    test::ExpectTensorFloatEqual(left, dy);
    test::ExpectTensorFloatEqual(right, expected);
  }
}

TEST_P(OrderedGradientTest, BiasRoundsOnceAcrossMultipleScales) {
  const auto device = GetDevice();
  constexpr float large = 0x1p120f, middle = 0x1p60f;
  constexpr float tiny = 0x1p-149f;
  constexpr float next = 0x1.000002p0f;
  constexpr int width = 7;
  const float values[][width] = {
      {large, -large, 1.f, 1.f, 1.f, large, large},
      {middle, -middle, 0x1p-24f, 0x1p-24f, 0x1.8p-23f, tiny, middle},
      {1.f, -1.f, 0.f, tiny, -tiny, -large, -middle},
      {-large, large, 0.f, 0.f, 0.f, 0.f, -large},
      {-middle, middle, 0.f, 0.f, 0.f, 0.f, 0.f},
  };
  const float expected[width] = {1.f, -1.f, 1.f, next, next, tiny, 0.f};
  for (int rows : {5, 32, 257, 2049}) {
    const Shape shape{1, rows, width}, bias{width};
    std::vector<float> dy(rows * width);
    std::memcpy(dy.data(), values, sizeof(values));
    auto grad =
        std::make_shared<Tensor>(dy.data(), shape, DataType::kFLOAT32, device);
    auto [left, right] = Dispatcher::Instance().Call<std::pair<Ptr, Ptr>>(
        {device.type(), "AddBiasBackwardWide"}, grad, shape, bias);
    test::ExpectTensorFloatEqual(left, dy);
    auto host = right->To(Device());
    ASSERT_EQ(host.NumElements(), width);
    EXPECT_EQ(std::memcmp(host.DataPtr(), expected, sizeof(expected)), 0);
  }
}

TEST_P(OrderedGradientTest, BiasGradientPropagatesNonFiniteValues) {
  const auto device = GetDevice();
  const auto inf = std::numeric_limits<float>::infinity();
  const Shape shape{2, 4}, bias{4};
  const float data[]{inf, -inf, inf,  std::numeric_limits<float>::quiet_NaN(),
                     2.f, 3.f,  -inf, 0.f};
  auto grad = std::make_shared<Tensor>(data, shape, DataType::kFLOAT32, device);
  auto result = Dispatcher::Instance().Call<std::pair<Ptr, Ptr>>(
      {device.type(), "AddBiasBackwardWide"}, grad, shape, bias);
  auto host = result.second->To(Device());
  auto *values = static_cast<const float *>(host.DataPtr());
  EXPECT_EQ(values[0], inf);
  EXPECT_EQ(values[1], -inf);
  EXPECT_TRUE(std::isnan(values[2]));
  EXPECT_TRUE(std::isnan(values[3]));
}

TEST_P(OrderedGradientTest, MultiplyBroadcastRowsColumnsAndInteriorAxis) {
  const auto device = GetDevice();
  const Shape shape{3, 5, 257};
  const int count = 3 * 5 * 257;
  std::vector<float> x(count), dy(count);
  for (int i = 0; i < count; ++i) {
    x[i] = ((i * 7) % 29 - 14) * .125f;
    dy[i] = ((i * 17) % 43 - 21) * .0625f;
  }
  auto a =
      std::make_shared<Tensor>(x.data(), shape, DataType::kFLOAT32, device);
  auto grad =
      std::make_shared<Tensor>(dy.data(), shape, DataType::kFLOAT32, device);
  for (const Shape &rhs :
       {Shape{3, 5, 1}, Shape{257}, Shape{1, 5, 1}, Shape{}}) {
    const size_t groups = std::accumulate(rhs.begin(), rhs.end(), size_t{1},
                                          std::multiplies<size_t>());
    std::vector<float> y(groups), da(count), db(groups);
    for (size_t j = 0; j < groups; ++j) {
      y[j] = (int(j % 13) - 6) * .25f;
    }
    for (int i = 0; i < count; ++i) {
      const auto group = rhs.empty()        ? 0
                         : rhs.size() == 1  ? i % 257
                         : rhs.front() == 3 ? i / 257
                                            : i / 257 % 5;
      da[i] = dy[i] * y[group];
      db[group] += dy[i] * x[i];
    }
    auto b =
        std::make_shared<Tensor>(y.data(), rhs, DataType::kFLOAT32, device);
    for (int repeat = 0; repeat < 3; ++repeat) {
      auto [left, right] = Dispatcher::Instance().Call<std::pair<Ptr, Ptr>>(
          {device.type(), "MulBackward"}, grad, a, b);
      auto host_left = left->To(Device()), host_right = right->To(Device());
      auto lhs = static_cast<const float *>(host_left.DataPtr()),
           rhs_grad = static_cast<const float *>(host_right.DataPtr());
      for (int i = 0; i < count; ++i) {
        ASSERT_EQ(lhs[i], da[i]);
      }
      for (size_t i = 0; i < groups; ++i) {
        ASSERT_EQ(rhs_grad[i], db[i]);
      }
    }
  }
}
// Compare the stored BF16 bits against a CPU accumulation with a single final
// rounding.
Ptr BFloatInput(const Shape &dims, const std::vector<BF16> &values,
                Device device) {
  Tensor host(dims, DataType::kBFLOAT16);
  std::memcpy(host.DataPtr(), values.data(), values.size() * sizeof(BF16));
  return std::make_shared<Tensor>(host.To(device));
}

void ExpectBFloatBits(const Ptr &value, const Shape &dims,
                      const std::vector<BF16> &reference) {
  ASSERT_EQ(value->Dims(), dims);
  ASSERT_TRUE(value->Dtype() == DataType::kBFLOAT16);
  ASSERT_EQ(value->NumElements(), reference.size());
  auto host = value->To(Device());
  ASSERT_EQ(std::memcmp(host.DataPtr(), reference.data(),
                        reference.size() * sizeof(BF16)),
            0);
}

TEST_P(OrderedGradientTest, ShortBFloatGemmHandlesPartialTiles) {
  // These binary fractions have exact FP32 products and sums. Check both
  // rounded BF16 and unrounded FP32 outputs, including untouched padding.
  using kernels::GemmTranspose;
  const auto device = GetDevice();
  constexpr int m = 11, n = 13, batches = 2;
  std::mt19937 rng(14807);
  std::uniform_int_distribution<int> sample(-9, 9);
  auto values = [&](int size) {
    std::vector<BF16> data(size);
    for (auto &item : data) item = BF16(sample(rng) * 0.25f);
    return data;
  };
  for (int k : {33, 64, 65, 117, 128, 129, 233, 256}) {
    for (int flags = 0; flags < 4; ++flags) {
      SCOPED_TRACE(k);
      SCOPED_TRACE(flags);
      const bool ta = flags & 1, tb = flags & 2;
      kernels::GemmParams p;
      p.m = m;
      p.n = n;
      p.k = k;
      p.trans_a = ta ? GemmTranspose::kTranspose : GemmTranspose::kNoTranspose;
      p.trans_b = tb ? GemmTranspose::kTranspose : GemmTranspose::kNoTranspose;
      p.lda = (ta ? k : m) + 1;
      p.ldb = (tb ? n : k) + 2;
      p.ldc = m + 3;
      p.batch_count = batches;
      p.stride_a = 0;  // Reuse the left operand across batches.
      p.stride_b = p.ldb * (tb ? k : n) + 1;
      p.stride_c = p.ldc * n + 2;
      p.input_dtype = DataType::kBFLOAT16;
      p.alpha = 0.5f;
      p.beta = -0.25f;
      auto a = values(p.lda * (ta ? m : k));
      auto b = values(batches * p.stride_b);
      auto left = BFloatInput({static_cast<int64_t>(a.size())}, a, device);
      auto right = BFloatInput({static_cast<int64_t>(b.size())}, b, device);
      p.A = left->DataPtr();
      p.B = right->DataPtr();
      Shape shape{batches * p.stride_c};
      std::vector<float> expected(shape[0], -2.f);
      for (int h = 0; h < batches; ++h) {
        for (int y = 0; y < n; ++y) {
          for (int x = 0; x < m; ++x) {
            float dot = 0.f;
            for (int z = 0; z < k; ++z) {
              const int i = ta ? x * p.lda + z : z * p.lda + x;
              const int j = tb ? z * p.ldb + y : y * p.ldb + z;
              dot += static_cast<float>(a[i]) *
                     static_cast<float>(b[h * p.stride_b + j]);
            }
            expected[h * p.stride_c + y * p.ldc + x] = p.alpha * dot + 0.5f;
          }
        }
      }
      for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        p.output_dtype = dtype;
        auto out = std::make_shared<Tensor>(shape, dtype, device);
        out->Fill(-2.f);
        p.C = out->DataPtr();
        Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device, p);
        if (dtype == DataType::kFLOAT32) {
          test::ExpectTensorNear(out, expected, 0.f);
        } else {
          std::vector<BF16> rounded;
          rounded.reserve(expected.size());
          for (float f : expected) rounded.emplace_back(f);
          ExpectBFloatBits(out, shape, rounded);
        }
      }
    }
  }
}

TEST_P(OrderedGradientTest, BFloatInteriorBroadcastAndGridStride) {
  const auto device = GetDevice();
  std::mt19937 rng(7543);
  std::uniform_int_distribution<int> sample(-127, 127);
  for (const Shape &dims : {Shape{17, 513, 9}, Shape{257, 3, 257}}) {
    const auto rows = dims[1], width = dims[2];
    const Shape rhs{dims[0], 1, width};
    const size_t groups = dims[0] * width;
    const size_t n = groups * rows;
    std::vector<BF16> x(n), dy(n), b(groups);
    for (size_t i = 0; i < n; ++i) {
      x[i] = BF16(sample(rng) / 128.f);
      dy[i] = BF16(sample(rng) / 128.f);
    }
    // Exact reciprocals isolate the reduction from division approximation.
    for (size_t i = 0; i < groups; ++i) {
      b[i] = BF16(i % 2 ? -2.f : 0.5f);
    }
    auto a = BFloatInput(dims, x, device), grad = BFloatInput(dims, dy, device);
    auto y = BFloatInput(rhs, b, device);
    for (const std::string op :
         {"AddBackward", "SubBackward", "MulBackward", "DivBackward"}) {
      SCOPED_TRACE(op);
      std::vector<BF16> da(n), db(groups);
      std::vector<float> sums(groups, 0.f);
      for (size_t i = 0; i < n; ++i) {
        const size_t k = i / (rows * width) * width + i % width;
        const float u = static_cast<float>(x[i]), v = static_cast<float>(b[k]);
        const float g = static_cast<float>(dy[i]);
        const float dl = op == "MulBackward"   ? v
                         : op == "DivBackward" ? 1.f / v
                                               : 1.f;
        const float dr = op == "MulBackward"   ? u
                         : op == "DivBackward" ? -u / (v * v)
                         : op == "SubBackward" ? -1.f
                                               : 1.f;
        da[i] = BF16(g * dl);
        sums[k] += static_cast<float>(BF16(g * dr));
      }
      for (size_t i = 0; i < groups; ++i) {
        db[i] = BF16(sums[i]);
      }
      for (int rep = 0; rep < 3; ++rep) {
        auto result = op == "AddBackward" || op == "SubBackward"
                          ? Dispatcher::Instance().Call<std::pair<Ptr, Ptr>>(
                                {device.type(), op}, grad, dims, rhs)
                          : Dispatcher::Instance().Call<std::pair<Ptr, Ptr>>(
                                {device.type(), op}, grad, a, y);
        ExpectBFloatBits(result.first, dims, da);
        ExpectBFloatBits(result.second, rhs, db);
      }
    }
  }
}

TEST_P(OrderedGradientTest, BFloatRepeatedTokenGradient) {
  const auto device = GetDevice();
  constexpr int n = 4099, width = 37, vocab = 23;
  Tensor ids({n}, DataType::kINT64);
  auto *index = static_cast<int64_t *>(ids.DataPtr());
  std::mt19937 rng(2421);
  std::uniform_int_distribution<int> value(-127, 127), token(-1, vocab - 3);
  std::vector<BF16> dy(n * width), reference(vocab * width);
  std::vector<float> sum(vocab * width, 0.f);
  for (int i = 0; i < n; ++i) {
    index[i] = i % 71 == 0 ? vocab : token(rng);
    for (int j = 0; j < width; ++j) {
      dy[i * width + j] = BF16(value(rng) / 128.f);
      if (index[i] >= 0 && index[i] < vocab) {
        sum[index[i] * width + j] += static_cast<float>(dy[i * width + j]);
      }
    }
  }
  for (size_t i = 0; i < sum.size(); ++i) {
    reference[i] = BF16(sum[i]);
  }
  auto input = std::make_shared<Tensor>(ids.To(device));
  auto grad = BFloatInput({n, width}, dy, device);
  const Shape shape{vocab, width};
  for (int rep = 0; rep < 3; ++rep) {
    auto result = Dispatcher::Instance().Call<Ptr>(
        {device.type(), "EmbeddingBackward"}, input, shape, grad);
    ExpectBFloatBits(result, shape, reference);
  }
}

INFINI_TRAIN_REGISTER_TEST(OrderedGradientTest);
}  // namespace
}  // namespace infini_train
