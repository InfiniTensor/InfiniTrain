#include <stddef.h>
#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/common/hook.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/vision.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/global_module_hook_registry.h"

#include "tests/common/test_utils.h"

namespace infini_train::nn {
namespace {
using T = std::shared_ptr<Tensor>;
T Values(std::vector<int64_t> shape, std::vector<float> data) {
  return std::make_shared<Tensor>(data.data(), shape, DataType::kFLOAT32);
}
// Explicitly expose packed element order for low-level kernel references.
// Normal To(CPU) and CopyFrom consumers see logical NCHW order.
T PhysicalFloat(const T &v) {
  auto raw = std::make_shared<Tensor>(
      *v, 0, std::vector<int64_t>{static_cast<int64_t>(v->NumElements())});
  return std::make_shared<Tensor>(raw->To(DataType::kFLOAT32));
}
class VisionFusionTest : public test::InfiniTrainTest {};

TEST_P(VisionFusionTest, GlobalAverageBroadcastsEachChannelGradient) {
  auto device = GetDevice();
  if (!Dispatcher::Instance().HasKernel({device.type(), "GlobalAvgForward"}))
    GTEST_SKIP() << "requires a vision backend";
  constexpr int batch = 2, channels = 11;
  for (int side : {1, 2, 3, 4, 8}) {
    const int area = side * side;
    const std::vector<int64_t> dims{batch, channels, side, side};
    for (auto dtype :
         {DataType::kFLOAT32, DataType::kFLOAT16, DataType::kBFLOAT16}) {
      const bool nhwc = dtype != DataType::kFLOAT32;
      if (nhwc && !device.IsCUDA()) continue;
      SCOPED_TRACE(::testing::Message()
                   << "side " << side << " dtype " << static_cast<int>(dtype));
      std::vector<float> x_data(batch * channels * area);
      std::vector<float> means(batch * channels), grad(batch * channels);
      for (int i = 0; i < batch * channels; ++i) {
        means[i] = (i - channels) * .25f;
        grad[i] = area * means[i];
        for (int p = 0; p < area; ++p) {
          int index = nhwc ? (i / channels * area + p) * channels + i % channels
                           : i * area + p;
          x_data[index] = means[i];
        }
      }
      auto cast = [&](const T &input) {
        auto t = std::make_shared<Tensor>(input->To(device));
        return std::make_shared<Tensor>(t->To(dtype));
      };
      auto x = cast(Values(dims, x_data));
      x->set_nhwc(nhwc);
      x->set_requires_grad(true);
      auto pool = std::make_shared<AdaptiveAvgPool2d>();
      auto y = (*pool)({x}).at(0);
      test::ExpectTensorFloatEqual(
          std::make_shared<Tensor>(y->To(DataType::kFLOAT32)), means);
      auto dy = Values({batch, channels, 1, 1}, grad);
      y->Backward(cast(dy));
      ASSERT_NE(x->grad(), nullptr);
      ASSERT_EQ(x->grad()->Dims(), dims);
      EXPECT_EQ(x->grad()->is_nhwc(), nhwc);
      test::ExpectTensorFloatEqual(PhysicalFloat(x->grad()), x_data);
    }
  }
}

TEST_P(VisionFusionTest, Relu6UsesRoundedActivationForBackward) {
  auto device = GetDevice();
  if (!Dispatcher::Instance().HasKernel({device.type(), "FusedBnReluForward"}))
    GTEST_SKIP() << "requires a vision backend";
  auto values =
      Values({2, 8, 1, 1}, {-1, 0, 1, 6, 7, 3, .5f, 8, 6, 1, 2, 3, 4, 5, 6, 7});
  auto input = std::make_shared<Tensor>(values->To(device));
  for (auto dtype :
       {DataType::kFLOAT32, DataType::kFLOAT16, DataType::kBFLOAT16}) {
    bool low = dtype != DataType::kFLOAT32;
    if (low && !device.IsCUDA()) continue;
    for (float bias : {0.f, -1.e-4f}) {
      auto bn = std::make_shared<BatchNorm2d>(8, 1.);
      bn->Eval();
      bn->RunningVar()->Fill(0.f);
      bn->parameter("bias")->Fill(bias);
      bn->To(device);
      auto x = std::make_shared<Tensor>(input->To(dtype));
      x->set_nhwc(low);
      x->set_requires_grad(true);
      auto y = FusedBatchNorm2dReLU(x, bn, true);
      auto grad = std::make_shared<Tensor>(x->Dims(), dtype, device);
      grad->Fill(1.f);
      grad->set_nhwc(low);
      y->Backward(grad);
      ASSERT_NE(x->grad(), nullptr);
      // 6 - 1e-4 rounds to the cap in both 16-bit formats.
      float active = (!low && bias < 0) ? 1.f : 0.f;
      auto dx = std::make_shared<Tensor>(x->grad()->To(DataType::kFLOAT32));
      test::ExpectTensorFloatEqual(
          dx, {0, 0, 1, active, 0, 1, 1, 0, active, 1, 1, 1, 1, 1, active, 0});
    }
  }
}
// Integer impulses keep the reference exactly representable in both AMP
// formats. Use an asymmetric tap and a channel permutation to expose layout
// mixups and a missing filter rotation in the input gradient.
void CheckVisionConv(Device device, DataType dtype, bool depthwise, int h,
                     int w, int stride, int c, int n = 64, int outputs = 0,
                     bool need_dx = true, bool need_dw = true,
                     float dx_atol = 0.f) {
  const int co = outputs ? outputs : c;
  auto nhwc = [&](int channels) {
    return dtype != DataType::kFLOAT32 && channels != 3;
  };
  bool low = dtype != DataType::kFLOAT32;
  SCOPED_TRACE(::testing::Message()
               << "shape=" << n << "x" << c << "x" << h << "x" << w
               << " stride=" << stride << " co=" << co << " dx=" << need_dx
               << " dw=" << need_dw);
  const int oh = (h + stride - 1) / stride, ow = (w + stride - 1) / stride;
  const int inputs = depthwise ? 1 : c;
  auto index = [&](int image, int ch, int p, int area, int channels) {
    return nhwc(channels) ? (image * area + p) * channels + ch
                          : (image * channels + ch) * area + p;
  };
  std::vector<float> x(n * c * h * w), dy(n * co * oh * ow),
      weight(co * inputs * 9);
  for (int i = 0; i < n; ++i) {
    for (int p = 0; p < h * w; ++p)
      x[index(i, (i + p) % c, p, h * w, c)] = (i % 2) ? -1.f : 1.f;
    for (int p = 0; p < oh * ow; ++p)
      dy[index(i, (3 * i + p) % co, p, oh * ow, co)] = (p % 3) ? 1.f : -1.f;
  }
  for (int o = 0; o < co; ++o)
    weight[(o * inputs + (5 * o + 1) % inputs) * 9 + o % 9] =
        o % 2 ? -1.f : 1.f;

  std::vector<float> y(dy.size()), dx(x.size()), dw(weight.size());
  for (int image = 0; image < n; ++image)
    for (int o = 0; o < co; ++o)
      for (int p = 0; p < oh * ow; ++p) {
        int out = index(image, o, p, oh * ow, co);
        for (int k = 0; k < 9; ++k) {
          int row = (p / ow) * stride + k / 3 - 1,
              col = (p % ow) * stride + k % 3 - 1;
          if (row < 0 || row >= h || col < 0 || col >= w) continue;
          // Only one input channel per filter has a nonzero coefficient.
          const int pos = row * w + col;
          const int source = (5 * o + 1) % inputs;
          int in = index(image, depthwise ? o : source, pos, h * w, c);
          int filter = (o * inputs + source) * 9 + k;
          y[out] += weight[filter] * x[in];
          dx[in] += dy[out] * weight[filter];
          // dW includes coefficients whose initial value is zero. At
          // each spatial site exactly one input channel contributes.
          if (dy[out] != 0.f) {
            int active = depthwise ? 0 : (image + pos) % c;
            int pixel = index(image, depthwise ? o : active, pos, h * w, c);
            dw[(o * inputs + active) * 9 + k] += dy[out] * x[pixel];
          }
        }
      }
  auto tensor = [&](int channels, int height, int width,
                    const std::vector<float> &data) {
    auto value = std::make_shared<Tensor>(
        Values({n, channels, height, width}, data)->To(device));
    if (low) value = std::make_shared<Tensor>(value->To(dtype));
    value->set_nhwc(nhwc(channels));
    return value;
  };
  auto op =
      std::make_shared<Conv2d>(c, co, 3, stride, 1, depthwise ? c : 1, false);
  op->parameter("weight")->CopyFrom(Values({co, inputs, 3, 3}, weight));
  op->To(device);
  if (!need_dw) op->parameter("weight")->set_requires_grad(false);
  auto input = tensor(c, h, w, x);
  if (need_dx) input->RequiresGrad();
  T output;
  if (low) {
    AutocastGuard guard(device.type(), dtype);
    // Mix regular casts and packed filters. The reference below also
    // checks that backward sees the original layout of each master weight.
    std::vector<T> filters;
    if (!depthwise && h == 32) {
      for (int i = 0; i < 7; ++i) {
        auto extra = std::make_shared<Tensor>(
            std::vector<int64_t>{32, i % 2 == 0 ? 32 : 1, 3, 3},
            DataType::kFLOAT32, device);
        extra->Fill(float(i));
        filters.push_back(extra);
      }
      filters.push_back(op->parameter("weight"));
    }
    ConvWeightCastGuard casts(filters);
    output = op->Forward({input})[0];
  } else {
    output = op->Forward({input})[0];
  }
  ASSERT_EQ(output->Dtype(), dtype);
  EXPECT_EQ(output->is_nhwc(), nhwc(co));
  output->Backward(tensor(co, oh, ow, dy));
  test::ExpectTensorFloatEqual(PhysicalFloat(output), y);
  if (need_dx) {
    ASSERT_NE(input->grad(), nullptr);
    auto grad = PhysicalFloat(input->grad());
    if (dx_atol > 0.f)
      test::ExpectTensorNear(grad, dx, dx_atol);
    else
      test::ExpectTensorFloatEqual(grad, dx);
  } else {
    EXPECT_EQ(input->grad(), nullptr);
  }
  // F(4,3) filter gradients have non-binary transform coefficients
  // even for these integer inputs.
  SCOPED_TRACE(static_cast<int>(dtype));
  if (need_dw) {
    ASSERT_NE(op->parameter("weight")->grad(), nullptr);
    test::ExpectTensorNear(op->parameter("weight")->grad(), dw,
                           low || depthwise ? 0.f : 1.e-5f);
  } else {
    EXPECT_EQ(op->parameter("weight")->grad(), nullptr);
  }
  test::ExpectTensorFloatEqual(op->parameter("weight"), weight);
}

TEST_P(VisionFusionTest, ConvolutionAndGradientLayouts) {
  auto device = GetDevice();
  if (!Dispatcher::Instance().HasKernel({device.type(), "Conv2dForward"}))
    GTEST_SKIP() << "requires a vision backend";
  auto check = [&](DataType dtype) {
    // Odd spatial extents use the general depthwise paths. Even extents
    // exercise both joint gradient kernels, including a partial channel tile.
    CheckVisionConv(device, dtype, true, 7, 9, 2, 8, 3);
    CheckVisionConv(device, dtype, true, 8, 12, 1, 48, 3);
    CheckVisionConv(device, dtype, true, 8, 12, 2, 48, 3);
    CheckVisionConv(device, dtype, false, 4, 4, 1, 64);
    if (device.IsCUDA()) {
      // The final CIFAR batch has 80 samples. Exercise the tile tail
      // and the full-resolution 64-channel convolution in each format.
      if (dtype != DataType::kFLOAT32) {
        // Reuse transformed inputs in dW, including a frozen input with no dX.
        CheckVisionConv(device, dtype, false, 16, 16, 1, 128, 80);
        CheckVisionConv(device, dtype, false, 16, 16, 1, 128, 64, 128, false);
      } else {
        // Either operand can be frozen. Leave eight images in the last
        // block and exercise the batched product for a partial channel tile.
        CheckVisionConv(device, dtype, false, 32, 32, 1, 64, 40, 64, false);
        CheckVisionConv(device, dtype, false, 32, 32, 1, 64, 40, 64, true,
                        false);
        CheckVisionConv(device, dtype, false, 32, 32, 1, 32, 40);
        CheckVisionConv(device, dtype, false, 32, 32, 1, 96, 40);
        CheckVisionConv(device, dtype, false, 16, 16, 1, 128, 80);
        CheckVisionConv(device, dtype, false, 4, 4, 1, 512, 40);
        // A full spatial plane per thread, including blocks that share
        // several images and a channel count divisible by four only.
        // This irregular dX uses cuDNN, which can select a transform
        // with non-binary coefficients. The forward result stays exact.
        CheckVisionConv(device, dtype, false, 4, 4, 1, 68, 128, 128, true, true,
                        1.e-5f);
        CheckVisionConv(device, dtype, false, 4, 4, 1, 512, 256);
        CheckVisionConv(device, dtype, false, 8, 8, 1, 256, 256);
      }
      CheckVisionConv(device, dtype, false, 8, 8, 1, 256, 80);
      CheckVisionConv(device, dtype, false, 32, 32, 1, 64);
      CheckVisionConv(device, dtype, false, 4, 4, 1, 512, 128);
      // RGB starts in NCHW. The optimizer needs the stem gradient even
      // though the original image does not require a gradient.
      for (int channels : {32, 64})
        CheckVisionConv(device, dtype, false, 32, 32, 1, 3, 16, channels,
                        false);
    } else {
      // Square depthwise kernels gather dX from a padded gradient, with
      // zero insertion on the stride-two path.
      for (int side : {4, 8, 16, 32, 64}) {
        CheckVisionConv(device, dtype, true, side, side, 1, 8, 3);
        if (side > 4) CheckVisionConv(device, dtype, true, side, side, 2, 8, 3);
      }
      // The residual stages and their stride-two transitions exercise
      // all seven 3x3 shapes with 16-channel vector accumulators.
      for (int side : {4, 8}) {
        CheckVisionConv(device, dtype, false, side, side, 1, 2048 / side, 8);
      }
      for (int side : {8, 16, 32}) {
        CheckVisionConv(device, dtype, false, side, side, 2, 2048 / side, 8,
                        4096 / side);
      }
      // Leave a single sample in the final packed matrix product.
      CheckVisionConv(device, dtype, false, 4, 4, 1, 128, 9);
      CheckVisionConv(device, dtype, false, 8, 8, 1, 128, 3);
      // Four F(2,3) tiles across a row. Odd channel counts also
      // exercise unaligned starts in the filter matrices.
      CheckVisionConv(device, dtype, false, 8, 8, 1, 67, 9);
      // Four and eight F(4,3) tiles per row. Both calls leave a single
      // image in the last activation block on the oneMKL path.
      CheckVisionConv(device, dtype, false, 16, 16, 1, 128, 17);
      CheckVisionConv(device, dtype, false, 32, 32, 1, 64, 9);
    }
  };
  check(DataType::kFLOAT32);
  if (device.IsCUDA() &&
      Dispatcher::Instance().HasKernel({device.type(), "CastConvFilterNhwc"})) {
    check(DataType::kBFLOAT16);
    check(DataType::kFLOAT16);
  }
}

// A single active channel in x and dY at each site gives an exact reference
// for both matrix products and for dW, including transposed projections.
void CheckPointwise(Device device, DataType dtype, int ci, int co,
                    int cuda_batch = 16) {
  SCOPED_TRACE(::testing::Message()
               << ci << " -> " << co << ", dtype " << static_cast<int>(dtype));
  const bool low = dtype != DataType::kFLOAT32;
  const int n = device.IsCUDA() ? cuda_batch : 2;
  const int side = device.IsCUDA() ? 32 : 8;
  const int area = side * side;
  auto index = [&](int pixel, int channel, int channels) {
    return low ? pixel * channels + channel
               : (pixel / area * channels + channel) * area + pixel % area;
  };
  std::vector<float> x(n * area * ci), dy(n * area * co), weight(co * ci);
  std::vector<float> y(dy.size()), dx(x.size()), dw(weight.size());
  for (int o = 0; o < co; ++o)
    for (int i = 0; i < ci; ++i)
      weight[o * ci + i] = (o * 7 + i * 3 + o * i) % 9 - 4;
  for (int p = 0; p < n * area; ++p) {
    const int in = (p * 17 + p / 3) % ci, out = (p * 7 + p / ci) % co;
    const float value = p % 5 ? 1.f : -2.f, grad = p % 7 ? -1.f : 2.f;
    x[index(p, in, ci)] = value;
    dy[index(p, out, co)] = grad;
    for (int o = 0; o < co; ++o)
      y[index(p, o, co)] = value * weight[o * ci + in];
    for (int i = 0; i < ci; ++i)
      dx[index(p, i, ci)] = grad * weight[out * ci + i];
    dw[out * ci + in] += grad * value;
  }
  auto tensor = [&](int channels, const std::vector<float> &data) {
    auto value = std::make_shared<Tensor>(
        Values({n, channels, side, side}, data)->To(device));
    if (low) value = std::make_shared<Tensor>(value->To(dtype));
    value->set_nhwc(low);
    return value;
  };
  auto op = std::make_shared<Conv2d>(ci, co, 1, 1, 0, 1, false);
  op->parameter("weight")->CopyFrom(Values({co, ci, 1, 1}, weight));
  op->To(device);
  auto input = tensor(ci, x)->RequiresGrad();
  T output;
  if (low) {
    AutocastGuard guard(device.type(), dtype);
    output = op->Forward({input})[0];
  } else {
    output = op->Forward({input})[0];
  }
  ASSERT_EQ(output->Dtype(), dtype);
  EXPECT_EQ(output->is_nhwc(), low);
  output->Backward(tensor(co, dy));
  ASSERT_NE(input->grad(), nullptr);
  ASSERT_NE(op->parameter("weight")->grad(), nullptr);
  test::ExpectTensorFloatEqual(PhysicalFloat(output), y);
  test::ExpectTensorFloatEqual(PhysicalFloat(input->grad()), dx);
  test::ExpectTensorFloatEqual(op->parameter("weight")->grad(), dw);
  test::ExpectTensorFloatEqual(op->parameter("weight"), weight);
}

TEST_P(VisionFusionTest, PointwiseExpansionAndProjection) {
  auto device = GetDevice();
  if (!Dispatcher::Instance().HasKernel({device.type(), "Conv2dForward"}))
    GTEST_SKIP() << "requires a vision backend";
  auto check = [&](DataType dtype) {
    for (int k : {16, 24}) {
      CheckPointwise(device, dtype, k, k * 6);
      CheckPointwise(device, dtype, k * 6, k);
    }
    if (dtype == DataType::kFLOAT32) return;
    // Narrow and tiled MMA in each orientation. The last three cases
    // cover both reduction grids and unequal split lengths for dW.
    CheckPointwise(device, dtype, 32, 144, 2);
    CheckPointwise(device, dtype, 144, 32, 2);
    CheckPointwise(device, dtype, 32, 192, 2);
    CheckPointwise(device, dtype, 64, 384, 2);
    CheckPointwise(device, dtype, 192, 32, 8);
    CheckPointwise(device, dtype, 384, 64, 8);
    CheckPointwise(device, dtype, 384, 96, 8);
  };
  check(DataType::kFLOAT32);
  if (device.IsCUDA() &&
      Dispatcher::Instance().HasKernel({device.type(), "CastConvFilterNhwc"})) {
    check(DataType::kBFLOAT16);
    check(DataType::kFLOAT16);
  }
}

TEST_P(VisionFusionTest, BatchedCastsReadCurrentWeights) {
  auto device = GetDevice();
  if (!Dispatcher::Instance().HasKernel({device.type(), "CastConvWeights"}))
    GTEST_SKIP() << "requires CUDA batched casts";
  auto conv = std::make_shared<Conv2d>(8, 8, 1, 1, 0, 1, false);
  conv->To(device);
  auto weight = conv->parameter("weight");
  std::vector<T> filters;
  // Exercise a second descriptor batch and a filter with a scalar tail.
  filters.push_back(std::make_shared<Tensor>(std::vector<int64_t>{1, 3, 1, 1},
                                             DataType::kFLOAT32, device));
  for (int i = 0; i < 129; ++i) {
    auto w =
        std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32, device);
    w->Fill(float(i));
    filters.push_back(w);
  }
  filters.push_back(weight);
  for (auto dtype : {DataType::kFLOAT16, DataType::kBFLOAT16}) {
    AutocastGuard amp(device.type(), dtype);
    auto x = std::make_shared<Tensor>(std::vector<int64_t>{16, 8, 2, 2}, dtype,
                                      device);
    x->Fill(1.f);
    x->set_nhwc(true);
    for (float value : {1.f, -2.f}) {
      weight->Fill(value);
      ConvWeightCastGuard guard(filters);
      {
        ConvWeightCastGuard nested({});
        EXPECT_EQ(conv->Forward({x})[0]->Dtype(), dtype);
      }
      auto y = conv->Forward({x})[0];
      EXPECT_EQ(y->Dtype(), dtype);
      test::ExpectTensorFloatEqual(
          std::make_shared<Tensor>(y->To(DataType::kFLOAT32)),
          std::vector<float>(y->NumElements(), value * 8.f));
    }
    EXPECT_EQ(weight->Dtype(), DataType::kFLOAT32);
  }
}

TEST_P(VisionFusionTest, ResidualNormalizationMatchesSeparateBranches) {
  const auto device = GetDevice();
  // CUDA without cuDNN registers Add+ReLU but has no BatchNorm backend.
  const auto &dispatcher = Dispatcher::Instance();
  if (!dispatcher.HasKernel({device.type(), "BatchNorm2dForward"}) ||
      !dispatcher.HasKernel({device.type(), "FusedAddReluForward"}))
    GTEST_SKIP() << "requires BatchNorm and Add+ReLU";
  for (auto dtype :
       {DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kFLOAT16}) {
    bool low = dtype != DataType::kFLOAT32;
    if (low && (!device.IsCUDA() || !Dispatcher::Instance().HasKernel(
                                        {device.type(), "FusedBnAddForward"})))
      continue;
    // Fall back for odd sizes, then exercise both channel reductions.
    for (bool relu : {false, true})
      for (int side : {3, 8, 16}) {
        const int n = side == 3 ? 3 : 128;
        const int channels = side == 3 && !low ? 3 : 8;
        SCOPED_TRACE(static_cast<int>(dtype));
        SCOPED_TRACE(side);
        auto input = [&](int stride) {
          std::vector<float> v(n * channels * side * side);
          for (size_t i = 0; i < v.size(); ++i)
            v[i] = float(int(i * stride % 127) - 63) / 32.f;
          auto src = std::make_shared<Tensor>(
              Values({n, channels, side, side}, v)->To(device));
          auto result = std::make_shared<Tensor>(src->To(dtype));
          result->set_nhwc(low);
          return result;
        };
        auto run = [&](bool fused) {
          auto x = input(7), skip = input(53);
          x->set_requires_grad(true);
          skip->set_requires_grad(true);
          auto bn = std::make_shared<BatchNorm2d>(channels);
          bn->parameter("weight")->Fill(.875f);
          bn->parameter("bias")->Fill(-.25f);
          bn->To(device);
          T y;
          if (fused)
            y = FusedBatchNorm2dAdd(x, bn, skip, relu);
          else {
            auto z = (*bn)({x})[0];
            y = relu ? FusedAddReLU(z, skip) : z->Add(skip);
          }
          y->Backward(input(17));
          EXPECT_EQ(y->is_nhwc(), low);
          auto count = bn->NumBatchesTracked()->To(Device());
          EXPECT_EQ(*static_cast<const int64_t *>(count.DataPtr()), 1);
          return std::vector<T>{y,
                                x->grad(),
                                skip->grad(),
                                bn->parameter("weight")->grad(),
                                bn->parameter("bias")->grad(),
                                bn->RunningMean(),
                                bn->RunningVar()};
        };
        auto reference = run(false), actual = run(true);
        for (size_t i = 0; i < reference.size(); ++i) {
          SCOPED_TRACE(i);
          ASSERT_NE(reference[i], nullptr);
          ASSERT_NE(actual[i], nullptr);
          ASSERT_EQ(actual[i]->Dtype(), reference[i]->Dtype());
          ASSERT_EQ(actual[i]->Dims(), reference[i]->Dims());
          auto a =
              std::make_shared<Tensor>(reference[i]->To(DataType::kFLOAT32))
                  ->To(Device());
          auto b = std::make_shared<Tensor>(actual[i]->To(DataType::kFLOAT32))
                       ->To(Device());
          auto *lhs = static_cast<const float *>(a.DataPtr());
          auto *rhs = static_cast<const float *>(b.DataPtr());
          for (size_t j = 0; j < a.NumElements(); ++j) {
            ASSERT_FLOAT_EQ(lhs[j], rhs[j]) << "flat index " << j;
          }
        }
      }
  }
}

// Compare two independent leaves with a shared activation, including a
// third incoming edge and an observer of the unfused convolution gradient.
TEST_P(VisionFusionTest, ResidualGradientAccumulatesOnce) {
  auto device = GetDevice();
  if (!Dispatcher::Instance().HasKernel({device.type(), "Conv2dBackwardAdd"}))
    GTEST_SKIP() << "requires a convolution gradient accumulation backend";
  constexpr int n = 32, channels = 64, side = 32;
  auto tensor = [&](int size, int seed, bool positive) {
    std::vector<float> v(n * channels * size * size);
    for (size_t i = 0; i < v.size(); ++i)
      v[i] = float(int(i * seed % 127) + (positive ? 1 : -63)) / 64.f;
    return std::make_shared<Tensor>(
        Values({n, channels, size, size}, v)->To(device));
  };
  enum class Branch { kSpatial, kProjection, kPointwise };
  for (Branch kind :
       {Branch::kSpatial, Branch::kProjection, Branch::kPointwise}) {
    const bool project = kind == Branch::kProjection;
    const bool spatial = kind == Branch::kSpatial;
    SCOPED_TRACE(static_cast<int>(kind));
    auto run = [&](bool split, bool hook) {
      auto relu = std::make_shared<ReLU>();
      auto pool = std::make_shared<MaxPool2d>(2, 2);
      auto conv =
          std::make_shared<Conv2d>(channels, channels, spatial ? 3 : 1,
                                   project ? 2 : 1, spatial ? 1 : 0, 1, false);
      auto bn = std::make_shared<BatchNorm2d>(channels);
      conv->parameter("weight")->Fill(.015625f);
      bn->parameter("weight")->Fill(.875f);
      bn->parameter("bias")->Fill(-.25f);
      conv->To(device);
      bn->To(device);
      auto x = tensor(side, 7, true);
      x->set_requires_grad(true);
      auto h = (*relu)({x})[0];
      T other = split ? tensor(side, 7, true) : h;
      if (split) other->set_requires_grad(true);
      auto branch = (*conv)({h})[0];
      T observed;
      std::shared_ptr<HookHandle> handle;
      if (hook) {
        handle = branch->grad_fn()->RegisterBackwardPostHook(
            [&](autograd::Function *, const std::vector<T> &inputs,
                const std::vector<T> &) {
              observed = std::make_shared<Tensor>(inputs[0]->To(Device()));
            });
      }
      auto residual = project ? (*pool)({other})[0] : other;
      auto y =
          FusedBatchNorm2dAdd(branch, bn, residual, kind != Branch::kPointwise);
      if (spatial && !split) y = y->Add(h);
      auto grad = tensor(project ? side / 2 : side, 17, false);
      y->Backward(grad);
      auto sum = x->grad();
      if (split) {
        observed = std::make_shared<Tensor>(sum->To(Device()));
        sum = sum->Add(other->grad());
        if (spatial) sum = sum->Add(grad);
      }
      return std::vector<T>{sum, conv->parameter("weight")->grad(), observed};
    };
    auto reference = run(true, false);
    for (bool hook : {false, true}) {
      SCOPED_TRACE(hook);
      auto actual = run(false, hook);
      for (int i = 0; i < (hook ? 3 : 2); ++i) {
        SCOPED_TRACE(i);
        ASSERT_NE(actual[i], nullptr);
        ASSERT_EQ(reference[i]->Dims(), actual[i]->Dims());
        auto a = reference[i]->To(Device());
        auto b = actual[i]->To(Device());
        auto *lhs = static_cast<const float *>(a.DataPtr());
        auto *rhs = static_cast<const float *>(b.DataPtr());
        for (size_t j = 0; j < a.NumElements(); ++j)
          ASSERT_EQ(lhs[j], rhs[j]) << "flat index " << j;
      }
    }
  }
}

TEST_P(VisionFusionTest, PointwiseGradientReadsResidualExactlyOnce) {
  auto device = GetDevice();
  auto &dispatcher = Dispatcher::Instance();
  if (!device.IsCUDA() ||
      !dispatcher.HasKernel({device.type(), "Conv2dBackwardAdd"}))
    GTEST_SKIP() << "requires mixed precision convolution gradients";
  for (auto dtype : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
    auto make = [&](int n, int c, int side, float value) {
      auto t = std::make_shared<Tensor>(std::vector<int64_t>{n, c, side, side},
                                        dtype, device);
      t->Fill(value);
      t->set_nhwc(true);
      return t;
    };
    auto x = make(8, 24, 16, .5f);
    auto w = make(144, 24, 1, .125f);
    auto dy = make(8, 144, 16, .25f);
    auto prior = make(8, 24, 16, -2.f);
    // A repeat with the same residual covers both tuning and cache hits.
    for (int i = 0; i < 2; ++i) {
      auto result = dispatcher.Call<std::vector<T>>(
          {device.type(), "Conv2dBackwardAdd"}, x, w, dy, 1, 0, true, prior);
      if (result.empty()) GTEST_SKIP() << "requires supported MMA kernels";
      ASSERT_EQ(result.size(), 3u);
      ASSERT_TRUE(result[0]->is_nhwc());
      test::ExpectTensorFloatEqual(PhysicalFloat(result[0]), 2.5f);
      test::ExpectTensorFloatEqual(PhysicalFloat(prior), -2.f);
      test::ExpectTensorFloatEqual(result[1], 256.f);
    }
  }
}

TEST_P(VisionFusionTest, MixedResidualGradientMatchesSeparateAdd) {
  auto device = GetDevice();
  auto &dispatcher = Dispatcher::Instance();
  if (!device.IsCUDA() ||
      !dispatcher.HasKernel({device.type(), "Conv2dBackwardAdd"}))
    GTEST_SKIP() << "requires mixed precision convolution gradients";
  using Grads = std::vector<T>;
  // Test the backend directly. Looking only at the final network gradient
  // cannot distinguish the fused path from an autograd fallback.
  auto exact = [](const T &a, const T &b) {
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    ASSERT_EQ(a->Dims(), b->Dims());
    ASSERT_EQ(a->Dtype(), b->Dtype());
    auto u = a->To(Device()), v = b->To(Device());
    const auto *lhs = static_cast<const uint8_t *>(u.DataPtr());
    const auto *rhs = static_cast<const uint8_t *>(v.DataPtr());
    for (size_t j = 0; j < u.SizeInBytes(); j++)
      if (lhs[j] != rhs[j]) FAIL() << "mismatch at byte " << j;
  };
  for (auto dtype : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
    auto tensor = [&](int n, int c, int h, int salt) {
      std::vector<float> v(n * c * h * h);
      for (size_t i = 0; i < v.size(); i++)
        v[i] = float(int((i * salt + i / 13) % 113) - 56) / 256.f;
      auto f = std::make_shared<Tensor>(Values({n, c, h, h}, v)->To(device));
      auto t = std::make_shared<Tensor>(f->To(dtype));
      t->set_nhwc(true);
      return t;
    };
    constexpr int batch = 32;
    for (int side : {4, 8, 16, 32}) {
      for (bool project : {false, true}) {
        if (project && side == 4) continue;
        int ci = 2048 / side, co = project ? 2 * ci : ci;
        int stride = project ? 2 : 1, pad = project ? 0 : 1;
        SCOPED_TRACE(::testing::Message()
                     << "side " << side << " projection " << project
                     << " dtype " << static_cast<int>(dtype));
        auto x = tensor(batch, ci, side, 7);
        auto w = tensor(co, ci, project ? 1 : 3, 19);
        auto dy = tensor(batch, co, side / stride, 29);
        auto old = tensor(batch, ci, side, 37);
        auto expected = tensor(batch, ci, side, 37);
        // Small spatial planes can save a transformed input for dW.
        auto saved = dispatcher.Call<Grads>(
            {device.type(), "Conv2dForwardSaveInput"}, x, w, stride, pad, 1);
        auto backward = [&](const T &prior) {
          if (!saved.empty())
            return dispatcher.Call<Grads>(
                {device.type(), "Conv2dBackwardSavedInput"}, saved[1], w, dy,
                true, prior);
          if (prior)
            return dispatcher.Call<Grads>({device.type(), "Conv2dBackwardAdd"},
                                          x, w, dy, stride, pad, true, prior);
          return dispatcher.Call<Grads>({device.type(), "Conv2dBackward"}, x, w,
                                        dy, stride, pad, 1, true, true, false);
        };
        if (!saved.empty()) {
          auto incompatible =
              std::make_shared<Tensor>(old->To(DataType::kFLOAT32));
          ASSERT_TRUE(incompatible->is_nhwc());
          EXPECT_TRUE(backward(incompatible).empty());
        }
        auto combined = backward(old);
        // MMA may be unavailable for the active device or binary.
        if (!project && side >= 16 && combined.empty()) continue;
        ASSERT_EQ(combined.size(), 3);
        ASSERT_EQ(combined[0], old);
        auto separate = backward(nullptr);
        ASSERT_EQ(separate.size(), 3);
        dispatcher.Call<void>({device.type(), "AccumulateGrad"}, separate[0],
                              1.f, expected);
        exact(combined[0], expected);
        exact(combined[1], separate[1]);
      }
    }
  }
}

TEST_P(VisionFusionTest, RecomputeDepthwiseInput) {
  auto device = GetDevice();
  auto &dispatcher = Dispatcher::Instance();
  if (!dispatcher.HasKernel({device.type(), "FusedBnReluForward"}))
    GTEST_SKIP() << "requires a vision backend";
  auto check = [&](DataType dtype) {
    const bool low = dtype != DataType::kFLOAT32;
    auto input = [&](int n, int side, int channels, int salt) {
      std::vector<float> values(n * channels * side * side);
      for (size_t j = 0; j < values.size(); ++j)
        values[j] = (static_cast<int>((j * salt + j / 9) % 113) - 56) * .03125f;
      auto t = std::make_shared<Tensor>(
          Values({n, channels, side, side}, values)->To(device));
      if (low) t = std::make_shared<Tensor>(t->To(dtype));
      t->set_nhwc(low);
      return t;
    };
    // Cover every single-block reduction size, the multi-block cutover,
    // and the final 80-example minibatch used in mixed precision.
    constexpr int shapes[][2] = {
        {32, 4},   {64, 4},  {128, 4}, {256, 4},  {16, 8},  {32, 8},  {64, 8},
        {128, 8},  {256, 8}, {16, 16}, {64, 16},  {16, 32}, {80, 16}, {128, 16},
        {256, 16}, {32, 32}, {64, 32}, {128, 32}, {256, 32}};
    for (auto [n, side] : shapes)
      for (int stride : {1, 2}) {
        if (!low && n == 80) continue;
        // On CUDA cover partial channel tiles in both layouts and
        // both the forward and backward passes.
        int channels =
            (device.IsCUDA() && n == 128 && side == 32) ? (low ? 40 : 104)
            : (device.IsCUDA() && low && n == 128 && (side == 16 || side == 8))
                ? 72
            : (device.IsCUDA() && low && n == 256 && side == 32) ? 144
                                                                 : 8;
        SCOPED_TRACE(::testing::Message()
                     << "batch " << n << " side " << side << " stride "
                     << stride << " dtype " << static_cast<int>(dtype));
        const bool post = low ||
                          (stride == 1 && ((side == 4 && n >= 32) ||
                                           (side == 8 && n <= 128))) ||
                          (n == 128 && side >= 16) || (side == 32 && n == 16);
        auto run = [&](bool fused) {
          auto bn = std::make_shared<BatchNorm2d>(channels, 1.e-4, .25f);
          auto after = std::make_shared<BatchNorm2d>(channels, 2.e-4, .125f);
          after->parameter("weight")->Fill(.875f);
          after->parameter("bias")->Fill(-.25f);
          after->To(device);
          auto conv = std::make_shared<Conv2d>(channels, channels, 3, stride, 1,
                                               channels, false);
          bn->parameter("weight")->Fill(4.5f);
          bn->parameter("bias")->Fill(1.25f);
          std::vector<float> filter(channels * 9);
          for (size_t j = 0; j < filter.size(); ++j)
            filter[j] = (static_cast<int>(j % 13) - 6) * .0625f;
          conv->parameter("weight")->CopyFrom(
              Values({channels, 1, 3, 3}, filter));
          bn->To(device);
          conv->To(device);
          auto x = input(n, side, channels, 17);
          x->set_requires_grad(true);
          T y;
          {
            AutocastGuard guard(AutocastContext{low, device.type(), dtype});
            // Exercise both the per-layer and the batched weight casts.
            ConvWeightCastGuard weights(
                low && fused && stride == 1
                    ? std::vector<T>{conv->parameter("weight")}
                    : std::vector<T>{});
            if (fused)
              y = conv->ForwardAfterBatchNormReLU6(x, bn,
                                                   post ? after : nullptr);
            else {
              y = (*conv)({FusedBatchNorm2dReLU(x, bn, true)})[0];
              if (post) y = FusedBatchNorm2dReLU(y, after, true);
            }
          }
          EXPECT_EQ(y->Dtype(), dtype);
          EXPECT_EQ(y->is_nhwc(), low);
          if (device.IsCUDA() && fused && (!post || stride == 1))
            EXPECT_EQ(y->grad_fn()->type(), "BatchNormReLU6Depthwise");
          y->Backward(input(n, side / stride, channels, 41));
          auto count = bn->NumBatchesTracked()->To(Device());
          EXPECT_EQ(*static_cast<const int64_t *>(count.DataPtr()), 1);
          std::vector<T> results{y,
                                 x->grad(),
                                 conv->parameter("weight")->grad(),
                                 bn->parameter("weight")->grad(),
                                 bn->parameter("bias")->grad(),
                                 bn->RunningMean(),
                                 bn->RunningVar()};
          if (post) {
            auto count2 = after->NumBatchesTracked()->To(Device());
            EXPECT_EQ(*static_cast<const int64_t *>(count2.DataPtr()), 1);
            results.insert(results.end(),
                           {after->parameter("weight")->grad(),
                            after->parameter("bias")->grad(),
                            after->RunningMean(), after->RunningVar()});
          }
          return results;
        };
        auto reference = run(false), actual = run(true);
        for (size_t k = 0; k < reference.size(); k++) {
          SCOPED_TRACE(k);
          ASSERT_NE(reference[k], nullptr);
          ASSERT_NE(actual[k], nullptr);
          ASSERT_EQ(reference[k]->Dims(), actual[k]->Dims());
          ASSERT_EQ(reference[k]->Dtype(), actual[k]->Dtype());
          if (k >= 2) ASSERT_EQ(actual[k]->Dtype(), DataType::kFLOAT32);
          auto a = reference[k]->To(DataType::kFLOAT32).To(Device());
          auto b = actual[k]->To(DataType::kFLOAT32).To(Device());
          auto *lhs = static_cast<const float *>(a.DataPtr());
          auto *rhs = static_cast<const float *>(b.DataPtr());
          // Only the input BN reduction in the joint NHWC backward
          // changes association. Check its dX, gamma and beta against
          // the standalone reduction. Require equality everywhere else.
          if (low && stride == 1 && post && (k == 1 || k == 3 || k == 4)) {
            double squared = 0., reference_squared = 0.;
            for (size_t j = 0; j < a.NumElements(); j++) {
              const double expected = lhs[j], error = expected - rhs[j];
              squared += error * error;
              reference_squared += expected * expected;
            }
            ASSERT_LE(squared, 1.e-10 * reference_squared);
          } else {
            for (size_t j = 0; j < a.NumElements(); j++)
              ASSERT_EQ(lhs[j], rhs[j]) << "flat index " << j;
          }
        }
      }
  };
  check(DataType::kFLOAT32);
  if (device.IsCUDA()) {
    check(DataType::kFLOAT16);
    check(DataType::kBFLOAT16);
  }
}

TEST_P(VisionFusionTest, DepthwisePreservesModuleHooks) {
  auto device = GetDevice();
  if (!Dispatcher::Instance().HasKernel({device.type(), "FusedBnReluForward"}))
    GTEST_SKIP() << "requires a vision backend";
  auto bn = std::make_shared<BatchNorm2d>(8);
  auto conv = std::make_shared<Conv2d>(8, 8, 3, 1, 1, 8, false);
  bn->To(device);
  conv->To(device);
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{16, 8, 32, 32},
                                    DataType::kFLOAT32, device);
  x->Fill(.25f);
  x->set_requires_grad(true);
  std::vector<std::string> calls;
  auto run = [&]() {
    auto y = conv->ForwardAfterBatchNormReLU6(x, bn);
    auto g = std::make_shared<Tensor>(y->Dims(), y->Dtype(), device);
    g->Fill(1.f);
    y->Backward(g);
  };
  auto dw_hook = conv->RegisterForwardPreHook(
      [&](Module *, const std::vector<T> &) { calls.push_back("dw-pre"); });
  run();
  EXPECT_EQ(calls, (std::vector<std::string>{"dw-pre"}));
  calls.clear();
  auto bn_hook = bn->RegisterForwardPostHook(
      [&](Module *, const std::vector<T> &, const std::vector<T> &) {
        calls.push_back("bn-post");
      });
  auto dw_grad = conv->RegisterBackwardPreHook(
      [&](Module *, const std::vector<T> &) { calls.push_back("dw-grad"); });
  auto bn_grad = bn->RegisterBackwardPostHook(
      [&](Module *, const std::vector<T> &, const std::vector<T> &) {
        calls.push_back("bn-grad");
      });
  run();
  EXPECT_EQ(calls, (std::vector<std::string>{"bn-post", "dw-pre", "dw-grad",
                                             "bn-grad"}));
  dw_hook->Remove();
  bn_hook->Remove();
  dw_grad->Remove();
  calls.clear();
  run();
  EXPECT_EQ(calls, (std::vector<std::string>{"bn-grad"}));
  bn_grad->Remove();
  calls.clear();
  auto global =
      utils::GlobalModuleHookRegistry::Instance().RegisterModuleForwardHook(
          [&](Module *m, const std::vector<T> &, const std::vector<T> &) {
            if (m == bn.get()) calls.push_back("bn");
            if (m == conv.get()) calls.push_back("dw");
          });
  run();
  global->Remove();
  EXPECT_EQ(calls, (std::vector<std::string>{"bn", "dw"}));
  auto after = std::make_shared<BatchNorm2d>(8);
  after->To(device);
  auto hook = after->RegisterForwardPostHook(
      [&](Module *, const std::vector<T> &, const std::vector<T> &) {
        calls.push_back("after");
      });
  calls.clear();
  conv->ForwardAfterBatchNormReLU6(x, bn, after);
  EXPECT_EQ(calls, (std::vector<std::string>{"after"}));
  hook->Remove();
  calls.clear();
  run();
  EXPECT_TRUE(calls.empty());
  EXPECT_FALSE(conv->HasHooks());
  EXPECT_FALSE(bn->HasHooks());
}

TEST_P(VisionFusionTest, PoolingAcrossLayoutsAndPrecisions) {
  const auto device = GetDevice();
  if (!Dispatcher::Instance().HasKernel({device.type(), "GlobalAvgForward"}))
    GTEST_SKIP() << "requires a vision backend";
  for (auto dtype :
       {DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kFLOAT16}) {
    if (!device.IsCUDA() && dtype != DataType::kFLOAT32) continue;
    for (bool nhwc : {false, true}) {
      auto tensor = [&](const T &input) {
        auto value = std::make_shared<Tensor>(input->To(device));
        return std::make_shared<Tensor>(value->To(dtype));
      };
      auto image = [&] {
        const std::vector<float> packed{1, 5, 2, 6, 3, 7, 4, 8},
            logical{1, 2, 3, 4, 5, 6, 7, 8};
        auto input = tensor(Values({1, 2, 2, 2}, nhwc ? packed : logical));
        input->set_nhwc(nhwc);
        return input->RequiresGrad();
      };
      auto average = std::make_shared<AdaptiveAvgPool2d>();
      auto maximum = std::make_shared<MaxPool2d>(2, 2);
      auto x = image(), z = image();
      auto y = (*average)({x})[0], m = (*maximum)({z})[0];
      EXPECT_EQ(y->Dtype(), dtype);
      EXPECT_EQ(m->Dtype(), dtype);
      test::ExpectTensorFloatEqual(PhysicalFloat(y), {2.5f, 6.5f});
      test::ExpectTensorFloatEqual(PhysicalFloat(m), {4, 8});
      auto seed = tensor(Values({1, 2, 1, 1}, {4, 8}));
      y->Backward(seed);
      m->Backward(seed);
      ASSERT_NE(x->grad(), nullptr);
      ASSERT_NE(z->grad(), nullptr);
      EXPECT_EQ(x->grad()->is_nhwc(), nhwc);
      EXPECT_EQ(z->grad()->is_nhwc(), nhwc);
      EXPECT_EQ(x->grad()->Dtype(), dtype);
      EXPECT_EQ(z->grad()->Dtype(), dtype);
      test::ExpectTensorFloatEqual(
          std::make_shared<Tensor>(x->grad()->To(DataType::kFLOAT32)),
          {1, 1, 1, 1, 2, 2, 2, 2});
      test::ExpectTensorFloatEqual(
          std::make_shared<Tensor>(z->grad()->To(DataType::kFLOAT32)),
          {0, 0, 0, 4, 0, 0, 0, 8});
    }
  }
}

TEST_P(VisionFusionTest, Fp32ConvolutionRestoresPackedInputGradient) {
  const auto device = GetDevice();
  if (!Dispatcher::Instance().HasKernel({device.type(), "Conv2dForward"}))
    GTEST_SKIP() << "requires convolution";
  auto conv = std::make_shared<Conv2d>(2, 2, 1, 1, 0, 1, false);
  conv->parameter("weight")->CopyFrom(Values({2, 2, 1, 1}, {1, 0, 0, 1}));
  conv->To(device);
  auto x = std::make_shared<Tensor>(
      Values({1, 2, 2, 2}, {1, 5, 2, 6, 3, 7, 4, 8})->To(device));
  x->set_nhwc(true);
  x->RequiresGrad();
  auto y = (*conv)({x})[0];
  test::ExpectTensorFloatEqual(y, {1, 2, 3, 4, 5, 6, 7, 8});
  auto seed = std::make_shared<Tensor>(
      Values({1, 2, 2, 2}, {8, 7, 6, 5, 4, 3, 2, 1})->To(device));
  y->Backward(seed);
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_TRUE(x->grad()->is_nhwc());
  test::ExpectTensorFloatEqual(PhysicalFloat(x->grad()),
                               {8, 4, 7, 3, 6, 2, 5, 1});
}

TEST_P(VisionFusionTest, InvalidNormalizationDoesNotMutateState) {
  const auto device = GetDevice();
  if (!Dispatcher::Instance().HasKernel({device.type(), "BatchNorm2dForward"}))
    GTEST_SKIP() << "requires BatchNorm";
  auto bn = std::make_shared<BatchNorm2d>(8);
  auto after = std::make_shared<BatchNorm2d>(16);
  auto conv = std::make_shared<Conv2d>(8, 8, 3, 1, 1, 8, false);
  bn->To(device);
  after->To(device);
  conv->To(device);
  auto verify = [](const std::shared_ptr<BatchNorm2d> &layer) {
    auto count = layer->NumBatchesTracked()->To(Device());
    EXPECT_EQ(*static_cast<const int64_t *>(count.DataPtr()), 0);
    test::ExpectTensorFloatEqual(layer->RunningMean(), 0.f);
    test::ExpectTensorFloatEqual(layer->RunningVar(), 1.f);
  };
  for (const auto &shape : std::vector<std::vector<int64_t>>{
           {16, 16, 32, 32}, {1, 8, 1, 1}, {2, 8, 2}}) {
    auto x = std::make_shared<Tensor>(shape, DataType::kFLOAT32, device);
    EXPECT_THROW((*bn)({x}), std::invalid_argument);
    EXPECT_THROW(FusedBatchNorm2dReLU(x, bn, false), std::invalid_argument);
    EXPECT_THROW(FusedBatchNorm2dAdd(x, bn, x, false), std::invalid_argument);
    EXPECT_THROW(conv->ForwardAfterBatchNormReLU6(x, bn),
                 std::invalid_argument);
    verify(bn);
  }
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{16, 8, 8, 8},
                                    DataType::kFLOAT32, device);
  EXPECT_THROW(conv->ForwardAfterBatchNormReLU6(x, bn, after),
               std::invalid_argument);
  verify(bn);
  verify(after);
  auto bad = std::make_shared<Tensor>(x->Dims(), DataType::kINT64, device);
  EXPECT_THROW((*bn)({bad}), std::invalid_argument);
  *bn->mutable_parameter("bias") = after->parameter("bias");
  EXPECT_THROW(FusedBatchNorm2dAdd(x, bn, x, true), std::invalid_argument);
  verify(bn);
}

TEST_P(VisionFusionTest, ResidualAndFlattenRespectLogicalLayout) {
  const auto device = GetDevice();
  if (!Dispatcher::Instance().HasKernel({device.type(), "FusedAddReluForward"}))
    GTEST_SKIP() << "requires a vision backend";
  const std::vector<int64_t> dims{1, 2, 2, 2};
  const std::vector<float> logical{1, 2, 3, 4, 5, 6, 7, 8};
  const std::vector<float> packed{1, 5, 2, 6, 3, 7, 4, 8};
  auto image = [&](bool nhwc) {
    auto v = std::make_shared<Tensor>(
        Values(dims, nhwc ? packed : logical)->To(device));
    v->set_nhwc(nhwc);
    return v->RequiresGrad();
  };
  for (bool fused : {true, false}) {
    auto a = image(true), b = image(false);
    EXPECT_FALSE(a->IsContiguous());
    auto y = fused ? FusedAddReLU(a, b) : b->Add(a);
    test::ExpectTensorFloatEqual(y, {2, 4, 6, 8, 10, 12, 14, 16});
    y->Backward(std::make_shared<Tensor>(Values(dims, logical)->To(device)));
    ASSERT_NE(a->grad(), nullptr);
    ASSERT_NE(b->grad(), nullptr);
    EXPECT_TRUE(a->grad()->is_nhwc());
    EXPECT_FALSE(b->grad()->is_nhwc());
    test::ExpectTensorFloatEqual(PhysicalFloat(a->grad()), packed);
    test::ExpectTensorFloatEqual(a->grad(), logical);
    test::ExpectTensorFloatEqual(b->grad(), logical);
  }
  auto x = image(true);
  auto flat = x->Flatten(1);
  test::ExpectTensorFloatEqual(flat, logical);
  flat->Backward(std::make_shared<Tensor>(Values({1, 8}, logical)->To(device)));
  test::ExpectTensorFloatEqual(PhysicalFloat(x->grad()), packed);
  EXPECT_TRUE(x->is_nhwc());
}

// Exercise the propagation boundary independently of the promotion in Add.
// Like an AMP kernel, this function returns an input gradient in its compute
// dtype.
class LowPrecisionIdentity final : public autograd::Function {
 public:
  explicit LowPrecisionIdentity(DataType dtype) : dtype_(dtype) {}
  std::vector<T> Forward(const std::vector<T> &inputs) override {
    return {std::make_shared<Tensor>(inputs[0]->To(dtype_))};
  }
  std::vector<T> Backward(const std::vector<T> &gradients) override {
    EXPECT_EQ(gradients[0]->Dtype(), dtype_);
    return gradients;
  }

 private:
  DataType dtype_;
};

TEST_P(VisionFusionTest, MixedPrecisionResidualInBothBranchOrders) {
  const auto device = GetDevice();
  if (!device.IsCUDA() ||
      !Dispatcher::Instance().HasKernel({device.type(), "FusedAddReluForward"}))
    GTEST_SKIP() << "requires CUDA mixed precision";
  const std::vector<int64_t> dims{1, 8, 1, 2};
  for (auto dtype : {DataType::kFLOAT16, DataType::kBFLOAT16}) {
    for (bool reverse : {true, false}) {
      auto p = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device, true);
      auto low = std::make_shared<Tensor>(dims, dtype, device, true);
      p->Fill(1.f);
      low->Fill(2.f);
      auto relu = std::make_shared<ReLU>();
      auto x = (*relu)({p})[0];
      auto z = FusedAddReLU(low, x);
      auto y = reverse ? x->Add(z) : z->Add(x);
      ASSERT_EQ(y->Dtype(), DataType::kFLOAT32);
      test::ExpectTensorFloatEqual(y, 4.f);
      auto seed = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
      seed->Fill(1.f);
      y->Backward(seed);
      test::ExpectTensorFloatEqual(p->grad(), 2.f);
      ASSERT_NE(low->grad(), nullptr);
      EXPECT_EQ(low->grad()->Dtype(), dtype);
      test::ExpectTensorFloatEqual(
          std::make_shared<Tensor>(low->grad()->To(DataType::kFLOAT32)), 1.f);
      test::ExpectTensorFloatEqual(seed, 1.f);

      auto base =
          std::make_shared<Tensor>(dims, DataType::kFLOAT32, device, true);
      base->Fill(2.f);
      auto branch = (*relu)({base})[0];
      auto half =
          std::make_shared<LowPrecisionIdentity>(dtype)->Apply({branch})[0];
      auto result = reverse ? branch->Add(half) : half->Add(branch);
      result->Backward(seed);
      test::ExpectTensorFloatEqual(base->grad(), 2.f);
      test::ExpectTensorFloatEqual(seed, 1.f);
    }
  }
}

TEST_P(VisionFusionTest, PackedAutocastConvolutionWithFp32Skip) {
  const auto device = GetDevice();
  if (!device.IsCUDA() || !Dispatcher::Instance().HasKernel(
                              {device.type(), "Conv2dForwardSaveInput"}))
    GTEST_SKIP() << "requires CUDA and the packed convolution backend";
  // The saved Winograd transform is low precision. Its residual input edge
  // still carries the original FP32 gradient, in either branch order.
  // The 8x8 case also saves input tiles on devices without the MMA path.
  for (int64_t side : {8, 16}) {
    const int64_t channels = 2048 / side;
    const std::vector<int64_t> dims{32, channels, side, side};
    auto tensor = [&](float value) {
      auto t = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
      t->set_nhwc(true);
      t->Fill(value);
      return t;
    };
    for (auto dtype : {DataType::kFLOAT16, DataType::kBFLOAT16}) {
      auto run = [&](bool split, bool reverse) {
        auto leaf = tensor(1.f)->RequiresGrad();
        auto relu = std::make_shared<ReLU>();
        auto x = (*relu)({leaf})[0];
        EXPECT_TRUE(x->is_nhwc());
        auto conv =
            std::make_shared<Conv2d>(channels, channels, 3, 1, 1, 1, false);
        conv->parameter("weight")->Fill(1.f / 1024);
        conv->To(device);
        T low;
        {
          AutocastGuard guard(device.type(), dtype);
          low = conv->Forward({x})[0];
        }
        EXPECT_EQ(low->Dtype(), dtype);
        auto skip = split ? tensor(1.f)->RequiresGrad() : x;
        auto y = reverse ? low->Add(skip) : skip->Add(low);
        EXPECT_EQ(y->Dtype(), DataType::kFLOAT32);
        y->Backward(tensor(.875f));
        auto dx = leaf->grad();
        if (split) dx = dx->Add(skip->grad());
        return dx;
      };
      auto reference = run(true, false)->To(Device());
      auto *expected = static_cast<const float *>(reference.DataPtr());
      for (bool reverse : {true, false}) {
        auto combined = run(false, reverse);
        ASSERT_NE(combined, nullptr);
        ASSERT_EQ(combined->Dtype(), DataType::kFLOAT32);
        ASSERT_TRUE(combined->is_nhwc());
        test::ExpectTensorFloatEqual(
            combined,
            std::vector<float>(expected, expected + reference.NumElements()));
      }
    }
  }
}

TEST_P(VisionFusionTest, UnalignedLowPrecisionResidualAndNormalization) {
  const auto device = GetDevice();
  if (!device.IsCUDA() ||
      !Dispatcher::Instance().HasKernel({device.type(), "FusedBnAddForward"}))
    GTEST_SKIP() << "requires CUDA and cuDNN";
  const std::vector<int64_t> dims{2, 8, 1, 2};
  for (auto dtype : {DataType::kFLOAT16, DataType::kBFLOAT16}) {
    auto tensor = [&](float value, bool nhwc) {
      auto storage =
          std::make_shared<Tensor>(std::vector<int64_t>{33}, dtype, device);
      storage->Fill(value);
      auto view = std::make_shared<Tensor>(*storage, 2, dims);
      view->set_nhwc(nhwc);
      return view;
    };
    auto fp32 = [](const T &v) {
      return std::make_shared<Tensor>(v->To(DataType::kFLOAT32));
    };
    auto a = tensor(1.f, true)->RequiresGrad();
    auto b = tensor(2.f, true)->RequiresGrad();
    auto z = FusedAddReLU(a, b);
    test::ExpectTensorFloatEqual(fp32(z), 3.f);
    z->Backward(tensor(1.f, true));
    test::ExpectTensorFloatEqual(fp32(a->grad()), 1.f);
    test::ExpectTensorFloatEqual(fp32(b->grad()), 1.f);
    auto bn = std::make_shared<BatchNorm2d>(8);
    bn->To(device);
    auto x = tensor(1.f, true)->RequiresGrad();
    auto skip = tensor(1.f, true)->RequiresGrad();
    auto y = FusedBatchNorm2dAdd(x, bn, skip, true);
    test::ExpectTensorFloatEqual(fp32(y), 1.f);
    auto grad = tensor(1.f, false);
    auto values = std::make_shared<Tensor>(
        Values(dims,
               {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16,
                17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32})
            ->To(device));
    grad->CopyFrom(values->To(dtype));
    y->Backward(grad);
    EXPECT_FALSE(grad->is_nhwc());
    test::ExpectTensorFloatEqual(
        PhysicalFloat(skip->grad()),
        {1,  3,  5,  7,  9,  11, 13, 15, 2,  4,  6,  8,  10, 12, 14, 16,
         17, 19, 21, 23, 25, 27, 29, 31, 18, 20, 22, 24, 26, 28, 30, 32});
    auto nchw = tensor(1.f, false)->RequiresGrad();
    auto ordinary = (*bn)({nchw})[0];
    ASSERT_EQ(ordinary->Dtype(), dtype);
    EXPECT_FALSE(ordinary->is_nhwc());
    ordinary->Backward(tensor(1.f, false));
    test::ExpectTensorFloatEqual(fp32(nchw->grad()), 0.f);
  }
}

INFINI_TRAIN_REGISTER_TEST(VisionFusionTest);

TEST(VisionCPU, RecursiveModeAndUnbiasedRunningVariance) {
  auto bn = std::make_shared<BatchNorm2d>(1);
  auto net =
      std::make_shared<Sequential>(std::vector<std::shared_ptr<Module>>{bn});
  auto x = Values({1, 1, 1, 2}, {1, 3});
  (*net)({x});
  auto state = bn->StateDict();
  EXPECT_FLOAT_EQ(*static_cast<float *>(state.at("running_mean")->DataPtr()),
                  .2f);
  EXPECT_FLOAT_EQ(*static_cast<float *>(state.at("running_var")->DataPtr()),
                  1.1f);
  net->To(DataType::kFLOAT32);
  EXPECT_EQ(bn->StateDict().at("num_batches_tracked")->Dtype(),
            DataType::kINT64);
  net->Eval();
  EXPECT_FALSE(bn->IsTraining());
  auto y = (*net)({x}).at(0);
  EXPECT_NEAR(*static_cast<float *>(y->DataPtr()), .76277f, 1e-4);
  EXPECT_EQ(*static_cast<int64_t *>(state.at("num_batches_tracked")->DataPtr()),
            1);
  net->Train();
  EXPECT_TRUE(bn->IsTraining());
}
TEST(VisionCPU, PoolScatterAddsToRepeatedMaximum) {
  auto x = Values({1, 1, 3, 3}, {0, 0, 0, 0, 9, 0, 0, 0, 0})->RequiresGrad();
  MaxPool2d op(2, 1);
  auto y = op.Forward({x}).at(0);
  y->Backward(Values({1, 1, 2, 2}, {1, 2, 3, 4}));
  auto *dx = static_cast<float *>(x->grad()->DataPtr());
  for (int i = 0; i < 9; ++i) EXPECT_FLOAT_EQ(dx[i], i == 4 ? 10.f : 0.f);
}
TEST(VisionCPU, GroupedConvolutionAfterTransposeAndStridedSlice) {
  std::vector<float> input{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  input.resize(24, 0.f);
  auto x = Values({1, 2, 3, 4}, input)->RequiresGrad();
  auto sliced = x->Transpose(2, 3)->Slice(2, 0, 4, 2);
  Conv2d conv(2, 2, 1, 1, 0, 2, false);
  auto weight = conv.parameter("weight");
  weight->Fill(2.f);
  auto y = conv.Forward({sliced}).at(0);
  std::vector<float> expected{0, 8, 16, 4, 12, 20};
  expected.resize(12, 0.f);
  const auto *output = static_cast<float *>(y->DataPtr());
  EXPECT_EQ(std::vector<float>(output, output + 12), expected);
  y->Backward(Values({1, 2, 2, 3}, {1, 2, 3, 4, 5, 6, 0, 0, 0, 0, 0, 0}));
  std::vector<float> expected_dx{2, 0, 8, 0, 4, 0, 10, 0, 6, 0, 12, 0};
  expected_dx.resize(24, 0.f);
  const auto *dx = static_cast<float *>(x->grad()->DataPtr());
  EXPECT_EQ(std::vector<float>(dx, dx + 24), expected_dx);
  const auto *dw = static_cast<float *>(weight->grad()->DataPtr());
  EXPECT_FLOAT_EQ(dw[0], 130.f);
  EXPECT_FLOAT_EQ(dw[1], 0.f);
}
TEST(VisionCPU, CrossEntropyRemainsFiniteForWidelySeparatedLogits) {
  auto x = Values({1, 2}, {1000, -1000})->RequiresGrad();
  auto y = std::make_shared<Tensor>(std::vector<int64_t>{1}, DataType::kINT64);
  y->Fill(1);
  auto loss = CrossEntropyLoss().Forward({x, y}).at(0);
  loss->Backward();
  EXPECT_FLOAT_EQ(*static_cast<float *>(loss->DataPtr()), 2000.f);
  auto *dx = static_cast<float *>(x->grad()->DataPtr());
  EXPECT_FLOAT_EQ(dx[0], 1.f);
  EXPECT_FLOAT_EQ(dx[1], -1.f);
}
}  // namespace
}  // namespace infini_train::nn
