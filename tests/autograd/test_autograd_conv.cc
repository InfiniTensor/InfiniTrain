#include <cstdint>
#include <initializer_list>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/conv.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

namespace {
// Reference values were exported with PyTorch 2.8 CPU FP32:
// make inputs as ((arange(n) * multiplier + shift) % 17 - 8) / 8,
// call torch.nn.functional.conv2d, backward(dy), then SGD(lr=0.125).
std::shared_ptr<Tensor> MakeTensor(const std::vector<int64_t> &dims,
                                   int multiplier, int shift,
                                   bool requires_grad = true) {
  int64_t count = 1;
  for (auto dim : dims) {
    count *= dim;
  }
  std::vector<float> values(count);
  for (int64_t i = 0; i < count; ++i) {
    values[i] = ((i * multiplier + shift) % 17 - 8) / 8.0f;
  }
  auto tensor = std::make_shared<Tensor>(values.data(), dims,
                                         DataType::kFLOAT32, Device());
  if (requires_grad) {
    tensor->RequiresGrad();
  }
  return tensor;
}

void ExpectReference(const std::vector<int64_t> &x_shape,
                     const std::vector<int64_t> &w_shape,
                     const std::vector<int64_t> &stride,
                     const std::vector<int64_t> &padding, int64_t groups,
                     bool use_bias, const std::vector<int64_t> &output_shape,
                     const std::vector<float> &expected_y,
                     const std::vector<float> &expected_dx,
                     const std::vector<float> &expected_dw,
                     const std::vector<float> &expected_db,
                     const std::vector<float> &expected_w_after,
                     const std::vector<float> &expected_b_after) {
  auto x = MakeTensor(x_shape, 5, 3);
  auto w = MakeTensor(w_shape, 7, 2);
  std::vector<std::shared_ptr<Tensor>> inputs{x, w};
  std::vector<std::shared_ptr<Tensor>> params{w};
  if (use_bias) {
    auto b = MakeTensor({w_shape[0]}, 3, 4);
    inputs.push_back(b);
    params.push_back(b);
  }
  auto fn = std::make_shared<autograd::Conv2d>(stride, padding, groups);
  auto outputs = fn->Apply(inputs);
  ASSERT_EQ(outputs.size(), 1u);
  const auto &y = outputs[0];
  ASSERT_EQ(y->Dims(), output_shape);
  test::ExpectTensorNear(y, expected_y, 1e-5f);
  y->Backward(MakeTensor(output_shape, 11, 1, false));
  ASSERT_NE(x->grad(), nullptr);
  ASSERT_NE(w->grad(), nullptr);
  test::ExpectTensorNear(x->grad(), expected_dx, 1e-5f);
  test::ExpectTensorNear(w->grad(), expected_dw, 1e-5f);
  if (use_bias) {
    ASSERT_NE(inputs[2]->grad(), nullptr);
    test::ExpectTensorNear(inputs[2]->grad(), expected_db, 1e-5f);
  }
  optimizers::SGD optimizer(params, 0.125f);
  optimizer.Step();
  test::ExpectTensorNear(w, expected_w_after, 1e-5f);
  if (use_bias) {
    test::ExpectTensorNear(inputs[2], expected_b_after, 1e-5f);
  }
}
}  // namespace

class AutogradConv2dTest : public test::InfiniTrainTest {};

TEST_P(AutogradConv2dTest, PointwiseWithBias) {
  ONLY_CPU();
  ExpectReference(
      {2, 2, 1, 2}, {2, 2, 1, 1}, {1, 1}, {0, 0}, 1, true, {2, 2, 1, 2},
      {0.046875, -0.609375, -0.90625, 0.09375, -0.1875, -0.84375, -0.625,
       0.375},
      {0.40625, -1.375, -0.046875, 0.3125, 0.71875, 0.53125, -0.203125,
       -0.109375},
      {0.3125, -0.421875, 0, 1.59375}, {-0.375, 0},
      {-0.7890625, 0.17773438, 1, -0.44921875}, {-0.453125, -0.125});
}

TEST_P(AutogradConv2dTest, SmallSpatialPointwiseMatchesScalarReference) {
  ONLY_CPU();
  // Area 1 exercises the serial fast path; area 6 also crosses its OpenMP
  // threshold when the CPU suite is run with multiple OpenMP threads.
  constexpr int64_t batch = 48;
  constexpr int64_t groups = 2;
  constexpr int64_t inputs = 8;
  constexpr int64_t outputs = 9;
  for (const auto width : {1, 3}) {
    const int64_t height = width == 1 ? 1 : 2;
    const int64_t area = height * width;
    const std::vector<int64_t> x_shape{batch, groups * inputs, height, width};
    const std::vector<int64_t> w_shape{groups * outputs, inputs, 1, 1};
    const std::vector<int64_t> y_shape{batch, groups * outputs, height, width};
    auto x = MakeTensor(x_shape, 5, 3);
    auto w = MakeTensor(w_shape, 7, 2);
    auto b = MakeTensor({groups * outputs}, 3, 4);
    auto dy = MakeTensor(y_shape, 11, 1, false);
    const auto *x_values = static_cast<const float *>(x->DataPtr());
    const auto *w_values = static_cast<const float *>(w->DataPtr());
    const auto *b_values = static_cast<const float *>(b->DataPtr());
    const auto *dy_values = static_cast<const float *>(dy->DataPtr());
    std::vector<float> y_ref(dy->NumElements(), 0);
    std::vector<float> dx_ref(x->NumElements(), 0);
    std::vector<float> dw_ref(w->NumElements(), 0);
    std::vector<float> db_ref(b->NumElements(), 0);

    for (int64_t n = 0; n < batch; ++n) {
      for (int64_t oc = 0; oc < groups * outputs; ++oc) {
        for (int64_t pos = 0; pos < area; ++pos) {
          const auto yi = (n * groups * outputs + oc) * area + pos;
          y_ref[yi] = b_values[oc];
          db_ref[oc] += dy_values[yi];
          for (int64_t ic = 0; ic < inputs; ++ic) {
            const auto global_ic = oc / outputs * inputs + ic;
            const auto xi = (n * groups * inputs + global_ic) * area + pos;
            const auto wi = oc * inputs + ic;
            y_ref[yi] += x_values[xi] * w_values[wi];
            dx_ref[xi] += dy_values[yi] * w_values[wi];
            dw_ref[wi] += dy_values[yi] * x_values[xi];
          }
        }
      }
    }
    auto fn = std::make_shared<autograd::Conv2d>(
        std::vector<int64_t>{1, 1}, std::vector<int64_t>{0, 0}, groups);
    auto y = fn->Apply({x, w, b})[0];
    ASSERT_EQ(y->Dims(), y_shape);
    test::ExpectTensorNear(y, y_ref, 1e-5f);
    y->Backward(dy);
    test::ExpectTensorNear(x->grad(), dx_ref, 1e-5f);
    test::ExpectTensorNear(w->grad(), dw_ref, 1e-5f);
    test::ExpectTensorNear(b->grad(), db_ref, 1e-5f);
  }
}

TEST_P(AutogradConv2dTest, GroupedStridedPadded) {
  ONLY_CPU();
  ExpectReference(
      {1, 4, 3, 3}, {4, 2, 2, 2}, {2, 1}, {1, 0}, 2, false, {1, 4, 2, 2},
      {0.3125, -0.21875, 1.875, 0.15625, 1.25, -0.375, -1.3125, 2.484375,
       1.0625, -0.59375, -1.03125, 0.84375, -0.421875, 1.34375, -0.828125,
       -1.140625},
      {-1.0625,   1.046875,  -0.265625, 0.0625,    1.4375,    0.0625,
       -0.75,     -0.6875,   0.34375,   0.109375,  0.53125,   -0.359375,
       -1.03125,  -0.6875,   0.625,     0.8125,    -0.15625,  0.90625,
       0.5,       -0.765625, 0.875,     0.8125,    -0.9375,   0.390625,
       -0.546875, 0.890625,  -0.9375,   0.3125,    -0.015625, 0.21875,
       -0.3125,   1.125,     -0.9375,   -0.078125, -0.234375, 0.390625},
      {0.46875,   -0.3125,  0.796875,  0.3125,    0.875,     0.625,    -1.96875,
       1,         -0.9375,  -0.15625,  0.640625,  -0.703125, 0.25,     -1.09375,
       1.03125,   0.484375, -0.265625, -0.578125, 0.40625,   -1.53125, 0.109375,
       -0.203125, 0.765625, 0.421875,  0.421875,  0.34375,   0.453125, 0.84375,
       0.515625,  0.4375,   -1.609375, 0.375},
      {}, {-0.80859375, 0.1640625,  0.90039062,  -0.2890625, 0.515625,
           -0.703125,   0.49609375, -1.125,      -0.0078125, 0.76953125,
           -0.58007812, 0.46289062, -0.90625,    0.13671875, 0.74609375,
           -0.43554688, 0.53320312, -0.67773438, 0.07421875, 1.19140625,
           -0.26367188, 0.65039062, -0.72070312, 0.19726562, -1.05273438,
           -0.16796875, 0.69335938, -0.60546875, 0.31054688, -0.9296875,
           0.20117188,  0.828125},
      {});
}

TEST_P(AutogradConv2dTest, DepthwiseMultiplierTwo) {
  ONLY_CPU();
  ExpectReference(
      {1, 2, 2, 3}, {4, 1, 2, 2}, {1, 2}, {0, 1}, 2, true, {1, 4, 1, 2},
      {-0.359375, -0.765625, 1.140625, -0.953125, 1.28125, 0.734375, 0.34375,
       0.453125},
      {0.046875, -1, 0.6875, 0.46875, 0.25, 0.875, 0.28125, -0.171875, -0.28125,
       -0.234375, 0.40625, -0.234375},
      {0, 0.859375, -0.125, 0.953125, 0, -0.46875, 0.25, -0.15625, 0.1875,
       0.328125, 0.28125, 0.328125, -0.125, 1.03125, -0.1875, 0.71875},
      {-0.375, -1.25, 0, 1.25},
      {-0.75, 0.01757812, 1.015625, -0.36914062, 0.625, -0.56640625, 0.21875,
       -0.98046875, -0.1484375, 0.70898438, -0.53515625, 0.33398438, -0.859375,
       -0.12890625, 0.8984375, -0.46484375},
      {-0.453125, 0.03125, 0.25, 0.46875});
}

TEST_P(AutogradConv2dTest, Depthwise3x3MatchesScalarReference) {
  ONLY_CPU();
  constexpr int64_t batch = 3;
  constexpr int64_t channels = 16;
  const std::vector<int64_t> pad{1, 1};
  for (const int64_t stride : {1, 2}) {
    for (const int64_t width : {1, 70}) {
      const int64_t height = width == 1 ? 1 : 5;
      const int64_t oh = (height - 1) / stride + 1;
      const int64_t ow = (width - 1) / stride + 1;
      const std::vector<int64_t> x_shape{batch, channels, height, width};
      const std::vector<int64_t> w_shape{channels, 1, 3, 3};
      const std::vector<int64_t> y_shape{batch, channels, oh, ow};
      auto x = MakeTensor(x_shape, 5, 3);
      auto w = MakeTensor(w_shape, 7, 2);
      auto b = MakeTensor({channels}, 3, 4);
      auto dy = MakeTensor(y_shape, 11, 1, false);
      const auto *xv = static_cast<const float *>(x->DataPtr());
      const auto *wv = static_cast<const float *>(w->DataPtr());
      const auto *bv = static_cast<const float *>(b->DataPtr());
      const auto *dyv = static_cast<const float *>(dy->DataPtr());
      std::vector<float> y_ref(dy->NumElements(), 0);
      std::vector<float> dx_ref(x->NumElements(), 0);
      std::vector<float> dw_ref(w->NumElements(), 0);
      std::vector<float> db_ref(b->NumElements(), 0);
      for (int64_t n = 0; n < batch; ++n) {
        for (int64_t c = 0; c < channels; ++c) {
          for (int64_t out_h = 0; out_h < oh; ++out_h) {
            for (int64_t out_w = 0; out_w < ow; ++out_w) {
              const auto yi = ((n * channels + c) * oh + out_h) * ow + out_w;
              y_ref[yi] = bv[c];
              db_ref[c] += dyv[yi];
              for (int64_t kh = 0; kh < 3; ++kh) {
                const auto in_h = out_h * stride + kh - 1;
                if (in_h < 0 || in_h >= height) continue;
                for (int64_t kw = 0; kw < 3; ++kw) {
                  const auto in_w = out_w * stride + kw - 1;
                  if (in_w < 0 || in_w >= width) continue;
                  const auto xi =
                      ((n * channels + c) * height + in_h) * width + in_w;
                  const auto wi = c * 9 + kh * 3 + kw;
                  y_ref[yi] += xv[xi] * wv[wi];
                  dx_ref[xi] += dyv[yi] * wv[wi];
                  dw_ref[wi] += dyv[yi] * xv[xi];
                }
              }
            }
          }
        }
      }
      auto fn = std::make_shared<autograd::Conv2d>(
          std::vector<int64_t>{stride, stride}, pad, channels);
      auto y = fn->Apply({x, w, b})[0];
      ASSERT_EQ(y->Dims(), y_shape);
      test::ExpectTensorNear(y, y_ref, 1e-5f);
      y->Backward(dy);
      test::ExpectTensorNear(x->grad(), dx_ref, 1e-5f);
      test::ExpectTensorNear(w->grad(), dw_ref, 1e-5f);
      test::ExpectTensorNear(b->grad(), db_ref, 1e-5f);
    }
  }
}

TEST_P(AutogradConv2dTest, FrozenInputsPreserveGradientSlots) {
  ONLY_CPU();
  const std::vector<int64_t> stride{1, 1};
  const std::vector<int64_t> padding{0, 0};
  auto x = MakeTensor({1, 1, 2, 2}, 5, 3, false);
  auto w = MakeTensor({1, 1, 1, 1}, 7, 2);
  auto b = MakeTensor({1}, 3, 4, false);
  auto fn = std::make_shared<autograd::Conv2d>(stride, padding, 1);
  const auto outputs = fn->Apply({x, w, b});
  auto grads = fn->Backward({MakeTensor(outputs[0]->Dims(), 11, 1, false)});
  ASSERT_EQ(grads.size(), 3u);
  EXPECT_EQ(grads[0], nullptr);
  EXPECT_NE(grads[1], nullptr);
  EXPECT_EQ(grads[2], nullptr);
}

TEST_P(AutogradConv2dTest, TiledGroupedConvCoversPaddingAndTail) {
  ONLY_CPU();
  // Two groups, stride two on width and 153 positions: the fast path
  // must handle both a partial final tile and padded boundary positions.
  std::vector<float> x_values(16 * 9 * 33);
  for (int64_t c = 0; c < 16; ++c) {
    for (int64_t i = 0; i < 9 * 33; ++i) {
      x_values[c * 9 * 33 + i] = static_cast<float>(c + 1);
    }
  }
  const std::vector<float> w_values(16 * 8 * 3 * 3, 0.125f);
  auto x = std::make_shared<Tensor>(x_values.data(),
                                    std::vector<int64_t>{1, 16, 9, 33},
                                    DataType::kFLOAT32, Device())
               ->RequiresGrad();
  auto w = std::make_shared<Tensor>(w_values.data(),
                                    std::vector<int64_t>{16, 8, 3, 3},
                                    DataType::kFLOAT32, Device())
               ->RequiresGrad();
  const std::vector<int64_t> stride{1, 2};
  const std::vector<int64_t> padding{1, 1};
  auto fn = std::make_shared<autograd::Conv2d>(stride, padding, 2);
  auto y = fn->Apply({x, w})[0];
  const std::vector<int64_t> dims{1, 16, 9, 17};
  ASSERT_EQ(y->Dims(), dims);

  std::vector<float> expected_y;
  for (int64_t c = 0; c < 16; ++c) {
    const float sum = c < 8 ? 36.0f : 100.0f;
    for (int64_t h = 0; h < 9; ++h) {
      for (int64_t col = 0; col < 17; ++col) {
        const int nh = h == 0 || h == 8 ? 2 : 3;
        const int nw = col == 0 || col == 16 ? 2 : 3;
        expected_y.push_back(sum * nh * nw * 0.125f);
      }
    }
  }
  test::ExpectTensorNear(y, expected_y, 1e-5f);
  const std::vector<float> ones(expected_y.size(), 1.0f);
  y->Backward(std::make_shared<Tensor>(ones.data(), dims, DataType::kFLOAT32,
                                       Device()));
  std::vector<float> expected_dx;
  for (int64_t c = 0; c < 16; ++c) {
    for (int64_t h = 0; h < 9; ++h) {
      for (int64_t col = 0; col < 33; ++col) {
        const int nh = h == 0 || h == 8 ? 2 : 3;
        const int nw = col % 2 == 0 ? 1 : 2;
        expected_dx.push_back(static_cast<float>(nh * nw));
      }
    }
  }
  test::ExpectTensorNear(x->grad(), expected_dx, 1e-5f);

  std::vector<float> expected_dw;
  for (int64_t oc = 0; oc < 16; ++oc) {
    for (int64_t ic = 0; ic < 8; ++ic) {
      const int64_t input_value = oc < 8 ? ic + 1 : ic + 9;
      for (int64_t kh = 0; kh < 3; ++kh) {
        for (int64_t kw = 0; kw < 3; ++kw) {
          const int nh = kh == 1 ? 9 : 8;
          const int nw = kw == 1 ? 17 : 16;
          expected_dw.push_back(static_cast<float>(input_value * nh * nw));
        }
      }
    }
  }
  test::ExpectTensorNear(w->grad(), expected_dw, 1e-5f);
}

TEST_P(AutogradConv2dTest, TiledPointwiseGradientsMatchScalarReference) {
  ONLY_CPU();
  constexpr int64_t batch = 2;
  constexpr int64_t in_channels = 12;
  constexpr int64_t out_channels = 16;
  constexpr int64_t h = 9;
  constexpr int64_t w = 15;
  constexpr int64_t spatial = h * w;
  const std::vector<int64_t> y_shape{batch, out_channels, h, w};
  auto x = MakeTensor({batch, in_channels, h, w}, 5, 3);
  auto weights = MakeTensor({out_channels, in_channels, 1, 1}, 7, 2);
  auto bias = MakeTensor({out_channels}, 3, 4);
  auto dy = MakeTensor(y_shape, 11, 1, false);
  const auto *xv = static_cast<const float *>(x->DataPtr());
  const auto *wv = static_cast<const float *>(weights->DataPtr());
  const auto *bv = static_cast<const float *>(bias->DataPtr());
  const auto *dyv = static_cast<const float *>(dy->DataPtr());
  std::vector<float> y_ref(dy->NumElements(), 0.0f);
  std::vector<float> dx_ref(x->NumElements(), 0.0f);
  std::vector<float> dw_ref(weights->NumElements(), 0.0f);
  std::vector<float> db_ref(bias->NumElements(), 0.0f);
  for (int64_t n = 0; n < batch; ++n) {
    for (int64_t oc = 0; oc < out_channels; ++oc) {
      for (int64_t pos = 0; pos < spatial; ++pos) {
        const int64_t yi = (n * out_channels + oc) * spatial + pos;
        y_ref[yi] = bv[oc];
        db_ref[oc] += dyv[yi];
        for (int64_t ic = 0; ic < in_channels; ++ic) {
          const int64_t xi = (n * in_channels + ic) * spatial + pos;
          const int64_t wi = oc * in_channels + ic;
          y_ref[yi] += xv[xi] * wv[wi];
          dx_ref[xi] += dyv[yi] * wv[wi];
          dw_ref[wi] += dyv[yi] * xv[xi];
        }
      }
    }
  }
  auto fn = std::make_shared<autograd::Conv2d>(std::vector<int64_t>{1, 1},
                                               std::vector<int64_t>{0, 0}, 1);
  auto y = fn->Apply({x, weights, bias})[0];
  ASSERT_EQ(y->Dims(), y_shape);
  test::ExpectTensorNear(y, y_ref, 1e-5f);
  y->Backward(dy);
  test::ExpectTensorNear(x->grad(), dx_ref, 1e-5f);
  test::ExpectTensorNear(weights->grad(), dw_ref, 1e-5f);
  test::ExpectTensorNear(bias->grad(), db_ref, 1e-5f);
}

TEST_P(AutogradConv2dTest, Dense3x3MatchesScalarReferenceAtBothStrides) {
  ONLY_CPU();
  constexpr int64_t batch = 2;
  constexpr int64_t inputs = 8;
  constexpr int64_t outputs = 16;
  constexpr int64_t height = 7;
  constexpr int64_t width = 11;
  for (const int64_t stride : {1, 2}) {
    SCOPED_TRACE(stride);
    const int64_t oh = (height - 1) / stride + 1;
    const int64_t ow = (width - 1) / stride + 1;
    const std::vector<int64_t> output_dims{batch, outputs, oh, ow};
    auto x = MakeTensor({batch, inputs, height, width}, 5, 3);
    auto w = MakeTensor({outputs, inputs, 3, 3}, 7, 2);
    auto dy = MakeTensor(output_dims, 11, 1, false);
    const auto *xv = static_cast<const float *>(x->DataPtr());
    const auto *wv = static_cast<const float *>(w->DataPtr());
    const auto *dyv = static_cast<const float *>(dy->DataPtr());
    std::vector<float> y_ref(dy->NumElements(), 0.0f);
    std::vector<float> dx_ref(x->NumElements(), 0.0f);
    std::vector<float> dw_ref(w->NumElements(), 0.0f);
    for (int64_t n = 0; n < batch; ++n) {
      for (int64_t oc = 0; oc < outputs; ++oc) {
        for (int64_t row = 0; row < oh; ++row) {
          for (int64_t col = 0; col < ow; ++col) {
            const int64_t yi = ((n * outputs + oc) * oh + row) * ow + col;
            for (int64_t ic = 0; ic < inputs; ++ic) {
              for (int64_t kh = 0; kh < 3; ++kh) {
                const int64_t ih = stride * row + kh - 1;
                if (ih < 0 || ih >= height) continue;
                for (int64_t kw = 0; kw < 3; ++kw) {
                  const int64_t iw = stride * col + kw - 1;
                  if (iw < 0 || iw >= width) continue;
                  const int64_t xi =
                      ((n * inputs + ic) * height + ih) * width + iw;
                  const int64_t wi = ((oc * inputs + ic) * 3 + kh) * 3 + kw;
                  y_ref[yi] += xv[xi] * wv[wi];
                  dx_ref[xi] += dyv[yi] * wv[wi];
                  dw_ref[wi] += dyv[yi] * xv[xi];
                }
              }
            }
          }
        }
      }
    }
    auto fn = std::make_shared<autograd::Conv2d>(
        std::vector<int64_t>{stride, stride}, std::vector<int64_t>{1, 1}, 1);
    auto y = fn->Apply({x, w})[0];
    ASSERT_EQ(y->Dims(), output_dims);
    test::ExpectTensorNear(y, y_ref, 1e-5f);
    y->Backward(dy);
    test::ExpectTensorNear(x->grad(), dx_ref, 1e-5f);
    test::ExpectTensorNear(w->grad(), dw_ref, 1e-5f);
  }
}

TEST_P(AutogradConv2dTest, StridedPointwiseProjectionMatchesScalarReference) {
  ONLY_CPU();
  constexpr int64_t batch = 2;
  constexpr int64_t inputs = 16;
  constexpr int64_t outputs = 32;
  constexpr int64_t height = 6;
  constexpr int64_t width = 9;
  constexpr int64_t oh = (height + 1) / 2;
  constexpr int64_t ow = (width + 1) / 2;
  const std::vector<int64_t> shape{batch, outputs, oh, ow};
  auto x = MakeTensor({batch, inputs, height, width}, 5, 3);
  auto w = MakeTensor({outputs, inputs, 1, 1}, 7, 2);
  auto dy = MakeTensor(shape, 11, 1, false);
  const auto *xv = static_cast<const float *>(x->DataPtr());
  const auto *wv = static_cast<const float *>(w->DataPtr());
  const auto *dyv = static_cast<const float *>(dy->DataPtr());
  std::vector<float> y_ref(dy->NumElements(), 0.0f);
  std::vector<float> dx_ref(x->NumElements(), 0.0f);
  std::vector<float> dw_ref(w->NumElements(), 0.0f);
  for (int64_t n = 0; n < batch; ++n) {
    for (int64_t oc = 0; oc < outputs; ++oc) {
      for (int64_t row = 0; row < oh; ++row) {
        for (int64_t col = 0; col < ow; ++col) {
          const int64_t yi = ((n * outputs + oc) * oh + row) * ow + col;
          for (int64_t ic = 0; ic < inputs; ++ic) {
            const int64_t xi =
                ((n * inputs + ic) * height + 2 * row) * width + 2 * col;
            const int64_t wi = oc * inputs + ic;
            y_ref[yi] += xv[xi] * wv[wi];
            dx_ref[xi] += dyv[yi] * wv[wi];
            dw_ref[wi] += dyv[yi] * xv[xi];
          }
        }
      }
    }
  }
  auto fn = std::make_shared<autograd::Conv2d>(std::vector<int64_t>{2, 2},
                                               std::vector<int64_t>{0, 0}, 1);
  auto y = fn->Apply({x, w})[0];
  ASSERT_EQ(y->Dims(), shape);
  test::ExpectTensorNear(y, y_ref, 1e-5f);
  y->Backward(dy);
  test::ExpectTensorNear(x->grad(), dx_ref, 1e-5f);
  test::ExpectTensorNear(w->grad(), dw_ref, 1e-5f);
}

#ifdef INFINI_TRAIN_TEST_WINOGRAD
TEST_P(AutogradConv2dTest, CifarDenseGradientsMatchSparseReference) {
  ONLY_CPU();
  if (!__builtin_cpu_supports("avx512f")) GTEST_SKIP();
  constexpr int64_t batch = 128;
  constexpr int64_t channels = 64;
  constexpr int64_t side = 32;
  const std::vector<int64_t> dims{batch, channels, side, side};
  const std::vector<int64_t> wdims{channels, channels, 3, 3};
  const auto index = [](int64_t n, int64_t c, int64_t h, int64_t w) {
    return ((n * channels + c) * side + h) * side + w;
  };
  constexpr int64_t count = batch * channels * side * side;
  std::vector<float> x(count, 0.0f);
  std::vector<float> grad(count, 0.0f);
  std::vector<float> weights(channels * channels * 9, 0.0f);
  x[index(0, 0, 0, 1)] = 0.25f;
  x[index(0, 63, 15, 16)] = -0.5f;
  x[index(127, 31, 30, 31)] = 0.75f;
  weights[(63 * channels + 0) * 9 + 5] = -0.25f;
  weights[(63 * channels + 63) * 9 + 4] = 0.5f;
  weights[(32 * channels + 31) * 9 + 1] = 0.75f;
  struct Entry {
    int64_t n, c, h, w;
    float value;
  };
  const std::vector<Entry> upstream{
      {0, 63, 0, 0, 0.5f}, {0, 63, 15, 16, -1.0f}, {127, 32, 31, 31, 1.5f}};
  std::vector<float> dx(count, 0.0f);
  std::vector<float> dw(weights.size(), 0.0f);
  for (const auto &e : upstream) {
    grad[index(e.n, e.c, e.h, e.w)] = e.value;
    for (int64_t ic = 0; ic < channels; ++ic) {
      for (int64_t kh = 0; kh < 3; ++kh) {
        for (int64_t kw = 0; kw < 3; ++kw) {
          const int64_t h = e.h + kh - 1;
          const int64_t w = e.w + kw - 1;
          if (h < 0 || h >= side || w < 0 || w >= side) continue;
          const int64_t xi = index(e.n, ic, h, w);
          const int64_t wi = (e.c * channels + ic) * 9 + kh * 3 + kw;
          dx[xi] += e.value * weights[wi];
          dw[wi] += e.value * x[xi];
        }
      }
    }
  }
  auto input =
      std::make_shared<Tensor>(x.data(), dims, DataType::kFLOAT32, Device())
          ->RequiresGrad();
  auto weight = std::make_shared<Tensor>(weights.data(), wdims,
                                         DataType::kFLOAT32, Device())
                    ->RequiresGrad();
  auto dy =
      std::make_shared<Tensor>(grad.data(), dims, DataType::kFLOAT32, Device());
  auto conv = std::make_shared<autograd::Conv2d>(std::vector<int64_t>{1, 1},
                                                 std::vector<int64_t>{1, 1}, 1);
  auto output = conv->Apply({input, weight})[0];
  ASSERT_EQ(output->Dims(), dims);
  output->Backward(dy);
  test::ExpectTensorNear(input->grad(), dx, 1e-5f);
  test::ExpectTensorNear(weight->grad(), dw, 1e-5f);
}
#endif

INFINI_TRAIN_REGISTER_TEST(AutogradConv2dTest);
