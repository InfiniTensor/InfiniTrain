#include <stddef.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/stream_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/conv2d.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
namespace {

class Conv2dTest : public test::InfiniTrainTest {};

struct Case {
  int64_t n, ci, co, h, w, kernel, stride, padding, groups;
  bool bias;
};

void CheckCase(const Case &c, Device device) {
  const int64_t oh = (c.h + 2 * c.padding - c.kernel) / c.stride + 1;
  const int64_t ow = (c.w + 2 * c.padding - c.kernel) / c.stride + 1;
  const int64_t ci_group = c.ci / c.groups;
  const int64_t co_group = c.co / c.groups;
  std::vector<float> x(c.n * c.ci * c.h * c.w);
  std::vector<float> w(c.co * ci_group * c.kernel * c.kernel);
  std::vector<float> b(c.co);
  std::vector<float> dy(c.n * c.co * oh * ow);
  for (size_t i = 0; i < x.size(); ++i)
    x[i] = (static_cast<int>(i % 13) - 6) * 0.13f;
  for (size_t i = 0; i < w.size(); ++i)
    w[i] = (static_cast<int>(i % 11) - 5) * 0.09f;
  for (size_t i = 0; i < b.size(); ++i)
    b[i] = (static_cast<int>(i) - 2) * 0.07f;
  for (size_t i = 0; i < dy.size(); ++i)
    dy[i] = (static_cast<int>(i % 7) - 3) * 0.17f;
  std::vector<float> y(dy.size(), 0.0f), dx(x.size(), 0.0f), dw(w.size(), 0.0f),
      db(b.size(), 0.0f);
  // Independent direct NCHW cross-correlation and its three derivatives.
  for (int64_t n = 0; n < c.n; ++n) {
    for (int64_t oc = 0; oc < c.co; ++oc) {
      for (int64_t oy = 0; oy < oh; ++oy) {
        for (int64_t ox = 0; ox < ow; ++ox) {
          const int64_t yi = ((n * c.co + oc) * oh + oy) * ow + ox;
          y[yi] = c.bias ? b[oc] : 0.0f;
          db[oc] += dy[yi];
          for (int64_t icg = 0; icg < ci_group; ++icg) {
            const int64_t ic = (oc / co_group) * ci_group + icg;
            for (int64_t ky = 0; ky < c.kernel; ++ky) {
              for (int64_t kx = 0; kx < c.kernel; ++kx) {
                const int64_t iy = oy * c.stride - c.padding + ky;
                const int64_t ix = ox * c.stride - c.padding + kx;
                if (iy < 0 || iy >= c.h || ix < 0 || ix >= c.w) continue;
                const int64_t xi = ((n * c.ci + ic) * c.h + iy) * c.w + ix;
                const int64_t wi =
                    ((oc * ci_group + icg) * c.kernel + ky) * c.kernel + kx;
                y[yi] += x[xi] * w[wi];
                dx[xi] += dy[yi] * w[wi];
                dw[wi] += dy[yi] * x[xi];
              }
            }
          }
        }
      }
    }
  }
  auto input = std::make_shared<Tensor>(
                   x.data(), std::vector<int64_t>{c.n, c.ci, c.h, c.w},
                   DataType::kFLOAT32, device)
                   ->RequiresGrad();
  nn::Conv2d conv(c.ci, c.co, c.kernel, c.stride, c.padding, c.groups, c.bias,
                  device);
  auto weight = conv.parameter("weight");
  ASSERT_EQ(weight->Dims(),
            (std::vector<int64_t>{c.co, ci_group, c.kernel, c.kernel}));
  weight->CopyFrom(std::make_shared<Tensor>(w.data(), weight->Dims(),
                                            DataType::kFLOAT32, device));
  ASSERT_EQ(conv.has_parameter("bias"), c.bias);
  if (c.bias) {
    auto bias = conv.parameter("bias");
    bias->CopyFrom(std::make_shared<Tensor>(b.data(), bias->Dims(),
                                            DataType::kFLOAT32, device));
  }
  auto output = conv({input})[0];
  ASSERT_EQ(output->Dims(), (std::vector<int64_t>{c.n, c.co, oh, ow}));
  test::ExpectTensorNear(output, y, 2e-4f);
  auto grad = std::make_shared<Tensor>(dy.data(), output->Dims(),
                                       DataType::kFLOAT32, device);
  output->Backward(grad);
  test::ExpectTensorNear(input->grad(), dx, 2e-4f);
  test::ExpectTensorNear(weight->grad(), dw, 2e-4f);
  if (c.bias) test::ExpectTensorNear(conv.parameter("bias")->grad(), db, 2e-4f);
}

TEST_P(Conv2dTest, ForwardAndGradients) {
  const std::vector<Case> cases = {
      {2, 3, 4, 4, 5, 3, 1, 1, 1, true},  {2, 4, 6, 5, 4, 3, 2, 1, 2, false},
      {2, 3, 6, 4, 5, 3, 1, 1, 3, true},  {2, 4, 6, 4, 5, 1, 1, 0, 2, true},
      {1, 3, 4, 5, 4, 1, 2, 1, 1, false},
  };
  for (size_t i = 0; i < cases.size(); ++i) {
    SCOPED_TRACE(i);
    CheckCase(cases[i], GetDevice());
  }
}

TEST_P(Conv2dTest, SelectiveGradients) {
  for (int mode = 0; mode < 3; ++mode) {
    SCOPED_TRACE(mode);
    auto input = std::make_shared<Tensor>(std::vector<int64_t>{1, 1, 2, 2},
                                          DataType::kFLOAT32, GetDevice());
    input->Fill(2.0f);
    input->set_requires_grad(mode == 0);
    nn::Conv2d conv(1, 1, 1, 1, 0, 1, true, GetDevice());
    auto weight = conv.parameter("weight");
    auto bias = conv.parameter("bias");
    weight->Fill(3.0f);
    bias->Fill(4.0f);
    weight->set_requires_grad(mode == 1);
    bias->set_requires_grad(mode == 2);
    auto output = conv({input})[0];
    test::ExpectTensorNear(output, 10.0f, 1e-6f);
    auto dy = std::make_shared<Tensor>(output->Dims(), DataType::kFLOAT32,
                                       GetDevice());
    dy->Fill(1.0f);
    output->Backward(dy);
    if (mode == 0)
      test::ExpectTensorNear(input->grad(), 3.0f, 1e-6f);
    else
      EXPECT_EQ(input->grad(), nullptr);
    if (mode == 1)
      test::ExpectTensorNear(weight->grad(), 8.0f, 1e-6f);
    else
      EXPECT_EQ(weight->grad(), nullptr);
    if (mode == 2)
      test::ExpectTensorNear(bias->grad(), 4.0f, 1e-6f);
    else
      EXPECT_EQ(bias->grad(), nullptr);
  }
}

TEST_P(Conv2dTest, PointwiseKeepsFloat32Precision) {
  const float value = 1.0003f;
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{1, 8, 1, 1},
                                        DataType::kFLOAT32, GetDevice());
  input->Fill(value);
  nn::Conv2d conv(8, 1, 1, 1, 0, 1, false, GetDevice());
  conv.parameter("weight")->Fill(value);
  auto output = conv({input})[0];
  test::ExpectTensorNear(output, 8.0f * value * value, 2e-6f);
}

TEST_P(Conv2dTest, NonDefaultStream) {
  SKIP_CPU();
  const auto device = GetDevice();
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto *stream = impl->CreateStream(device);
  {
    core::StreamGuard guard(device, stream);
    CheckCase({2, 3, 4, 4, 5, 3, 1, 1, 1, true}, device);
    CheckCase({2, 3, 6, 4, 5, 3, 1, 1, 3, true}, device);
    CheckCase({2, 4, 6, 4, 5, 1, 1, 0, 2, true}, device);
    impl->SynchronizeStream(stream);
  }
  impl->DestroyStream(stream);
}

INFINI_TRAIN_REGISTER_TEST(Conv2dTest);

}  // namespace
}  // namespace infini_train
