#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"
#include "gtest/gtest.h"

#include "infini_train/include/autograd/conv.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace {

using infini_train::ClearConvBackendOverride;
using infini_train::Conv2dParams;
using infini_train::ConvBackend;
using infini_train::DataType;
using infini_train::Device;
using infini_train::GetConvBackend;
using infini_train::HasConvBackendOverride;
using infini_train::IsCudnnAvailable;
using infini_train::SetConvBackend;
using infini_train::Tensor;
using infini_train::autograd::Conv2dCudaBackend;
using infini_train::autograd::GetConv2dCudaBackend;
using infini_train::autograd::SetConv2dCudaBackend;

struct ScopedConvBackend {
  bool had_override;
  ConvBackend prev;
  explicit ScopedConvBackend(ConvBackend next)
      : had_override(HasConvBackendOverride()), prev(GetConvBackend()) {
    SetConvBackend(next);
  }
  ~ScopedConvBackend() {
    if (had_override) {
      SetConvBackend(prev);
    } else {
      ClearConvBackendOverride();
    }
  }
};

struct ScopedEnvVar {
  std::string name;
  bool had_value = false;
  std::string prev_value;

  ScopedEnvVar(const char *env_name, const char *value) : name(env_name) {
    const char *prev = std::getenv(name.c_str());
    if (prev != nullptr) {
      had_value = true;
      prev_value = prev;
    }
    Set(value);
  }

  ~ScopedEnvVar() { Set(had_value ? prev_value.c_str() : nullptr); }

  void Set(const char *value) const {
#ifdef _WIN32
    CHECK_EQ(_putenv_s(name.c_str(), value != nullptr ? value : ""), 0);
#else
    if (value != nullptr) {
      CHECK_EQ(setenv(name.c_str(), value, 1), 0);
    } else {
      CHECK_EQ(unsetenv(name.c_str()), 0);
    }
#endif
  }

  ScopedEnvVar(const ScopedEnvVar &) = delete;
  ScopedEnvVar &operator=(const ScopedEnvVar &) = delete;
};

std::tuple<int64_t, int64_t, int64_t, int64_t> GetConv2dDebugStats() {
  return infini_train::Dispatcher::Instance()
      .Call<std::tuple<int64_t, int64_t, int64_t, int64_t>>(
          {Device::DeviceType::kCUDA, "Conv2dDebugStats"});
}

std::vector<float> MakeValues(size_t count, float scale, float shift,
                              int seed_offset) {
  std::vector<float> vals(count);
  for (size_t i = 0; i < count; ++i) {
    const double t = static_cast<double>(i + 1) * 1.61803398875 +
                     static_cast<double>(seed_offset);
    vals[i] = static_cast<float>(std::sin(t) * scale + shift);
  }
  return vals;
}

std::shared_ptr<Tensor> ToDeviceTensor(const std::vector<float> &vals,
                                       const std::vector<int64_t> &dims,
                                       Device device, bool requires_grad) {
  auto t =
      std::make_shared<Tensor>(vals.data(), dims, DataType::kFLOAT32, device);
  infini_train::core::GetDeviceGuardImpl(device.type())
      ->SynchronizeDevice(device);
  t->set_requires_grad(requires_grad);
  return t;
}

std::vector<float> FromDeviceTensor(const std::shared_ptr<Tensor> &t) {
  auto cpu_t = t->To(Device());
  const Device dev = t->GetDevice();
  infini_train::core::GetDeviceGuardImpl(dev.type())->SynchronizeDevice(dev);
  const float *ptr = static_cast<const float *>(cpu_t.DataPtr());
  return std::vector<float>(ptr, ptr + cpu_t.NumElements());
}

void ExpectAllCloseMaxAbs(const std::vector<float> &actual,
                          const std::vector<float> &expected, float tol,
                          const std::string &tag) {
  ASSERT_EQ(actual.size(), expected.size()) << tag;
  float max_abs = 0.0f;
  for (size_t i = 0; i < actual.size(); ++i) {
    const float diff = std::fabs(actual[i] - expected[i]);
    max_abs = std::max(max_abs, diff);
    ASSERT_LE(diff, tol) << tag << " mismatch at flat index " << i
                         << ": actual=" << actual[i]
                         << ", expected=" << expected[i];
  }
  EXPECT_LE(max_abs, tol) << tag;
}

void ExpectRelL2AndCombinedClose(const std::vector<float> &actual,
                                 const std::vector<float> &expected,
                                 float rel_l2_tol, float atol, float rtol,
                                 const std::string &tag) {
  ASSERT_EQ(actual.size(), expected.size()) << tag;
  double diff_sq = 0.0;
  double ref_sq = 0.0;
  for (size_t i = 0; i < actual.size(); ++i) {
    const double diff =
        static_cast<double>(actual[i]) - static_cast<double>(expected[i]);
    const double ref = static_cast<double>(expected[i]);
    diff_sq += diff * diff;
    ref_sq += ref * ref;
    const float tol = atol + rtol * std::fabs(expected[i]);
    ASSERT_LE(std::fabs(actual[i] - expected[i]), tol)
        << tag << " mismatch at flat index " << i << ": actual=" << actual[i]
        << ", expected=" << expected[i] << ", tol=" << tol;
  }
  const double rel_l2 = std::sqrt(diff_sq) / std::max(std::sqrt(ref_sq), 1e-12);
  EXPECT_LE(rel_l2, static_cast<double>(rel_l2_tol)) << tag;
}

void ExpectRelL2Close(const std::vector<float> &actual,
                      const std::vector<float> &expected, float rel_l2_tol,
                      const std::string &tag) {
  ASSERT_EQ(actual.size(), expected.size()) << tag;
  double diff_sq = 0.0;
  double ref_sq = 0.0;
  for (size_t i = 0; i < actual.size(); ++i) {
    const double diff =
        static_cast<double>(actual[i]) - static_cast<double>(expected[i]);
    const double ref = static_cast<double>(expected[i]);
    diff_sq += diff * diff;
    ref_sq += ref * ref;
  }
  const double rel_l2 = std::sqrt(diff_sq) / std::max(std::sqrt(ref_sq), 1e-12);
  EXPECT_LE(rel_l2, static_cast<double>(rel_l2_tol)) << tag;
}

void ReferenceConv2d(const std::vector<float> &x, const std::vector<float> &w,
                     const std::vector<float> *b, const std::vector<float> &dy,
                     const std::vector<int64_t> &in_dims,
                     const std::vector<int64_t> &w_dims, Conv2dParams p,
                     std::vector<float> *y_out, std::vector<float> *dx_out,
                     std::vector<float> *dw_out, std::vector<float> *db_out) {
  const int64_t n_batch = in_dims[0];
  const int64_t c_in = in_dims[1];
  const int64_t in_h = in_dims[2];
  const int64_t in_w = in_dims[3];
  const int64_t c_out = w_dims[0];
  const int64_t c_in_g = w_dims[1];
  const int64_t kh = w_dims[2];
  const int64_t kw = w_dims[3];
  const int64_t groups = p.groups;
  const int64_t c_out_g = c_out / groups;
  const int64_t out_h =
      (in_h + 2 * p.pad_h - p.dilation_h * (kh - 1) - 1) / p.stride_h + 1;
  const int64_t out_w =
      (in_w + 2 * p.pad_w - p.dilation_w * (kw - 1) - 1) / p.stride_w + 1;

  y_out->assign(static_cast<size_t>(n_batch * c_out * out_h * out_w), 0.0f);
  dx_out->assign(x.size(), 0.0f);
  dw_out->assign(w.size(), 0.0f);
  std::vector<double> dx_acc(x.size(), 0.0);
  std::vector<double> dw_acc(w.size(), 0.0);
  std::vector<double> db_acc(static_cast<size_t>(c_out), 0.0);

  for (int64_t n = 0; n < n_batch; ++n) {
    for (int64_t g = 0; g < groups; ++g) {
      for (int64_t co_g = 0; co_g < c_out_g; ++co_g) {
        const int64_t co = g * c_out_g + co_g;
        for (int64_t oh = 0; oh < out_h; ++oh) {
          for (int64_t ow = 0; ow < out_w; ++ow) {
            const int64_t out_idx =
                ((n * c_out + co) * out_h + oh) * out_w + ow;
            double acc = (b != nullptr) ? static_cast<double>((*b)[co]) : 0.0;
            const double dy_val = static_cast<double>(dy[out_idx]);
            db_acc[co] += dy_val;
            for (int64_t ci_g = 0; ci_g < c_in_g; ++ci_g) {
              const int64_t ci = g * c_in_g + ci_g;
              for (int64_t ky = 0; ky < kh; ++ky) {
                const int64_t ih =
                    oh * p.stride_h - p.pad_h + ky * p.dilation_h;
                if (ih < 0 || ih >= in_h) {
                  continue;
                }
                for (int64_t kx = 0; kx < kw; ++kx) {
                  const int64_t iw =
                      ow * p.stride_w - p.pad_w + kx * p.dilation_w;
                  if (iw < 0 || iw >= in_w) {
                    continue;
                  }
                  const int64_t in_idx =
                      ((n * c_in + ci) * in_h + ih) * in_w + iw;
                  const int64_t w_idx =
                      ((co * c_in_g + ci_g) * kh + ky) * kw + kx;
                  acc += static_cast<double>(x[in_idx]) *
                         static_cast<double>(w[w_idx]);
                  dx_acc[in_idx] += dy_val * static_cast<double>(w[w_idx]);
                  dw_acc[w_idx] += dy_val * static_cast<double>(x[in_idx]);
                }
              }
            }
            (*y_out)[out_idx] = static_cast<float>(acc);
          }
        }
      }
    }
  }

  for (size_t i = 0; i < dx_acc.size(); ++i) {
    (*dx_out)[i] = static_cast<float>(dx_acc[i]);
  }
  for (size_t i = 0; i < dw_acc.size(); ++i) {
    (*dw_out)[i] = static_cast<float>(dw_acc[i]);
  }
  if (db_out != nullptr) {
    db_out->resize(static_cast<size_t>(c_out));
    for (int64_t co = 0; co < c_out; ++co) {
      (*db_out)[co] = static_cast<float>(db_acc[co]);
    }
  }
}

struct GoldenConvCase {
  const char *name;
  std::vector<int64_t> in_dims;
  int64_t out_channels;
  std::pair<int64_t, int64_t> kernel;
  std::pair<int64_t, int64_t> stride;
  std::pair<int64_t, int64_t> padding;
  int64_t groups;
  bool bias;
};

class AutogradConv2dTest : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradConv2dTest, AllGoldenConfigsAcrossBackends) {
  const Device dev = GetDevice();
  std::vector<ConvBackend> backends = {ConvBackend::kCustom,
                                       ConvBackend::kIm2ColGemm};
  if (dev.IsCUDA() && IsCudnnAvailable()) {
    backends.push_back(ConvBackend::kCudnn);
  }

  // Exact 6 golden configurations from scripts/pytorch_ref/gen_op_goldens.py,
  // plus multi-batch (bs=6) 1x1 & grouped 3x3 exercising chunked packed dW.
  const std::vector<GoldenConvCase> cases = {
      {"conv2d_std_k3s1p1_nobias",
       {2, 3, 16, 16},
       8,
       {3, 3},
       {1, 1},
       {1, 1},
       1,
       false},
      {"conv2d_std_k3s2p1_bias",
       {2, 8, 16, 16},
       16,
       {3, 3},
       {2, 2},
       {1, 1},
       1,
       true},
      {"conv2d_pointwise_k1s1p0_nobias",
       {2, 16, 8, 8},
       32,
       {1, 1},
       {1, 1},
       {0, 0},
       1,
       false},
      {"conv2d_grouped_g2_k3s1p1_bias",
       {2, 8, 8, 8},
       12,
       {3, 3},
       {1, 1},
       {1, 1},
       2,
       true},
      {"conv2d_depthwise_s1p1_nobias",
       {2, 16, 16, 16},
       16,
       {3, 3},
       {1, 1},
       {1, 1},
       16,
       false},
      {"conv2d_depthwise_s2p1_bias",
       {2, 16, 16, 16},
       16,
       {3, 3},
       {2, 2},
       {1, 1},
       16,
       true},
      {"conv2d_pointwise_grouped_bs6",
       {6, 8, 5, 5},
       12,
       {1, 1},
       {1, 1},
       {0, 0},
       2,
       true},
  };

  for (size_t idx = 0; idx < cases.size(); ++idx) {
    const auto &tc = cases[idx];
    const int64_t c_in = tc.in_dims[1];
    const std::vector<int64_t> w_dims = {tc.out_channels, c_in / tc.groups,
                                         tc.kernel.first, tc.kernel.second};
    const int64_t out_h =
        (tc.in_dims[2] + 2 * tc.padding.first - tc.kernel.first) /
            tc.stride.first +
        1;
    const int64_t out_w =
        (tc.in_dims[3] + 2 * tc.padding.second - tc.kernel.second) /
            tc.stride.second +
        1;
    const std::vector<int64_t> out_dims = {tc.in_dims[0], tc.out_channels,
                                           out_h, out_w};
    const Conv2dParams p{.stride_h = tc.stride.first,
                         .stride_w = tc.stride.second,
                         .pad_h = tc.padding.first,
                         .pad_w = tc.padding.second,
                         .groups = tc.groups};

    const size_t x_cnt = static_cast<size_t>(tc.in_dims[0] * tc.in_dims[1] *
                                             tc.in_dims[2] * tc.in_dims[3]);
    const size_t w_cnt =
        static_cast<size_t>(w_dims[0] * w_dims[1] * w_dims[2] * w_dims[3]);
    const size_t y_cnt = static_cast<size_t>(out_dims[0] * out_dims[1] *
                                             out_dims[2] * out_dims[3]);
    const int seed_base = static_cast<int>(idx * 17 + 5);
    auto x_vals = MakeValues(x_cnt, 0.5f, 0.05f, seed_base);
    auto w_vals = MakeValues(w_cnt, 0.25f, -0.02f, seed_base + 3);
    auto b_vals = MakeValues(static_cast<size_t>(tc.out_channels), 0.1f, 0.0f,
                             seed_base + 7);
    auto dy_vals = MakeValues(y_cnt, 0.4f, -0.03f, seed_base + 11);

    std::vector<float> y_ref;
    std::vector<float> dx_ref;
    std::vector<float> dw_ref;
    std::vector<float> db_ref;
    ReferenceConv2d(x_vals, w_vals, tc.bias ? &b_vals : nullptr, dy_vals,
                    tc.in_dims, w_dims, p, &y_ref, &dx_ref, &dw_ref,
                    tc.bias ? &db_ref : nullptr);

    for (ConvBackend backend : backends) {
      ScopedConvBackend scope(backend);
      // Run twice on CUDA to verify both cold creation and cached cuDNN plan
      // execution.
      const int repeats =
          (dev.IsCUDA() && backend == ConvBackend::kCudnn) ? 2 : 1;
      for (int rep = 0; rep < repeats; ++rep) {
        auto x = ToDeviceTensor(x_vals, tc.in_dims, dev, true);
        auto w = ToDeviceTensor(w_vals, w_dims, dev, true);
        auto dy = ToDeviceTensor(dy_vals, out_dims, dev, false);

        auto fn = std::make_shared<infini_train::autograd::Conv2d>(
            tc.stride, tc.padding, std::pair<int64_t, int64_t>{1, 1},
            tc.groups);
        std::shared_ptr<Tensor> b = nullptr;
        std::shared_ptr<Tensor> y = nullptr;
        if (tc.bias) {
          b = ToDeviceTensor(b_vals, {tc.out_channels}, dev, true);
          y = fn->Apply({x, w, b})[0];
        } else {
          y = fn->Apply({x, w})[0];
        }

        ASSERT_EQ(y->Dims(), out_dims);
        ExpectAllCloseMaxAbs(FromDeviceTensor(y), y_ref, 2e-5f, tc.name);

        y->Backward(dy);
        ASSERT_NE(x->grad(), nullptr);
        ASSERT_NE(w->grad(), nullptr);
        ExpectAllCloseMaxAbs(FromDeviceTensor(x->grad()), dx_ref, 2e-5f,
                             std::string(tc.name) + ":dx");
        ExpectAllCloseMaxAbs(FromDeviceTensor(w->grad()), dw_ref, 3e-5f,
                             std::string(tc.name) + ":dw");
        if (tc.bias) {
          ASSERT_NE(b->grad(), nullptr);
          ExpectAllCloseMaxAbs(FromDeviceTensor(b->grad()), db_ref, 2e-5f,
                               std::string(tc.name) + ":db");
        }
      }
    }
  }
}

TEST_P(AutogradConv2dTest, AsymmetricKernelAndDepthwiseMultiplier) {
  const Device dev = GetDevice();
  // 1. Asymmetric k=(2, 3), s=(1, 2), p=(1, 0) standard conv.
  {
    const std::vector<int64_t> in_dims = {3, 4, 5, 7};
    const std::vector<int64_t> w_dims = {5, 4, 2, 3};
    const Conv2dParams p{.stride_h = 1, .stride_w = 2, .pad_h = 1, .pad_w = 0};
    const std::vector<int64_t> out_dims = {3, 5, 6, 3};

    auto x_vals = MakeValues(3 * 4 * 35, 0.6f, 0.0f, 51);
    auto w_vals = MakeValues(5 * 4 * 6, 0.3f, 0.0f, 53);
    auto dy_vals = MakeValues(3 * 5 * 18, 0.5f, 0.0f, 59);
    std::vector<float> y_ref;
    std::vector<float> dx_ref;
    std::vector<float> dw_ref;
    ReferenceConv2d(x_vals, w_vals, nullptr, dy_vals, in_dims, w_dims, p,
                    &y_ref, &dx_ref, &dw_ref, nullptr);

    ScopedConvBackend scope(ConvBackend::kCustom);
    auto x = ToDeviceTensor(x_vals, in_dims, dev, true);
    auto w = ToDeviceTensor(w_vals, w_dims, dev, true);
    auto dy = ToDeviceTensor(dy_vals, out_dims, dev, false);
    auto y =
        std::make_shared<infini_train::autograd::Conv2d>(p)->Apply({x, w})[0];
    ExpectAllCloseMaxAbs(FromDeviceTensor(y), y_ref, 2e-5f, "asym_y");
    y->Backward(dy);
    ExpectAllCloseMaxAbs(FromDeviceTensor(x->grad()), dx_ref, 2e-5f, "asym_dx");
    ExpectAllCloseMaxAbs(FromDeviceTensor(w->grad()), dw_ref, 2e-5f, "asym_dw");
  }

  // 2. Depthwise 5x5 with channel multiplier c_mul = 2 (c_in=3, c_out=6, g=3).
  {
    const std::vector<int64_t> in_dims = {2, 3, 7, 6};
    const std::vector<int64_t> w_dims = {6, 1, 5, 5};
    const Conv2dParams p{
        .stride_h = 2, .stride_w = 1, .pad_h = 2, .pad_w = 2, .groups = 3};
    const std::vector<int64_t> out_dims = {2, 6, 4, 6};

    auto x_vals = MakeValues(2 * 3 * 42, 0.5f, 0.0f, 61);
    auto w_vals = MakeValues(6 * 25, 0.25f, 0.0f, 67);
    auto dy_vals = MakeValues(2 * 6 * 24, 0.4f, 0.0f, 71);
    std::vector<float> y_ref;
    std::vector<float> dx_ref;
    std::vector<float> dw_ref;
    ReferenceConv2d(x_vals, w_vals, nullptr, dy_vals, in_dims, w_dims, p,
                    &y_ref, &dx_ref, &dw_ref, nullptr);

    ScopedConvBackend scope(ConvBackend::kCustom);
    auto x = ToDeviceTensor(x_vals, in_dims, dev, true);
    auto w = ToDeviceTensor(w_vals, w_dims, dev, true);
    auto dy = ToDeviceTensor(dy_vals, out_dims, dev, false);
    auto y =
        std::make_shared<infini_train::autograd::Conv2d>(p)->Apply({x, w})[0];
    ExpectAllCloseMaxAbs(FromDeviceTensor(y), y_ref, 2e-5f, "dw5x5_y");
    y->Backward(dy);
    ExpectAllCloseMaxAbs(FromDeviceTensor(x->grad()), dx_ref, 2e-5f,
                         "dw5x5_dx");
    ExpectAllCloseMaxAbs(FromDeviceTensor(w->grad()), dw_ref, 2e-5f,
                         "dw5x5_dw");
  }
}

TEST_P(AutogradConv2dTest, ModuleApiInitBoundsAndBackendSwitch) {
  const Device dev = GetDevice();
  infini_train::nn::Conv2d conv(4, 8, 3, 2, 1, 1, 2, true, dev);
  EXPECT_EQ(conv.in_channels(), 4);
  EXPECT_EQ(conv.out_channels(), 8);
  EXPECT_EQ(conv.kernel_size(), (std::pair<int64_t, int64_t>{3, 3}));
  EXPECT_EQ(conv.stride(), (std::pair<int64_t, int64_t>{2, 2}));
  EXPECT_EQ(conv.padding(), (std::pair<int64_t, int64_t>{1, 1}));
  EXPECT_EQ(conv.dilation(), (std::pair<int64_t, int64_t>{1, 1}));
  EXPECT_EQ(conv.groups(), 2);
  EXPECT_TRUE(conv.has_bias());
  EXPECT_EQ(conv.Parameters().size(), 2u);

  const auto state = conv.StateDict();
  ASSERT_TRUE(state.count("weight") > 0);
  ASSERT_TRUE(state.count("bias") > 0);
  EXPECT_EQ(state.at("weight")->Dims(), (std::vector<int64_t>{8, 2, 3, 3}));
  EXPECT_EQ(state.at("bias")->Dims(), (std::vector<int64_t>{8}));

  // KaimingUniform(a=sqrt(5)) and Uniform(-bound, bound) have bound =
  // 1 / sqrt(fan_in) where fan_in = (4 / 2) * 3 * 3 = 18.
  const float bound = 1.0f / std::sqrt(18.0f) + 1e-6f;
  for (float v : FromDeviceTensor(state.at("weight"))) {
    EXPECT_LE(std::fabs(v), bound);
  }
  for (float v : FromDeviceTensor(state.at("bias"))) {
    EXPECT_LE(std::fabs(v), bound);
  }

  auto x = ToDeviceTensor(MakeValues(2 * 4 * 6 * 6, 0.5f, 0.0f, 83),
                          {2, 4, 6, 6}, dev, true);
  auto out = conv({x})[0];
  EXPECT_EQ(out->Dims(), (std::vector<int64_t>{2, 8, 3, 3}));

  // Verify SetConv2dCudaBackend <-> GetConvBackend mapping.
  const bool had_override = HasConvBackendOverride();
  const ConvBackend orig = GetConvBackend();
  SetConv2dCudaBackend(Conv2dCudaBackend::kCustomGemm);
  EXPECT_EQ(GetConv2dCudaBackend(), Conv2dCudaBackend::kCustomGemm);
  EXPECT_EQ(GetConvBackend(), ConvBackend::kCustom);
  SetConv2dCudaBackend(Conv2dCudaBackend::kIm2ColGemm);
  EXPECT_EQ(GetConv2dCudaBackend(), Conv2dCudaBackend::kIm2ColGemm);
  SetConv2dCudaBackend(Conv2dCudaBackend::kCudnn);
  EXPECT_EQ(GetConv2dCudaBackend(), Conv2dCudaBackend::kCudnn);
  if (had_override) {
    SetConvBackend(orig);
  } else {
    ClearConvBackendOverride();
  }
}

TEST_P(AutogradConv2dTest, Winograd3x3FullThreeWayForwardDxDw) {
  const Device dev = GetDevice();
  struct ShapeCase {
    const char *name;
    std::vector<int64_t> in_dims;
    int64_t c_out;
  };
  const std::vector<ShapeCase> shapes = {
      {"even_8x8", {5, 6, 8, 8}, 7},
      {"odd_7x9", {5, 4, 7, 9}, 9},
  };
  const Conv2dParams params{.stride_h = 1,
                            .stride_w = 1,
                            .pad_h = 1,
                            .pad_w = 1,
                            .dilation_h = 1,
                            .dilation_w = 1,
                            .groups = 1};
  const std::vector<std::pair<bool, bool>> grad_modes = {
      {true, true},
      {true, false},
      {false, true},
  };

  for (size_t s_idx = 0; s_idx < shapes.size(); ++s_idx) {
    const auto &sc = shapes[s_idx];
    const std::vector<int64_t> w_dims = {sc.c_out, sc.in_dims[1], 3, 3};
    const std::vector<int64_t> out_dims = {sc.in_dims[0], sc.c_out,
                                           sc.in_dims[2], sc.in_dims[3]};
    const size_t x_cnt = static_cast<size_t>(sc.in_dims[0] * sc.in_dims[1] *
                                             sc.in_dims[2] * sc.in_dims[3]);
    const size_t w_cnt = static_cast<size_t>(sc.c_out * sc.in_dims[1] * 9);
    const size_t y_cnt = static_cast<size_t>(out_dims[0] * out_dims[1] *
                                             out_dims[2] * out_dims[3]);
    const int seed_base = static_cast<int>(101 + s_idx * 23);
    const auto x_vals = MakeValues(x_cnt, 0.45f, 0.03f, seed_base);
    const auto w_vals = MakeValues(w_cnt, 0.25f, -0.02f, seed_base + 5);
    const auto b_vals =
        MakeValues(static_cast<size_t>(sc.c_out), 0.12f, 0.01f, seed_base + 9);
    const auto dy_vals = MakeValues(y_cnt, 0.35f, -0.04f, seed_base + 13);

    for (bool with_bias : {false, true}) {
      std::vector<float> y_ref;
      std::vector<float> dx_ref;
      std::vector<float> dw_ref;
      std::vector<float> db_ref;
      ReferenceConv2d(x_vals, w_vals, with_bias ? &b_vals : nullptr, dy_vals,
                      sc.in_dims, w_dims, params, &y_ref, &dx_ref, &dw_ref,
                      with_bias ? &db_ref : nullptr);

      for (const auto &[req_x, req_w] : grad_modes) {
        const std::string tag =
            std::string(sc.name) + (with_bias ? "_bias" : "_nobias") + "_gx" +
            (req_x ? "1" : "0") + "_gw" + (req_w ? "1" : "0");

        std::vector<float> y_custom;
        std::vector<float> dx_custom;
        std::vector<float> dw_custom;
        std::vector<float> db_custom;
        {
          ScopedConvBackend scope(ConvBackend::kCustom);
          auto x = ToDeviceTensor(x_vals, sc.in_dims, dev, req_x);
          auto w = ToDeviceTensor(w_vals, w_dims, dev, req_w);
          auto dy = ToDeviceTensor(dy_vals, out_dims, dev, false);
          auto fn = std::make_shared<infini_train::autograd::Conv2d>(params);
          std::shared_ptr<Tensor> b = nullptr;
          std::shared_ptr<Tensor> y = nullptr;
          if (with_bias) {
            b = ToDeviceTensor(b_vals, {sc.c_out}, dev, true);
            y = fn->Apply({x, w, b})[0];
          } else {
            y = fn->Apply({x, w})[0];
          }
          y_custom = FromDeviceTensor(y);
          ExpectAllCloseMaxAbs(y_custom, y_ref, 1e-4f, tag + ":ref_y");

          y->Backward(dy);
          if (req_x) {
            ASSERT_NE(x->grad(), nullptr) << tag;
            dx_custom = FromDeviceTensor(x->grad());
            ExpectAllCloseMaxAbs(dx_custom, dx_ref, 1e-4f, tag + ":ref_dx");
          } else {
            EXPECT_EQ(x->grad(), nullptr) << tag;
          }
          if (req_w) {
            ASSERT_NE(w->grad(), nullptr) << tag;
            dw_custom = FromDeviceTensor(w->grad());
            ExpectAllCloseMaxAbs(dw_custom, dw_ref, 1e-4f, tag + ":ref_dw");
          } else {
            EXPECT_EQ(w->grad(), nullptr) << tag;
          }
          if (with_bias) {
            ASSERT_NE(b->grad(), nullptr) << tag;
            db_custom = FromDeviceTensor(b->grad());
            ExpectAllCloseMaxAbs(db_custom, db_ref, 1e-4f, tag + ":ref_db");
          }
        }

        {
          ScopedConvBackend scope(ConvBackend::kIm2ColGemm);
          auto x = ToDeviceTensor(x_vals, sc.in_dims, dev, req_x);
          auto w = ToDeviceTensor(w_vals, w_dims, dev, req_w);
          auto dy = ToDeviceTensor(dy_vals, out_dims, dev, false);
          auto fn = std::make_shared<infini_train::autograd::Conv2d>(params);
          std::shared_ptr<Tensor> b = nullptr;
          std::shared_ptr<Tensor> y = nullptr;
          if (with_bias) {
            b = ToDeviceTensor(b_vals, {sc.c_out}, dev, true);
            y = fn->Apply({x, w, b})[0];
          } else {
            y = fn->Apply({x, w})[0];
          }
          ExpectAllCloseMaxAbs(y_custom, FromDeviceTensor(y), 1e-4f,
                               tag + ":im2col_y");

          y->Backward(dy);
          if (req_x) {
            ASSERT_NE(x->grad(), nullptr) << tag;
            ExpectAllCloseMaxAbs(dx_custom, FromDeviceTensor(x->grad()), 1e-4f,
                                 tag + ":im2col_dx");
          }
          if (req_w) {
            ASSERT_NE(w->grad(), nullptr) << tag;
            ExpectAllCloseMaxAbs(dw_custom, FromDeviceTensor(w->grad()), 1e-4f,
                                 tag + ":im2col_dw");
          }
          if (with_bias) {
            ASSERT_NE(b->grad(), nullptr) << tag;
            ExpectAllCloseMaxAbs(db_custom, FromDeviceTensor(b->grad()), 1e-4f,
                                 tag + ":im2col_db");
          }
        }
      }
    }
  }

  // Multi-chunk Winograd dW check: {12, 64, 128, 128} forces V+Y > 320 MiB
  // (chunk_n = 9 < 12), exercising n0 > 0, beta = 1.0f accumulation.
  // Strictly positive x in [0.07, 0.23], dy in [0.07, 0.23], and w in
  // [0.02, 0.10] eliminate cancellation across up to 196,608 positive spatial
  // products per interior filter weight; omitting chunk 1 (3/12 samples) drops
  // dW by ~25% (rel_l2 ~= 0.25). Both rel_l2 <= 1e-4f and combined
  // |a - b| <= 1e-3f + 1e-4f * |b| are enforced.
  if (dev.IsCUDA()) {
    const std::vector<int64_t> in_dims = {12, 64, 128, 128};
    const std::vector<int64_t> w_dims = {64, 64, 3, 3};
    const size_t x_cnt = static_cast<size_t>(12) * 64 * 128 * 128;
    const size_t w_cnt = static_cast<size_t>(64) * 64 * 9;
    const auto x_vals = MakeValues(x_cnt, 0.08f, 0.15f, 401);
    const auto w_vals = MakeValues(w_cnt, 0.04f, 0.06f, 409);
    const auto dy_vals = MakeValues(x_cnt, 0.08f, 0.15f, 419);

    std::vector<float> y_custom;
    std::vector<float> dx_custom;
    std::vector<float> dw_custom;
    {
      ScopedConvBackend scope(ConvBackend::kCustom);
      auto x = ToDeviceTensor(x_vals, in_dims, dev, true);
      auto w = ToDeviceTensor(w_vals, w_dims, dev, true);
      auto dy = ToDeviceTensor(dy_vals, in_dims, dev, false);
      auto y = std::make_shared<infini_train::autograd::Conv2d>(params)->Apply(
          {x, w})[0];
      y_custom = FromDeviceTensor(y);
      y->Backward(dy);
      ASSERT_NE(x->grad(), nullptr) << "winograd_multichunk:dx";
      ASSERT_NE(w->grad(), nullptr) << "winograd_multichunk:dw";
      dx_custom = FromDeviceTensor(x->grad());
      dw_custom = FromDeviceTensor(w->grad());
    }

    {
      ScopedConvBackend scope(ConvBackend::kIm2ColGemm);
      auto x = ToDeviceTensor(x_vals, in_dims, dev, true);
      auto w = ToDeviceTensor(w_vals, w_dims, dev, true);
      auto dy = ToDeviceTensor(dy_vals, in_dims, dev, false);
      auto y = std::make_shared<infini_train::autograd::Conv2d>(params)->Apply(
          {x, w})[0];
      ExpectRelL2AndCombinedClose(y_custom, FromDeviceTensor(y), 1e-4f, 1e-3f,
                                  1e-4f, "winograd_multichunk:y");
      y->Backward(dy);
      ASSERT_NE(x->grad(), nullptr) << "winograd_multichunk:im2col_dx";
      ASSERT_NE(w->grad(), nullptr) << "winograd_multichunk:im2col_dw";
      ExpectRelL2AndCombinedClose(dx_custom, FromDeviceTensor(x->grad()), 1e-4f,
                                  1e-3f, 1e-4f, "winograd_multichunk:dx");
      ExpectRelL2AndCombinedClose(dw_custom, FromDeviceTensor(w->grad()), 1e-4f,
                                  1e-3f, 1e-4f, "winograd_multichunk:dw");
    }

    // FP16 Winograd Forward + dX + dW parity against kIm2ColGemm.
    {
      const std::vector<int64_t> fp16_in_dims = {4, 8, 9, 7};
      const std::vector<int64_t> fp16_w_dims = {10, 8, 3, 3};
      const std::vector<int64_t> fp16_out_dims = {4, 10, 9, 7};
      const auto hx = MakeValues(4 * 8 * 63, 0.3f, 0.0f, 503);
      const auto hw = MakeValues(10 * 8 * 9, 0.2f, 0.0f, 509);
      const auto hdy = MakeValues(4 * 10 * 63, 0.3f, 0.0f, 521);

      std::vector<float> y_fp16;
      std::vector<float> dx_fp16;
      std::vector<float> dw_fp16;
      {
        ScopedConvBackend scope(ConvBackend::kCustom);
        auto x = std::make_shared<Tensor>(
            ToDeviceTensor(hx, fp16_in_dims, dev, false)
                ->To(DataType::kFLOAT16));
        auto w =
            std::make_shared<Tensor>(ToDeviceTensor(hw, fp16_w_dims, dev, false)
                                         ->To(DataType::kFLOAT16));
        auto dy = std::make_shared<Tensor>(
            ToDeviceTensor(hdy, fp16_out_dims, dev, false)
                ->To(DataType::kFLOAT16));
        x->set_requires_grad(true);
        w->set_requires_grad(true);
        auto y =
            std::make_shared<infini_train::autograd::Conv2d>(params)->Apply(
                {x, w})[0];
        y_fp16 = FromDeviceTensor(
            std::make_shared<Tensor>(y->To(DataType::kFLOAT32)));
        y->Backward(dy);
        ASSERT_NE(x->grad(), nullptr) << "winograd_fp16:dx";
        ASSERT_NE(w->grad(), nullptr) << "winograd_fp16:dw";
        dx_fp16 = FromDeviceTensor(
            std::make_shared<Tensor>(x->grad()->To(DataType::kFLOAT32)));
        dw_fp16 = FromDeviceTensor(
            std::make_shared<Tensor>(w->grad()->To(DataType::kFLOAT32)));
      }

      {
        ScopedConvBackend scope(ConvBackend::kIm2ColGemm);
        auto x = std::make_shared<Tensor>(
            ToDeviceTensor(hx, fp16_in_dims, dev, false)
                ->To(DataType::kFLOAT16));
        auto w =
            std::make_shared<Tensor>(ToDeviceTensor(hw, fp16_w_dims, dev, false)
                                         ->To(DataType::kFLOAT16));
        auto dy = std::make_shared<Tensor>(
            ToDeviceTensor(hdy, fp16_out_dims, dev, false)
                ->To(DataType::kFLOAT16));
        x->set_requires_grad(true);
        w->set_requires_grad(true);
        auto y =
            std::make_shared<infini_train::autograd::Conv2d>(params)->Apply(
                {x, w})[0];
        ExpectRelL2Close(y_fp16,
                         FromDeviceTensor(std::make_shared<Tensor>(
                             y->To(DataType::kFLOAT32))),
                         1e-2f, "winograd_fp16:y");
        y->Backward(dy);
        ASSERT_NE(x->grad(), nullptr) << "winograd_fp16:im2col_dx";
        ASSERT_NE(w->grad(), nullptr) << "winograd_fp16:im2col_dw";
        ExpectRelL2Close(dx_fp16,
                         FromDeviceTensor(std::make_shared<Tensor>(
                             x->grad()->To(DataType::kFLOAT32))),
                         1e-2f, "winograd_fp16:dx");
        ExpectRelL2Close(dw_fp16,
                         FromDeviceTensor(std::make_shared<Tensor>(
                             w->grad()->To(DataType::kFLOAT32))),
                         1e-2f, "winograd_fp16:dw");
      }
    }
  }
}

TEST_P(AutogradConv2dTest, AutoBackendDepthwise3x3ParityAndBnInteraction) {
  const Device dev = GetDevice();
  if (!dev.IsCUDA()) {
    GTEST_SKIP() << "CUDA-only kAuto depthwise 3x3 parity test";
  }

  ScopedEnvVar tf32_scope("INFINITRAIN_ALLOW_TF32", "0");
  ScopedEnvVar det_scope("INFINITRAIN_DETERMINISTIC", nullptr);
  ScopedEnvVar clear_bn("INFINITRAIN_CUDNN_BN", nullptr);
  ScopedEnvVar clear_bn_persist("INFINITRAIN_CUDNN_BN_PERSISTENT", nullptr);
  ScopedEnvVar fwd_algo_scope("INFINITRAIN_CUDNN_FWD_ALGO", nullptr);
  ScopedEnvVar bwd_data_algo_scope("INFINITRAIN_CUDNN_BWD_DATA_ALGO", nullptr);
  ScopedEnvVar bwd_filter_algo_scope("INFINITRAIN_CUDNN_BWD_FILTER_ALGO",
                                     nullptr);

  std::vector<ConvBackend> backends = {
      ConvBackend::kAuto,
      ConvBackend::kCustom,
      ConvBackend::kIm2ColGemm,
  };
  if (IsCudnnAvailable()) {
    backends.push_back(ConvBackend::kCudnn);
  }

  for (int64_t stride : {int64_t{1}, int64_t{2}}) {
    const std::vector<int64_t> in_dims = {3, 8, 9, 7};
    const std::vector<int64_t> w_dims = {8, 1, 3, 3};
    const Conv2dParams params{
        .stride_h = stride,
        .stride_w = stride,
        .pad_h = 1,
        .pad_w = 1,
        .dilation_h = 1,
        .dilation_w = 1,
        .groups = 8,
    };
    const int64_t out_h = (in_dims[2] + 2 - 3) / stride + 1;
    const int64_t out_w = (in_dims[3] + 2 - 3) / stride + 1;
    const std::vector<int64_t> out_dims = {in_dims[0], 8, out_h, out_w};
    const int seed = static_cast<int>(211 + stride * 13);
    const auto x_vals = MakeValues(3 * 8 * 9 * 7, 0.5f, 0.02f, seed);
    const auto w_vals = MakeValues(8 * 9, 0.3f, -0.01f, seed + 3);
    const auto b_vals = MakeValues(8, 0.1f, 0.02f, seed + 5);
    const auto dy_vals = MakeValues(static_cast<size_t>(3 * 8 * out_h * out_w),
                                    0.4f, -0.03f, seed + 7);

    std::vector<float> y_ref;
    std::vector<float> dx_ref;
    std::vector<float> dw_ref;
    std::vector<float> db_ref;
    ReferenceConv2d(x_vals, w_vals, &b_vals, dy_vals, in_dims, w_dims, params,
                    &y_ref, &dx_ref, &dw_ref, &db_ref);

    for (ConvBackend backend : backends) {
      ScopedConvBackend backend_scope(backend);
      const auto stats_before = GetConv2dDebugStats();
      auto x = ToDeviceTensor(x_vals, in_dims, dev, true);
      auto w = ToDeviceTensor(w_vals, w_dims, dev, true);
      auto b = ToDeviceTensor(b_vals, {8}, dev, true);
      auto dy = ToDeviceTensor(dy_vals, out_dims, dev, false);
      auto y = std::make_shared<infini_train::autograd::Conv2d>(params)->Apply(
          {x, w, b})[0];
      const std::string tag = "dw3x3_s" + std::to_string(stride) + "_b" +
                              std::to_string(static_cast<int>(backend));
      ExpectAllCloseMaxAbs(FromDeviceTensor(y), y_ref, 1e-4f, tag + ":y");
      y->Backward(dy);
      const auto stats_after = GetConv2dDebugStats();
      if (IsCudnnAvailable()) {
        const int64_t expected_inc = (backend == ConvBackend::kAuto) ? 1 : 0;
        EXPECT_EQ(std::get<0>(stats_after) - std::get<0>(stats_before),
                  expected_inc)
            << tag << ":auto_dw_fwd";
        EXPECT_EQ(std::get<1>(stats_after) - std::get<1>(stats_before),
                  expected_inc)
            << tag << ":auto_dw_bwd";
      }
      ASSERT_NE(x->grad(), nullptr) << tag;
      ASSERT_NE(w->grad(), nullptr) << tag;
      ASSERT_NE(b->grad(), nullptr) << tag;
      ExpectAllCloseMaxAbs(FromDeviceTensor(x->grad()), dx_ref, 1e-4f,
                           tag + ":dx");
      ExpectAllCloseMaxAbs(FromDeviceTensor(w->grad()), dw_ref, 1e-4f,
                           tag + ":dw");
      ExpectAllCloseMaxAbs(FromDeviceTensor(b->grad()), db_ref, 1e-4f,
                           tag + ":db");
    }
  }

  // Verify nn::Conv2d(depthwise 3x3) -> nn::BatchNorm2d works cleanly under
  // ConvBackend::kAuto in training mode and keeps cuDNN BN active.
  {
    ScopedConvBackend backend_scope(ConvBackend::kAuto);
    infini_train::nn::Conv2d dw_conv(8, 8, 3, 1, 1, 1, 8, false, dev);
    infini_train::nn::BatchNorm2d bn(8, 1e-5f, 0.1f, true, true, dev);
    const std::vector<int64_t> dims = {3, 8, 9, 7};
    auto x = ToDeviceTensor(MakeValues(3 * 8 * 63, 0.5f, 0.0f, 601), dims, dev,
                            true);
    auto dy = ToDeviceTensor(MakeValues(3 * 8 * 63, 0.4f, 0.0f, 607), dims, dev,
                             false);
    auto h = dw_conv({x})[0];
    auto y = bn({h})[0];
    ASSERT_EQ(y->Dims(), dims);
    for (float v : FromDeviceTensor(y)) {
      ASSERT_TRUE(std::isfinite(v));
    }
    if (IsCudnnAvailable()) {
      auto bn_w = ToDeviceTensor(std::vector<float>(8, 1.0f), {8}, dev, false);
      auto bn_b = ToDeviceTensor(std::vector<float>(8, 0.0f), {8}, dev, false);
      auto rm = ToDeviceTensor(std::vector<float>(8, 0.0f), {8}, dev, false);
      auto rv = ToDeviceTensor(std::vector<float>(8, 1.0f), {8}, dev, false);
      using BnRet = std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                               std::shared_ptr<Tensor>, int>;
      auto [bn_out, save_mean, save_invstd, bn_fwd_mode] =
          infini_train::Dispatcher::Instance()
              .Call<BnRet, std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                    std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                    std::shared_ptr<Tensor>, bool, float, float>(
                  {Device::DeviceType::kCUDA, "BatchNorm2dForward"}, h, bn_w,
                  bn_b, rm, rv, true, 0.1f, 1e-5f);
      (void)bn_out;
      EXPECT_GE(bn_fwd_mode, 1);
      const auto bn_bwd_res =
          infini_train::Dispatcher::Instance()
              .Call<BnRet, std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                    std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                    std::shared_ptr<Tensor>, bool, bool, bool, bool, float,
                    int>({Device::DeviceType::kCUDA, "BatchNorm2dBackward"}, h,
                         dy, bn_w, save_mean, save_invstd, true, true, true,
                         true, 1e-5f, bn_fwd_mode);
      EXPECT_EQ(std::get<3>(bn_bwd_res), bn_fwd_mode);
      EXPECT_GE(std::get<3>(bn_bwd_res), 1);
    }
    y->Backward(dy);
    ASSERT_NE(x->grad(), nullptr);
    for (const auto &p : dw_conv.Parameters()) {
      ASSERT_NE(p->grad(), nullptr);
      for (float v : FromDeviceTensor(p->grad())) {
        ASSERT_TRUE(std::isfinite(v));
      }
    }
    for (const auto &p : bn.Parameters()) {
      ASSERT_NE(p->grad(), nullptr);
      for (float v : FromDeviceTensor(p->grad())) {
        ASSERT_TRUE(std::isfinite(v));
      }
    }
  }
}

TEST_P(AutogradConv2dTest, CudnnBenchmarkAutotunerParity) {
  const Device dev = GetDevice();
  if (!dev.IsCUDA() || !IsCudnnAvailable()) {
    GTEST_SKIP() << "Requires CUDA with cuDNN";
  }

  infini_train::Dispatcher::Instance().Call<void>(
      {Device::DeviceType::kCUDA, "Conv2dResetPlanCacheForTest"});

  ScopedConvBackend backend_scope(ConvBackend::kCudnn);
  ScopedEnvVar tf32_scope("INFINITRAIN_ALLOW_TF32", "0");
  ScopedEnvVar fwd_algo_scope("INFINITRAIN_CUDNN_FWD_ALGO", nullptr);
  ScopedEnvVar bwd_data_algo_scope("INFINITRAIN_CUDNN_BWD_DATA_ALGO", nullptr);
  ScopedEnvVar bwd_filter_algo_scope("INFINITRAIN_CUDNN_BWD_FILTER_ALGO",
                                     nullptr);

  const Conv2dParams params{
      .stride_h = 1,
      .stride_w = 1,
      .pad_h = 1,
      .pad_w = 1,
      .dilation_h = 1,
      .dilation_w = 1,
      .groups = 1,
  };
  struct ModeCase {
    const char *det_val;
    const char *bench_val;
    int64_t spatial;
    int64_t expected_findex_delta;
    bool check_second_step_cache;
  };
  const std::vector<ModeCase> modes = {
      {"0", "1", 9, 3, true},
      {"0", "0", 11, 0, false},
      {"1", "1", 13, 3, false},
  };
  for (size_t idx = 0; idx < modes.size(); ++idx) {
    const auto &mc = modes[idx];
    const std::vector<int64_t> in_dims = {3, 4, mc.spatial, mc.spatial};
    const std::vector<int64_t> w_dims = {6, 4, 3, 3};
    const std::vector<int64_t> out_dims = {3, 6, mc.spatial, mc.spatial};
    const size_t hw = static_cast<size_t>(mc.spatial * mc.spatial);
    const int seed = static_cast<int>(307 + idx * 31);
    const auto x_vals = MakeValues(3 * 4 * hw, 0.5f, 0.04f, seed);
    const auto w_vals = MakeValues(6 * 4 * 9, 0.25f, -0.02f, seed + 4);
    const auto b_vals = MakeValues(6, 0.1f, 0.0f, seed + 6);
    const auto dy_vals = MakeValues(3 * 6 * hw, 0.4f, -0.03f, seed + 10);

    std::vector<float> y_ref;
    std::vector<float> dx_ref;
    std::vector<float> dw_ref;
    std::vector<float> db_ref;
    ReferenceConv2d(x_vals, w_vals, &b_vals, dy_vals, in_dims, w_dims, params,
                    &y_ref, &dx_ref, &dw_ref, &db_ref);

    ScopedEnvVar det_scope("INFINITRAIN_DETERMINISTIC", mc.det_val);
    ScopedEnvVar bench_scope("INFINITRAIN_CUDNN_BENCHMARK", mc.bench_val);
    const int steps = mc.check_second_step_cache ? 2 : 1;
    for (int step = 0; step < steps; ++step) {
      const auto stats_before = GetConv2dDebugStats();
      auto x = ToDeviceTensor(x_vals, in_dims, dev, true);
      auto w = ToDeviceTensor(w_vals, w_dims, dev, true);
      auto b = ToDeviceTensor(b_vals, {6}, dev, true);
      auto dy = ToDeviceTensor(dy_vals, out_dims, dev, false);
      auto y = std::make_shared<infini_train::autograd::Conv2d>(params)->Apply(
          {x, w, b})[0];
      const std::string tag = std::string("cudnn_det") + mc.det_val + "_bench" +
                              mc.bench_val + "_s" + std::to_string(step);
      ExpectAllCloseMaxAbs(FromDeviceTensor(y), y_ref, 1e-4f, tag + ":y");
      y->Backward(dy);
      const auto stats_after = GetConv2dDebugStats();
      if (step == 0) {
        EXPECT_EQ(std::get<2>(stats_after) - std::get<2>(stats_before),
                  mc.expected_findex_delta)
            << tag << ":findex_calls";
      } else {
        EXPECT_EQ(std::get<2>(stats_after) - std::get<2>(stats_before), 0)
            << tag << ":findex_calls_cached";
        EXPECT_EQ(std::get<3>(stats_after) - std::get<3>(stats_before), 3)
            << tag << ":plan_cache_hits";
      }
      ASSERT_NE(x->grad(), nullptr) << tag;
      ASSERT_NE(w->grad(), nullptr) << tag;
      ASSERT_NE(b->grad(), nullptr) << tag;
      ExpectAllCloseMaxAbs(FromDeviceTensor(x->grad()), dx_ref, 1e-4f,
                           tag + ":dx");
      ExpectAllCloseMaxAbs(FromDeviceTensor(w->grad()), dw_ref, 1e-4f,
                           tag + ":dw");
      ExpectAllCloseMaxAbs(FromDeviceTensor(b->grad()), db_ref, 1e-4f,
                           tag + ":db");
    }
  }

  // Same-shape preferred-algorithm transition check on the already-warmed 9x9
  // shape: setting INFINITRAIN_CUDNN_FWD_ALGO=1 must miss the pref_fwd=-1
  // cached plan, and clearing it must hit the original pref_fwd=-1 plan again.
  {
    const std::vector<int64_t> in_dims = {3, 4, 9, 9};
    const std::vector<int64_t> w_dims = {6, 4, 3, 3};
    const std::vector<int64_t> out_dims = {3, 6, 9, 9};
    const size_t hw = 81;
    const auto x_vals = MakeValues(3 * 4 * hw, 0.5f, 0.04f, 307);
    const auto w_vals = MakeValues(6 * 4 * 9, 0.25f, -0.02f, 311);
    const auto b_vals = MakeValues(6, 0.1f, 0.0f, 313);
    const auto dy_vals = MakeValues(3 * 6 * hw, 0.4f, -0.03f, 317);

    std::vector<float> y_ref;
    std::vector<float> dx_ref;
    std::vector<float> dw_ref;
    std::vector<float> db_ref;
    ReferenceConv2d(x_vals, w_vals, &b_vals, dy_vals, in_dims, w_dims, params,
                    &y_ref, &dx_ref, &dw_ref, &db_ref);

    ScopedEnvVar det_scope("INFINITRAIN_DETERMINISTIC", "0");
    ScopedEnvVar bench_scope("INFINITRAIN_CUDNN_BENCHMARK", "1");
    {
      ScopedEnvVar pref_fwd_override("INFINITRAIN_CUDNN_FWD_ALGO", "1");
      const auto stats_before = GetConv2dDebugStats();
      auto x = ToDeviceTensor(x_vals, in_dims, dev, true);
      auto w = ToDeviceTensor(w_vals, w_dims, dev, true);
      auto b = ToDeviceTensor(b_vals, {6}, dev, true);
      auto dy = ToDeviceTensor(dy_vals, out_dims, dev, false);
      auto y = std::make_shared<infini_train::autograd::Conv2d>(params)->Apply(
          {x, w, b})[0];
      ExpectAllCloseMaxAbs(FromDeviceTensor(y), y_ref, 1e-4f,
                           "cudnn_pref_fwd1:y");
      y->Backward(dy);
      const auto stats_after = GetConv2dDebugStats();
      EXPECT_EQ(std::get<3>(stats_after) - std::get<3>(stats_before), 0)
          << "cudnn_pref_fwd1:plan_cache_hits";
      ExpectAllCloseMaxAbs(FromDeviceTensor(x->grad()), dx_ref, 1e-4f,
                           "cudnn_pref_fwd1:dx");
      ExpectAllCloseMaxAbs(FromDeviceTensor(w->grad()), dw_ref, 1e-4f,
                           "cudnn_pref_fwd1:dw");
      ExpectAllCloseMaxAbs(FromDeviceTensor(b->grad()), db_ref, 1e-4f,
                           "cudnn_pref_fwd1:db");
    }
    {
      const auto stats_before = GetConv2dDebugStats();
      auto x = ToDeviceTensor(x_vals, in_dims, dev, true);
      auto w = ToDeviceTensor(w_vals, w_dims, dev, true);
      auto b = ToDeviceTensor(b_vals, {6}, dev, true);
      auto dy = ToDeviceTensor(dy_vals, out_dims, dev, false);
      auto y = std::make_shared<infini_train::autograd::Conv2d>(params)->Apply(
          {x, w, b})[0];
      ExpectAllCloseMaxAbs(FromDeviceTensor(y), y_ref, 1e-4f,
                           "cudnn_pref_restored:y");
      y->Backward(dy);
      const auto stats_after = GetConv2dDebugStats();
      EXPECT_EQ(std::get<2>(stats_after) - std::get<2>(stats_before), 0)
          << "cudnn_pref_restored:findex_calls";
      EXPECT_EQ(std::get<3>(stats_after) - std::get<3>(stats_before), 3)
          << "cudnn_pref_restored:plan_cache_hits";
      ExpectAllCloseMaxAbs(FromDeviceTensor(x->grad()), dx_ref, 1e-4f,
                           "cudnn_pref_restored:dx");
      ExpectAllCloseMaxAbs(FromDeviceTensor(w->grad()), dw_ref, 1e-4f,
                           "cudnn_pref_restored:dw");
      ExpectAllCloseMaxAbs(FromDeviceTensor(b->grad()), db_ref, 1e-4f,
                           "cudnn_pref_restored:db");
    }
  }
}

}  // namespace

INFINI_TRAIN_REGISTER_TEST(AutogradConv2dTest);
