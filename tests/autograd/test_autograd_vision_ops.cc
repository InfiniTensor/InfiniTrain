#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <memory>
#include <ostream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "glog/logging.h"
#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/conv.h"
#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/loss.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/autograd/pooling.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace {

using infini_train::AutocastGuard;
using infini_train::Conv2dParams;
using infini_train::ConvBackend;
using infini_train::DataType;
using infini_train::Device;
using infini_train::IsCudnnAvailable;
using infini_train::Pool2dParams;
using infini_train::SetConvBackend;
using infini_train::Tensor;

struct ConvBackendScope {
  bool had_override;
  ConvBackend prev;
  explicit ConvBackendScope(ConvBackend next)
      : had_override(infini_train::HasConvBackendOverride()),
        prev(infini_train::GetConvBackend()) {
    SetConvBackend(next);
  }
  ~ConvBackendScope() {
    if (had_override) {
      SetConvBackend(prev);
    } else {
      infini_train::ClearConvBackendOverride();
    }
  }
};

struct ScopedUnsetEnv {
  std::string name;
  bool had_value = false;
  std::string prev_value;

  explicit ScopedUnsetEnv(const char *env_name) : name(env_name) {
    const char *prev = std::getenv(name.c_str());
    if (prev != nullptr) {
      had_value = true;
      prev_value = prev;
    }
#ifdef _WIN32
    CHECK_EQ(_putenv_s(name.c_str(), ""), 0);
#else
    CHECK_EQ(unsetenv(name.c_str()), 0);
#endif
  }

  ~ScopedUnsetEnv() {
#ifdef _WIN32
    CHECK_EQ(_putenv_s(name.c_str(), had_value ? prev_value.c_str() : ""), 0);
#else
    if (had_value) {
      CHECK_EQ(setenv(name.c_str(), prev_value.c_str(), 1), 0);
    } else {
      CHECK_EQ(unsetenv(name.c_str()), 0);
    }
#endif
  }

  ScopedUnsetEnv(const ScopedUnsetEnv &) = delete;
  ScopedUnsetEnv &operator=(const ScopedUnsetEnv &) = delete;
};

struct ScopedSetEnv {
  std::string name;
  bool had_value = false;
  std::string prev_value;

  ScopedSetEnv(const char *env_name, const char *value) : name(env_name) {
    const char *prev = std::getenv(name.c_str());
    if (prev != nullptr) {
      had_value = true;
      prev_value = prev;
    }
#ifdef _WIN32
    CHECK_EQ(_putenv_s(name.c_str(), value), 0);
#else
    CHECK_EQ(setenv(name.c_str(), value, 1), 0);
#endif
  }

  ~ScopedSetEnv() {
#ifdef _WIN32
    CHECK_EQ(_putenv_s(name.c_str(), had_value ? prev_value.c_str() : ""), 0);
#else
    if (had_value) {
      CHECK_EQ(setenv(name.c_str(), prev_value.c_str(), 1), 0);
    } else {
      CHECK_EQ(unsetenv(name.c_str()), 0);
    }
#endif
  }

  ScopedSetEnv(const ScopedSetEnv &) = delete;
  ScopedSetEnv &operator=(const ScopedSetEnv &) = delete;
};

struct ScopedThreadsafeDeathTest {
  std::string prev_style;

  ScopedThreadsafeDeathTest() : prev_style(GTEST_FLAG_GET(death_test_style)) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
  }

  ~ScopedThreadsafeDeathTest() { GTEST_FLAG_SET(death_test_style, prev_style); }

  ScopedThreadsafeDeathTest(const ScopedThreadsafeDeathTest &) = delete;
  ScopedThreadsafeDeathTest &operator=(const ScopedThreadsafeDeathTest &) =
      delete;
};

std::vector<float> MakeDeterministicValues(size_t count, float scale = 0.5f,
                                           float shift = 0.0f,
                                           int seed_offset = 1) {
  std::vector<float> out(count);
  for (size_t i = 0; i < count; ++i) {
    const double angle =
        static_cast<double>(i + 1) * 1.37 + static_cast<double>(seed_offset);
    out[i] = static_cast<float>(std::sin(angle) * scale + shift);
  }
  return out;
}

std::shared_ptr<Tensor> MakeTensorF32(const std::vector<float> &vals,
                                      const std::vector<int64_t> &dims,
                                      Device device,
                                      bool requires_grad = false) {
  auto t =
      std::make_shared<Tensor>(vals.data(), dims, DataType::kFLOAT32, device);
  infini_train::core::GetDeviceGuardImpl(device.type())
      ->SynchronizeDevice(device);
  t->set_requires_grad(requires_grad);
  return t;
}

std::vector<float> ReadTensorF32(const std::shared_ptr<Tensor> &t) {
  CHECK_NE(t, nullptr);
  CHECK_EQ(static_cast<int>(t->Dtype()), static_cast<int>(DataType::kFLOAT32))
      << "ReadTensorF32 requires kFLOAT32 tensor";
  auto cpu_t = t->To(Device());
  const Device src_dev = t->GetDevice();
  infini_train::core::GetDeviceGuardImpl(src_dev.type())
      ->SynchronizeDevice(src_dev);
  const float *ptr = static_cast<const float *>(cpu_t.DataPtr());
  return std::vector<float>(ptr, ptr + cpu_t.NumElements());
}

void ExpectMaxAbsLe(const std::vector<float> &actual,
                    const std::vector<float> &expected, float tol) {
  ASSERT_EQ(actual.size(), expected.size());
  float max_abs = 0.0f;
  for (size_t i = 0; i < actual.size(); ++i) {
    const float diff = std::fabs(actual[i] - expected[i]);
    max_abs = std::max(max_abs, diff);
    EXPECT_LE(diff, tol) << "Mismatch at index " << i
                         << ": actual=" << actual[i]
                         << ", expected=" << expected[i];
  }
  EXPECT_LE(max_abs, tol);
}

void ExpectRelL2AndMaxAbsLe(const std::vector<float> &actual,
                            const std::vector<float> &expected,
                            float rel_l2_tol, float max_abs_tol) {
  ASSERT_EQ(actual.size(), expected.size());
  double diff_sq = 0.0;
  double ref_sq = 0.0;
  float max_abs = 0.0f;
  for (size_t i = 0; i < actual.size(); ++i) {
    const double diff =
        static_cast<double>(actual[i]) - static_cast<double>(expected[i]);
    const double ref = static_cast<double>(expected[i]);
    diff_sq += diff * diff;
    ref_sq += ref * ref;
    max_abs = std::max(max_abs, static_cast<float>(std::fabs(diff)));
  }
  const double rel_l2 = std::sqrt(diff_sq) / std::max(std::sqrt(ref_sq), 1e-12);
  EXPECT_LE(rel_l2, static_cast<double>(rel_l2_tol));
  EXPECT_LE(max_abs, max_abs_tol);
}

void ReadGradF32Checked(const std::shared_ptr<Tensor> &param,
                        std::vector<float> *out) {
  ASSERT_NE(param, nullptr);
  ASSERT_NE(param->grad(), nullptr);
  ASSERT_EQ(param->grad()->Dtype(), DataType::kFLOAT32);
  *out = ReadTensorF32(param->grad());
}

void ExpectGradF32AndFinite(const std::shared_ptr<Tensor> &param) {
  std::vector<float> vals;
  ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(param, &vals));
  ASSERT_FALSE(vals.empty());
  double sq_norm = 0.0;
  for (size_t i = 0; i < vals.size(); ++i) {
    ASSERT_TRUE(std::isfinite(vals[i])) << "Non-finite grad at index " << i;
    sq_norm += static_cast<double>(vals[i]) * static_cast<double>(vals[i]);
  }
  EXPECT_GT(sq_norm, 0.0);
}

void RefConv2dForwardBackward(
    const std::vector<float> &x, const std::vector<float> &w,
    const std::vector<float> *b, const std::vector<float> &dy,
    const std::vector<int64_t> &in_dims, const std::vector<int64_t> &w_dims,
    Conv2dParams p, std::vector<float> *y_out, std::vector<float> *dx_out,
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
  if (db_out != nullptr) {
    db_out->assign(static_cast<size_t>(c_out), 0.0f);
  }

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
            if (db_out != nullptr) {
              (*db_out)[co] = static_cast<float>(
                  static_cast<double>((*db_out)[co]) + dy_val);
            }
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
                  (*dx_out)[in_idx] = static_cast<float>(
                      static_cast<double>((*dx_out)[in_idx]) +
                      dy_val * static_cast<double>(w[w_idx]));
                  (*dw_out)[w_idx] = static_cast<float>(
                      static_cast<double>((*dw_out)[w_idx]) +
                      dy_val * static_cast<double>(x[in_idx]));
                }
              }
            }
            (*y_out)[out_idx] = static_cast<float>(acc);
          }
        }
      }
    }
  }
}

void RefBatchNorm2dForwardBackward(
    const std::vector<float> &x, const std::vector<float> *w,
    const std::vector<float> *b, const std::vector<float> *rm_in,
    const std::vector<float> *rv_in, const std::vector<float> &dy,
    const std::vector<int64_t> &dims, bool training, float momentum, float eps,
    std::vector<float> *y_out, std::vector<float> *dx_out,
    std::vector<float> *dw_out, std::vector<float> *db_out,
    std::vector<float> *rm_out, std::vector<float> *rv_out) {
  const int64_t n_batch = dims[0];
  const int64_t channels = dims[1];
  const int64_t hw = dims[2] * dims[3];
  const int64_t m_count = n_batch * hw;

  y_out->assign(x.size(), 0.0f);
  dx_out->assign(x.size(), 0.0f);
  if (dw_out != nullptr) {
    dw_out->assign(static_cast<size_t>(channels), 0.0f);
  }
  if (db_out != nullptr) {
    db_out->assign(static_cast<size_t>(channels), 0.0f);
  }
  if (rm_out != nullptr && rm_in != nullptr) {
    *rm_out = *rm_in;
  }
  if (rv_out != nullptr && rv_in != nullptr) {
    *rv_out = *rv_in;
  }

  for (int64_t c = 0; c < channels; ++c) {
    double mean = 0.0;
    double invstd = 1.0;
    if (training) {
      double sum = 0.0;
      for (int64_t n = 0; n < n_batch; ++n) {
        for (int64_t s = 0; s < hw; ++s) {
          sum += static_cast<double>(x[(n * channels + c) * hw + s]);
        }
      }
      mean = sum / static_cast<double>(m_count);
      double sq_sum = 0.0;
      for (int64_t n = 0; n < n_batch; ++n) {
        for (int64_t s = 0; s < hw; ++s) {
          const double d =
              static_cast<double>(x[(n * channels + c) * hw + s]) - mean;
          sq_sum += d * d;
        }
      }
      const double var_biased = sq_sum / static_cast<double>(m_count);
      invstd = 1.0 / std::sqrt(var_biased + static_cast<double>(eps));
      if (rm_out != nullptr && rv_out != nullptr && rm_in != nullptr &&
          rv_in != nullptr) {
        const double mom = static_cast<double>(momentum);
        const double var_unbiased =
            (m_count > 1) ? (sq_sum / static_cast<double>(m_count - 1))
                          : var_biased;
        (*rm_out)[c] = static_cast<float>(
            (1.0 - mom) * static_cast<double>((*rm_in)[c]) + mom * mean);
        (*rv_out)[c] =
            static_cast<float>((1.0 - mom) * static_cast<double>((*rv_in)[c]) +
                               mom * var_unbiased);
      }
    } else {
      mean = static_cast<double>((*rm_in)[c]);
      invstd = 1.0 / std::sqrt(static_cast<double>((*rv_in)[c]) +
                               static_cast<double>(eps));
    }

    const double gamma = (w != nullptr) ? static_cast<double>((*w)[c]) : 1.0;
    const double beta = (b != nullptr) ? static_cast<double>((*b)[c]) : 0.0;
    double sum_dy = 0.0;
    double dot_p = 0.0;
    for (int64_t n = 0; n < n_batch; ++n) {
      for (int64_t s = 0; s < hw; ++s) {
        const int64_t idx = (n * channels + c) * hw + s;
        const double xv = static_cast<double>(x[idx]);
        const double dyv = static_cast<double>(dy[idx]);
        (*y_out)[idx] = static_cast<float>((xv - mean) * invstd * gamma + beta);
        sum_dy += dyv;
        dot_p += dyv * (xv - mean);
      }
    }
    if (dw_out != nullptr) {
      (*dw_out)[c] = static_cast<float>(dot_p * invstd);
    }
    if (db_out != nullptr) {
      (*db_out)[c] = static_cast<float>(sum_dy);
    }
    const double scale = gamma * invstd;
    if (training) {
      const double inv_m = 1.0 / static_cast<double>(m_count);
      const double k_coeff = dot_p * invstd * invstd * inv_m;
      const double grad_mean = sum_dy * inv_m;
      for (int64_t n = 0; n < n_batch; ++n) {
        for (int64_t s = 0; s < hw; ++s) {
          const int64_t idx = (n * channels + c) * hw + s;
          const double xv = static_cast<double>(x[idx]);
          const double dyv = static_cast<double>(dy[idx]);
          (*dx_out)[idx] = static_cast<float>(
              (dyv - grad_mean - (xv - mean) * k_coeff) * scale);
        }
      }
    } else {
      for (int64_t n = 0; n < n_batch; ++n) {
        for (int64_t s = 0; s < hw; ++s) {
          const int64_t idx = (n * channels + c) * hw + s;
          (*dx_out)[idx] =
              static_cast<float>(static_cast<double>(dy[idx]) * scale);
        }
      }
    }
  }
}

class AutogradVisionOpsTest : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradVisionOpsTest, Conv2dStandardStridedAndLeafInputPruning) {
  const Device dev = GetDevice();
  const std::vector<int64_t> in_dims = {2, 3, 6, 6};
  const std::vector<int64_t> w_dims = {4, 3, 3, 3};
  const Conv2dParams p{
      .stride_h = 2, .stride_w = 2, .pad_h = 1, .pad_w = 1, .groups = 1};
  const std::vector<int64_t> out_dims = {2, 4, 3, 3};

  auto x_vals = MakeDeterministicValues(2 * 3 * 6 * 6, 0.7f, 0.1f, 3);
  auto w_vals = MakeDeterministicValues(4 * 3 * 3 * 3, 0.4f, -0.05f, 7);
  auto b_vals = MakeDeterministicValues(4, 0.2f, 0.05f, 11);
  auto dy_vals = MakeDeterministicValues(2 * 4 * 3 * 3, 0.6f, -0.1f, 13);

  std::vector<float> y_ref;
  std::vector<float> dx_ref;
  std::vector<float> dw_ref;
  std::vector<float> db_ref;
  RefConv2dForwardBackward(x_vals, w_vals, &b_vals, dy_vals, in_dims, w_dims, p,
                           &y_ref, &dx_ref, &dw_ref, &db_ref);

  auto x = MakeTensorF32(x_vals, in_dims, dev, /*requires_grad=*/true);
  auto w = MakeTensorF32(w_vals, w_dims, dev, /*requires_grad=*/true);
  auto b = MakeTensorF32(b_vals, {4}, dev, /*requires_grad=*/true);
  auto dy = MakeTensorF32(dy_vals, out_dims, dev, /*requires_grad=*/false);

  auto y =
      std::make_shared<infini_train::autograd::Conv2d>(p)->Apply({x, w, b})[0];
  ASSERT_EQ(y->Dims(), out_dims);
  ExpectMaxAbsLe(ReadTensorF32(y), y_ref, 1e-5f);

  y->Backward(dy);
  ASSERT_NE(x->grad(), nullptr);
  ASSERT_NE(w->grad(), nullptr);
  ASSERT_NE(b->grad(), nullptr);
  ExpectMaxAbsLe(ReadTensorF32(x->grad()), dx_ref, 1e-5f);
  ExpectMaxAbsLe(ReadTensorF32(w->grad()), dw_ref, 1e-5f);
  ExpectMaxAbsLe(ReadTensorF32(b->grad()), db_ref, 1e-5f);

  // Verify conv1 image path where input has requires_grad=false and no bias.
  auto x_no_grad = MakeTensorF32(x_vals, in_dims, dev, /*requires_grad=*/false);
  auto w2 = MakeTensorF32(w_vals, w_dims, dev, /*requires_grad=*/true);
  auto y2 = std::make_shared<infini_train::autograd::Conv2d>(p)->Apply(
      {x_no_grad, w2})[0];
  y2->Backward(dy);
  EXPECT_EQ(x_no_grad->grad(), nullptr);
  ASSERT_NE(w2->grad(), nullptr);
  ExpectMaxAbsLe(ReadTensorF32(w2->grad()), dw_ref, 1e-5f);
}

TEST_P(AutogradVisionOpsTest, Conv2dPointwiseBatch1AndGroupedAndDepthwise) {
  const Device dev = GetDevice();

  // 1. Pointwise 1x1 with batch_size = 1 (exercises batch_count=1 guard).
  {
    const std::vector<int64_t> in_dims = {1, 4, 5, 5};
    const std::vector<int64_t> w_dims = {6, 4, 1, 1};
    const Conv2dParams p{.stride_h = 1, .stride_w = 1, .pad_h = 0, .pad_w = 0};
    const std::vector<int64_t> out_dims = {1, 6, 5, 5};

    auto x_vals = MakeDeterministicValues(100, 0.8f, 0.0f, 17);
    auto w_vals = MakeDeterministicValues(24, 0.5f, 0.0f, 19);
    auto dy_vals = MakeDeterministicValues(150, 0.4f, 0.0f, 23);

    std::vector<float> y_ref;
    std::vector<float> dx_ref;
    std::vector<float> dw_ref;
    RefConv2dForwardBackward(x_vals, w_vals, nullptr, dy_vals, in_dims, w_dims,
                             p, &y_ref, &dx_ref, &dw_ref, nullptr);

    auto x = MakeTensorF32(x_vals, in_dims, dev, true);
    auto w = MakeTensorF32(w_vals, w_dims, dev, true);
    auto dy = MakeTensorF32(dy_vals, out_dims, dev, false);
    auto y =
        std::make_shared<infini_train::autograd::Conv2d>(p)->Apply({x, w})[0];
    ExpectMaxAbsLe(ReadTensorF32(y), y_ref, 1e-5f);
    y->Backward(dy);
    ExpectMaxAbsLe(ReadTensorF32(x->grad()), dx_ref, 1e-5f);
    ExpectMaxAbsLe(ReadTensorF32(w->grad()), dw_ref, 1e-5f);
  }

  // 2. Grouped Conv2d (groups = 2) and Depthwise Conv2d (groups = c_in = 8).
  for (int64_t groups : {int64_t{2}, int64_t{8}}) {
    const std::vector<int64_t> in_dims = {2, 8, 6, 6};
    const int64_t c_out = (groups == 2) ? 12 : 8;
    const std::vector<int64_t> w_dims = {c_out, 8 / groups, 3, 3};
    const int64_t stride = (groups == 8) ? 2 : 1;
    const Conv2dParams p{.stride_h = stride,
                         .stride_w = stride,
                         .pad_h = 1,
                         .pad_w = 1,
                         .groups = groups};
    const int64_t out_s = (6 + 2 - 3) / stride + 1;
    const std::vector<int64_t> out_dims = {2, c_out, out_s, out_s};

    auto x_vals = MakeDeterministicValues(2 * 8 * 36, 0.6f, 0.1f, 29);
    auto w_vals = MakeDeterministicValues(
        static_cast<size_t>(c_out * (8 / groups) * 9), 0.3f, 0.0f, 31);
    auto b_vals =
        MakeDeterministicValues(static_cast<size_t>(c_out), 0.2f, 0.0f, 37);
    auto dy_vals = MakeDeterministicValues(
        static_cast<size_t>(2 * c_out * out_s * out_s), 0.5f, 0.0f, 41);

    std::vector<float> y_ref;
    std::vector<float> dx_ref;
    std::vector<float> dw_ref;
    std::vector<float> db_ref;
    RefConv2dForwardBackward(x_vals, w_vals, &b_vals, dy_vals, in_dims, w_dims,
                             p, &y_ref, &dx_ref, &dw_ref, &db_ref);

    auto x = MakeTensorF32(x_vals, in_dims, dev, true);
    auto w = MakeTensorF32(w_vals, w_dims, dev, true);
    auto b = MakeTensorF32(b_vals, {c_out}, dev, true);
    auto dy = MakeTensorF32(dy_vals, out_dims, dev, false);

    auto y = std::make_shared<infini_train::autograd::Conv2d>(p)->Apply(
        {x, w, b})[0];
    ExpectMaxAbsLe(ReadTensorF32(y), y_ref, 1e-5f);
    y->Backward(dy);
    ExpectMaxAbsLe(ReadTensorF32(x->grad()), dx_ref, 1e-5f);
    ExpectMaxAbsLe(ReadTensorF32(w->grad()), dw_ref, 1e-5f);
    ExpectMaxAbsLe(ReadTensorF32(b->grad()), db_ref, 1e-5f);
  }
}

TEST_P(AutogradVisionOpsTest, Conv2dBackendParityCustomIm2ColAndCudnn) {
  const Device dev = GetDevice();
  std::vector<ConvBackend> backends = {ConvBackend::kCustom,
                                       ConvBackend::kIm2ColGemm};
  if (dev.IsCUDA() && IsCudnnAvailable()) {
    backends.push_back(ConvBackend::kCudnn);
  }

  for (int64_t groups : {int64_t{1}, int64_t{4}}) {
    const std::vector<int64_t> in_dims = {2, 4, 7, 7};
    const std::vector<int64_t> w_dims = {4, 4 / groups, 3, 3};
    const Conv2dParams p{
        .stride_h = 2, .stride_w = 2, .pad_h = 1, .pad_w = 1, .groups = groups};
    const std::vector<int64_t> out_dims = {2, 4, 4, 4};

    auto x_vals = MakeDeterministicValues(2 * 4 * 49, 0.5f, 0.0f, 43);
    auto w_vals = MakeDeterministicValues(
        static_cast<size_t>(4 * (4 / groups) * 9), 0.4f, 0.0f, 47);
    auto b_vals = MakeDeterministicValues(4, 0.1f, 0.0f, 53);
    auto dy_vals = MakeDeterministicValues(2 * 4 * 16, 0.5f, 0.0f, 59);

    std::vector<float> y_ref;
    std::vector<float> dx_ref;
    std::vector<float> dw_ref;
    std::vector<float> db_ref;
    RefConv2dForwardBackward(x_vals, w_vals, &b_vals, dy_vals, in_dims, w_dims,
                             p, &y_ref, &dx_ref, &dw_ref, &db_ref);

    for (ConvBackend backend : backends) {
      ConvBackendScope scope(backend);
      auto x = MakeTensorF32(x_vals, in_dims, dev, true);
      auto w = MakeTensorF32(w_vals, w_dims, dev, true);
      auto b = MakeTensorF32(b_vals, {4}, dev, true);
      auto dy = MakeTensorF32(dy_vals, out_dims, dev, false);

      auto y = std::make_shared<infini_train::autograd::Conv2d>(p)->Apply(
          {x, w, b})[0];
      ExpectMaxAbsLe(ReadTensorF32(y), y_ref, 1e-5f);
      y->Backward(dy);
      ExpectMaxAbsLe(ReadTensorF32(x->grad()), dx_ref, 1e-5f);
      ExpectMaxAbsLe(ReadTensorF32(w->grad()), dw_ref, 1e-5f);
      ExpectMaxAbsLe(ReadTensorF32(b->grad()), db_ref, 1e-5f);
    }
  }
}

TEST_P(AutogradVisionOpsTest, BatchNorm2dTrainUnbiasedStatsAndEvalMode) {
  const Device dev = GetDevice();
  const int64_t n_batch = 2;
  const int64_t channels = 4;
  const int64_t hw = 16;  // 4x4 -> M = 32 (unbiased 32/31 differs by ~3.2%)
  const int64_t m_count = n_batch * hw;
  const std::vector<int64_t> dims = {n_batch, channels, 4, 4};
  const float momentum = 0.2f;
  const float eps = 1e-3f;

  auto x_vals = MakeDeterministicValues(
      static_cast<size_t>(n_batch * channels * hw), 1.5f, 0.4f, 61);
  auto w_vals = MakeDeterministicValues(channels, 0.3f, 1.0f, 67);
  auto b_vals = MakeDeterministicValues(channels, 0.2f, -0.1f, 71);
  auto rm_init = MakeDeterministicValues(channels, 0.4f, 0.2f, 73);
  std::vector<float> rv_init = {0.6f, 0.9f, 1.2f, 0.75f};
  auto dy_vals = MakeDeterministicValues(
      static_cast<size_t>(n_batch * channels * hw), 0.5f, -0.05f, 79);

  // Analytical FP64 reference for training mode.
  std::vector<float> y_train_ref(x_vals.size());
  std::vector<float> dx_train_ref(x_vals.size());
  std::vector<float> dw_train_ref(channels);
  std::vector<float> db_train_ref(channels);
  std::vector<float> rm_expected(channels);
  std::vector<float> rv_expected(channels);

  for (int64_t c = 0; c < channels; ++c) {
    double sum = 0.0;
    for (int64_t n = 0; n < n_batch; ++n) {
      for (int64_t s = 0; s < hw; ++s) {
        sum += static_cast<double>(x_vals[(n * channels + c) * hw + s]);
      }
    }
    const double mean = sum / static_cast<double>(m_count);
    double sq = 0.0;
    for (int64_t n = 0; n < n_batch; ++n) {
      for (int64_t s = 0; s < hw; ++s) {
        const double d =
            static_cast<double>(x_vals[(n * channels + c) * hw + s]) - mean;
        sq += d * d;
      }
    }
    const double var_biased = sq / static_cast<double>(m_count);
    const double var_unbiased = sq / static_cast<double>(m_count - 1);
    const double invstd =
        1.0 / std::sqrt(var_biased + static_cast<double>(eps));
    rm_expected[c] = static_cast<float>((1.0 - static_cast<double>(momentum)) *
                                            static_cast<double>(rm_init[c]) +
                                        static_cast<double>(momentum) * mean);
    rv_expected[c] =
        static_cast<float>((1.0 - static_cast<double>(momentum)) *
                               static_cast<double>(rv_init[c]) +
                           static_cast<double>(momentum) * var_unbiased);

    double s1 = 0.0;
    double s2 = 0.0;
    for (int64_t n = 0; n < n_batch; ++n) {
      for (int64_t s = 0; s < hw; ++s) {
        const size_t idx = static_cast<size_t>((n * channels + c) * hw + s);
        const double x_d = static_cast<double>(x_vals[idx]);
        const double dy_d = static_cast<double>(dy_vals[idx]);
        y_train_ref[idx] = static_cast<float>(
            (x_d - mean) * invstd * static_cast<double>(w_vals[c]) +
            static_cast<double>(b_vals[c]));
        s1 += dy_d;
        s2 += dy_d * (x_d - mean);
      }
    }
    db_train_ref[c] = static_cast<float>(s1);
    dw_train_ref[c] = static_cast<float>(s2 * invstd);
    const double inv_m = 1.0 / static_cast<double>(m_count);
    for (int64_t n = 0; n < n_batch; ++n) {
      for (int64_t s = 0; s < hw; ++s) {
        const size_t idx = static_cast<size_t>((n * channels + c) * hw + s);
        const double x_d = static_cast<double>(x_vals[idx]);
        const double dy_d = static_cast<double>(dy_vals[idx]);
        const double dx_d =
            (dy_d - s1 * inv_m - (x_d - mean) * invstd * invstd * s2 * inv_m) *
            static_cast<double>(w_vals[c]) * invstd;
        dx_train_ref[idx] = static_cast<float>(dx_d);
      }
    }
  }

  // Precompute eval-mode reference.
  std::vector<float> y_eval_ref(x_vals.size());
  std::vector<float> dx_eval_ref(x_vals.size());
  for (int64_t c = 0; c < channels; ++c) {
    const float invstd = 1.0f / std::sqrt(rv_init[c] + eps);
    for (int64_t n = 0; n < n_batch; ++n) {
      for (int64_t s = 0; s < hw; ++s) {
        const size_t idx = static_cast<size_t>((n * channels + c) * hw + s);
        y_eval_ref[idx] =
            (x_vals[idx] - rm_init[c]) * invstd * w_vals[c] + b_vals[c];
        dx_eval_ref[idx] = dy_vals[idx] * w_vals[c] * invstd;
      }
    }
  }

  // Precompute larger spatial reference (4x4x32x32, M=4096).
  const int64_t n_lg = 4;
  const int64_t hw_lg = 32 * 32;
  const int64_t m_lg = n_lg * hw_lg;
  const std::vector<int64_t> lg_dims = {n_lg, channels, 32, 32};
  auto x_lg_vals = MakeDeterministicValues(
      static_cast<size_t>(n_lg * channels * hw_lg), 1.3f, -0.2f, 81);
  auto dy_lg_vals = MakeDeterministicValues(
      static_cast<size_t>(n_lg * channels * hw_lg), 0.4f, 0.05f, 82);

  std::vector<float> y_lg_ref(x_lg_vals.size());
  std::vector<float> dx_lg_ref(x_lg_vals.size());
  std::vector<float> dw_lg_ref(channels);
  std::vector<float> db_lg_ref(channels);
  std::vector<float> rm_lg_ref(channels);
  std::vector<float> rv_lg_ref(channels);

  for (int64_t c = 0; c < channels; ++c) {
    double sum = 0.0;
    for (int64_t n = 0; n < n_lg; ++n) {
      for (int64_t s = 0; s < hw_lg; ++s) {
        sum += static_cast<double>(x_lg_vals[(n * channels + c) * hw_lg + s]);
      }
    }
    const double mean = sum / static_cast<double>(m_lg);
    double sq = 0.0;
    for (int64_t n = 0; n < n_lg; ++n) {
      for (int64_t s = 0; s < hw_lg; ++s) {
        const double d =
            static_cast<double>(x_lg_vals[(n * channels + c) * hw_lg + s]) -
            mean;
        sq += d * d;
      }
    }
    const double var_biased = sq / static_cast<double>(m_lg);
    const double var_unbiased = sq / static_cast<double>(m_lg - 1);
    const double invstd =
        1.0 / std::sqrt(var_biased + static_cast<double>(eps));
    rm_lg_ref[c] = static_cast<float>((1.0 - static_cast<double>(momentum)) *
                                          static_cast<double>(rm_init[c]) +
                                      static_cast<double>(momentum) * mean);
    rv_lg_ref[c] =
        static_cast<float>((1.0 - static_cast<double>(momentum)) *
                               static_cast<double>(rv_init[c]) +
                           static_cast<double>(momentum) * var_unbiased);

    double s1 = 0.0;
    double s2 = 0.0;
    for (int64_t n = 0; n < n_lg; ++n) {
      for (int64_t s = 0; s < hw_lg; ++s) {
        const size_t idx = static_cast<size_t>((n * channels + c) * hw_lg + s);
        const double x_d = static_cast<double>(x_lg_vals[idx]);
        const double dy_d = static_cast<double>(dy_lg_vals[idx]);
        y_lg_ref[idx] = static_cast<float>((x_d - mean) * invstd *
                                               static_cast<double>(w_vals[c]) +
                                           static_cast<double>(b_vals[c]));
        s1 += dy_d;
        s2 += dy_d * (x_d - mean);
      }
    }
    db_lg_ref[c] = static_cast<float>(s1);
    dw_lg_ref[c] = static_cast<float>(s2 * invstd);
    const double inv_m = 1.0 / static_cast<double>(m_lg);
    for (int64_t n = 0; n < n_lg; ++n) {
      for (int64_t s = 0; s < hw_lg; ++s) {
        const size_t idx = static_cast<size_t>((n * channels + c) * hw_lg + s);
        const double x_d = static_cast<double>(x_lg_vals[idx]);
        const double dy_d = static_cast<double>(dy_lg_vals[idx]);
        const double dx_d =
            (dy_d - s1 * inv_m - (x_d - mean) * invstd * invstd * s2 * inv_m) *
            static_cast<double>(w_vals[c]) * invstd;
        dx_lg_ref[idx] = static_cast<float>(dx_d);
      }
    }
  }

  ScopedUnsetEnv unset_bn_env("INFINITRAIN_CUDNN_BN");
  std::vector<ConvBackend> bn_backends;
  if (dev.IsCUDA() && IsCudnnAvailable()) {
    bn_backends = {ConvBackend::kCustom, ConvBackend::kCudnn};
  } else {
    bn_backends = {ConvBackend::kAuto};
  }

  for (ConvBackend backend : bn_backends) {
    SCOPED_TRACE(static_cast<int>(backend));
    ConvBackendScope scope(backend);

    auto x = MakeTensorF32(x_vals, dims, dev, true);
    auto w = MakeTensorF32(w_vals, {channels}, dev, true);
    auto b = MakeTensorF32(b_vals, {channels}, dev, true);
    auto rm = MakeTensorF32(rm_init, {channels}, dev, false);
    auto rv = MakeTensorF32(rv_init, {channels}, dev, false);
    auto dy = MakeTensorF32(dy_vals, dims, dev, false);

    auto bn_outs = std::make_shared<infini_train::autograd::BatchNorm2d>(
                       rm, rv, /*training=*/true, momentum, eps)
                       ->Apply({x, w, b});
    ASSERT_EQ(bn_outs.size(), 3);
    EXPECT_FALSE(bn_outs[1]->requires_grad());
    EXPECT_FALSE(bn_outs[2]->requires_grad());
    EXPECT_FALSE(rm->requires_grad());
    EXPECT_FALSE(rv->requires_grad());

    ASSERT_NE(bn_outs[0], nullptr);
    ASSERT_EQ(bn_outs[0]->Dtype(), DataType::kFLOAT32);
    ASSERT_EQ(rm->Dtype(), DataType::kFLOAT32);
    ASSERT_EQ(rv->Dtype(), DataType::kFLOAT32);
    ExpectMaxAbsLe(ReadTensorF32(bn_outs[0]), y_train_ref, 1e-5f);
    ExpectMaxAbsLe(ReadTensorF32(rm), rm_expected, 1e-6f);
    ExpectMaxAbsLe(ReadTensorF32(rv), rv_expected, 1e-6f);

    bn_outs[0]->Backward(dy);
    EXPECT_EQ(rm->grad(), nullptr);
    EXPECT_EQ(rv->grad(), nullptr);
    std::vector<float> dx_actual;
    std::vector<float> dw_actual;
    std::vector<float> db_actual;
    ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(x, &dx_actual));
    ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(w, &dw_actual));
    ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(b, &db_actual));
    ExpectMaxAbsLe(dx_actual, dx_train_ref, 1e-5f);
    ExpectMaxAbsLe(dw_actual, dw_train_ref, 1e-5f);
    ExpectMaxAbsLe(db_actual, db_train_ref, 1e-5f);

    // Partial-grad checks exercise disabled-output scratch paths in cuDNN BN.
    for (int disabled = 0; disabled < 3; ++disabled) {
      SCOPED_TRACE(disabled);
      auto xp = MakeTensorF32(x_vals, dims, dev, disabled != 0);
      auto wp = MakeTensorF32(w_vals, {channels}, dev, disabled != 1);
      auto bp = MakeTensorF32(b_vals, {channels}, dev, disabled != 2);
      auto rmp = MakeTensorF32(rm_init, {channels}, dev, false);
      auto rvp = MakeTensorF32(rv_init, {channels}, dev, false);
      auto p_outs = std::make_shared<infini_train::autograd::BatchNorm2d>(
                        rmp, rvp, /*training=*/true, momentum, eps)
                        ->Apply({xp, wp, bp});
      p_outs[0]->Backward(dy);
      if (disabled == 0) {
        EXPECT_EQ(xp->grad(), nullptr);
      } else {
        std::vector<float> xp_grad;
        ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(xp, &xp_grad));
        ExpectMaxAbsLe(xp_grad, dx_train_ref, 1e-5f);
      }
      if (disabled == 1) {
        EXPECT_EQ(wp->grad(), nullptr);
      } else {
        std::vector<float> wp_grad;
        ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(wp, &wp_grad));
        ExpectMaxAbsLe(wp_grad, dw_train_ref, 1e-5f);
      }
      if (disabled == 2) {
        EXPECT_EQ(bp->grad(), nullptr);
      } else {
        std::vector<float> bp_grad;
        ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(bp, &bp_grad));
        ExpectMaxAbsLe(bp_grad, db_train_ref, 1e-5f);
      }
    }

    // Eval mode: running stats must stay completely untouched (max_abs == 0).
    auto x_eval = MakeTensorF32(x_vals, dims, dev, true);
    auto w_eval = MakeTensorF32(w_vals, {channels}, dev, true);
    auto b_eval = MakeTensorF32(b_vals, {channels}, dev, true);
    auto rm_eval = MakeTensorF32(rm_init, {channels}, dev, false);
    auto rv_eval = MakeTensorF32(rv_init, {channels}, dev, false);

    auto eval_outs = std::make_shared<infini_train::autograd::BatchNorm2d>(
                         rm_eval, rv_eval, /*training=*/false, momentum, eps)
                         ->Apply({x_eval, w_eval, b_eval});
    ASSERT_NE(eval_outs[0], nullptr);
    ASSERT_EQ(eval_outs[0]->Dtype(), DataType::kFLOAT32);
    ASSERT_EQ(rm_eval->Dtype(), DataType::kFLOAT32);
    ASSERT_EQ(rv_eval->Dtype(), DataType::kFLOAT32);
    ExpectMaxAbsLe(ReadTensorF32(rm_eval), rm_init, 0.0f);
    ExpectMaxAbsLe(ReadTensorF32(rv_eval), rv_init, 0.0f);
    ExpectMaxAbsLe(ReadTensorF32(eval_outs[0]), y_eval_ref, 1e-5f);
    eval_outs[0]->Backward(dy);
    std::vector<float> dx_eval_actual;
    ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(x_eval, &dx_eval_actual));
    ExpectMaxAbsLe(dx_eval_actual, dx_eval_ref, 1e-5f);

    // Larger spatial shape (4x4x32x32, M=4096) exercising multi-tile BN and
    // cuDNN BN backward reductions (where |db_lg_ref| ~ 205).
    auto x_lg = MakeTensorF32(x_lg_vals, lg_dims, dev, true);
    auto w_lg = MakeTensorF32(w_vals, {channels}, dev, true);
    auto b_lg = MakeTensorF32(b_vals, {channels}, dev, true);
    auto rm_lg = MakeTensorF32(rm_init, {channels}, dev, false);
    auto rv_lg = MakeTensorF32(rv_init, {channels}, dev, false);
    auto dy_lg = MakeTensorF32(dy_lg_vals, lg_dims, dev, false);

    auto outs_lg = std::make_shared<infini_train::autograd::BatchNorm2d>(
                       rm_lg, rv_lg, /*training=*/true, momentum, eps)
                       ->Apply({x_lg, w_lg, b_lg});
    ASSERT_NE(outs_lg[0], nullptr);
    ASSERT_EQ(outs_lg[0]->Dtype(), DataType::kFLOAT32);
    ASSERT_EQ(rm_lg->Dtype(), DataType::kFLOAT32);
    ASSERT_EQ(rv_lg->Dtype(), DataType::kFLOAT32);
    ExpectMaxAbsLe(ReadTensorF32(outs_lg[0]), y_lg_ref, 1e-5f);
    ExpectMaxAbsLe(ReadTensorF32(rm_lg), rm_lg_ref, 1e-6f);
    ExpectMaxAbsLe(ReadTensorF32(rv_lg), rv_lg_ref, 1e-6f);
    outs_lg[0]->Backward(dy_lg);
    std::vector<float> dx_lg_actual;
    std::vector<float> dw_lg_actual;
    std::vector<float> db_lg_actual;
    ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(x_lg, &dx_lg_actual));
    ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(w_lg, &dw_lg_actual));
    ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(b_lg, &db_lg_actual));
    ExpectMaxAbsLe(dx_lg_actual, dx_lg_ref, 1e-5f);
    const float lg_param_abs_tol =
        (backend == ConvBackend::kCudnn) ? 2.5e-4f : 1e-4f;
    ExpectRelL2AndMaxAbsLe(dw_lg_actual, dw_lg_ref, 1e-5f, lg_param_abs_tol);
    ExpectRelL2AndMaxAbsLe(db_lg_actual, db_lg_ref, 1e-5f, lg_param_abs_tol);
  }
}

TEST_P(AutogradVisionOpsTest, ReLUAndReLU6ForwardBackward) {
  const Device dev = GetDevice();
  const std::vector<float> x_vals = {-3.5f, -0.1f, 0.25f, 2.5f,
                                     5.75f, 6.25f, 9.0f,  -1.2f};
  const std::vector<float> dy_vals = {1.0f,  -2.0f, 0.5f,  3.0f,
                                      -1.5f, 4.0f,  -0.5f, 2.0f};
  const std::vector<int64_t> dims = {1, 2, 2, 2};

  // ReLU
  {
    auto x = MakeTensorF32(x_vals, dims, dev, true);
    auto dy = MakeTensorF32(dy_vals, dims, dev, false);
    auto y = std::make_shared<infini_train::autograd::ReLU>()->Apply({x})[0];
    const std::vector<float> y_exp = {0.0f,  0.0f,  0.25f, 2.5f,
                                      5.75f, 6.25f, 9.0f,  0.0f};
    const std::vector<float> dx_exp = {0.0f,  0.0f, 0.5f,  3.0f,
                                       -1.5f, 4.0f, -0.5f, 0.0f};
    ExpectMaxAbsLe(ReadTensorF32(y), y_exp, 1e-6f);
    y->Backward(dy);
    ExpectMaxAbsLe(ReadTensorF32(x->grad()), dx_exp, 1e-6f);
  }

  // ReLU6
  {
    auto x = MakeTensorF32(x_vals, dims, dev, true);
    auto dy = MakeTensorF32(dy_vals, dims, dev, false);
    auto y = std::make_shared<infini_train::autograd::ReLU6>()->Apply({x})[0];
    const std::vector<float> y_exp = {0.0f,  0.0f, 0.25f, 2.5f,
                                      5.75f, 6.0f, 6.0f,  0.0f};
    const std::vector<float> dx_exp = {0.0f,  0.0f, 0.5f, 3.0f,
                                       -1.5f, 0.0f, 0.0f, 0.0f};
    ExpectMaxAbsLe(ReadTensorF32(y), y_exp, 1e-6f);
    y->Backward(dy);
    ExpectMaxAbsLe(ReadTensorF32(x->grad()), dx_exp, 1e-6f);
  }
}

TEST_P(AutogradVisionOpsTest, MaxPool2dAllNegativePaddingAndOverlappingK3S2P1) {
  const Device dev = GetDevice();
  // All-negative 1x1x4x4 input with k=3, s=2, p=1 -> output 1x1x2x2.
  // Center element (-0.5f at (1, 1), flat idx 5) wins ALL 4 overlapping windows
  // if we place -0.5f at (1, 1) and <= -1.0f everywhere else!
  // Also tests that border padding uses -inf (not 0.0f, which beats -0.5f).
  const std::vector<float> x_vals = {
      -9.0f, -8.0f, -7.0f, -6.0f,  // row 0
      -5.0f, -0.5f, -4.0f, -3.0f,  // row 1: (1,1) = -0.5f wins all 4 windows!
      -8.5f, -4.5f, -2.0f, -1.5f,  // row 2
      -9.5f, -7.5f, -6.5f, -1.2f,  // row 3
  };
  const std::vector<float> dy_vals = {1.0f, 2.0f, 4.0f, 8.0f};
  const Pool2dParams p{.kernel_h = 3,
                       .kernel_w = 3,
                       .stride_h = 2,
                       .stride_w = 2,
                       .pad_h = 1,
                       .pad_w = 1};

  auto x = MakeTensorF32(x_vals, {1, 1, 4, 4}, dev, true);
  auto dy = MakeTensorF32(dy_vals, {1, 1, 2, 2}, dev, false);

  auto outs =
      std::make_shared<infini_train::autograd::MaxPool2d>(p)->Apply({x});
  ASSERT_EQ(outs.size(), 2);
  EXPECT_FALSE(outs[1]->requires_grad());

  // Window (0,0) covers rows [-1..1], cols [-1..1] -> max is -0.5f (idx 5)
  // Window (0,1) covers rows [-1..1], cols [1..3]  -> max is -0.5f (idx 5)
  // Window (1,0) covers rows [1..3],  cols [-1..1] -> max is -0.5f (idx 5)
  // Window (1,1) covers rows [1..3],  cols [1..3]  -> max is -0.5f (idx 5)
  ExpectMaxAbsLe(ReadTensorF32(outs[0]), {-0.5f, -0.5f, -0.5f, -0.5f}, 1e-6f);

  outs[0]->Backward(dy);
  std::vector<float> dx_exp(16, 0.0f);
  dx_exp[5] = 1.0f + 2.0f + 4.0f + 8.0f;
  ExpectMaxAbsLe(ReadTensorF32(x->grad()), dx_exp, 1e-6f);
}

TEST_P(AutogradVisionOpsTest, AdaptiveAvgPool2dGlobalAndGeneralNonDivisible) {
  const Device dev = GetDevice();

  // 1. Global (1, 1) on 2x3x8x8 (exercises >=64 block-reduce CUDA fast path).
  {
    const std::vector<int64_t> in_dims = {2, 3, 8, 8};
    auto x_vals = MakeDeterministicValues(2 * 3 * 64, 1.2f, -0.3f, 83);
    auto dy_vals = MakeDeterministicValues(2 * 3, 0.7f, 0.1f, 89);

    std::vector<float> y_exp(6, 0.0f);
    std::vector<float> dx_exp(x_vals.size(), 0.0f);
    for (int plane = 0; plane < 6; ++plane) {
      double s = 0.0;
      for (int i = 0; i < 64; ++i) {
        s += static_cast<double>(x_vals[plane * 64 + i]);
        dx_exp[plane * 64 + i] = dy_vals[plane] / 64.0f;
      }
      y_exp[plane] = static_cast<float>(s / 64.0);
    }

    auto x = MakeTensorF32(x_vals, in_dims, dev, true);
    auto dy = MakeTensorF32(dy_vals, {2, 3, 1, 1}, dev, false);
    auto y = std::make_shared<infini_train::autograd::AdaptiveAvgPool2d>(1, 1)
                 ->Apply({x})[0];
    ExpectMaxAbsLe(ReadTensorF32(y), y_exp, 1e-6f);
    y->Backward(dy);
    ExpectMaxAbsLe(ReadTensorF32(x->grad()), dx_exp, 1e-6f);
  }

  // 2. General non-divisible 7x7 -> (2, 2) with overlapping middle row/col 3.
  {
    const std::vector<int64_t> in_dims = {1, 2, 7, 7};
    auto x_vals = MakeDeterministicValues(2 * 49, 1.0f, 0.2f, 97);
    auto dy_vals = MakeDeterministicValues(2 * 4, 0.8f, -0.2f, 101);

    std::vector<float> y_exp(8, 0.0f);
    std::vector<float> dx_exp(x_vals.size(), 0.0f);
    const int h0[2] = {0, 3};
    const int h1[2] = {4, 7};
    for (int c = 0; c < 2; ++c) {
      for (int oh = 0; oh < 2; ++oh) {
        for (int ow = 0; ow < 2; ++ow) {
          const int area = (h1[oh] - h0[oh]) * (h1[ow] - h0[ow]);
          double sum = 0.0;
          const float dy_v = dy_vals[c * 4 + oh * 2 + ow];
          for (int ih = h0[oh]; ih < h1[oh]; ++ih) {
            for (int iw = h0[ow]; iw < h1[ow]; ++iw) {
              sum += static_cast<double>(x_vals[c * 49 + ih * 7 + iw]);
              dx_exp[c * 49 + ih * 7 + iw] += dy_v / static_cast<float>(area);
            }
          }
          y_exp[c * 4 + oh * 2 + ow] =
              static_cast<float>(sum / static_cast<double>(area));
        }
      }
    }

    auto x = MakeTensorF32(x_vals, in_dims, dev, true);
    auto dy = MakeTensorF32(dy_vals, {1, 2, 2, 2}, dev, false);
    auto y = std::make_shared<infini_train::autograd::AdaptiveAvgPool2d>(2, 2)
                 ->Apply({x})[0];
    ExpectMaxAbsLe(ReadTensorF32(y), y_exp, 1e-6f);
    y->Backward(dy);
    ExpectMaxAbsLe(ReadTensorF32(x->grad()), dx_exp, 1e-6f);
  }
}

TEST_P(AutogradVisionOpsTest, FlattenDiamondResidualAddAndAutocastBFloat16) {
  const Device dev = GetDevice();

  // Diamond residual block: stem(x) -> fork -> {Conv-BN-ReLU, Identity} -> Add
  // -> AdaptiveAvgPool2d(1,1) -> Flatten(1,-1) -> Linear -> CrossEntropy
  const std::vector<int64_t> x_dims = {2, 4, 4, 4};
  auto x_vals = MakeDeterministicValues(2 * 4 * 16, 0.5f, 0.1f, 103);
  auto w_vals = MakeDeterministicValues(4 * 4 * 9, 0.3f, 0.0f, 107);
  auto bn_w_vals = {1.1f, 0.9f, 1.2f, 0.8f};
  auto bn_b_vals = {0.05f, -0.05f, 0.1f, 0.0f};
  auto fc_w_vals = MakeDeterministicValues(3 * 4, 0.4f, 0.0f, 109);
  auto fc_b_vals = {0.1f, -0.1f, 0.05f};

  auto x = MakeTensorF32(x_vals, x_dims, dev, true);
  auto stem = x * 1.0f;  // non-leaf fork node testing BackwardPartial accum
  auto w = MakeTensorF32(w_vals, {4, 4, 3, 3}, dev, true);
  auto bn_w = MakeTensorF32(std::vector<float>(bn_w_vals), {4}, dev, true);
  auto bn_b = MakeTensorF32(std::vector<float>(bn_b_vals), {4}, dev, true);
  auto rm = MakeTensorF32({0.0f, 0.0f, 0.0f, 0.0f}, {4}, dev, false);
  auto rv = MakeTensorF32({1.0f, 1.0f, 1.0f, 1.0f}, {4}, dev, false);
  auto fc_w = MakeTensorF32(fc_w_vals, {3, 4}, dev, true);
  auto fc_b = MakeTensorF32(std::vector<float>(fc_b_vals), {3}, dev, true);

  auto target_cpu =
      std::make_shared<Tensor>(std::vector<int64_t>{2}, DataType::kINT64);
  static_cast<int64_t *>(target_cpu->DataPtr())[0] = 1;
  static_cast<int64_t *>(target_cpu->DataPtr())[1] = 2;
  auto target = std::make_shared<Tensor>(target_cpu->To(dev));

  const Conv2dParams cp{.stride_h = 1, .stride_w = 1, .pad_h = 1, .pad_w = 1};
  auto conv_out =
      std::make_shared<infini_train::autograd::Conv2d>(cp)->Apply({stem, w})[0];
  auto bn_out = std::make_shared<infini_train::autograd::BatchNorm2d>(
                    rm, rv, true, 0.1f, 1e-5f)
                    ->Apply({conv_out, bn_w, bn_b})[0];
  auto relu_out =
      std::make_shared<infini_train::autograd::ReLU>()->Apply({bn_out})[0];
  auto res_out = relu_out + stem;
  auto pooled =
      std::make_shared<infini_train::autograd::AdaptiveAvgPool2d>(1, 1)->Apply(
          {res_out})[0];
  auto flat = pooled->Flatten(1, -1);
  ASSERT_EQ(flat->Dims(), (std::vector<int64_t>{2, 4}));
  auto logits = std::make_shared<infini_train::autograd::Linear>()->Apply(
      {flat, fc_w, fc_b})[0];
  auto loss = std::make_shared<infini_train::autograd::CrossEntropy>()->Apply(
      {logits, target})[0];
  loss->Backward();

  ASSERT_EQ(loss->Dtype(), DataType::kFLOAT32);
  const float loss_fp32_ref = ReadTensorF32(loss)[0];
  std::vector<float> x_grad_ref;
  std::vector<float> w_grad_ref;
  std::vector<float> bn_w_grad_ref;
  std::vector<float> bn_b_grad_ref;
  std::vector<float> fc_w_grad_ref;
  std::vector<float> fc_b_grad_ref;
  ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(x, &x_grad_ref));
  ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(w, &w_grad_ref));
  ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(bn_w, &bn_w_grad_ref));
  ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(bn_b, &bn_b_grad_ref));
  ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(fc_w, &fc_w_grad_ref));
  ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(fc_b, &fc_b_grad_ref));

  // Finite-difference spot check on x[0] through the diamond residual graph.
  const float eps_fd = 1e-3f;
  auto eval_loss_at = [&](int idx, float delta) -> float {
    infini_train::autograd::NoGradGuard no_grad;
    auto x_mod = x_vals;
    x_mod[idx] += delta;
    auto xm = MakeTensorF32(x_mod, x_dims, dev, false);
    auto rm_tmp = MakeTensorF32({0.0f, 0.0f, 0.0f, 0.0f}, {4}, dev, false);
    auto rv_tmp = MakeTensorF32({1.0f, 1.0f, 1.0f, 1.0f}, {4}, dev, false);
    auto c =
        std::make_shared<infini_train::autograd::Conv2d>(cp)->Apply({xm, w})[0];
    auto bn = std::make_shared<infini_train::autograd::BatchNorm2d>(
                  rm_tmp, rv_tmp, true, 0.1f, 1e-5f)
                  ->Apply({c, bn_w, bn_b})[0];
    auto r = std::make_shared<infini_train::autograd::ReLU>()->Apply({bn})[0];
    auto s = r + xm;
    auto p = std::make_shared<infini_train::autograd::AdaptiveAvgPool2d>(1, 1)
                 ->Apply({s})[0];
    auto f = p->Flatten(1, -1);
    auto lg = std::make_shared<infini_train::autograd::Linear>()->Apply(
        {f, fc_w, fc_b})[0];
    auto ls = std::make_shared<infini_train::autograd::CrossEntropy>()->Apply(
        {lg, target})[0];
    return ReadTensorF32(ls)[0];
  };
  const float x_grad_0 = ReadTensorF32(x->grad())[0];
  const float fd_grad_0 =
      (eval_loss_at(0, eps_fd) - eval_loss_at(0, -eps_fd)) / (2.0f * eps_fd);
  EXPECT_NEAR(x_grad_0, fd_grad_0, 2e-3f);

  // Pure lower-precision residual graph FP32 reference (r + c).
  x->ZeroGrad();
  w->ZeroGrad();
  bn_w->ZeroGrad();
  bn_b->ZeroGrad();
  fc_w->ZeroGrad();
  fc_b->ZeroGrad();
  auto rm_p_ref = MakeTensorF32({0.0f, 0.0f, 0.0f, 0.0f}, {4}, dev, false);
  auto rv_p_ref = MakeTensorF32({1.0f, 1.0f, 1.0f, 1.0f}, {4}, dev, false);
  auto c_p_ref =
      std::make_shared<infini_train::autograd::Conv2d>(cp)->Apply({x, w})[0];
  auto bn_p_ref = std::make_shared<infini_train::autograd::BatchNorm2d>(
                      rm_p_ref, rv_p_ref, true, 0.1f, 1e-5f)
                      ->Apply({c_p_ref, bn_w, bn_b})[0];
  auto r_p_ref =
      std::make_shared<infini_train::autograd::ReLU>()->Apply({bn_p_ref})[0];
  auto res_p_ref = r_p_ref + c_p_ref;
  auto p_p_ref =
      std::make_shared<infini_train::autograd::AdaptiveAvgPool2d>(1, 1)->Apply(
          {res_p_ref})[0];
  auto f_p_ref = p_p_ref->Flatten(1, -1);
  auto lg_p_ref = std::make_shared<infini_train::autograd::Linear>()->Apply(
      {f_p_ref, fc_w, fc_b})[0];
  auto ls_p_ref =
      std::make_shared<infini_train::autograd::CrossEntropy>()->Apply(
          {lg_p_ref, target})[0];
  const float pure_loss_fp32_ref = ReadTensorF32(ls_p_ref)[0];
  ls_p_ref->Backward();
  std::vector<float> pure_x_grad_ref;
  std::vector<float> pure_w_grad_ref;
  std::vector<float> pure_bn_w_grad_ref;
  std::vector<float> pure_bn_b_grad_ref;
  std::vector<float> pure_fc_w_grad_ref;
  std::vector<float> pure_fc_b_grad_ref;
  ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(x, &pure_x_grad_ref));
  ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(w, &pure_w_grad_ref));
  ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(bn_w, &pure_bn_w_grad_ref));
  ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(bn_b, &pure_bn_b_grad_ref));
  ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(fc_w, &pure_fc_w_grad_ref));
  ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(fc_b, &pure_fc_b_grad_ref));

  // Autocast BF16 and FP16 full diamond residual graph checks (including Linear
  // bias): FP32 master parameters must receive non-null, finite, non-zero FP32
  // gradients close to the FP32 reference.
  for (DataType amp_dtype : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
    SCOPED_TRACE(static_cast<int>(amp_dtype));
    x->ZeroGrad();
    w->ZeroGrad();
    bn_w->ZeroGrad();
    bn_b->ZeroGrad();
    fc_w->ZeroGrad();
    fc_b->ZeroGrad();
    auto rm_amp = MakeTensorF32({0.0f, 0.0f, 0.0f, 0.0f}, {4}, dev, false);
    auto rv_amp = MakeTensorF32({1.0f, 1.0f, 1.0f, 1.0f}, {4}, dev, false);
    AutocastGuard amp_guard(dev.type(), amp_dtype);
    auto stem_amp = x * 1.0f;
    auto c_amp = std::make_shared<infini_train::autograd::Conv2d>(cp)->Apply(
        {stem_amp, w})[0];
    EXPECT_EQ(c_amp->Dtype(), amp_dtype);
    auto bn_amp = std::make_shared<infini_train::autograd::BatchNorm2d>(
                      rm_amp, rv_amp, true, 0.1f, 1e-5f)
                      ->Apply({c_amp, bn_w, bn_b})[0];
    EXPECT_EQ(bn_amp->Dtype(), amp_dtype);
    EXPECT_EQ(rm_amp->Dtype(), DataType::kFLOAT32);
    EXPECT_EQ(rv_amp->Dtype(), DataType::kFLOAT32);
    auto r_amp =
        std::make_shared<infini_train::autograd::ReLU>()->Apply({bn_amp})[0];
    EXPECT_EQ(r_amp->Dtype(), amp_dtype);
    {
      infini_train::autograd::NoGradGuard no_grad;
      auto pure_res_amp = r_amp + c_amp;
      EXPECT_EQ(pure_res_amp->Dtype(), amp_dtype);
    }
    auto res_amp = r_amp + stem_amp;
    auto p_amp =
        std::make_shared<infini_train::autograd::AdaptiveAvgPool2d>(1, 1)
            ->Apply({res_amp})[0];
    auto f_amp = p_amp->Flatten(1, -1);
    auto lg_amp = std::make_shared<infini_train::autograd::Linear>()->Apply(
        {f_amp, fc_w, fc_b})[0];
    EXPECT_EQ(lg_amp->Dtype(), amp_dtype);
    auto ls_amp =
        std::make_shared<infini_train::autograd::CrossEntropy>()->Apply(
            {lg_amp, target})[0];
    ASSERT_EQ(ls_amp->Dtype(), DataType::kFLOAT32);
    const float loss_amp = ReadTensorF32(ls_amp)[0];
    EXPECT_TRUE(std::isfinite(loss_amp));
    EXPECT_NEAR(loss_amp, loss_fp32_ref, 2e-2f);
    ls_amp->Backward();

    ASSERT_NO_FATAL_FAILURE(ExpectGradF32AndFinite(x));
    ASSERT_NO_FATAL_FAILURE(ExpectGradF32AndFinite(w));
    ASSERT_NO_FATAL_FAILURE(ExpectGradF32AndFinite(bn_w));
    ASSERT_NO_FATAL_FAILURE(ExpectGradF32AndFinite(bn_b));
    ASSERT_NO_FATAL_FAILURE(ExpectGradF32AndFinite(fc_w));
    ASSERT_NO_FATAL_FAILURE(ExpectGradF32AndFinite(fc_b));
    ExpectRelL2AndMaxAbsLe(ReadTensorF32(x->grad()), x_grad_ref, 5e-2f, 5e-2f);
    ExpectRelL2AndMaxAbsLe(ReadTensorF32(w->grad()), w_grad_ref, 5e-2f, 5e-2f);
    ExpectRelL2AndMaxAbsLe(ReadTensorF32(bn_w->grad()), bn_w_grad_ref, 5e-2f,
                           5e-2f);
    ExpectRelL2AndMaxAbsLe(ReadTensorF32(bn_b->grad()), bn_b_grad_ref, 5e-2f,
                           5e-2f);
    ExpectRelL2AndMaxAbsLe(ReadTensorF32(fc_w->grad()), fc_w_grad_ref, 5e-2f,
                           5e-2f);
    ExpectRelL2AndMaxAbsLe(ReadTensorF32(fc_b->grad()), fc_b_grad_ref, 5e-2f,
                           5e-2f);

    // End-to-end pure lower-precision residual graph (r_p + c_p).
    x->ZeroGrad();
    w->ZeroGrad();
    bn_w->ZeroGrad();
    bn_b->ZeroGrad();
    fc_w->ZeroGrad();
    fc_b->ZeroGrad();
    auto rm_p_amp = MakeTensorF32({0.0f, 0.0f, 0.0f, 0.0f}, {4}, dev, false);
    auto rv_p_amp = MakeTensorF32({1.0f, 1.0f, 1.0f, 1.0f}, {4}, dev, false);
    auto c_p_amp =
        std::make_shared<infini_train::autograd::Conv2d>(cp)->Apply({x, w})[0];
    EXPECT_EQ(c_p_amp->Dtype(), amp_dtype);
    auto bn_p_amp = std::make_shared<infini_train::autograd::BatchNorm2d>(
                        rm_p_amp, rv_p_amp, true, 0.1f, 1e-5f)
                        ->Apply({c_p_amp, bn_w, bn_b})[0];
    EXPECT_EQ(bn_p_amp->Dtype(), amp_dtype);
    auto r_p_amp =
        std::make_shared<infini_train::autograd::ReLU>()->Apply({bn_p_amp})[0];
    auto pure_res = r_p_amp + c_p_amp;
    EXPECT_EQ(pure_res->Dtype(), amp_dtype);
    auto p_p_amp =
        std::make_shared<infini_train::autograd::AdaptiveAvgPool2d>(1, 1)
            ->Apply({pure_res})[0];
    auto f_p_amp = p_p_amp->Flatten(1, -1);
    auto lg_p_amp = std::make_shared<infini_train::autograd::Linear>()->Apply(
        {f_p_amp, fc_w, fc_b})[0];
    auto ls_p_amp =
        std::make_shared<infini_train::autograd::CrossEntropy>()->Apply(
            {lg_p_amp, target})[0];
    ASSERT_EQ(ls_p_amp->Dtype(), DataType::kFLOAT32);
    const float pure_loss_amp = ReadTensorF32(ls_p_amp)[0];
    EXPECT_TRUE(std::isfinite(pure_loss_amp));
    EXPECT_NEAR(pure_loss_amp, pure_loss_fp32_ref, 2e-2f);
    ls_p_amp->Backward();
    ASSERT_NO_FATAL_FAILURE(ExpectGradF32AndFinite(x));
    ASSERT_NO_FATAL_FAILURE(ExpectGradF32AndFinite(w));
    ASSERT_NO_FATAL_FAILURE(ExpectGradF32AndFinite(bn_w));
    ASSERT_NO_FATAL_FAILURE(ExpectGradF32AndFinite(bn_b));
    ASSERT_NO_FATAL_FAILURE(ExpectGradF32AndFinite(fc_w));
    ASSERT_NO_FATAL_FAILURE(ExpectGradF32AndFinite(fc_b));
    ExpectRelL2AndMaxAbsLe(ReadTensorF32(x->grad()), pure_x_grad_ref, 5e-2f,
                           5e-2f);
    ExpectRelL2AndMaxAbsLe(ReadTensorF32(w->grad()), pure_w_grad_ref, 5e-2f,
                           5e-2f);
    ExpectRelL2AndMaxAbsLe(ReadTensorF32(bn_w->grad()), pure_bn_w_grad_ref,
                           5e-2f, 5e-2f);
    ExpectRelL2AndMaxAbsLe(ReadTensorF32(bn_b->grad()), pure_bn_b_grad_ref,
                           5e-2f, 5e-2f);
    ExpectRelL2AndMaxAbsLe(ReadTensorF32(fc_w->grad()), pure_fc_w_grad_ref,
                           5e-2f, 5e-2f);
    ExpectRelL2AndMaxAbsLe(ReadTensorF32(fc_b->grad()), pure_fc_b_grad_ref,
                           5e-2f, 5e-2f);
  }

  // Explicit heterogeneous-dtype Linear checks outside AutocastGuard:
  // saved_weight must match forward effective compute dtype (input->Dtype()).
  {
    const auto lin_x_vals = MakeDeterministicValues(2 * 4, 0.7f, 0.1f, 127);

    // (a) FP32 input + FP16 weight/bias with tiny dy=1e-6f (proves backward
    // runs in FP32 rather than FP16).
    auto x_a = MakeTensorF32(lin_x_vals, {2, 4}, dev, true);
    auto w_a_src = MakeTensorF32(fc_w_vals, {3, 4}, dev, false);
    auto w_a = std::make_shared<Tensor>(w_a_src->To(DataType::kFLOAT16));
    w_a->set_requires_grad(true);
    auto b_a_src =
        MakeTensorF32(std::vector<float>(fc_b_vals), {3}, dev, false);
    auto b_a = std::make_shared<Tensor>(b_a_src->To(DataType::kFLOAT16));
    b_a->set_requires_grad(true);
    const std::vector<float> dy_a_vals(2 * 3, 1e-6f);
    auto dy_a = MakeTensorF32(dy_a_vals, {2, 3}, dev, false);

    auto y_a = std::make_shared<infini_train::autograd::Linear>()->Apply(
        {x_a, w_a, b_a})[0];
    ASSERT_EQ(y_a->Dtype(), DataType::kFLOAT32);
    y_a->Backward(dy_a);

    const auto w_a_f32_vals =
        ReadTensorF32(std::make_shared<Tensor>(w_a->To(DataType::kFLOAT32)));
    const auto b_a_f32_vals =
        ReadTensorF32(std::make_shared<Tensor>(b_a->To(DataType::kFLOAT32)));
    std::vector<float> y_a_ref(2 * 3, 0.0f);
    std::vector<float> dx_a_ref(2 * 4, 0.0f);
    std::vector<float> dw_a_ref(3 * 4, 0.0f);
    std::vector<float> db_a_ref(3, 0.0f);
    for (int64_t n = 0; n < 2; ++n) {
      for (int64_t o = 0; o < 3; ++o) {
        double y_acc = static_cast<double>(b_a_f32_vals[o]);
        for (int64_t i = 0; i < 4; ++i) {
          y_acc += static_cast<double>(lin_x_vals[n * 4 + i]) *
                   static_cast<double>(w_a_f32_vals[o * 4 + i]);
          dx_a_ref[n * 4 + i] = static_cast<float>(
              static_cast<double>(dx_a_ref[n * 4 + i]) +
              static_cast<double>(dy_a_vals[n * 3 + o]) *
                  static_cast<double>(w_a_f32_vals[o * 4 + i]));
          dw_a_ref[o * 4 + i] = static_cast<float>(
              static_cast<double>(dw_a_ref[o * 4 + i]) +
              static_cast<double>(dy_a_vals[n * 3 + o]) *
                  static_cast<double>(lin_x_vals[n * 4 + i]));
        }
        y_a_ref[n * 3 + o] = static_cast<float>(y_acc);
        db_a_ref[o] =
            static_cast<float>(static_cast<double>(db_a_ref[o]) +
                               static_cast<double>(dy_a_vals[n * 3 + o]));
      }
    }
    ExpectRelL2AndMaxAbsLe(ReadTensorF32(y_a), y_a_ref, 1e-5f, 1e-5f);
    ASSERT_NO_FATAL_FAILURE(ExpectGradF32AndFinite(x_a));
    std::vector<float> dx_a_actual;
    ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(x_a, &dx_a_actual));
    ExpectRelL2AndMaxAbsLe(dx_a_actual, dx_a_ref, 1e-5f, 1e-10f);
    ASSERT_NE(w_a->grad(), nullptr);
    ASSERT_EQ(w_a->grad()->Dtype(), DataType::kFLOAT16);
    const auto dw_a_actual = ReadTensorF32(
        std::make_shared<Tensor>(w_a->grad()->To(DataType::kFLOAT32)));
    ExpectMaxAbsLe(dw_a_actual, dw_a_ref, 1e-7f);
    ASSERT_NE(b_a->grad(), nullptr);
    ASSERT_EQ(b_a->grad()->Dtype(), DataType::kFLOAT16);
    const auto db_a_actual = ReadTensorF32(
        std::make_shared<Tensor>(b_a->grad()->To(DataType::kFLOAT32)));
    ExpectMaxAbsLe(db_a_actual, db_a_ref, 1e-7f);

    // (b) FP16 input + FP32 weight/bias provably sensitive to FP32 -> FP16
    // operand rounding: all exact FP16-rounded outputs match to 0 ULPs while
    // skipping rounding on w_b (1.0004f -> 1.0f), b_b (1.0004f -> 1.0f), or
    // both shifts y_b/dx_b by 4e-4f..1.95e-3f (>> 1e-4f).
    const std::vector<float> x_b_vals = {
        2.0f, 0.25f, -0.5f, 0.125f, -1.0f, -0.5f, 0.25f, -0.25f,
    };
    const std::vector<float> w_b_vals = {
        1.0004f, 0.0f,   0.0f,  0.0f,   2.0f,  0.25f,
        -0.25f,  0.125f, -0.5f, 0.125f, 0.25f, -0.25f,
    };
    const std::vector<float> b_b_vals = {1.0004f, 0.125f, -0.125f};
    const std::vector<float> dy_b_vals = {
        2.0f, -1.0f, 0.25f, 1.0f, 0.5f, -0.5f,
    };
    auto x_b_src = MakeTensorF32(x_b_vals, {2, 4}, dev, false);
    auto x_b = std::make_shared<Tensor>(x_b_src->To(DataType::kFLOAT16));
    x_b->set_requires_grad(true);
    auto w_b = MakeTensorF32(w_b_vals, {3, 4}, dev, true);
    auto b_b = MakeTensorF32(b_b_vals, {3}, dev, true);
    auto dy_b_src = MakeTensorF32(dy_b_vals, {2, 3}, dev, false);
    auto dy_b = std::make_shared<Tensor>(dy_b_src->To(DataType::kFLOAT16));

    auto y_b = std::make_shared<infini_train::autograd::Linear>()->Apply(
        {x_b, w_b, b_b})[0];
    ASSERT_EQ(y_b->Dtype(), DataType::kFLOAT16);
    y_b->Backward(dy_b);

    ASSERT_NE(x_b->grad(), nullptr);
    ASSERT_EQ(x_b->grad()->Dtype(), DataType::kFLOAT16);
    ASSERT_NO_FATAL_FAILURE(ExpectGradF32AndFinite(w_b));
    ASSERT_NO_FATAL_FAILURE(ExpectGradF32AndFinite(b_b));

    auto w_b_fp16 = std::make_shared<Tensor>(w_b->To(DataType::kFLOAT16));
    auto b_b_fp16 = std::make_shared<Tensor>(b_b->To(DataType::kFLOAT16));
    const auto x_b_fp16_vals =
        ReadTensorF32(std::make_shared<Tensor>(x_b->To(DataType::kFLOAT32)));
    const auto w_b_fp16_vals = ReadTensorF32(
        std::make_shared<Tensor>(w_b_fp16->To(DataType::kFLOAT32)));
    const auto b_b_fp16_vals = ReadTensorF32(
        std::make_shared<Tensor>(b_b_fp16->To(DataType::kFLOAT32)));
    const auto dy_b_f32_vals =
        ReadTensorF32(std::make_shared<Tensor>(dy_b->To(DataType::kFLOAT32)));
    std::vector<float> y_b_ref(2 * 3, 0.0f);
    std::vector<float> dx_b_ref(2 * 4, 0.0f);
    std::vector<float> dw_b_ref(3 * 4, 0.0f);
    std::vector<float> db_b_ref(3, 0.0f);
    for (int64_t n = 0; n < 2; ++n) {
      for (int64_t o = 0; o < 3; ++o) {
        double y_acc = static_cast<double>(b_b_fp16_vals[o]);
        for (int64_t i = 0; i < 4; ++i) {
          y_acc += static_cast<double>(x_b_fp16_vals[n * 4 + i]) *
                   static_cast<double>(w_b_fp16_vals[o * 4 + i]);
          dx_b_ref[n * 4 + i] = static_cast<float>(
              static_cast<double>(dx_b_ref[n * 4 + i]) +
              static_cast<double>(dy_b_f32_vals[n * 3 + o]) *
                  static_cast<double>(w_b_fp16_vals[o * 4 + i]));
          dw_b_ref[o * 4 + i] = static_cast<float>(
              static_cast<double>(dw_b_ref[o * 4 + i]) +
              static_cast<double>(dy_b_f32_vals[n * 3 + o]) *
                  static_cast<double>(x_b_fp16_vals[n * 4 + i]));
        }
        y_b_ref[n * 3 + o] = static_cast<float>(y_acc);
        db_b_ref[o] =
            static_cast<float>(static_cast<double>(db_b_ref[o]) +
                               static_cast<double>(dy_b_f32_vals[n * 3 + o]));
      }
    }
    auto y_b_ref_fp16 = std::make_shared<Tensor>(
        MakeTensorF32(y_b_ref, {2, 3}, dev, false)->To(DataType::kFLOAT16));
    auto dx_b_ref_fp16 = std::make_shared<Tensor>(
        MakeTensorF32(dx_b_ref, {2, 4}, dev, false)->To(DataType::kFLOAT16));
    const auto y_b_exp = ReadTensorF32(
        std::make_shared<Tensor>(y_b_ref_fp16->To(DataType::kFLOAT32)));
    const auto dx_b_exp = ReadTensorF32(
        std::make_shared<Tensor>(dx_b_ref_fp16->To(DataType::kFLOAT32)));
    const auto y_b_actual =
        ReadTensorF32(std::make_shared<Tensor>(y_b->To(DataType::kFLOAT32)));
    const auto dx_b_actual = ReadTensorF32(
        std::make_shared<Tensor>(x_b->grad()->To(DataType::kFLOAT32)));
    std::vector<float> dw_b_actual;
    std::vector<float> db_b_actual;
    ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(w_b, &dw_b_actual));
    ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(b_b, &db_b_actual));
    ExpectMaxAbsLe(y_b_actual, y_b_exp, 1e-4f);
    ExpectMaxAbsLe(dx_b_actual, dx_b_exp, 1e-4f);
    ExpectMaxAbsLe(dw_b_actual, dw_b_ref, 1e-5f);
    ExpectMaxAbsLe(db_b_actual, db_b_ref, 1e-5f);
  }
}

TEST_P(AutogradVisionOpsTest, BatchNorm2dSemiPrecisionAndPersistentModes) {
  const Device dev = GetDevice();
  ScopedUnsetEnv unset_bn("INFINITRAIN_CUDNN_BN");
  ScopedUnsetEnv unset_bn_persistent("INFINITRAIN_CUDNN_BN_PERSISTENT");
  ScopedUnsetEnv unset_det("INFINITRAIN_DETERMINISTIC");

  std::vector<ConvBackend> backends = {ConvBackend::kAuto};
  if (dev.IsCUDA() && IsCudnnAvailable()) {
    backends = {ConvBackend::kCustom, ConvBackend::kCudnn};
  }

  const std::vector<int64_t> dims = {2, 4, 8, 8};
  const int64_t channels = dims[1];
  const size_t total =
      static_cast<size_t>(dims[0] * dims[1] * dims[2] * dims[3]);
  const float momentum = 0.1f;
  const float eps = 1e-5f;

  const auto x_vals = MakeDeterministicValues(total, 0.6f, 0.1f, 211);
  const auto dy_vals = MakeDeterministicValues(total, 0.5f, -0.05f, 223);
  const auto w_vals =
      MakeDeterministicValues(static_cast<size_t>(channels), 0.3f, 1.0f, 227);
  const auto b_vals =
      MakeDeterministicValues(static_cast<size_t>(channels), 0.2f, 0.05f, 229);
  const auto rm_init =
      MakeDeterministicValues(static_cast<size_t>(channels), 0.2f, 0.0f, 233);
  const std::vector<float> rv_init = {0.8f, 1.2f, 0.5f, 1.5f};

  for (ConvBackend backend : backends) {
    SCOPED_TRACE(static_cast<int>(backend));
    ConvBackendScope backend_scope(backend);

    for (DataType dt : {DataType::kFLOAT16, DataType::kBFLOAT16}) {
      SCOPED_TRACE(static_cast<int>(dt));
      const float tol = (dt == DataType::kBFLOAT16) ? 5e-2f : 2e-2f;
      for (bool training : {true, false}) {
        SCOPED_TRACE(training);
        for (int disabled = 0; disabled < 3; ++disabled) {
          SCOPED_TRACE(disabled);
          const bool req_x = (disabled != 1);
          const bool req_w = (disabled != 2);
          const bool req_b = (disabled != 2);

          auto x_src = MakeTensorF32(x_vals, dims, dev, false);
          auto x = std::make_shared<Tensor>(x_src->To(dt));
          x->set_requires_grad(req_x);
          auto w = MakeTensorF32(w_vals, {channels}, dev, req_w);
          auto b = MakeTensorF32(b_vals, {channels}, dev, req_b);
          auto rm = MakeTensorF32(rm_init, {channels}, dev, false);
          auto rv = MakeTensorF32(rv_init, {channels}, dev, false);
          auto dy_src = MakeTensorF32(dy_vals, dims, dev, false);
          auto dy = std::make_shared<Tensor>(dy_src->To(dt));

          const auto x_rounded = ReadTensorF32(
              std::make_shared<Tensor>(x->To(DataType::kFLOAT32)));
          const auto dy_rounded = ReadTensorF32(
              std::make_shared<Tensor>(dy->To(DataType::kFLOAT32)));
          std::vector<float> y_ref;
          std::vector<float> dx_ref;
          std::vector<float> dw_ref;
          std::vector<float> db_ref;
          std::vector<float> rm_ref;
          std::vector<float> rv_ref;
          RefBatchNorm2dForwardBackward(x_rounded, &w_vals, &b_vals, &rm_init,
                                        &rv_init, dy_rounded, dims, training,
                                        momentum, eps, &y_ref, &dx_ref, &dw_ref,
                                        &db_ref, &rm_ref, &rv_ref);

          auto y = std::make_shared<infini_train::autograd::BatchNorm2d>(
                       rm, rv, training, momentum, eps)
                       ->Apply({x, w, b})[0];
          ASSERT_EQ(y->Dtype(), dt);
          ASSERT_EQ(rm->Dtype(), DataType::kFLOAT32);
          ASSERT_EQ(rv->Dtype(), DataType::kFLOAT32);
          const auto y_actual = ReadTensorF32(
              std::make_shared<Tensor>(y->To(DataType::kFLOAT32)));
          ExpectRelL2AndMaxAbsLe(y_actual, y_ref, tol, tol);
          ExpectMaxAbsLe(ReadTensorF32(rm), rm_ref, training ? 1e-3f : 0.0f);
          ExpectMaxAbsLe(ReadTensorF32(rv), rv_ref, training ? 1e-3f : 0.0f);

          y->Backward(dy);
          if (req_x) {
            ASSERT_NE(x->grad(), nullptr);
            ASSERT_EQ(x->grad()->Dtype(), dt);
            const auto dx_actual = ReadTensorF32(
                std::make_shared<Tensor>(x->grad()->To(DataType::kFLOAT32)));
            ExpectRelL2AndMaxAbsLe(dx_actual, dx_ref, tol, tol);
          } else {
            EXPECT_EQ(x->grad(), nullptr);
          }
          if (req_w) {
            std::vector<float> dw_actual;
            ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(w, &dw_actual));
            ExpectRelL2AndMaxAbsLe(dw_actual, dw_ref, tol, tol);
          } else {
            EXPECT_EQ(w->grad(), nullptr);
          }
          if (req_b) {
            std::vector<float> db_actual;
            ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(b, &db_actual));
            ExpectRelL2AndMaxAbsLe(db_actual, db_ref, tol, tol);
          } else {
            EXPECT_EQ(b->grad(), nullptr);
          }
        }
      }
    }

    if (backend == ConvBackend::kCudnn) {
      for (DataType dt : {DataType::kFLOAT32, DataType::kFLOAT16}) {
        SCOPED_TRACE(static_cast<int>(dt));
        const bool is_fp32 = (dt == DataType::kFLOAT32);
        const float tol = is_fp32 ? 1e-4f : 2e-2f;
        for (int disabled : {0, 1}) {
          SCOPED_TRACE(disabled);
          const bool req_x = (disabled == 0);
          std::vector<float> y_modes[4];
          std::vector<float> dx_modes[4];
          std::vector<float> dw_modes[4];
          std::vector<float> db_modes[4];
          std::vector<float> rm_modes[4];
          std::vector<float> rv_modes[4];

          for (int mode = 0; mode < 4; ++mode) {
            auto run_once = [&]() {
              auto x_src = MakeTensorF32(x_vals, dims, dev, false);
              auto x =
                  is_fp32 ? x_src : std::make_shared<Tensor>(x_src->To(dt));
              x->set_requires_grad(req_x);
              auto w = MakeTensorF32(w_vals, {channels}, dev, true);
              auto b = MakeTensorF32(b_vals, {channels}, dev, true);
              auto rm = MakeTensorF32(rm_init, {channels}, dev, false);
              auto rv = MakeTensorF32(rv_init, {channels}, dev, false);
              auto dy_src = MakeTensorF32(dy_vals, dims, dev, false);
              auto dy =
                  is_fp32 ? dy_src : std::make_shared<Tensor>(dy_src->To(dt));

              const auto x_r = is_fp32 ? x_vals
                                       : ReadTensorF32(std::make_shared<Tensor>(
                                             x->To(DataType::kFLOAT32)));
              const auto dy_r = is_fp32
                                    ? dy_vals
                                    : ReadTensorF32(std::make_shared<Tensor>(
                                          dy->To(DataType::kFLOAT32)));
              std::vector<float> y_ref;
              std::vector<float> dx_ref;
              std::vector<float> dw_ref;
              std::vector<float> db_ref;
              std::vector<float> rm_ref;
              std::vector<float> rv_ref;
              RefBatchNorm2dForwardBackward(x_r, &w_vals, &b_vals, &rm_init,
                                            &rv_init, dy_r, dims, true,
                                            momentum, eps, &y_ref, &dx_ref,
                                            &dw_ref, &db_ref, &rm_ref, &rv_ref);

              auto y = std::make_shared<infini_train::autograd::BatchNorm2d>(
                           rm, rv, true, momentum, eps)
                           ->Apply({x, w, b})[0];
              ASSERT_EQ(y->Dtype(), dt);
              y_modes[mode] = is_fp32 ? ReadTensorF32(y)
                                      : ReadTensorF32(std::make_shared<Tensor>(
                                            y->To(DataType::kFLOAT32)));
              rm_modes[mode] = ReadTensorF32(rm);
              rv_modes[mode] = ReadTensorF32(rv);
              ExpectRelL2AndMaxAbsLe(y_modes[mode], y_ref, tol, tol);
              ExpectMaxAbsLe(rm_modes[mode], rm_ref, is_fp32 ? 1e-4f : 1e-3f);
              ExpectMaxAbsLe(rv_modes[mode], rv_ref, is_fp32 ? 1e-4f : 1e-3f);

              y->Backward(dy);
              if (req_x) {
                ASSERT_NE(x->grad(), nullptr);
                ASSERT_EQ(x->grad()->Dtype(), dt);
                dx_modes[mode] = is_fp32
                                     ? ReadTensorF32(x->grad())
                                     : ReadTensorF32(std::make_shared<Tensor>(
                                           x->grad()->To(DataType::kFLOAT32)));
                ExpectRelL2AndMaxAbsLe(dx_modes[mode], dx_ref, tol, tol);
              } else {
                EXPECT_EQ(x->grad(), nullptr);
              }
              ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(w, &dw_modes[mode]));
              ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(b, &db_modes[mode]));
              ExpectRelL2AndMaxAbsLe(dw_modes[mode], dw_ref, tol, tol);
              ExpectRelL2AndMaxAbsLe(db_modes[mode], db_ref, tol, tol);
            };
            if (mode == 0) {
              ScopedSetEnv non_persist("INFINITRAIN_CUDNN_BN_PERSISTENT", "0");
              ASSERT_NO_FATAL_FAILURE(run_once());
            } else if (mode == 1) {
              ScopedUnsetEnv persist("INFINITRAIN_CUDNN_BN_PERSISTENT");
              ASSERT_NO_FATAL_FAILURE(run_once());
            } else if (mode == 2) {
              ScopedSetEnv force_fb("INFINITRAIN_CUDNN_BN_PERSISTENT",
                                    "fallback_test");
              ASSERT_NO_FATAL_FAILURE(run_once());
            } else {
              ScopedSetEnv force_bwd_fb("INFINITRAIN_CUDNN_BN_PERSISTENT",
                                        "bwd_fallback_test");
              ASSERT_NO_FATAL_FAILURE(run_once());

              // Prove persistent forward genuinely returned mode == 2 before
              // simulated backward fallback runs with disabled-grad scratch.
              auto xd_src = MakeTensorF32(x_vals, dims, dev, false);
              auto xd =
                  is_fp32 ? xd_src : std::make_shared<Tensor>(xd_src->To(dt));
              auto wd = MakeTensorF32(w_vals, {channels}, dev, false);
              auto bd = MakeTensorF32(b_vals, {channels}, dev, false);
              auto rmd = MakeTensorF32(rm_init, {channels}, dev, false);
              auto rvd = MakeTensorF32(rv_init, {channels}, dev, false);
              auto dyd_src = MakeTensorF32(dy_vals, dims, dev, false);
              auto dyd =
                  is_fp32 ? dyd_src : std::make_shared<Tensor>(dyd_src->To(dt));
              auto fwd_tuple =
                  infini_train::Dispatcher::Instance()
                      .Call<std::tuple<std::shared_ptr<Tensor>,
                                       std::shared_ptr<Tensor>,
                                       std::shared_ptr<Tensor>, int>>(
                          {dev.type(), "BatchNorm2dForward"}, xd, wd, bd, rmd,
                          rvd, true, momentum, eps);
              ASSERT_EQ(std::get<3>(fwd_tuple), 2);
              ASSERT_NE(std::get<0>(fwd_tuple), nullptr);
              ASSERT_NE(std::get<1>(fwd_tuple), nullptr);
              ASSERT_NE(std::get<2>(fwd_tuple), nullptr);
              ASSERT_EQ(std::get<0>(fwd_tuple)->Dtype(), dt);
              ASSERT_EQ(std::get<1>(fwd_tuple)->Dtype(), DataType::kFLOAT32);
              ASSERT_EQ(std::get<2>(fwd_tuple)->Dtype(), DataType::kFLOAT32);
              auto bwd_tuple =
                  infini_train::Dispatcher::Instance()
                      .Call<std::tuple<std::shared_ptr<Tensor>,
                                       std::shared_ptr<Tensor>,
                                       std::shared_ptr<Tensor>, int>>(
                          {dev.type(), "BatchNorm2dBackward"}, xd, dyd, wd,
                          std::get<1>(fwd_tuple), std::get<2>(fwd_tuple), true,
                          req_x, true, true, eps, std::get<3>(fwd_tuple));
              ASSERT_EQ(std::get<3>(bwd_tuple), 0);
              if (req_x) {
                ASSERT_NE(std::get<0>(bwd_tuple), nullptr);
                ASSERT_EQ(std::get<0>(bwd_tuple)->Dtype(), dt);
                const auto dxd_vals =
                    is_fp32
                        ? ReadTensorF32(std::get<0>(bwd_tuple))
                        : ReadTensorF32(std::make_shared<Tensor>(
                              std::get<0>(bwd_tuple)->To(DataType::kFLOAT32)));
                ExpectMaxAbsLe(dxd_vals, dx_modes[0], tol);
              } else {
                EXPECT_EQ(std::get<0>(bwd_tuple), nullptr);
              }
              ASSERT_NE(std::get<1>(bwd_tuple), nullptr);
              ASSERT_NE(std::get<2>(bwd_tuple), nullptr);
              ASSERT_EQ(std::get<1>(bwd_tuple)->Dtype(), DataType::kFLOAT32);
              ASSERT_EQ(std::get<2>(bwd_tuple)->Dtype(), DataType::kFLOAT32);
              ExpectMaxAbsLe(ReadTensorF32(std::get<1>(bwd_tuple)), dw_modes[0],
                             tol);
              ExpectMaxAbsLe(ReadTensorF32(std::get<2>(bwd_tuple)), db_modes[0],
                             tol);
            }
          }

          for (int cmp = 1; cmp <= 3; ++cmp) {
            ExpectMaxAbsLe(y_modes[cmp], y_modes[0], tol);
            ExpectMaxAbsLe(rm_modes[cmp], rm_modes[0], is_fp32 ? 1e-4f : 1e-3f);
            ExpectMaxAbsLe(rv_modes[cmp], rv_modes[0], is_fp32 ? 1e-4f : 1e-3f);
            if (req_x) {
              ExpectMaxAbsLe(dx_modes[cmp], dx_modes[0], tol);
            }
            ExpectMaxAbsLe(dw_modes[cmp], dw_modes[0], tol);
            ExpectMaxAbsLe(db_modes[cmp], db_modes[0], tol);
          }
        }

        // Verify deterministic env policy alignment with PyTorch cuDNN BN.
        struct PolicyCase {
          const char *persist;
          const char *det;
          int expected_fwd_mode;
          int expected_bwd_mode;
        };
        const PolicyCase policy_cases[] = {
            {nullptr, nullptr, 2, 2},
            {nullptr, "0", 2, 2},
            {nullptr, "1", 1, 1},
            {nullptr, "01", 1, 1},
            {nullptr, "00", 1, 1},
            {nullptr, "false", 1, 1},
            {"", "", 2, 2},
            {"", "1", 1, 1},
            {"1", "1", 2, 2},
            {"0", "0", 1, 1},
            {"fallback_test", "1", 1, 1},
            {"bwd_fallback_test", "1", 2, 0},
        };
        const size_t num_policy_cases =
            sizeof(policy_cases) / sizeof(policy_cases[0]);
        for (size_t pc_idx = 0; pc_idx < num_policy_cases; ++pc_idx) {
          const auto &pc = policy_cases[pc_idx];
          SCOPED_TRACE(pc_idx);
          std::unique_ptr<ScopedUnsetEnv> u_p;
          std::unique_ptr<ScopedSetEnv> s_p;
          std::unique_ptr<ScopedUnsetEnv> u_d;
          std::unique_ptr<ScopedSetEnv> s_d;
          if (pc.persist == nullptr) {
            u_p = std::make_unique<ScopedUnsetEnv>(
                "INFINITRAIN_CUDNN_BN_PERSISTENT");
          } else {
            s_p = std::make_unique<ScopedSetEnv>(
                "INFINITRAIN_CUDNN_BN_PERSISTENT", pc.persist);
          }
          if (pc.det == nullptr) {
            u_d = std::make_unique<ScopedUnsetEnv>("INFINITRAIN_DETERMINISTIC");
          } else {
            s_d = std::make_unique<ScopedSetEnv>("INFINITRAIN_DETERMINISTIC",
                                                 pc.det);
          }

          auto xp_src = MakeTensorF32(x_vals, dims, dev, false);
          auto xp = is_fp32 ? xp_src : std::make_shared<Tensor>(xp_src->To(dt));
          auto wp = MakeTensorF32(w_vals, {channels}, dev, false);
          auto bp = MakeTensorF32(b_vals, {channels}, dev, false);
          auto rmp = MakeTensorF32(rm_init, {channels}, dev, false);
          auto rvp = MakeTensorF32(rv_init, {channels}, dev, false);
          auto dyp_src = MakeTensorF32(dy_vals, dims, dev, false);
          auto dyp =
              is_fp32 ? dyp_src : std::make_shared<Tensor>(dyp_src->To(dt));

          const auto xp_r = is_fp32 ? x_vals
                                    : ReadTensorF32(std::make_shared<Tensor>(
                                          xp->To(DataType::kFLOAT32)));
          const auto dyp_r = is_fp32 ? dy_vals
                                     : ReadTensorF32(std::make_shared<Tensor>(
                                           dyp->To(DataType::kFLOAT32)));
          std::vector<float> y_ref;
          std::vector<float> dx_ref;
          std::vector<float> dw_ref;
          std::vector<float> db_ref;
          std::vector<float> rm_ref;
          std::vector<float> rv_ref;
          RefBatchNorm2dForwardBackward(xp_r, &w_vals, &b_vals, &rm_init,
                                        &rv_init, dyp_r, dims, true, momentum,
                                        eps, &y_ref, &dx_ref, &dw_ref, &db_ref,
                                        &rm_ref, &rv_ref);

          auto fwd_tuple = infini_train::Dispatcher::Instance()
                               .Call<std::tuple<std::shared_ptr<Tensor>,
                                                std::shared_ptr<Tensor>,
                                                std::shared_ptr<Tensor>, int>>(
                                   {dev.type(), "BatchNorm2dForward"}, xp, wp,
                                   bp, rmp, rvp, true, momentum, eps);
          ASSERT_NE(std::get<0>(fwd_tuple), nullptr);
          ASSERT_NE(std::get<1>(fwd_tuple), nullptr);
          ASSERT_NE(std::get<2>(fwd_tuple), nullptr);
          ASSERT_EQ(std::get<0>(fwd_tuple)->Dtype(), dt);
          ASSERT_EQ(std::get<1>(fwd_tuple)->Dtype(), DataType::kFLOAT32);
          ASSERT_EQ(std::get<2>(fwd_tuple)->Dtype(), DataType::kFLOAT32);
          ASSERT_EQ(std::get<3>(fwd_tuple), pc.expected_fwd_mode);
          const auto yp_vals =
              is_fp32 ? ReadTensorF32(std::get<0>(fwd_tuple))
                      : ReadTensorF32(std::make_shared<Tensor>(
                            std::get<0>(fwd_tuple)->To(DataType::kFLOAT32)));
          ExpectRelL2AndMaxAbsLe(yp_vals, y_ref, tol, tol);
          ExpectMaxAbsLe(ReadTensorF32(rmp), rm_ref, is_fp32 ? 1e-4f : 1e-3f);
          ExpectMaxAbsLe(ReadTensorF32(rvp), rv_ref, is_fp32 ? 1e-4f : 1e-3f);

          auto bwd_tuple =
              infini_train::Dispatcher::Instance()
                  .Call<std::tuple<std::shared_ptr<Tensor>,
                                   std::shared_ptr<Tensor>,
                                   std::shared_ptr<Tensor>, int>>(
                      {dev.type(), "BatchNorm2dBackward"}, xp, dyp, wp,
                      std::get<1>(fwd_tuple), std::get<2>(fwd_tuple), true,
                      true, true, true, eps, std::get<3>(fwd_tuple));
          ASSERT_EQ(std::get<3>(bwd_tuple), pc.expected_bwd_mode);
          ASSERT_NE(std::get<0>(bwd_tuple), nullptr);
          ASSERT_NE(std::get<1>(bwd_tuple), nullptr);
          ASSERT_NE(std::get<2>(bwd_tuple), nullptr);
          ASSERT_EQ(std::get<0>(bwd_tuple)->Dtype(), dt);
          ASSERT_EQ(std::get<1>(bwd_tuple)->Dtype(), DataType::kFLOAT32);
          ASSERT_EQ(std::get<2>(bwd_tuple)->Dtype(), DataType::kFLOAT32);
          const auto dxp_vals =
              is_fp32 ? ReadTensorF32(std::get<0>(bwd_tuple))
                      : ReadTensorF32(std::make_shared<Tensor>(
                            std::get<0>(bwd_tuple)->To(DataType::kFLOAT32)));
          ExpectRelL2AndMaxAbsLe(dxp_vals, dx_ref, tol, tol);
          ExpectRelL2AndMaxAbsLe(ReadTensorF32(std::get<1>(bwd_tuple)), dw_ref,
                                 tol, tol);
          ExpectRelL2AndMaxAbsLe(ReadTensorF32(std::get<2>(bwd_tuple)), db_ref,
                                 tol, tol);
        }

        // Flip INFINITRAIN_DETERMINISTIC between forward and backward in both
        // directions; backward must honor saved forward mode and stay accurate.
        struct FlipCase {
          const char *fwd_det;
          const char *bwd_det;
          int expected_mode;
        };
        const FlipCase flip_cases[] = {
            {nullptr, "1", 2},
            {"1", "0", 1},
        };
        const size_t num_flip_cases =
            sizeof(flip_cases) / sizeof(flip_cases[0]);
        for (size_t flip_idx = 0; flip_idx < num_flip_cases; ++flip_idx) {
          const auto &fc = flip_cases[flip_idx];
          SCOPED_TRACE(flip_idx);
          ScopedUnsetEnv unset_p("INFINITRAIN_CUDNN_BN_PERSISTENT");
          auto xf_src = MakeTensorF32(x_vals, dims, dev, false);
          auto xf = is_fp32 ? xf_src : std::make_shared<Tensor>(xf_src->To(dt));
          auto wf = MakeTensorF32(w_vals, {channels}, dev, false);
          auto bf = MakeTensorF32(b_vals, {channels}, dev, false);
          auto rmf = MakeTensorF32(rm_init, {channels}, dev, false);
          auto rvf = MakeTensorF32(rv_init, {channels}, dev, false);
          auto dyf_src = MakeTensorF32(dy_vals, dims, dev, false);
          auto dyf =
              is_fp32 ? dyf_src : std::make_shared<Tensor>(dyf_src->To(dt));

          const auto xf_r = is_fp32 ? x_vals
                                    : ReadTensorF32(std::make_shared<Tensor>(
                                          xf->To(DataType::kFLOAT32)));
          const auto dyf_r = is_fp32 ? dy_vals
                                     : ReadTensorF32(std::make_shared<Tensor>(
                                           dyf->To(DataType::kFLOAT32)));
          std::vector<float> y_ref;
          std::vector<float> dx_ref;
          std::vector<float> dw_ref;
          std::vector<float> db_ref;
          std::vector<float> rm_ref;
          std::vector<float> rv_ref;
          RefBatchNorm2dForwardBackward(xf_r, &w_vals, &b_vals, &rm_init,
                                        &rv_init, dyf_r, dims, true, momentum,
                                        eps, &y_ref, &dx_ref, &dw_ref, &db_ref,
                                        &rm_ref, &rv_ref);

          int saved_mode = -1;
          std::shared_ptr<Tensor> saved_mean;
          std::shared_ptr<Tensor> saved_invstd;
          {
            std::unique_ptr<ScopedUnsetEnv> u_fwd;
            std::unique_ptr<ScopedSetEnv> s_fwd;
            if (fc.fwd_det == nullptr) {
              u_fwd =
                  std::make_unique<ScopedUnsetEnv>("INFINITRAIN_DETERMINISTIC");
            } else {
              s_fwd = std::make_unique<ScopedSetEnv>(
                  "INFINITRAIN_DETERMINISTIC", fc.fwd_det);
            }
            auto fwd_tuple =
                infini_train::Dispatcher::Instance()
                    .Call<std::tuple<std::shared_ptr<Tensor>,
                                     std::shared_ptr<Tensor>,
                                     std::shared_ptr<Tensor>, int>>(
                        {dev.type(), "BatchNorm2dForward"}, xf, wf, bf, rmf,
                        rvf, true, momentum, eps);
            saved_mode = std::get<3>(fwd_tuple);
            ASSERT_EQ(saved_mode, fc.expected_mode);
            ASSERT_NE(std::get<0>(fwd_tuple), nullptr);
            ASSERT_NE(std::get<1>(fwd_tuple), nullptr);
            ASSERT_NE(std::get<2>(fwd_tuple), nullptr);
            ASSERT_EQ(std::get<0>(fwd_tuple)->Dtype(), dt);
            ASSERT_EQ(std::get<1>(fwd_tuple)->Dtype(), DataType::kFLOAT32);
            ASSERT_EQ(std::get<2>(fwd_tuple)->Dtype(), DataType::kFLOAT32);
            saved_mean = std::get<1>(fwd_tuple);
            saved_invstd = std::get<2>(fwd_tuple);
          }
          {
            ScopedSetEnv set_det_bwd("INFINITRAIN_DETERMINISTIC", fc.bwd_det);
            auto bwd_tuple =
                infini_train::Dispatcher::Instance()
                    .Call<std::tuple<std::shared_ptr<Tensor>,
                                     std::shared_ptr<Tensor>,
                                     std::shared_ptr<Tensor>, int>>(
                        {dev.type(), "BatchNorm2dBackward"}, xf, dyf, wf,
                        saved_mean, saved_invstd, true, true, true, true, eps,
                        saved_mode);
            ASSERT_EQ(std::get<3>(bwd_tuple), fc.expected_mode);
            ASSERT_NE(std::get<0>(bwd_tuple), nullptr);
            ASSERT_NE(std::get<1>(bwd_tuple), nullptr);
            ASSERT_NE(std::get<2>(bwd_tuple), nullptr);
            ASSERT_EQ(std::get<0>(bwd_tuple)->Dtype(), dt);
            ASSERT_EQ(std::get<1>(bwd_tuple)->Dtype(), DataType::kFLOAT32);
            ASSERT_EQ(std::get<2>(bwd_tuple)->Dtype(), DataType::kFLOAT32);
            const auto dxf_vals =
                is_fp32 ? ReadTensorF32(std::get<0>(bwd_tuple))
                        : ReadTensorF32(std::make_shared<Tensor>(
                              std::get<0>(bwd_tuple)->To(DataType::kFLOAT32)));
            ExpectRelL2AndMaxAbsLe(dxf_vals, dx_ref, tol, tol);
            ExpectRelL2AndMaxAbsLe(ReadTensorF32(std::get<1>(bwd_tuple)),
                                   dw_ref, tol, tol);
            ExpectRelL2AndMaxAbsLe(ReadTensorF32(std::get<2>(bwd_tuple)),
                                   db_ref, tol, tol);
          }
        }
      }
    }
  }
}

TEST_P(AutogradVisionOpsTest, Conv2dCustomWinograd3x3S1P1EvenOddAndAutocast) {
  const Device dev = GetDevice();
  ConvBackendScope custom_scope(ConvBackend::kCustom);
  const Conv2dParams p{.stride_h = 1,
                       .stride_w = 1,
                       .pad_h = 1,
                       .pad_w = 1,
                       .dilation_h = 1,
                       .dilation_w = 1,
                       .groups = 1};

  struct WinogradCase {
    std::vector<int64_t> in_dims;
    int64_t c_out;
    bool with_bias;
    int seed;
  };
  const std::vector<WinogradCase> cases = {
      {{2, 4, 8, 8}, 6, true, 307},  {{3, 5, 7, 9}, 7, false, 311},
      {{1, 3, 5, 5}, 4, true, 313},  {{2, 3, 1, 5}, 4, true, 317},
      {{1, 4, 1, 1}, 3, false, 319}, {{2, 4, 6, 7}, 5, true, 321},
  };

  for (const auto &tc : cases) {
    SCOPED_TRACE(tc.seed);
    const std::vector<int64_t> w_dims = {tc.c_out, tc.in_dims[1], 3, 3};
    const std::vector<int64_t> out_dims = {tc.in_dims[0], tc.c_out,
                                           tc.in_dims[2], tc.in_dims[3]};
    const size_t x_sz = static_cast<size_t>(tc.in_dims[0] * tc.in_dims[1] *
                                            tc.in_dims[2] * tc.in_dims[3]);
    const size_t w_sz = static_cast<size_t>(tc.c_out * tc.in_dims[1] * 9);
    const size_t y_sz = static_cast<size_t>(out_dims[0] * out_dims[1] *
                                            out_dims[2] * out_dims[3]);

    const auto x_vals = MakeDeterministicValues(x_sz, 0.5f, 0.05f, tc.seed);
    const auto w_vals =
        MakeDeterministicValues(w_sz, 0.3f, -0.02f, tc.seed + 1);
    const auto b_vals = MakeDeterministicValues(static_cast<size_t>(tc.c_out),
                                                0.2f, 0.03f, tc.seed + 2);
    const auto dy_vals =
        MakeDeterministicValues(y_sz, 0.4f, -0.04f, tc.seed + 3);

    std::vector<float> y_ref;
    std::vector<float> dx_ref;
    std::vector<float> dw_ref;
    std::vector<float> db_ref;
    RefConv2dForwardBackward(x_vals, w_vals, tc.with_bias ? &b_vals : nullptr,
                             dy_vals, tc.in_dims, w_dims, p, &y_ref, &dx_ref,
                             &dw_ref, tc.with_bias ? &db_ref : nullptr);

    auto x = MakeTensorF32(x_vals, tc.in_dims, dev, true);
    auto w = MakeTensorF32(w_vals, w_dims, dev, true);
    auto dy = MakeTensorF32(dy_vals, out_dims, dev, false);
    std::shared_ptr<Tensor> b =
        tc.with_bias ? MakeTensorF32(b_vals, {tc.c_out}, dev, true) : nullptr;
    std::vector<std::shared_ptr<Tensor>> inputs =
        tc.with_bias ? std::vector<std::shared_ptr<Tensor>>{x, w, b}
                     : std::vector<std::shared_ptr<Tensor>>{x, w};

    auto y =
        std::make_shared<infini_train::autograd::Conv2d>(p)->Apply(inputs)[0];
    ASSERT_EQ(y->Dims(), out_dims);
    ExpectMaxAbsLe(ReadTensorF32(y), y_ref, 1e-5f);

    y->Backward(dy);
    ASSERT_NE(x->grad(), nullptr);
    ASSERT_NE(w->grad(), nullptr);
    ExpectMaxAbsLe(ReadTensorF32(x->grad()), dx_ref, 1e-5f);
    ExpectMaxAbsLe(ReadTensorF32(w->grad()), dw_ref, 1e-5f);
    if (tc.with_bias) {
      ASSERT_NE(b->grad(), nullptr);
      ExpectMaxAbsLe(ReadTensorF32(b->grad()), db_ref, 1e-5f);
    }

    if (tc.seed == 307) {
      // Leaf input pruning with requires_grad=false.
      auto x_no_grad = MakeTensorF32(x_vals, tc.in_dims, dev, false);
      auto w2 = MakeTensorF32(w_vals, w_dims, dev, true);
      auto b2 = MakeTensorF32(b_vals, {tc.c_out}, dev, true);
      auto y2 = std::make_shared<infini_train::autograd::Conv2d>(p)->Apply(
          {x_no_grad, w2, b2})[0];
      y2->Backward(dy);
      EXPECT_EQ(x_no_grad->grad(), nullptr);
      ASSERT_NE(w2->grad(), nullptr);
      ASSERT_NE(b2->grad(), nullptr);
      ExpectMaxAbsLe(ReadTensorF32(w2->grad()), dw_ref, 1e-5f);
      ExpectMaxAbsLe(ReadTensorF32(b2->grad()), db_ref, 1e-5f);

      // dX-only pruning with weight requires_grad=false.
      auto x_dx = MakeTensorF32(x_vals, tc.in_dims, dev, true);
      auto w_no_grad = MakeTensorF32(w_vals, w_dims, dev, false);
      auto y_dx = std::make_shared<infini_train::autograd::Conv2d>(p)->Apply(
          {x_dx, w_no_grad})[0];
      y_dx->Backward(dy);
      ASSERT_NE(x_dx->grad(), nullptr);
      EXPECT_EQ(w_no_grad->grad(), nullptr);
      ExpectMaxAbsLe(ReadTensorF32(x_dx->grad()), dx_ref, 1e-5f);

      // Autocast FP16 and BF16 Winograd forward/backward checks.
      for (DataType amp_dtype : {DataType::kFLOAT16, DataType::kBFLOAT16}) {
        SCOPED_TRACE(static_cast<int>(amp_dtype));
        const float tol = (amp_dtype == DataType::kBFLOAT16) ? 5e-2f : 2e-2f;
        auto xa = MakeTensorF32(x_vals, tc.in_dims, dev, true);
        auto wa = MakeTensorF32(w_vals, w_dims, dev, true);
        auto ba = MakeTensorF32(b_vals, {tc.c_out}, dev, true);
        auto dya = std::make_shared<Tensor>(dy->To(amp_dtype));

        AutocastGuard amp_guard(dev.type(), amp_dtype);
        auto ya = std::make_shared<infini_train::autograd::Conv2d>(p)->Apply(
            {xa, wa, ba})[0];
        ASSERT_EQ(ya->Dtype(), amp_dtype);
        const auto ya_f32 =
            ReadTensorF32(std::make_shared<Tensor>(ya->To(DataType::kFLOAT32)));
        ExpectRelL2AndMaxAbsLe(ya_f32, y_ref, tol, tol);

        ya->Backward(dya);
        std::vector<float> dxa_vals;
        std::vector<float> dwa_vals;
        std::vector<float> dba_vals;
        ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(xa, &dxa_vals));
        ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(wa, &dwa_vals));
        ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(ba, &dba_vals));
        ExpectRelL2AndMaxAbsLe(dxa_vals, dx_ref, tol, tol);
        ExpectRelL2AndMaxAbsLe(dwa_vals, dw_ref, tol, tol);
        ExpectRelL2AndMaxAbsLe(dba_vals, db_ref, tol, tol);
      }

      // Reduced-precision odd shape ({2, 4, 5, 7} -> 6).
      const std::vector<int64_t> odd_in = {2, 4, 5, 7};
      const std::vector<int64_t> odd_w = {6, 4, 3, 3};
      const std::vector<int64_t> odd_out = {2, 6, 5, 7};
      const auto ox_v = MakeDeterministicValues(2 * 4 * 5 * 7, 0.4f, 0.0f, 331);
      const auto ow_v = MakeDeterministicValues(6 * 4 * 9, 0.3f, 0.0f, 337);
      const auto ody_v =
          MakeDeterministicValues(2 * 6 * 5 * 7, 0.4f, 0.0f, 347);
      std::vector<float> oy_ref;
      std::vector<float> odx_ref;
      std::vector<float> odw_ref;
      RefConv2dForwardBackward(ox_v, ow_v, nullptr, ody_v, odd_in, odd_w, p,
                               &oy_ref, &odx_ref, &odw_ref, nullptr);
      for (DataType amp_dtype : {DataType::kFLOAT16, DataType::kBFLOAT16}) {
        SCOPED_TRACE(static_cast<int>(amp_dtype));
        const float tol = (amp_dtype == DataType::kBFLOAT16) ? 5e-2f : 2e-2f;
        auto ox = MakeTensorF32(ox_v, odd_in, dev, true);
        auto ow = MakeTensorF32(ow_v, odd_w, dev, true);
        auto ody = std::make_shared<Tensor>(
            MakeTensorF32(ody_v, odd_out, dev, false)->To(amp_dtype));
        AutocastGuard amp_guard(dev.type(), amp_dtype);
        auto oy = std::make_shared<infini_train::autograd::Conv2d>(p)->Apply(
            {ox, ow})[0];
        ASSERT_EQ(oy->Dtype(), amp_dtype);
        ExpectRelL2AndMaxAbsLe(
            ReadTensorF32(std::make_shared<Tensor>(oy->To(DataType::kFLOAT32))),
            oy_ref, tol, tol);
        oy->Backward(ody);
        std::vector<float> odx_vals;
        std::vector<float> odw_vals;
        ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(ox, &odx_vals));
        ASSERT_NO_FATAL_FAILURE(ReadGradF32Checked(ow, &odw_vals));
        ExpectRelL2AndMaxAbsLe(odx_vals, odx_ref, tol, tol);
        ExpectRelL2AndMaxAbsLe(odw_vals, odw_ref, tol, tol);
      }

      // FP16 high-dynamic-range check: 4 * 20000 = 80000 > 65504 would overflow
      // FP16 Winograd intermediates, but FP32 U/V/M storage keeps y & dx exact.
      {
        const std::vector<int64_t> hdr_in = {2, 2, 4, 4};
        const std::vector<int64_t> hdr_w = {2, 2, 3, 3};
        const std::vector<float> hx_f32(2 * 2 * 4 * 4, 20000.0f);
        const std::vector<float> hw_f32(2 * 2 * 9, 1e-3f);
        const std::vector<float> hdy_f32(2 * 2 * 4 * 4, 20000.0f);
        auto hx = std::make_shared<Tensor>(
            MakeTensorF32(hx_f32, hdr_in, dev, false)->To(DataType::kFLOAT16));
        hx->set_requires_grad(true);
        auto hw = std::make_shared<Tensor>(
            MakeTensorF32(hw_f32, hdr_w, dev, false)->To(DataType::kFLOAT16));
        auto hdy = std::make_shared<Tensor>(
            MakeTensorF32(hdy_f32, hdr_in, dev, false)->To(DataType::kFLOAT16));
        const auto hx_r =
            ReadTensorF32(std::make_shared<Tensor>(hx->To(DataType::kFLOAT32)));
        const auto hw_r =
            ReadTensorF32(std::make_shared<Tensor>(hw->To(DataType::kFLOAT32)));
        const auto hdy_r = ReadTensorF32(
            std::make_shared<Tensor>(hdy->To(DataType::kFLOAT32)));
        std::vector<float> hy_ref;
        std::vector<float> hdx_ref;
        std::vector<float> hdw_ref;
        RefConv2dForwardBackward(hx_r, hw_r, nullptr, hdy_r, hdr_in, hdr_w, p,
                                 &hy_ref, &hdx_ref, &hdw_ref, nullptr);
        auto hy = std::make_shared<infini_train::autograd::Conv2d>(p)->Apply(
            {hx, hw})[0];
        ASSERT_EQ(hy->Dtype(), DataType::kFLOAT16);
        const auto hy_vals =
            ReadTensorF32(std::make_shared<Tensor>(hy->To(DataType::kFLOAT32)));
        for (float v : hy_vals) {
          ASSERT_TRUE(std::isfinite(v));
        }
        ExpectRelL2AndMaxAbsLe(hy_vals, hy_ref, 5e-3f, 1.0f);
        hy->Backward(hdy);
        ASSERT_NE(hx->grad(), nullptr);
        ASSERT_EQ(hx->grad()->Dtype(), DataType::kFLOAT16);
        const auto hdx_vals = ReadTensorF32(
            std::make_shared<Tensor>(hx->grad()->To(DataType::kFLOAT32)));
        for (float v : hdx_vals) {
          ASSERT_TRUE(std::isfinite(v));
        }
        ExpectRelL2AndMaxAbsLe(hdx_vals, hdx_ref, 5e-3f, 1.0f);
      }
    }
  }
}

TEST_P(AutogradVisionOpsTest, ElementwisePrecisionAndBroadcastChecks) {
  const Device dev = GetDevice();

  // FP16 scalar comparison must not narrow float scalar 1.0004f to FP16 1.0f.
  {
    auto x_fp16 = std::make_shared<Tensor>(
        MakeTensorF32({1.0f}, {1}, dev, false)->To(DataType::kFLOAT16));
    auto lt_res =
        std::make_shared<infini_train::autograd::LtScalar>(1.0004f)->Apply(
            {x_fp16})[0];
    auto eq_res =
        std::make_shared<infini_train::autograd::EqualsScalar>(1.0004f)->Apply(
            {x_fp16})[0];
    ASSERT_EQ(lt_res->Dtype(), DataType::kFLOAT16);
    ASSERT_EQ(eq_res->Dtype(), DataType::kFLOAT16);
    EXPECT_FLOAT_EQ(ReadTensorF32(std::make_shared<Tensor>(
                        lt_res->To(DataType::kFLOAT32)))[0],
                    1.0f);
    EXPECT_FLOAT_EQ(ReadTensorF32(std::make_shared<Tensor>(
                        eq_res->To(DataType::kFLOAT32)))[0],
                    0.0f);
  }

  // Valid FP16 one-way broadcast forward and backward.
  {
    auto a = std::make_shared<Tensor>(
        MakeTensorF32({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, dev, false)
            ->To(DataType::kFLOAT16));
    a->set_requires_grad(true);
    auto b = std::make_shared<Tensor>(
        MakeTensorF32({0.5f, 1.5f, -0.5f}, {1, 3}, dev, false)
            ->To(DataType::kFLOAT16));
    b->set_requires_grad(true);
    auto dy = std::make_shared<Tensor>(
        MakeTensorF32({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, dev, false)
            ->To(DataType::kFLOAT16));
    auto y = a + b;
    ASSERT_EQ(y->Dtype(), DataType::kFLOAT16);
    ExpectMaxAbsLe(
        ReadTensorF32(std::make_shared<Tensor>(y->To(DataType::kFLOAT32))),
        {1.5f, 3.5f, 2.5f, 4.5f, 6.5f, 5.5f}, 1e-3f);
    y->Backward(dy);
    ASSERT_NE(a->grad(), nullptr);
    ASSERT_NE(b->grad(), nullptr);
    ExpectMaxAbsLe(ReadTensorF32(std::make_shared<Tensor>(
                       a->grad()->To(DataType::kFLOAT32))),
                   {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, 1e-3f);
    ExpectMaxAbsLe(ReadTensorF32(std::make_shared<Tensor>(
                       b->grad()->To(DataType::kFLOAT32))),
                   {5.0f, 7.0f, 9.0f}, 1e-3f);
  }

  auto make_typed_tensor = [&](DataType dt, const std::vector<int64_t> &dims,
                               auto fill_fn, bool requires_grad = false) {
    auto cpu_t = std::make_shared<Tensor>(dims, dt);
    fill_fn(cpu_t->DataPtr());
    auto t = dev.IsCUDA() ? std::make_shared<Tensor>(cpu_t->To(dev)) : cpu_t;
    if (dev.IsCUDA()) {
      infini_train::core::GetDeviceGuardImpl(dev.type())
          ->SynchronizeDevice(dev);
    }
    t->set_requires_grad(requires_grad);
    return t;
  };
  auto read_typed_vec = [&](const std::shared_ptr<Tensor> &t, auto read_fn) {
    auto cpu_t = t->To(Device());
    infini_train::core::GetDeviceGuardImpl(t->GetDevice().type())
        ->SynchronizeDevice(t->GetDevice());
    read_fn(cpu_t.DataPtr(), cpu_t.NumElements());
  };

  // INT64 exact large-integer comparisons (> 2^53) on both CPU and CUDA.
  {
    const int64_t v_a = (int64_t{1} << 54) + 1;
    const int64_t v_b = (int64_t{1} << 54);
    const float v_b_f = static_cast<float>(v_b);
    auto t_a = make_typed_tensor(DataType::kINT64, {1}, [&](void *p) {
      static_cast<int64_t *>(p)[0] = v_a;
    });
    auto t_b = make_typed_tensor(DataType::kINT64, {1}, [&](void *p) {
      static_cast<int64_t *>(p)[0] = v_b;
    });
    auto eq_ab = std::make_shared<infini_train::autograd::Equals>()->Apply(
        {t_a, t_b})[0];
    auto gt_ab =
        std::make_shared<infini_train::autograd::Gt>()->Apply({t_a, t_b})[0];
    auto eq_sf =
        std::make_shared<infini_train::autograd::EqualsScalar>(v_b_f)->Apply(
            {t_a})[0];
    auto gt_sf =
        std::make_shared<infini_train::autograd::GtScalar>(v_b_f)->Apply(
            {t_a})[0];
    auto read_i64_0 = [&](const std::shared_ptr<Tensor> &t) {
      int64_t out = -1;
      read_typed_vec(t, [&](const void *p, size_t) {
        out = static_cast<const int64_t *>(p)[0];
      });
      return out;
    };
    EXPECT_EQ(read_i64_0(eq_ab), 0);
    EXPECT_EQ(read_i64_0(gt_ab), 1);
    EXPECT_EQ(read_i64_0(eq_sf), 0);
    EXPECT_EQ(read_i64_0(gt_sf), 1);
  }

  // BOOL comparisons and logical ops on both CPU and CUDA.
  {
    auto b_t = make_typed_tensor(DataType::kBOOL, {1}, [](void *p) {
      static_cast<bool *>(p)[0] = true;
    });
    auto b_f = make_typed_tensor(DataType::kBOOL, {1}, [](void *p) {
      static_cast<bool *>(p)[0] = false;
    });
    auto read_bool_0 = [&](const std::shared_ptr<Tensor> &t) {
      bool out = false;
      read_typed_vec(t, [&](const void *p, size_t) {
        out = static_cast<const bool *>(p)[0];
      });
      return out;
    };
    auto eq_tf = std::make_shared<infini_train::autograd::Equals>()->Apply(
        {b_t, b_f})[0];
    auto lt_ft =
        std::make_shared<infini_train::autograd::Lt>()->Apply({b_f, b_t})[0];
    auto or_tf =
        std::make_shared<infini_train::autograd::Or>()->Apply({b_t, b_f})[0];
    auto and_tf =
        std::make_shared<infini_train::autograd::And>()->Apply({b_t, b_f})[0];
    EXPECT_FALSE(read_bool_0(eq_tf));
    EXPECT_TRUE(read_bool_0(lt_ft));
    EXPECT_TRUE(read_bool_0(or_tf));
    EXPECT_FALSE(read_bool_0(and_tf));
  }

  // FLOAT64 full 53-bit precision & broadcast backward on both CPU and CUDA.
  {
    auto td_a = make_typed_tensor(DataType::kFLOAT64, {1}, [](void *p) {
      static_cast<double *>(p)[0] = 16777217.0;
    });
    auto td_b = make_typed_tensor(DataType::kFLOAT64, {1}, [](void *p) {
      static_cast<double *>(p)[0] = 0.0;
    });
    auto td_sum = td_a + td_b;
    ASSERT_EQ(td_sum->Dtype(), DataType::kFLOAT64);
    double d_val = 0.0;
    read_typed_vec(td_sum, [&](const void *p, size_t) {
      d_val = static_cast<const double *>(p)[0];
    });
    EXPECT_EQ(d_val, 16777217.0);

    auto da = make_typed_tensor(
        DataType::kFLOAT64, {2, 3},
        [](void *p) {
          auto *d = static_cast<double *>(p);
          for (int i = 0; i < 6; ++i) {
            d[i] = static_cast<double>(i + 1);
          }
        },
        true);
    auto db = make_typed_tensor(
        DataType::kFLOAT64, {1, 3},
        [](void *p) {
          auto *d = static_cast<double *>(p);
          d[0] = 0.25;
          d[1] = 0.5;
          d[2] = 0.75;
        },
        true);
    auto ddy = make_typed_tensor(DataType::kFLOAT64, {2, 3}, [](void *p) {
      auto *d = static_cast<double *>(p);
      for (int i = 0; i < 6; ++i) {
        d[i] = static_cast<double>(i + 1);
      }
    });
    auto dy_f64 = da + db;
    ASSERT_EQ(dy_f64->Dtype(), DataType::kFLOAT64);
    dy_f64->Backward(ddy);
    ASSERT_NE(db->grad(), nullptr);
    ASSERT_EQ(db->grad()->Dtype(), DataType::kFLOAT64);
    std::vector<double> db_grad(3, 0.0);
    read_typed_vec(db->grad(), [&](const void *p, size_t n) {
      ASSERT_EQ(n, 3u);
      const auto *d = static_cast<const double *>(p);
      db_grad.assign(d, d + 3);
    });
    EXPECT_DOUBLE_EQ(db_grad[0], 5.0);
    EXPECT_DOUBLE_EQ(db_grad[1], 7.0);
    EXPECT_DOUBLE_EQ(db_grad[2], 9.0);
  }

  // Mixed-dtype broadcast backward (FP16 {2, 3} + FP32 {1, 3}).
  {
    auto ma = std::make_shared<Tensor>(
        MakeTensorF32({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, dev, false)
            ->To(DataType::kFLOAT16));
    ma->set_requires_grad(true);
    auto mb = MakeTensorF32({0.25f, 0.5f, 0.75f}, {1, 3}, dev, true);
    auto mdy =
        MakeTensorF32({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, dev, false);
    auto my = ma + mb;
    ASSERT_EQ(my->Dtype(), DataType::kFLOAT32);
    my->Backward(mdy);
    ASSERT_NE(ma->grad(), nullptr);
    ASSERT_EQ(ma->grad()->Dtype(), DataType::kFLOAT16);
    ASSERT_NO_FATAL_FAILURE(ExpectGradF32AndFinite(mb));
    ExpectMaxAbsLe(ReadTensorF32(mb->grad()), {5.0f, 7.0f, 9.0f}, 1e-5f);
  }

  // Invalid broadcast dims with divisible element count ({2, 3} vs {3, 2}),
  // invalid rank ({3} vs {1, 3}), and mismatched backward grad shape.
  {
    ScopedThreadsafeDeathTest death_scope;
    auto bad_a =
        MakeTensorF32({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, dev, false);
    auto bad_b =
        MakeTensorF32({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {3, 2}, dev, false);
    EXPECT_DEATH((void)(bad_a + bad_b), "Incompatible broadcast dims");

    auto rank_a = MakeTensorF32({1.0f, 2.0f, 3.0f}, {3}, dev, false);
    auto rank_b = MakeTensorF32({1.0f, 2.0f, 3.0f}, {1, 3}, dev, false);
    EXPECT_DEATH((void)(rank_a + rank_b), "a.ndim >= b.ndim");

    auto bwd_a =
        MakeTensorF32({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, dev, true);
    auto bwd_b = MakeTensorF32({1.0f, 2.0f, 3.0f}, {1, 3}, dev, true);
    auto bwd_y = bwd_a + bwd_b;
    auto bad_go =
        MakeTensorF32({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {3, 2}, dev, false);
    EXPECT_DEATH(bwd_y->Backward(bad_go), "");
    using TensorPair =
        std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>;
    auto call_bad_add_bwd = [&]() {
      (void)infini_train::Dispatcher::Instance().Call<TensorPair>(
          {dev.type(), "AddBackward"}, bad_go, std::vector<int64_t>{2, 3},
          std::vector<int64_t>{1, 3});
    };
    EXPECT_DEATH(call_bad_add_bwd(), "a_dims == grad_output->Dims");
  }

  // Zero-element forward and backward broadcast ({0, 3} + {1, 3}).
  {
    auto za = make_typed_tensor(
        DataType::kFLOAT32, {0, 3}, [](void *) {}, true);
    auto zb = MakeTensorF32({1.0f, 2.0f, 3.0f}, {1, 3}, dev, true);
    auto zy = za + zb;
    ASSERT_EQ(zy->Dims(), (std::vector<int64_t>{0, 3}));
    auto zgo = make_typed_tensor(DataType::kFLOAT32, {0, 3}, [](void *) {});
    zy->Backward(zgo);
    ASSERT_NE(za->grad(), nullptr);
    EXPECT_EQ(za->grad()->Dims(), (std::vector<int64_t>{0, 3}));
    ASSERT_NE(zb->grad(), nullptr);
    EXPECT_EQ(zb->grad()->Dims(), (std::vector<int64_t>{1, 3}));
    ExpectMaxAbsLe(ReadTensorF32(zb->grad()), {0.0f, 0.0f, 0.0f}, 0.0f);
  }

  // Value-preserving mixed-dtype comparisons on both CPU and CUDA.
  {
    auto u_one = make_typed_tensor(DataType::kUINT64, {1}, [](void *p) {
      static_cast<uint64_t *>(p)[0] = 1ULL;
    });
    auto i_neg1 = make_typed_tensor(DataType::kINT64, {1}, [](void *p) {
      static_cast<int64_t *>(p)[0] = -1LL;
    });
    auto u_max = make_typed_tensor(DataType::kUINT64, {1}, [](void *p) {
      static_cast<uint64_t *>(p)[0] = std::numeric_limits<uint64_t>::max();
    });
    auto read_as_bool = [&](const std::shared_ptr<Tensor> &t) {
      bool out = false;
      read_typed_vec(t, [&](const void *p, size_t) {
        switch (t->Dtype()) {
          case DataType::kBOOL:
            out = static_cast<const bool *>(p)[0];
            break;
          case DataType::kUINT8:
            out = static_cast<const uint8_t *>(p)[0] != 0;
            break;
          case DataType::kINT8:
            out = static_cast<const int8_t *>(p)[0] != 0;
            break;
          case DataType::kINT32:
            out = static_cast<const int32_t *>(p)[0] != 0;
            break;
          case DataType::kUINT32:
            out = static_cast<const uint32_t *>(p)[0] != 0;
            break;
          case DataType::kUINT64:
            out = static_cast<const uint64_t *>(p)[0] != 0;
            break;
          case DataType::kINT64:
            out = static_cast<const int64_t *>(p)[0] != 0;
            break;
          case DataType::kFLOAT16:
          case DataType::kBFLOAT16: {
            auto f32 = std::make_shared<Tensor>(t->To(DataType::kFLOAT32));
            out = ReadTensorF32(f32)[0] != 0.0f;
            break;
          }
          case DataType::kFLOAT32:
            out = static_cast<const float *>(p)[0] != 0.0f;
            break;
          case DataType::kFLOAT64:
            out = static_cast<const double *>(p)[0] != 0.0;
            break;
          default:
            FAIL() << "Unexpected dtype " << static_cast<int>(t->Dtype());
        }
      });
      return out;
    };
    auto gt_ui = std::make_shared<infini_train::autograd::Gt>()->Apply(
        {u_one, i_neg1})[0];
    auto eq_iu = std::make_shared<infini_train::autograd::Equals>()->Apply(
        {i_neg1, u_max})[0];
    EXPECT_TRUE(read_as_bool(gt_ui));
    EXPECT_FALSE(read_as_bool(eq_iu));

    auto b_true = make_typed_tensor(DataType::kBOOL, {1}, [](void *p) {
      static_cast<bool *>(p)[0] = true;
    });
    auto u8_two = make_typed_tensor(DataType::kUINT8, {1}, [](void *p) {
      static_cast<uint8_t *>(p)[0] = 2;
    });
    auto u8_one = make_typed_tensor(DataType::kUINT8, {1}, [](void *p) {
      static_cast<uint8_t *>(p)[0] = 1;
    });
    EXPECT_FALSE(
        read_as_bool(std::make_shared<infini_train::autograd::Equals>()->Apply(
            {b_true, u8_two})[0]));
    EXPECT_TRUE(
        read_as_bool(std::make_shared<infini_train::autograd::Equals>()->Apply(
            {b_true, u8_one})[0]));

    auto h_2048 = std::make_shared<Tensor>(
        MakeTensorF32({2048.0f}, {1}, dev, false)->To(DataType::kFLOAT16));
    auto i32_2049 = make_typed_tensor(DataType::kINT32, {1}, [](void *p) {
      static_cast<int32_t *>(p)[0] = 2049;
    });
    EXPECT_FALSE(
        read_as_bool(std::make_shared<infini_train::autograd::Equals>()->Apply(
            {h_2048, i32_2049})[0]));
    EXPECT_TRUE(
        read_as_bool(std::make_shared<infini_train::autograd::Lt>()->Apply(
            {h_2048, i32_2049})[0]));

    // Exact 64-bit int vs FP64 > 2^53 and unordered NaN comparisons.
    auto i64_hi = make_typed_tensor(DataType::kINT64, {1}, [](void *p) {
      static_cast<int64_t *>(p)[0] = (int64_t{1} << 54) + 1;
    });
    auto f64_54 = make_typed_tensor(DataType::kFLOAT64, {1}, [](void *p) {
      static_cast<double *>(p)[0] = static_cast<double>(int64_t{1} << 54);
    });
    EXPECT_TRUE(
        read_as_bool(std::make_shared<infini_train::autograd::Gt>()->Apply(
            {i64_hi, f64_54})[0]));
    EXPECT_FALSE(
        read_as_bool(std::make_shared<infini_train::autograd::Equals>()->Apply(
            {i64_hi, f64_54})[0]));

    auto u64_hi = make_typed_tensor(DataType::kUINT64, {1}, [](void *p) {
      static_cast<uint64_t *>(p)[0] = (uint64_t{1} << 55) + 1ULL;
    });
    auto f64_55 = make_typed_tensor(DataType::kFLOAT64, {1}, [](void *p) {
      static_cast<double *>(p)[0] = static_cast<double>(uint64_t{1} << 55);
    });
    EXPECT_TRUE(
        read_as_bool(std::make_shared<infini_train::autograd::Gt>()->Apply(
            {u64_hi, f64_55})[0]));
    EXPECT_FALSE(
        read_as_bool(std::make_shared<infini_train::autograd::Equals>()->Apply(
            {u64_hi, f64_55})[0]));

    auto f64_nan = make_typed_tensor(DataType::kFLOAT64, {1}, [](void *p) {
      static_cast<double *>(p)[0] = std::numeric_limits<double>::quiet_NaN();
    });
    auto i64_zero = make_typed_tensor(DataType::kINT64, {1}, [](void *p) {
      static_cast<int64_t *>(p)[0] = 0;
    });
    EXPECT_FALSE(
        read_as_bool(std::make_shared<infini_train::autograd::Equals>()->Apply(
            {f64_nan, i64_zero})[0]));
    EXPECT_FALSE(
        read_as_bool(std::make_shared<infini_train::autograd::Lt>()->Apply(
            {f64_nan, i64_zero})[0]));
    EXPECT_FALSE(
        read_as_bool(std::make_shared<infini_train::autograd::Le>()->Apply(
            {f64_nan, i64_zero})[0]));
    EXPECT_FALSE(
        read_as_bool(std::make_shared<infini_train::autograd::Gt>()->Apply(
            {f64_nan, i64_zero})[0]));
    EXPECT_FALSE(
        read_as_bool(std::make_shared<infini_train::autograd::Ge>()->Apply(
            {f64_nan, i64_zero})[0]));
  }

  // True FP64 warp-uniform broadcast backward precision (fails in FP32).
  auto check_f64_warp_bwd = [&](double head, double tail, double expected) {
    auto wa = make_typed_tensor(
        DataType::kFLOAT64, {32, 1},
        [](void *p) {
          auto *d = static_cast<double *>(p);
          for (int i = 0; i < 32; ++i) {
            d[i] = 1.0;
          }
        },
        true);
    auto wb = make_typed_tensor(
        DataType::kFLOAT64, {1, 1},
        [](void *p) { static_cast<double *>(p)[0] = 0.0; }, true);
    auto wgo = make_typed_tensor(DataType::kFLOAT64, {32, 1}, [&](void *p) {
      auto *d = static_cast<double *>(p);
      d[0] = head;
      for (int i = 1; i < 32; ++i) {
        d[i] = tail;
      }
    });
    auto wy = wa + wb;
    ASSERT_EQ(wy->Dtype(), DataType::kFLOAT64);
    wy->Backward(wgo);
    ASSERT_NE(wb->grad(), nullptr);
    ASSERT_EQ(wb->grad()->Dtype(), DataType::kFLOAT64);
    double wb_g = 0.0;
    read_typed_vec(wb->grad(), [&](const void *p, size_t) {
      wb_g = static_cast<const double *>(p)[0];
    });
    EXPECT_DOUBLE_EQ(wb_g, expected);
  };
  ASSERT_NO_FATAL_FAILURE(check_f64_warp_bwd(16777216.0, 1.0, 16777247.0));
  ASSERT_NO_FATAL_FAILURE(
      check_f64_warp_bwd(static_cast<double>(int64_t{1} << 52), 1.0,
                         static_cast<double>((int64_t{1} << 52) + 31)));
  ASSERT_NO_FATAL_FAILURE(
      check_f64_warp_bwd(static_cast<double>(int64_t{1} << 53), 2.0,
                         static_cast<double>((int64_t{1} << 53) + 62)));
  // Mixed-sign cancellation: 2^53 + 30*2.0 + (-2^53) == 60.0.
  // Use 2.0 (the ULP of 2^53 in IEEE-754 double) so every reduction order
  // (sequential CPU and CUDA WarpReduce tree) is exact.
  {
    auto wa = make_typed_tensor(
        DataType::kFLOAT64, {32, 1},
        [](void *p) {
          auto *d = static_cast<double *>(p);
          for (int i = 0; i < 32; ++i) {
            d[i] = 1.0;
          }
        },
        true);
    auto wb = make_typed_tensor(
        DataType::kFLOAT64, {1, 1},
        [](void *p) { static_cast<double *>(p)[0] = 0.0; }, true);
    auto wgo = make_typed_tensor(DataType::kFLOAT64, {32, 1}, [](void *p) {
      auto *d = static_cast<double *>(p);
      d[0] = static_cast<double>(int64_t{1} << 53);
      for (int i = 1; i < 31; ++i) {
        d[i] = 2.0;
      }
      d[31] = -static_cast<double>(int64_t{1} << 53);
    });
    auto wy = wa + wb;
    ASSERT_EQ(wy->Dtype(), DataType::kFLOAT64);
    wy->Backward(wgo);
    ASSERT_NE(wb->grad(), nullptr);
    ASSERT_EQ(wb->grad()->Dtype(), DataType::kFLOAT64);
    double wb_g = 0.0;
    read_typed_vec(wb->grad(), [&](const void *p, size_t) {
      wb_g = static_cast<const double *>(p)[0];
    });
    EXPECT_DOUBLE_EQ(wb_g, 60.0);
  }

  // CPU integer AddScalar fractional boundary checks without double rounding.
  if (!dev.IsCUDA()) {
    auto i_p = make_typed_tensor(DataType::kINT64, {1}, [](void *p) {
      static_cast<int64_t *>(p)[0] = (int64_t{1} << 54) + 1;
    });
    auto i_max = make_typed_tensor(DataType::kINT64, {1}, [](void *p) {
      static_cast<int64_t *>(p)[0] = std::numeric_limits<int64_t>::max();
    });
    auto i_min = make_typed_tensor(DataType::kINT64, {1}, [](void *p) {
      static_cast<int64_t *>(p)[0] = std::numeric_limits<int64_t>::min();
    });
    auto i_neg5 = make_typed_tensor(DataType::kINT64, {1}, [](void *p) {
      static_cast<int64_t *>(p)[0] = -5;
    });
    auto u_max = make_typed_tensor(DataType::kUINT64, {1}, [](void *p) {
      static_cast<uint64_t *>(p)[0] = std::numeric_limits<uint64_t>::max();
    });
    auto r1 = std::make_shared<infini_train::autograd::AddScalar>(0.5f)->Apply(
        {i_p})[0];
    auto r2 = std::make_shared<infini_train::autograd::AddScalar>(-0.5f)->Apply(
        {i_p})[0];
    auto r3 = std::make_shared<infini_train::autograd::AddScalar>(0.5f)->Apply(
        {i_max})[0];
    auto r4 = std::make_shared<infini_train::autograd::AddScalar>(-0.5f)->Apply(
        {i_min})[0];
    auto r5 = std::make_shared<infini_train::autograd::AddScalar>(0.5f)->Apply(
        {u_max})[0];
    auto r6 = std::make_shared<infini_train::autograd::AddScalar>(0.5f)->Apply(
        {i_neg5})[0];
    auto r7 = std::make_shared<infini_train::autograd::AddScalar>(-0.5f)->Apply(
        {i_neg5})[0];
    EXPECT_EQ(static_cast<const int64_t *>(r1->DataPtr())[0],
              (int64_t{1} << 54) + 1);
    EXPECT_EQ(static_cast<const int64_t *>(r2->DataPtr())[0],
              (int64_t{1} << 54));
    EXPECT_EQ(static_cast<const int64_t *>(r3->DataPtr())[0],
              std::numeric_limits<int64_t>::max());
    EXPECT_EQ(static_cast<const int64_t *>(r4->DataPtr())[0],
              std::numeric_limits<int64_t>::min());
    EXPECT_EQ(static_cast<const uint64_t *>(r5->DataPtr())[0],
              std::numeric_limits<uint64_t>::max());
    EXPECT_EQ(static_cast<const int64_t *>(r6->DataPtr())[0], -4);
    EXPECT_EQ(static_cast<const int64_t *>(r7->DataPtr())[0], -5);
    ScopedThreadsafeDeathTest death_scope;
    EXPECT_DEATH((void)std::make_shared<infini_train::autograd::AddScalar>(
                     std::numeric_limits<float>::quiet_NaN())
                     ->Apply({i_neg5}),
                 "finite scalar");
    EXPECT_DEATH((void)std::make_shared<infini_train::autograd::AddScalar>(
                     std::numeric_limits<float>::infinity())
                     ->Apply({i_neg5}),
                 "finite scalar");
  }
}

}  // namespace

INFINI_TRAIN_REGISTER_TEST(AutogradVisionOpsTest);
