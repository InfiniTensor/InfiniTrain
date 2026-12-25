#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

// ReLU
std::shared_ptr<Tensor> ReLUForward(const std::shared_ptr<Tensor> &input) {
  CHECK(input->Dtype() == DataType::kFLOAT32);
  auto output =
      std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, Device());
  const float *x = static_cast<const float *>(input->DataPtr());
  float *y = static_cast<float *>(output->DataPtr());
  const int64_t n = input->NumElements();
  for (int64_t i = 0; i < n; ++i) {
    y[i] = x[i] > 0.0f ? x[i] : 0.0f;
  }
  return output;
}

std::shared_ptr<Tensor> ReLUBackward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK(input->Dtype() == DataType::kFLOAT32);
  CHECK(grad_output->Dtype() == DataType::kFLOAT32);
  auto grad_input =
      std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, Device());
  const float *x = static_cast<const float *>(input->DataPtr());
  const float *dy = static_cast<const float *>(grad_output->DataPtr());
  float *dx = static_cast<float *>(grad_input->DataPtr());
  const int64_t n = input->NumElements();
  for (int64_t i = 0; i < n; ++i) {
    dx[i] = x[i] > 0.0f ? dy[i] : 0.0f;
  }
  return grad_input;
}

// ReLU6
std::shared_ptr<Tensor> ReLU6Forward(const std::shared_ptr<Tensor> &input) {
  CHECK(input->Dtype() == DataType::kFLOAT32);
  auto output =
      std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, Device());
  const float *x = static_cast<const float *>(input->DataPtr());
  float *y = static_cast<float *>(output->DataPtr());
  const int64_t n = input->NumElements();
  for (int64_t i = 0; i < n; ++i) {
    y[i] = std::min(std::max(x[i], 0.0f), 6.0f);
  }
  return output;
}

std::shared_ptr<Tensor> ReLU6Backward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK(input->Dtype() == DataType::kFLOAT32);
  CHECK(grad_output->Dtype() == DataType::kFLOAT32);
  auto grad_input =
      std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, Device());
  const float *x = static_cast<const float *>(input->DataPtr());
  const float *dy = static_cast<const float *>(grad_output->DataPtr());
  float *dx = static_cast<float *>(grad_input->DataPtr());
  const int64_t n = input->NumElements();
  for (int64_t i = 0; i < n; ++i) {
    dx[i] = (x[i] > 0.0f && x[i] < 6.0f) ? dy[i] : 0.0f;
  }
  return grad_input;
}

// Conv2d (NCHW, dilation=1, supports groups / depthwise / 1x1)
std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      int64_t stride_h, int64_t stride_w,
                                      int64_t pad_h, int64_t pad_w,
                                      int64_t groups) {
  CHECK_EQ(input->Dims().size(), 4);
  CHECK_EQ(weight->Dims().size(), 4);
  CHECK(input->Dtype() == DataType::kFLOAT32);
  CHECK(weight->Dtype() == DataType::kFLOAT32);

  const int64_t N = input->Dims()[0];
  const int64_t C_in = input->Dims()[1];
  const int64_t H = input->Dims()[2];
  const int64_t W = input->Dims()[3];

  const int64_t C_out = weight->Dims()[0];
  const int64_t C_in_per_group = weight->Dims()[1];
  const int64_t kH = weight->Dims()[2];
  const int64_t kW = weight->Dims()[3];

  CHECK_GT(groups, 0);
  CHECK_EQ(C_in, C_in_per_group * groups);
  CHECK_EQ(C_out % groups, 0);
  const int64_t C_out_per_group = C_out / groups;

  const int64_t out_H = (H + 2 * pad_h - kH) / stride_h + 1;
  const int64_t out_W = (W + 2 * pad_w - kW) / stride_w + 1;
  CHECK_GT(out_H, 0);
  CHECK_GT(out_W, 0);

  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{N, C_out, out_H, out_W}, DataType::kFLOAT32,
      Device());
  const float *x = static_cast<const float *>(input->DataPtr());
  const float *w = static_cast<const float *>(weight->DataPtr());
  const float *b = bias ? static_cast<const float *>(bias->DataPtr()) : nullptr;
  float *y = static_cast<float *>(output->DataPtr());

#ifdef USE_OMP
#pragma omp parallel for collapse(2)
#endif
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t co = 0; co < C_out; ++co) {
      const int64_t g = co / C_out_per_group;
      const int64_t ci_start = g * C_in_per_group;
      const float bias_val = b ? b[co] : 0.0f;
      for (int64_t oh = 0; oh < out_H; ++oh) {
        for (int64_t ow = 0; ow < out_W; ++ow) {
          float acc = bias_val;
          for (int64_t ci = 0; ci < C_in_per_group; ++ci) {
            const int64_t x_c_base = ((n * C_in + (ci_start + ci)) * H);
            const int64_t w_c_base = ((co * C_in_per_group + ci) * kH);
            for (int64_t kh = 0; kh < kH; ++kh) {
              const int64_t ih = oh * stride_h - pad_h + kh;
              if (ih < 0 || ih >= H) {
                continue;
              }
              for (int64_t kw = 0; kw < kW; ++kw) {
                const int64_t iw = ow * stride_w - pad_w + kw;
                if (iw < 0 || iw >= W) {
                  continue;
                }
                acc += x[(x_c_base + ih) * W + iw] *
                       w[(w_c_base + kh) * kW + kw];
              }
            }
          }
          y[((n * C_out + co) * out_H + oh) * out_W + ow] = acc;
        }
      }
    }
  }
  return output;
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
Conv2dBackward(const std::shared_ptr<Tensor> &input,
               const std::shared_ptr<Tensor> &weight,
               const std::shared_ptr<Tensor> &grad_output, int64_t stride_h,
               int64_t stride_w, int64_t pad_h, int64_t pad_w, int64_t groups,
               bool has_bias) {
  const int64_t N = input->Dims()[0];
  const int64_t C_in = input->Dims()[1];
  const int64_t H = input->Dims()[2];
  const int64_t W = input->Dims()[3];

  const int64_t C_out = weight->Dims()[0];
  const int64_t C_in_per_group = weight->Dims()[1];
  const int64_t kH = weight->Dims()[2];
  const int64_t kW = weight->Dims()[3];
  const int64_t C_out_per_group = C_out / groups;

  const int64_t out_H = grad_output->Dims()[2];
  const int64_t out_W = grad_output->Dims()[3];

  auto grad_input =
      std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, Device());
  auto grad_weight =
      std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32, Device());
  std::shared_ptr<Tensor> grad_bias =
      has_bias ? std::make_shared<Tensor>(std::vector<int64_t>{C_out},
                                          DataType::kFLOAT32, Device())
               : nullptr;
  grad_input->Fill(0.0f);
  grad_weight->Fill(0.0f);
  if (grad_bias) {
    grad_bias->Fill(0.0f);
  }

  const float *x = static_cast<const float *>(input->DataPtr());
  const float *w = static_cast<const float *>(weight->DataPtr());
  const float *dy = static_cast<const float *>(grad_output->DataPtr());
  float *dx = static_cast<float *>(grad_input->DataPtr());
  float *dw = static_cast<float *>(grad_weight->DataPtr());
  float *db = grad_bias ? static_cast<float *>(grad_bias->DataPtr()) : nullptr;

  // grad_bias & grad_weight (parallel over C_out -> race-free!)
#ifdef USE_OMP
#pragma omp parallel for
#endif
  for (int64_t co = 0; co < C_out; ++co) {
    const int64_t g = co / C_out_per_group;
    const int64_t ci_start = g * C_in_per_group;
    double b_acc = 0.0;
    for (int64_t n = 0; n < N; ++n) {
      for (int64_t oh = 0; oh < out_H; ++oh) {
        for (int64_t ow = 0; ow < out_W; ++ow) {
          const float gval = dy[((n * C_out + co) * out_H + oh) * out_W + ow];
          b_acc += gval;
          for (int64_t ci = 0; ci < C_in_per_group; ++ci) {
            const int64_t x_c_base = ((n * C_in + (ci_start + ci)) * H);
            const int64_t w_c_base = ((co * C_in_per_group + ci) * kH);
            for (int64_t kh = 0; kh < kH; ++kh) {
              const int64_t ih = oh * stride_h - pad_h + kh;
              if (ih < 0 || ih >= H) {
                continue;
              }
              for (int64_t kw = 0; kw < kW; ++kw) {
                const int64_t iw = ow * stride_w - pad_w + kw;
                if (iw < 0 || iw >= W) {
                  continue;
                }
                dw[(w_c_base + kh) * kW + kw] +=
                    gval * x[(x_c_base + ih) * W + iw];
              }
            }
          }
        }
      }
    }
    if (db) {
      db[co] = static_cast<float>(b_acc);
    }
  }

  // grad_input (parallel over n, ci_full -> race-free!)
#ifdef USE_OMP
#pragma omp parallel for collapse(2)
#endif
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t ci_full = 0; ci_full < C_in; ++ci_full) {
      const int64_t g = ci_full / C_in_per_group;
      const int64_t ci = ci_full % C_in_per_group;
      const int64_t co_start = g * C_out_per_group;
      for (int64_t co_local = 0; co_local < C_out_per_group; ++co_local) {
        const int64_t co = co_start + co_local;
        const int64_t w_c_base = (co * C_in_per_group + ci) * kH;
        for (int64_t oh = 0; oh < out_H; ++oh) {
          for (int64_t ow = 0; ow < out_W; ++ow) {
            const float gval = dy[((n * C_out + co) * out_H + oh) * out_W + ow];
            for (int64_t kh = 0; kh < kH; ++kh) {
              const int64_t ih = oh * stride_h - pad_h + kh;
              if (ih < 0 || ih >= H) {
                continue;
              }
              for (int64_t kw = 0; kw < kW; ++kw) {
                const int64_t iw = ow * stride_w - pad_w + kw;
                if (iw < 0 || iw >= W) {
                  continue;
                }
                dx[((n * C_in + ci_full) * H + ih) * W + iw] +=
                    gval * w[(w_c_base + kh) * kW + kw];
              }
            }
          }
        }
      }
    }
  }

  return {grad_input, grad_weight, grad_bias};
}

// BatchNorm2d (FP64 reduction, unbiased running_var matching PyTorch)
std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dForward(const std::shared_ptr<Tensor> &input,
                   const std::shared_ptr<Tensor> &weight,
                   const std::shared_ptr<Tensor> &bias,
                   const std::shared_ptr<Tensor> &running_mean,
                   const std::shared_ptr<Tensor> &running_var, bool training,
                   float momentum, float eps) {
  CHECK_EQ(input->Dims().size(), 4);
  const int64_t N = input->Dims()[0];
  const int64_t C = input->Dims()[1];
  const int64_t H = input->Dims()[2];
  const int64_t W = input->Dims()[3];
  const int64_t HW = H * W;
  const int64_t count = N * HW;

  auto output =
      std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, Device());
  auto save_mean = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                            DataType::kFLOAT32, Device());
  auto save_invstd = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                              DataType::kFLOAT32, Device());

  const float *x = static_cast<const float *>(input->DataPtr());
  const float *gamma = static_cast<const float *>(weight->DataPtr());
  const float *beta = static_cast<const float *>(bias->DataPtr());
  float *rm = static_cast<float *>(running_mean->DataPtr());
  float *rv = static_cast<float *>(running_var->DataPtr());
  float *y = static_cast<float *>(output->DataPtr());
  float *sm = static_cast<float *>(save_mean->DataPtr());
  float *si = static_cast<float *>(save_invstd->DataPtr());

  for (int64_t c = 0; c < C; ++c) {
    double mean = 0.0;
    double var = 0.0;
    if (training) {
      double sum = 0.0;
      for (int64_t n = 0; n < N; ++n) {
        const float *x_nc = x + (n * C + c) * HW;
        for (int64_t s = 0; s < HW; ++s) {
          sum += x_nc[s];
        }
      }
      mean = sum / static_cast<double>(count);
      double vsum = 0.0;
      for (int64_t n = 0; n < N; ++n) {
        const float *x_nc = x + (n * C + c) * HW;
        for (int64_t s = 0; s < HW; ++s) {
          const double d = static_cast<double>(x_nc[s]) - mean;
          vsum += d * d;
        }
      }
      var = vsum / static_cast<double>(count);
      const double unbiased_var =
          count > 1 ? vsum / static_cast<double>(count - 1) : 0.0;
      rm[c] = static_cast<float>((1.0 - momentum) * rm[c] + momentum * mean);
      rv[c] = static_cast<float>((1.0 - momentum) * rv[c] +
                                 momentum * unbiased_var);
    } else {
      mean = rm[c];
      var = rv[c];
    }
    const double invstd = 1.0 / std::sqrt(var + static_cast<double>(eps));
    sm[c] = static_cast<float>(mean);
    si[c] = static_cast<float>(invstd);

    const double g = gamma[c];
    const double b = beta[c];
    for (int64_t n = 0; n < N; ++n) {
      const float *x_nc = x + (n * C + c) * HW;
      float *y_nc = y + (n * C + c) * HW;
      for (int64_t s = 0; s < HW; ++s) {
        const double xhat = (static_cast<double>(x_nc[s]) - mean) * invstd;
        y_nc[s] = static_cast<float>(xhat * g + b);
      }
    }
  }
  return {output, save_mean, save_invstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dBackward(const std::shared_ptr<Tensor> &input,
                    const std::shared_ptr<Tensor> &weight,
                    const std::shared_ptr<Tensor> &grad_output,
                    const std::shared_ptr<Tensor> &save_mean,
                    const std::shared_ptr<Tensor> &save_invstd,
                    const std::shared_ptr<Tensor> &running_mean,
                    const std::shared_ptr<Tensor> &running_var, bool training,
                    float eps) {
  const int64_t N = input->Dims()[0];
  const int64_t C = input->Dims()[1];
  const int64_t H = input->Dims()[2];
  const int64_t W = input->Dims()[3];
  const int64_t HW = H * W;
  const double count = static_cast<double>(N * HW);

  auto grad_input =
      std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, Device());
  auto grad_weight = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                              DataType::kFLOAT32, Device());
  auto grad_bias = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                            DataType::kFLOAT32, Device());

  const float *x = static_cast<const float *>(input->DataPtr());
  const float *gamma = static_cast<const float *>(weight->DataPtr());
  const float *dy = static_cast<const float *>(grad_output->DataPtr());
  const float *sm = static_cast<const float *>(save_mean->DataPtr());
  const float *si = static_cast<const float *>(save_invstd->DataPtr());
  const float *rm = static_cast<const float *>(running_mean->DataPtr());
  const float *rv = static_cast<const float *>(running_var->DataPtr());

  float *dx = static_cast<float *>(grad_input->DataPtr());
  float *dg = static_cast<float *>(grad_weight->DataPtr());
  float *db = static_cast<float *>(grad_bias->DataPtr());

  for (int64_t c = 0; c < C; ++c) {
    const double mean = training ? sm[c] : rm[c];
    const double invstd =
        training ? si[c] : 1.0 / std::sqrt(static_cast<double>(rv[c]) + eps);
    const double g = gamma[c];

    double sum_dy = 0.0;
    double sum_dy_xhat = 0.0;
    for (int64_t n = 0; n < N; ++n) {
      const float *x_nc = x + (n * C + c) * HW;
      const float *dy_nc = dy + (n * C + c) * HW;
      for (int64_t s = 0; s < HW; ++s) {
        const double xhat = (static_cast<double>(x_nc[s]) - mean) * invstd;
        const double d = dy_nc[s];
        sum_dy += d;
        sum_dy_xhat += d * xhat;
      }
    }
    dg[c] = static_cast<float>(sum_dy_xhat);
    db[c] = static_cast<float>(sum_dy);

    for (int64_t n = 0; n < N; ++n) {
      const float *x_nc = x + (n * C + c) * HW;
      const float *dy_nc = dy + (n * C + c) * HW;
      float *dx_nc = dx + (n * C + c) * HW;
      for (int64_t s = 0; s < HW; ++s) {
        if (training) {
          const double xhat = (static_cast<double>(x_nc[s]) - mean) * invstd;
          dx_nc[s] = static_cast<float>(
              g * invstd *
              (static_cast<double>(dy_nc[s]) - sum_dy / count -
               xhat * (sum_dy_xhat / count)));
        } else {
          dx_nc[s] = static_cast<float>(g * invstd * dy_nc[s]);
        }
      }
    }
  }
  return {grad_input, grad_weight, grad_bias};
}

// MaxPool2d
std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MaxPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t kH, int64_t kW,
    int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w) {
  CHECK_EQ(input->Dims().size(), 4);
  const int64_t N = input->Dims()[0];
  const int64_t C = input->Dims()[1];
  const int64_t H = input->Dims()[2];
  const int64_t W = input->Dims()[3];
  const int64_t out_H = (H + 2 * pad_h - kH) / stride_h + 1;
  const int64_t out_W = (W + 2 * pad_w - kW) / stride_w + 1;

  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{N, C, out_H, out_W}, DataType::kFLOAT32, Device());
  auto indices = std::make_shared<Tensor>(
      std::vector<int64_t>{N, C, out_H, out_W}, DataType::kINT64, Device());

  const float *x = static_cast<const float *>(input->DataPtr());
  float *y = static_cast<float *>(output->DataPtr());
  int64_t *idx = static_cast<int64_t *>(indices->DataPtr());

  for (int64_t n = 0; n < N; ++n) {
    for (int64_t c = 0; c < C; ++c) {
      const float *x_nc = x + (n * C + c) * H * W;
      for (int64_t oh = 0; oh < out_H; ++oh) {
        for (int64_t ow = 0; ow < out_W; ++ow) {
          float best = -std::numeric_limits<float>::infinity();
          int64_t best_pos = -1;
          for (int64_t kh = 0; kh < kH; ++kh) {
            const int64_t ih = oh * stride_h - pad_h + kh;
            if (ih < 0 || ih >= H) {
              continue;
            }
            for (int64_t kw = 0; kw < kW; ++kw) {
              const int64_t iw = ow * stride_w - pad_w + kw;
              if (iw < 0 || iw >= W) {
                continue;
              }
              const int64_t pos = ih * W + iw;
              const float v = x_nc[pos];
              if (v > best) {
                best = v;
                best_pos = pos;
              }
            }
          }
          const int64_t oidx = ((n * C + c) * out_H + oh) * out_W + ow;
          y[oidx] = best;
          idx[oidx] = best_pos;
        }
      }
    }
  }
  return {output, indices};
}

std::shared_ptr<Tensor> MaxPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &indices,
    const std::vector<int64_t> &input_dims) {
  const int64_t N = input_dims[0];
  const int64_t C = input_dims[1];
  const int64_t H = input_dims[2];
  const int64_t W = input_dims[3];
  const int64_t out_HW = grad_output->Dims()[2] * grad_output->Dims()[3];

  auto grad_input =
      std::make_shared<Tensor>(input_dims, DataType::kFLOAT32, Device());
  grad_input->Fill(0.0f);

  const float *dy = static_cast<const float *>(grad_output->DataPtr());
  const int64_t *idx = static_cast<const int64_t *>(indices->DataPtr());
  float *dx = static_cast<float *>(grad_input->DataPtr());

  for (int64_t n = 0; n < N; ++n) {
    for (int64_t c = 0; c < C; ++c) {
      float *dx_nc = dx + (n * C + c) * H * W;
      const float *dy_nc = dy + (n * C + c) * out_HW;
      const int64_t *idx_nc = idx + (n * C + c) * out_HW;
      for (int64_t s = 0; s < out_HW; ++s) {
        if (idx_nc[s] >= 0) {
          dx_nc[idx_nc[s]] += dy_nc[s];
        }
      }
    }
  }
  return grad_input;
}

// AdaptiveAvgPool2d (PyTorch start/end formula)
static inline int64_t StartIndex(int64_t out_idx, int64_t out_size,
                                 int64_t in_size) {
  return (out_idx * in_size) / out_size;
}

static inline int64_t EndIndex(int64_t out_idx, int64_t out_size,
                               int64_t in_size) {
  return ((out_idx + 1) * in_size + out_size - 1) / out_size;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t out_H, int64_t out_W) {
  CHECK_EQ(input->Dims().size(), 4);
  const int64_t N = input->Dims()[0];
  const int64_t C = input->Dims()[1];
  const int64_t H = input->Dims()[2];
  const int64_t W = input->Dims()[3];

  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{N, C, out_H, out_W}, DataType::kFLOAT32, Device());
  const float *x = static_cast<const float *>(input->DataPtr());
  float *y = static_cast<float *>(output->DataPtr());

  for (int64_t n = 0; n < N; ++n) {
    for (int64_t c = 0; c < C; ++c) {
      const float *x_nc = x + (n * C + c) * H * W;
      float *y_nc = y + (n * C + c) * out_H * out_W;
      for (int64_t oh = 0; oh < out_H; ++oh) {
        const int64_t ih0 = StartIndex(oh, out_H, H);
        const int64_t ih1 = EndIndex(oh, out_H, H);
        for (int64_t ow = 0; ow < out_W; ++ow) {
          const int64_t iw0 = StartIndex(ow, out_W, W);
          const int64_t iw1 = EndIndex(ow, out_W, W);
          double sum = 0.0;
          const int64_t cnt = (ih1 - ih0) * (iw1 - iw0);
          for (int64_t ih = ih0; ih < ih1; ++ih) {
            for (int64_t iw = iw0; iw < iw1; ++iw) {
              sum += x_nc[ih * W + iw];
            }
          }
          y_nc[oh * out_W + ow] = static_cast<float>(sum / cnt);
        }
      }
    }
  }
  return output;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  const int64_t N = input_dims[0];
  const int64_t C = input_dims[1];
  const int64_t H = input_dims[2];
  const int64_t W = input_dims[3];
  const int64_t out_H = grad_output->Dims()[2];
  const int64_t out_W = grad_output->Dims()[3];

  auto grad_input =
      std::make_shared<Tensor>(input_dims, DataType::kFLOAT32, Device());
  grad_input->Fill(0.0f);

  const float *dy = static_cast<const float *>(grad_output->DataPtr());
  float *dx = static_cast<float *>(grad_input->DataPtr());

  for (int64_t n = 0; n < N; ++n) {
    for (int64_t c = 0; c < C; ++c) {
      const float *dy_nc = dy + (n * C + c) * out_H * out_W;
      float *dx_nc = dx + (n * C + c) * H * W;
      for (int64_t oh = 0; oh < out_H; ++oh) {
        const int64_t ih0 = StartIndex(oh, out_H, H);
        const int64_t ih1 = EndIndex(oh, out_H, H);
        for (int64_t ow = 0; ow < out_W; ++ow) {
          const int64_t iw0 = StartIndex(ow, out_W, W);
          const int64_t iw1 = EndIndex(ow, out_W, W);
          const int64_t cnt = (ih1 - ih0) * (iw1 - iw0);
          const float g = dy_nc[oh * out_W + ow] / static_cast<float>(cnt);
          for (int64_t ih = ih0; ih < ih1; ++ih) {
            for (int64_t iw = iw0; iw < iw1; ++iw) {
              dx_nc[ih * W + iw] += g;
            }
          }
        }
      }
    }
  }
  return grad_input;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_VISION_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_VISION_KERNEL(ReLUForward)
REGISTER_CPU_VISION_KERNEL(ReLUBackward)
REGISTER_CPU_VISION_KERNEL(ReLU6Forward)
REGISTER_CPU_VISION_KERNEL(ReLU6Backward)
REGISTER_CPU_VISION_KERNEL(Conv2dForward)
REGISTER_CPU_VISION_KERNEL(Conv2dBackward)
REGISTER_CPU_VISION_KERNEL(BatchNorm2dForward)
REGISTER_CPU_VISION_KERNEL(BatchNorm2dBackward)
REGISTER_CPU_VISION_KERNEL(MaxPool2dForward)
REGISTER_CPU_VISION_KERNEL(MaxPool2dBackward)
REGISTER_CPU_VISION_KERNEL(AdaptiveAvgPool2dForward)
REGISTER_CPU_VISION_KERNEL(AdaptiveAvgPool2dBackward)

#undef REGISTER_CPU_VISION_KERNEL
