// CPU kernel for BatchNorm2d.
//
// Layout: NCHW, FP32.
// input:        (N, C, H, W)
// weight:       (C,)   gamma
// bias:         (C,)   beta
// running_mean: (C,)   buffer (updated in-place during training)
// running_var:  (C,)   buffer (updated in-place during training)
// output:       (N, C, H, W)
//
// Forward (training):
//   For each channel c, M = N*H*W:
//     mean_c   = (1/M) * sum x[n,c,h,w]
//     var_c    = (1/M) * sum (x - mean)^2           (biased, unbiased=False)
//     rstd_c   = 1 / sqrt(var_c + eps)
//     x_hat    = (x - mean) * rstd
//     y        = weight * x_hat + bias
//   Side-effect (no autograd):
//     running_mean = (1-momentum)*running_mean + momentum*mean
//     running_var  = (1-momentum)*running_var  + momentum*unbiased_var
//       where unbiased_var = var * M / (M-1)   (Bessel correction)
//   Returns {output, mean, rstd}
//
// Forward (eval):
//   rstd_c = 1 / sqrt(running_var[c] + eps)
//   x_hat  = (x - running_mean) * rstd
//   y      = weight * x_hat + bias
//   Returns {output}   (mean/rstd not needed for eval backward)
//
// Backward (training, per channel c, M = N*H*W):
//   dx_hat      = grad_output * weight
//   sum_dxhat   = sum(dx_hat)
//   sum_dx_xhat = sum(dx_hat * x_hat)
//   dx = (rstd / M) * (M * dx_hat - sum_dxhat - x_hat * sum_dx_xhat)
//   dweight = sum(grad_output * x_hat)   over (N,H,W)
//   dbias   = sum(grad_output)           over (N,H,W)
//
// Backward (eval, per channel c):
//   rstd = 1 / sqrt(running_var + eps)
//   x_hat = (x - running_mean) * rstd
//   dx    = grad_output * weight * rstd
//   dweight = sum(grad_output * x_hat)   over (N,H,W)
//   dbias   = sum(grad_output)           over (N,H,W)

#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------
std::vector<std::shared_ptr<Tensor>> BatchNorm2dForward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &bias,
    const std::shared_ptr<Tensor> &running_mean,
    const std::shared_ptr<Tensor> &running_var,
    float eps, float momentum, bool training) {
  const auto &idims = input->Dims();
  CHECK_EQ(idims.size(), 4);
  const int64_t N = idims[0], C = idims[1], H = idims[2], W = idims[3];
  const int64_t M = N * H * W;  // elements per channel

  CHECK_EQ(weight->Dims().size(), 1);
  CHECK_EQ(weight->Dims()[0], C);
  CHECK_EQ(bias->Dims().size(), 1);
  CHECK_EQ(bias->Dims()[0], C);
  CHECK_EQ(running_mean->Dims().size(), 1);
  CHECK_EQ(running_mean->Dims()[0], C);
  CHECK_EQ(running_var->Dims().size(), 1);
  CHECK_EQ(running_var->Dims()[0], C);

  auto output = std::make_shared<Tensor>(idims, DataType::kFLOAT32);
  output->Fill(0.0f);

  const float *in_data = static_cast<const float *>(input->DataPtr());
  const float *w_data = static_cast<const float *>(weight->DataPtr());
  const float *b_data = static_cast<const float *>(bias->DataPtr());
  float *out_data = static_cast<float *>(output->DataPtr());
  float *rm_data = static_cast<float *>(running_mean->DataPtr());
  float *rv_data = static_cast<float *>(running_var->DataPtr());

  std::shared_ptr<Tensor> mean_tensor;
  std::shared_ptr<Tensor> rstd_tensor;

  if (training) {
    mean_tensor = std::make_shared<Tensor>(
        std::vector<int64_t>{C}, DataType::kFLOAT32);
    rstd_tensor = std::make_shared<Tensor>(
        std::vector<int64_t>{C}, DataType::kFLOAT32);
    float *mean_data = static_cast<float *>(mean_tensor->DataPtr());
    float *rstd_data = static_cast<float *>(rstd_tensor->DataPtr());

    for (int64_t c = 0; c < C; ++c) {
      // --- compute mean ---
      double sum = 0.0;
      for (int64_t n = 0; n < N; ++n) {
        const float *x_ch = in_data + ((n * C + c) * H) * W;
        for (int64_t i = 0; i < H * W; ++i) { sum += x_ch[i]; }
      }
      float mean = static_cast<float>(sum / M);
      mean_data[c] = mean;

      // --- compute biased variance ---
      double sq_sum = 0.0;
      for (int64_t n = 0; n < N; ++n) {
        const float *x_ch = in_data + ((n * C + c) * H) * W;
        for (int64_t i = 0; i < H * W; ++i) {
          double d = static_cast<double>(x_ch[i]) - mean;
          sq_sum += d * d;
        }
      }
      float var = static_cast<float>(sq_sum / M);
      float rstd = 1.0f / std::sqrt(var + eps);
      rstd_data[c] = rstd;

      // --- normalize + scale + shift ---
      const float gamma = w_data[c];
      const float beta = b_data[c];
      for (int64_t n = 0; n < N; ++n) {
        float *o_ch = out_data + ((n * C + c) * H) * W;
        const float *x_ch = in_data + ((n * C + c) * H) * W;
        for (int64_t i = 0; i < H * W; ++i) {
          float x_hat = (x_ch[i] - mean) * rstd;
          o_ch[i] = gamma * x_hat + beta;
        }
      }

      // --- update running stats (side effect, no autograd) ---
      // running_var update uses unbiased variance (Bessel correction):
      //   unbiased_var = var * M / (M - 1)
      float unbiased_var = (M > 1) ? var * static_cast<float>(M) /
                                         static_cast<float>(M - 1)
                                   : var;
      rm_data[c] = (1.0f - momentum) * rm_data[c] + momentum * mean;
      rv_data[c] = (1.0f - momentum) * rv_data[c] + momentum * unbiased_var;
    }

    return {output, mean_tensor, rstd_tensor};
  } else {
    // ---- eval mode: use running stats ----
    for (int64_t c = 0; c < C; ++c) {
      float rstd = 1.0f / std::sqrt(rv_data[c] + eps);
      const float gamma = w_data[c];
      const float beta = b_data[c];
      const float rm = rm_data[c];
      for (int64_t n = 0; n < N; ++n) {
        float *o_ch = out_data + ((n * C + c) * H) * W;
        const float *x_ch = in_data + ((n * C + c) * H) * W;
        for (int64_t i = 0; i < H * W; ++i) {
          float x_hat = (x_ch[i] - rm) * rstd;
          o_ch[i] = gamma * x_hat + beta;
        }
      }
    }
    // Return {output, nullptr, nullptr} for consistent 3-element vector.
    return {output, nullptr, nullptr};
  }
}

// ---------------------------------------------------------------------------
// Backward: grad_input
//   training: mean = batch mean, rstd_or_var = rstd (1/sqrt(var+eps))
//   eval:     mean = running_mean, rstd_or_var = running_var
// ---------------------------------------------------------------------------
std::shared_ptr<Tensor> BatchNorm2dBackwardInput(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &mean,
    const std::shared_ptr<Tensor> &rstd_or_var,
    float eps, bool training) {
  const auto &idims = input->Dims();
  CHECK_EQ(idims.size(), 4);
  const int64_t N = idims[0], C = idims[1], H = idims[2], W = idims[3];
  const int64_t M = N * H * W;

  auto grad_input = std::make_shared<Tensor>(idims, DataType::kFLOAT32);
  grad_input->Fill(0.0f);

  const float *go_data = static_cast<const float *>(grad_output->DataPtr());
  const float *w_data = static_cast<const float *>(weight->DataPtr());
  const float *in_data = static_cast<const float *>(input->DataPtr());
  const float *mean_data = static_cast<const float *>(mean->DataPtr());
  const float *rv_data = static_cast<const float *>(rstd_or_var->DataPtr());
  float *gi_data = static_cast<float *>(grad_input->DataPtr());

  if (training) {
    // rstd_or_var is rstd (1/sqrt(var+eps))
    const float *rstd_data = rv_data;

    for (int64_t c = 0; c < C; ++c) {
      const float gamma = w_data[c];
      const float mean_c = mean_data[c];
      const float rstd_c = rstd_data[c];
      const float inv_M = 1.0f / static_cast<float>(M);

      // Pass 1: compute dx_hat = grad_output * gamma,
      //         sum_dxhat, and sum_dxhat_xhat
      double sum_dxhat = 0.0;
      double sum_dxhat_xhat = 0.0;
      for (int64_t n = 0; n < N; ++n) {
        const int64_t base = ((n * C + c) * H) * W;
        const float *x_ch = in_data + base;
        const float *go_ch = go_data + base;
        for (int64_t i = 0; i < H * W; ++i) {
          float dx_hat = go_ch[i] * gamma;
          float x_hat = (x_ch[i] - mean_c) * rstd_c;
          sum_dxhat += dx_hat;
          sum_dxhat_xhat += static_cast<double>(dx_hat) * x_hat;
        }
      }
      float s_dxhat = static_cast<float>(sum_dxhat);
      float s_dxhat_xhat = static_cast<float>(sum_dxhat_xhat);

      // Pass 2: dx = (rstd / M) * (M * dx_hat - sum_dxhat - x_hat * sum_dxhat_xhat)
      float scale = rstd_c * inv_M;
      for (int64_t n = 0; n < N; ++n) {
        const int64_t base = ((n * C + c) * H) * W;
        const float *x_ch = in_data + base;
        const float *go_ch = go_data + base;
        float *gi_ch = gi_data + base;
        for (int64_t i = 0; i < H * W; ++i) {
          float dx_hat = go_ch[i] * gamma;
          float x_hat = (x_ch[i] - mean_c) * rstd_c;
          gi_ch[i] = scale * (static_cast<float>(M) * dx_hat - s_dxhat
                              - x_hat * s_dxhat_xhat);
        }
      }
    }
  } else {
    // eval mode: dx = grad_output * weight * rstd_eval
    // rstd_or_var is running_var; rstd_eval = 1/sqrt(running_var + eps)
    for (int64_t c = 0; c < C; ++c) {
      const float gamma = w_data[c];
      const float rstd = 1.0f / std::sqrt(rv_data[c] + eps);
      for (int64_t n = 0; n < N; ++n) {
        const int64_t base = ((n * C + c) * H) * W;
        const float *go_ch = go_data + base;
        float *gi_ch = gi_data + base;
        for (int64_t i = 0; i < H * W; ++i) {
          gi_ch[i] = go_ch[i] * gamma * rstd;
        }
      }
    }
  }

  return grad_input;
}

// ---------------------------------------------------------------------------
// Backward: grad_weight (gamma)
//   dweight[c] = sum(grad_output * x_hat) over (N, H, W)
//   x_hat computed from mean/rstd (training) or running_mean/running_var (eval)
// ---------------------------------------------------------------------------
std::shared_ptr<Tensor> BatchNorm2dBackwardWeight(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &mean,
    const std::shared_ptr<Tensor> &rstd_or_var,
    float eps, bool training) {
  const auto &idims = input->Dims();
  CHECK_EQ(idims.size(), 4);
  const int64_t N = idims[0], C = idims[1], H = idims[2], W = idims[3];

  auto grad_weight = std::make_shared<Tensor>(
      std::vector<int64_t>{C}, DataType::kFLOAT32);
  grad_weight->Fill(0.0f);

  const float *go_data = static_cast<const float *>(grad_output->DataPtr());
  const float *in_data = static_cast<const float *>(input->DataPtr());
  const float *mean_data = static_cast<const float *>(mean->DataPtr());
  const float *rv_data = static_cast<const float *>(rstd_or_var->DataPtr());
  float *gw_data = static_cast<float *>(grad_weight->DataPtr());

  for (int64_t c = 0; c < C; ++c) {
    float mean_c = mean_data[c];
    float rstd;
    if (training) {
      rstd = rv_data[c];  // rstd_or_var is rstd
    } else {
      rstd = 1.0f / std::sqrt(rv_data[c] + eps);  // rstd_or_var is running_var
    }
    double sum = 0.0;
    for (int64_t n = 0; n < N; ++n) {
      const int64_t base = ((n * C + c) * H) * W;
      const float *x_ch = in_data + base;
      const float *go_ch = go_data + base;
      for (int64_t i = 0; i < H * W; ++i) {
        float x_hat = (x_ch[i] - mean_c) * rstd;
        sum += static_cast<double>(go_ch[i]) * x_hat;
      }
    }
    gw_data[c] = static_cast<float>(sum);
  }

  return grad_weight;
}

// ---------------------------------------------------------------------------
// Backward: grad_bias (beta)
//   dbias[c] = sum(grad_output) over (N, H, W)
// ---------------------------------------------------------------------------
std::shared_ptr<Tensor> BatchNorm2dBackwardBias(
    const std::shared_ptr<Tensor> &grad_output) {
  const auto &gdims = grad_output->Dims();
  CHECK_EQ(gdims.size(), 4);
  const int64_t N = gdims[0], C = gdims[1], H = gdims[2], W = gdims[3];

  auto grad_bias = std::make_shared<Tensor>(
      std::vector<int64_t>{C}, DataType::kFLOAT32);
  grad_bias->Fill(0.0f);

  const float *go_data = static_cast<const float *>(grad_output->DataPtr());
  float *gb_data = static_cast<float *>(grad_bias->DataPtr());

  for (int64_t c = 0; c < C; ++c) {
    double sum = 0.0;
    for (int64_t n = 0; n < N; ++n) {
      const float *go_ch = go_data + ((n * C + c) * H) * W;
      for (int64_t i = 0; i < H * W; ++i) { sum += go_ch[i]; }
    }
    gb_data[c] = static_cast<float>(sum);
  }

  return grad_bias;
}

}  // namespace infini_train::kernels::cpu

// ---------------------------------------------------------------------------
// Register CPU kernels with the Dispatcher.
// ---------------------------------------------------------------------------
#define REGISTER_CPU_BATCHNORM2D_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name,   \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_BATCHNORM2D_KERNEL(BatchNorm2dForward)
REGISTER_CPU_BATCHNORM2D_KERNEL(BatchNorm2dBackwardInput)
REGISTER_CPU_BATCHNORM2D_KERNEL(BatchNorm2dBackwardWeight)
REGISTER_CPU_BATCHNORM2D_KERNEL(BatchNorm2dBackwardBias)

#undef REGISTER_CPU_BATCHNORM2D_KERNEL
