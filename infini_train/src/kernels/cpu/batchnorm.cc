#include <cmath>
#include <cstdint>
#include <memory>
#include <ostream>
#include <tuple>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {
// Algorithm follows PyTorch's native CPU batch norm semantics: biased variance
// for normalization, unbiased variance n/(n-1) for the running-stat update.
struct BatchNorm2dShape {
  int64_t N, C, H, W, HW, S;
};

BatchNorm2dShape CheckedBatchNorm2dShape(const Tensor &input) {
  CHECK_EQ(input.Dims().size(), 4)
      << "BatchNorm2d expects a 4D [N, C, H, W] input";
  const int64_t n = input.Dims()[0];
  const int64_t c = input.Dims()[1];
  const int64_t hw = input.Dims()[2] * input.Dims()[3];
  CHECK_GT(n, 0);
  CHECK_GT(c, 0);
  CHECK_GT(hw, 0);
  return {n, c, input.Dims()[2], input.Dims()[3], hw, n * hw};
}

// PyTorch's CPU BatchNorm backward reduction uses 8-lane float vector
// accumulators on this host and reduces short planes (<8 values) sequentially.
// Matching that lane width and fold tree keeps the BatchNorm gradients
// bitwise consistent with the PyTorch CPU reference.
int BatchNormVecWidth() { return 8; }

void ReduceLanes(float *lanes, int width) {
  float tmp[16];
  for (int mask = width / 2; mask >= 1; mask >>= 1) {
    for (int j = 0; j < width; ++j) {
      tmp[j] = lanes[j] + lanes[j ^ mask];
    }
    for (int j = 0; j < width; ++j) {
      lanes[j] = tmp[j];
    }
  }
}

float VecReduceSum(const float *data, int64_t n) {
  const int width = BatchNormVecWidth();
  float lanes[16] = {};
  if (n < width) {
    // PyTorch's short-vector path reduces lane 0 with each remaining lane
    // sequentially instead of using the balanced SIMD tree.
    float sum = data[0];
    for (int64_t j = 1; j < n; ++j) {
      sum += data[j];
    }
    return sum;
  }
  for (int j = 0; j < width; ++j) {
    lanes[j] = data[j];
  }
  int64_t d = width;
  for (; d < n - (n % width); d += width) {
    for (int j = 0; j < width; ++j) {
      lanes[j] += data[d + j];
    }
  }
  const int64_t rem = n - d;
  for (int64_t j = 0; j < rem; ++j) {
    lanes[j] += data[d + j];
  }
  ReduceLanes(lanes, width);
  return lanes[0];
}

float VecReduceMap2(const float *x, const float *dy, int64_t n, float mean) {
  const int width = BatchNormVecWidth();
  float lanes[16] = {};
  if (n < width) {
    // PyTorch's short-vector path reduces lane 0 with each remaining lane
    // sequentially instead of using the balanced SIMD tree.
    float sum = (x[0] - mean) * dy[0];
    for (int64_t j = 1; j < n; ++j) {
      const float product = (x[j] - mean) * dy[j];
      sum = sum + product;
    }
    return sum;
  }
  for (int j = 0; j < width; ++j) {
    lanes[j] = (x[j] - mean) * dy[j];
  }
  int64_t d = width;
  for (; d < n - (n % width); d += width) {
    for (int j = 0; j < width; ++j) {
      const float product = (x[d + j] - mean) * dy[d + j];
      lanes[j] = lanes[j] + product;
    }
  }
  const int64_t rem = n - d;
  for (int64_t j = 0; j < rem; ++j) {
    const float product = (x[d + j] - mean) * dy[d + j];
    lanes[j] = lanes[j] + product;
  }
  ReduceLanes(lanes, width);
  return lanes[0];
}
}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNormForward(const std::shared_ptr<Tensor> &input,
                 const std::shared_ptr<Tensor> &weight,
                 const std::shared_ptr<Tensor> &bias,
                 const std::shared_ptr<Tensor> &running_mean,
                 const std::shared_ptr<Tensor> &running_var,
                 const bool training, const float momentum, const double eps,
                 const int layout) {
  (void)layout;  // CPU path only supports NCHW; NHWC is materialized by caller.
  const auto shape = CheckedBatchNorm2dShape(*input);
  CHECK(input->Dtype() == DataType::kFLOAT32)
      << "CPU BatchNorm2d currently supports FP32 only";
  CHECK_EQ(weight->Dims()[0], shape.C);
  CHECK_EQ(bias->Dims()[0], shape.C);
  CHECK_EQ(running_mean->Dims()[0], shape.C);
  CHECK_EQ(running_var->Dims()[0], shape.C);

  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  auto mean = std::make_shared<Tensor>(std::vector<int64_t>{shape.C},
                                       DataType::kFLOAT32);
  auto rstd = std::make_shared<Tensor>(std::vector<int64_t>{shape.C},
                                       DataType::kFLOAT32);

  const float *x = static_cast<const float *>(input->DataPtr());
  const float *w = static_cast<const float *>(weight->DataPtr());
  const float *b = static_cast<const float *>(bias->DataPtr());
  float *rm = static_cast<float *>(running_mean->DataPtr());
  float *rv = static_cast<float *>(running_var->DataPtr());
  float *y = static_cast<float *>(output->DataPtr());
  float *m_out = static_cast<float *>(mean->DataPtr());
  float *r_out = static_cast<float *>(rstd->DataPtr());

  const float momentum_f = momentum;
  const float n_f = static_cast<float>(shape.S);

#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t c = 0; c < shape.C; ++c) {
    float mean_c = 0.0f;
    float invstd_out = 0.0f;
    if (training) {
      double sum = 0.0;
      for (int64_t n = 0; n < shape.N; ++n) {
        const float *xc = x + n * shape.C * shape.HW + c * shape.HW;
        for (int64_t s = 0; s < shape.HW; ++s) {
          sum += static_cast<double>(xc[s]);
        }
      }
      mean_c = static_cast<float>(sum / static_cast<double>(shape.S));
      double var_sum = 0.0;
      for (int64_t n = 0; n < shape.N; ++n) {
        const float *xc = x + n * shape.C * shape.HW + c * shape.HW;
        for (int64_t s = 0; s < shape.HW; ++s) {
          const float diff = xc[s] - mean_c;
          const float sq = diff * diff;
          var_sum += static_cast<double>(sq);
        }
      }
      const float var_sum_f = static_cast<float>(var_sum);
      const float var_div_f = var_sum_f / n_f;
      invstd_out = static_cast<float>(
          1.0 / std::sqrt(static_cast<double>(var_div_f) + eps));
      m_out[c] = mean_c;
      r_out[c] = invstd_out;

      rm[c] = momentum_f * mean_c + (1.0f - momentum_f) * rm[c];
      const double unbiased_var =
          shape.S > 1
              ? static_cast<double>(var_sum_f / static_cast<float>(shape.S - 1))
              : 0.0;
      rv[c] =
          static_cast<float>(static_cast<double>(momentum_f) * unbiased_var +
                             static_cast<double>((1.0f - momentum_f) * rv[c]));
    } else {
      mean_c = rm[c];
      const float var_c = rv[c];
      invstd_out =
          static_cast<float>(1.0f / std::sqrt(var_c + static_cast<float>(eps)));
      m_out[c] = mean_c;
      // The CPU backward recomputes invstd in double for eval mode; store that
      // value so backward matches PyTorch without a separate running_var arg.
      r_out[c] =
          static_cast<float>(1.0 / std::sqrt(static_cast<double>(var_c) + eps));
    }

    const float alpha = invstd_out * w[c];
    const float beta = std::fmaf(-mean_c, alpha, b[c]);
    for (int64_t n = 0; n < shape.N; ++n) {
      const float *xc = x + n * shape.C * shape.HW + c * shape.HW;
      float *yc = y + n * shape.C * shape.HW + c * shape.HW;
      for (int64_t s = 0; s < shape.HW; ++s) {
        yc[s] = std::fmaf(xc[s], alpha, beta);
      }
    }
  }

  return {output, mean, rstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNormBackward(const std::shared_ptr<Tensor> &input,
                  const std::shared_ptr<Tensor> &weight,
                  const std::shared_ptr<Tensor> &mean,
                  const std::shared_ptr<Tensor> &rstd,
                  const std::shared_ptr<Tensor> &grad_output,
                  const bool training, const int layout, const double eps) {
  (void)layout;
  (void)eps;
  const auto shape = CheckedBatchNorm2dShape(*input);
  CHECK(input->Dtype() == DataType::kFLOAT32);

  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  auto grad_weight =
      std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32);
  auto grad_bias = std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32);

  const float *x = static_cast<const float *>(input->DataPtr());
  const float *w = static_cast<const float *>(weight->DataPtr());
  const float *m = static_cast<const float *>(mean->DataPtr());
  const float *r = static_cast<const float *>(rstd->DataPtr());
  const float *dy = static_cast<const float *>(grad_output->DataPtr());
  float *dx = static_cast<float *>(grad_input->DataPtr());
  float *dw = static_cast<float *>(grad_weight->DataPtr());
  float *db = static_cast<float *>(grad_bias->DataPtr());

  const float n_f = static_cast<float>(shape.S);
#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t c = 0; c < shape.C; ++c) {
    const float mean_c = m[c];
    const float invstd = r[c];
    const float wc = w[c];
    double sum = 0.0;
    double dotp = 0.0;
    for (int64_t n = 0; n < shape.N; ++n) {
      const float *xc = x + n * shape.C * shape.HW + c * shape.HW;
      const float *dyc = dy + n * shape.C * shape.HW + c * shape.HW;
      sum += static_cast<double>(VecReduceSum(dyc, shape.HW));
      dotp += static_cast<double>(VecReduceMap2(xc, dyc, shape.HW, mean_c));
    }

    dw[c] = static_cast<float>(dotp * static_cast<double>(invstd));
    db[c] = static_cast<float>(sum);

    if (training) {
      const float k = ((static_cast<float>(dotp) * invstd) * invstd) / n_f;
      const float grad_mean =
          static_cast<float>(sum / static_cast<double>(shape.S));
      for (int64_t n = 0; n < shape.N; ++n) {
        const float *xc = x + n * shape.C * shape.HW + c * shape.HW;
        const float *dyc = dy + n * shape.C * shape.HW + c * shape.HW;
        float *dxc = dx + n * shape.C * shape.HW + c * shape.HW;
        for (int64_t s = 0; s < shape.HW; ++s) {
          const float xm = xc[s] - mean_c;
          // PyTorch contracts `dy - grad_mean - (x - mean) * k` into a single
          // fused multiply-subtract.
          const float t = std::fmaf(-xm, k, dyc[s] - grad_mean);
          dxc[s] = (t * invstd) * wc;
        }
      }
    } else {
      for (int64_t n = 0; n < shape.N; ++n) {
        const float *dyc = dy + n * shape.C * shape.HW + c * shape.HW;
        float *dxc = dx + n * shape.C * shape.HW + c * shape.HW;
        for (int64_t s = 0; s < shape.HW; ++s) {
          dxc[s] = (dyc[s] * invstd) * wc;
        }
      }
    }
  }

  return {grad_input, grad_weight, grad_bias};
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_BATCHNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_BATCHNORM_KERNEL(BatchNormForward)
REGISTER_CPU_BATCHNORM_KERNEL(BatchNormBackward)

#undef REGISTER_CPU_BATCHNORM_KERNEL
