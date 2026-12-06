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

#ifdef USE_DNNL
#include <array>
#include <bit>
#include <map>
#include <mutex>

#include <oneapi/dnnl/dnnl.hpp>
#endif

namespace infini_train::kernels::cpu {
namespace {
// Algorithm follows PyTorch's native batch norm (and TensorPlay's
// `_batch_norm_helper` decomposition): biased variance for normalization,
// unbiased variance n/(n-1) for the running-stat update.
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

#ifdef USE_DNNL
struct DnnlBatchNormPrimitives {
  DnnlBatchNormPrimitives(const BatchNorm2dShape &shape, float eps)
      : engine(dnnl::engine::kind::cpu, 0),
        data_desc({shape.N, shape.C, shape.H, shape.W},
                  dnnl::memory::data_type::f32,
                  dnnl::memory::format_tag::nchw) {
    channel_desc = dnnl::memory::desc({shape.C}, dnnl::memory::data_type::f32,
                                      dnnl::memory::format_tag::x);
    const auto flags = dnnl::normalization_flags::use_scale |
                       dnnl::normalization_flags::use_shift;
    forward_pd =
        std::make_shared<dnnl::batch_normalization_forward::primitive_desc>(
            engine, dnnl::prop_kind::forward_training, data_desc, data_desc,
            eps, flags);
    backward_hint_pd =
        std::make_shared<dnnl::batch_normalization_forward::primitive_desc>(
            engine, dnnl::prop_kind::forward_training, data_desc, data_desc,
            0.0f, flags);
    backward_pd =
        std::make_shared<dnnl::batch_normalization_backward::primitive_desc>(
            engine, dnnl::prop_kind::backward, data_desc, data_desc, data_desc,
            0.0f, flags, *backward_hint_pd);
    forward = std::make_shared<dnnl::batch_normalization_forward>(*forward_pd);
    backward =
        std::make_shared<dnnl::batch_normalization_backward>(*backward_pd);
  }

  dnnl::engine engine;
  dnnl::memory::desc data_desc;
  dnnl::memory::desc channel_desc;
  std::shared_ptr<dnnl::batch_normalization_forward::primitive_desc> forward_pd;
  std::shared_ptr<dnnl::batch_normalization_forward::primitive_desc>
      backward_hint_pd;
  std::shared_ptr<dnnl::batch_normalization_backward::primitive_desc>
      backward_pd;
  std::shared_ptr<dnnl::batch_normalization_forward> forward;
  std::shared_ptr<dnnl::batch_normalization_backward> backward;
};

std::shared_ptr<DnnlBatchNormPrimitives> GetDnnlBatchNormPrimitives(
    const BatchNorm2dShape &shape, float eps) {
  using Key = std::array<int64_t, 5>;
  const Key key = {shape.N, shape.C, shape.H, shape.W,
                   static_cast<int64_t>(std::bit_cast<uint32_t>(eps))};
  static std::mutex cache_mutex;
  static std::map<Key, std::shared_ptr<DnnlBatchNormPrimitives>> cache;
  std::lock_guard<std::mutex> lock(cache_mutex);
  auto &entry = cache[key];
  if (!entry) {
    entry = std::make_shared<DnnlBatchNormPrimitives>(shape, eps);
  }
  return entry;
}
#endif
}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNormForward(const std::shared_ptr<Tensor> &input,
                 const std::shared_ptr<Tensor> &weight,
                 const std::shared_ptr<Tensor> &bias,
                 const std::shared_ptr<Tensor> &running_mean,
                 const std::shared_ptr<Tensor> &running_var,
                 const bool training, const float momentum, const float eps,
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

  const float unbiased_scale = shape.S > 1 ? static_cast<float>(shape.S) /
                                                 static_cast<float>(shape.S - 1)
                                           : 1.0f;

#ifdef USE_DNNL
  if (training) {
    auto primitives = GetDnnlBatchNormPrimitives(shape, eps);
    auto variance = std::make_shared<Tensor>(std::vector<int64_t>{shape.C},
                                             DataType::kFLOAT32);
    dnnl::stream stream(primitives->engine);
    dnnl::memory src(primitives->data_desc, primitives->engine,
                     input->DataPtr());
    dnnl::memory scale(primitives->channel_desc, primitives->engine,
                       weight->DataPtr());
    dnnl::memory shift(primitives->channel_desc, primitives->engine,
                       bias->DataPtr());
    dnnl::memory dst(primitives->data_desc, primitives->engine,
                     output->DataPtr());
    dnnl::memory mean_mem(primitives->channel_desc, primitives->engine,
                          mean->DataPtr());
    dnnl::memory variance_mem(primitives->channel_desc, primitives->engine,
                              variance->DataPtr());
    primitives->forward->execute(stream, {{DNNL_ARG_SRC, src},
                                          {DNNL_ARG_SCALE, scale},
                                          {DNNL_ARG_SHIFT, shift},
                                          {DNNL_ARG_DST, dst},
                                          {DNNL_ARG_MEAN, mean_mem},
                                          {DNNL_ARG_VARIANCE, variance_mem}});
    stream.wait();

    const float *mean_data = static_cast<const float *>(mean->DataPtr());
    const float *variance_data =
        static_cast<const float *>(variance->DataPtr());
    for (int64_t c = 0; c < shape.C; ++c) {
      const float mean_c = mean_data[c];
      const float var_c = variance_data[c];
      rm[c] = momentum * mean_c + (1.0f - momentum) * rm[c];
      rv[c] = momentum * var_c * unbiased_scale + (1.0f - momentum) * rv[c];
      r_out[c] = 1.0f / std::sqrt(var_c + eps);
    }
    return {output, mean, rstd};
  }
#endif

#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t c = 0; c < shape.C; ++c) {
    float mean_c = 0.0f;
    float var_c = 0.0f;
    if (training) {
      for (int64_t n = 0; n < shape.N; ++n) {
        const float *xc = x + n * shape.C * shape.HW + c * shape.HW;
        for (int64_t s = 0; s < shape.HW; ++s) {
          mean_c += xc[s];
        }
      }
      mean_c /= static_cast<float>(shape.S);
      for (int64_t n = 0; n < shape.N; ++n) {
        const float *xc = x + n * shape.C * shape.HW + c * shape.HW;
        for (int64_t s = 0; s < shape.HW; ++s) {
          const float diff = xc[s] - mean_c;
          var_c += diff * diff;
        }
      }
      var_c /= static_cast<float>(shape.S);
      // In-place EMA update of running statistics (buffers, no autograd).
      rm[c] = momentum * mean_c + (1.0f - momentum) * rm[c];
      rv[c] = momentum * var_c * unbiased_scale + (1.0f - momentum) * rv[c];
    } else {
      mean_c = rm[c];
      var_c = rv[c];
    }

    const float rstd_c = 1.0f / std::sqrt(var_c + eps);
    m_out[c] = mean_c;
    r_out[c] = rstd_c;
    for (int64_t n = 0; n < shape.N; ++n) {
      const float *xc = x + n * shape.C * shape.HW + c * shape.HW;
      float *yc = y + n * shape.C * shape.HW + c * shape.HW;
      for (int64_t s = 0; s < shape.HW; ++s) {
        yc[s] = ((xc[s] - mean_c) * rstd_c) * w[c] + b[c];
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
                  const bool training, const int layout) {
  (void)layout;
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

#ifdef USE_DNNL
  if (training) {
    auto primitives = GetDnnlBatchNormPrimitives(shape, 0.0f);
    auto variance = std::make_shared<Tensor>(std::vector<int64_t>{shape.C},
                                             DataType::kFLOAT32);
    float *variance_data = static_cast<float *>(variance->DataPtr());
    for (int64_t c = 0; c < shape.C; ++c) {
      variance_data[c] = 1.0f / (r[c] * r[c]);
    }

    dnnl::stream stream(primitives->engine);
    dnnl::memory src(primitives->data_desc, primitives->engine,
                     input->DataPtr());
    dnnl::memory diff_dst(primitives->data_desc, primitives->engine,
                          grad_output->DataPtr());
    dnnl::memory scale(primitives->channel_desc, primitives->engine,
                       weight->DataPtr());
    dnnl::memory mean_mem(primitives->channel_desc, primitives->engine,
                          mean->DataPtr());
    dnnl::memory variance_mem(primitives->channel_desc, primitives->engine,
                              variance->DataPtr());
    dnnl::memory diff_src(primitives->data_desc, primitives->engine,
                          grad_input->DataPtr());
    dnnl::memory diff_scale(primitives->channel_desc, primitives->engine,
                            grad_weight->DataPtr());
    dnnl::memory diff_shift(primitives->channel_desc, primitives->engine,
                            grad_bias->DataPtr());
    primitives->backward->execute(stream, {{DNNL_ARG_SRC, src},
                                           {DNNL_ARG_DIFF_DST, diff_dst},
                                           {DNNL_ARG_SCALE, scale},
                                           {DNNL_ARG_MEAN, mean_mem},
                                           {DNNL_ARG_VARIANCE, variance_mem},
                                           {DNNL_ARG_DIFF_SRC, diff_src},
                                           {DNNL_ARG_DIFF_SCALE, diff_scale},
                                           {DNNL_ARG_DIFF_SHIFT, diff_shift}});
    stream.wait();
    return {grad_input, grad_weight, grad_bias};
  }
#endif

  const float inv_s = 1.0f / static_cast<float>(shape.S);
#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t c = 0; c < shape.C; ++c) {
    float sum_dy = 0.0f;
    float sum_dy_xhat = 0.0f;
    for (int64_t n = 0; n < shape.N; ++n) {
      const int64_t base = n * shape.C * shape.HW + c * shape.HW;
      for (int64_t s = 0; s < shape.HW; ++s) {
        const float xhat = (x[base + s] - m[c]) * r[c];
        const float dy_c = dy[base + s];
        sum_dy += dy_c;
        sum_dy_xhat += dy_c * xhat;
      }
    }

    dw[c] = sum_dy_xhat;
    db[c] = sum_dy;
    for (int64_t n = 0; n < shape.N; ++n) {
      const int64_t base = n * shape.C * shape.HW + c * shape.HW;
      for (int64_t s = 0; s < shape.HW; ++s) {
        const float xhat = (x[base + s] - m[c]) * r[c];
        const float dy_c = dy[base + s];
        // Training: subtract the contributions of the batch statistics.
        // Eval: statistics are constants, so only the affine term remains.
        dx[base + s] =
            training
                ? r[c] * w[c] *
                      (dy_c - sum_dy * inv_s - xhat * (sum_dy_xhat * inv_s))
                : r[c] * w[c] * dy_c;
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
