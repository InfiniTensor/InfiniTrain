#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <ostream>
#include <tuple>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cpu/common_cpu.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
namespace {
template <typename T>
inline T ApplyCpuBnActFwd(float raw_val, int32_t act_type) {
  const T bn_t = common::cpu::Cast<T>(raw_val);
  if (act_type == 0) {
    return bn_t;
  }
  const float v = common::cpu::Cast<float>(bn_t);
  if (std::isnan(v)) {
    return bn_t;
  }
  if (act_type == 1) {
    return v > 0.0f ? bn_t : common::cpu::Cast<T>(0.0f);
  }
  return common::cpu::Cast<T>(std::min(std::max(v, 0.0f), 6.0f));
}

template <typename T>
inline float MaskCpuBnActDy(float x_f, float scale, float shift, float dy_f,
                            int32_t act_type) {
  if (act_type == 0) {
    return dy_f;
  }
  const float v =
      common::cpu::Cast<float>(common::cpu::Cast<T>(x_f * scale + shift));
  if (std::isnan(v)) {
    return dy_f;
  }
  if (act_type == 1) {
    return v > 0.0f ? dy_f : 0.0f;
  }
  return (v > 0.0f && v < 6.0f) ? dy_f : 0.0f;
}
}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dForwardImpl(const std::shared_ptr<Tensor> &input,
                       const std::shared_ptr<Tensor> &add_input,
                       const std::shared_ptr<Tensor> &weight,
                       const std::shared_ptr<Tensor> &bias,
                       const std::shared_ptr<Tensor> &running_mean,
                       const std::shared_ptr<Tensor> &running_var,
                       const std::shared_ptr<Tensor> &num_batches_tracked,
                       bool training, float momentum, float eps,
                       int32_t act_type) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  if (add_input) {
    CHECK(add_input->Dims() == dims)
        << "BatchNorm2dAddForward add_input dims mismatch";
    CHECK_EQ(static_cast<int>(add_input->Dtype()),
             static_cast<int>(input->Dtype()));
  }
  const int64_t N = dims[0];
  const int64_t C = dims[1];
  const int64_t H = dims[2];
  const int64_t W = dims[3];
  const int64_t HW = H * W;
  const int64_t M = N * HW;
  if (training) {
    CHECK_GT(M, 1) << "BatchNorm2d training requires N*H*W > 1 per channel";
  } else {
    CHECK_NOTNULL(running_mean);
    CHECK_NOTNULL(running_var);
  }
  if (weight) {
    CHECK_EQ(weight->Dims().size(), 1);
    CHECK_EQ(weight->Dims()[0], C);
  }
  if (bias) {
    CHECK_EQ(bias->Dims().size(), 1);
    CHECK_EQ(bias->Dims()[0], C);
  }
  if (training && num_batches_tracked) {
    *static_cast<int64_t *>(num_batches_tracked->DataPtr()) += 1;
  }

  auto output =
      std::make_shared<Tensor>(dims, input->Dtype(), input->GetDevice());
  auto save_mean = std::make_shared<Tensor>(
      std::vector<int64_t>{C}, DataType::kFLOAT32, input->GetDevice());
  auto save_invstd = std::make_shared<Tensor>(
      std::vector<int64_t>{C}, DataType::kFLOAT32, input->GetDevice());

  const DataType weight_dtype =
      weight ? weight->Dtype() : (bias ? bias->Dtype() : DataType::kFLOAT32);

  core::cpu::DispatchCpuFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                             DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {input->Dtype(), weight_dtype},
      [=]<typename T, typename TWeight>() {
        const T *x_ptr = static_cast<const T *>(input->DataPtr());
        const T *add_ptr =
            add_input ? static_cast<const T *>(add_input->DataPtr()) : nullptr;
        const TWeight *w_ptr =
            weight ? static_cast<const TWeight *>(weight->DataPtr()) : nullptr;
        const TWeight *b_ptr =
            bias ? static_cast<const TWeight *>(bias->DataPtr()) : nullptr;
        T *y_ptr = static_cast<T *>(output->DataPtr());
        float *rm_ptr = running_mean
                            ? static_cast<float *>(running_mean->DataPtr())
                            : nullptr;
        float *rv_ptr = running_var
                            ? static_cast<float *>(running_var->DataPtr())
                            : nullptr;
        float *sm_ptr = static_cast<float *>(save_mean->DataPtr());
        float *si_ptr = static_cast<float *>(save_invstd->DataPtr());

#pragma omp parallel for
        for (int64_t c = 0; c < C; ++c) {
          float mean = 0.0f;
          float invstd = 0.0f;
          if (training) {
            double sum = 0.0;
            for (int64_t n = 0; n < N; ++n) {
              const T *x_nc = x_ptr + (n * C + c) * HW;
              for (int64_t hw = 0; hw < HW; ++hw) {
                sum += static_cast<double>(common::cpu::Cast<float>(x_nc[hw]));
              }
            }
            mean = static_cast<float>(sum / static_cast<double>(M));
            double sq_sum = 0.0;
            for (int64_t n = 0; n < N; ++n) {
              const T *x_nc = x_ptr + (n * C + c) * HW;
              for (int64_t hw = 0; hw < HW; ++hw) {
                const double diff =
                    static_cast<double>(common::cpu::Cast<float>(x_nc[hw])) -
                    static_cast<double>(mean);
                sq_sum += diff * diff;
              }
            }
            const float var =
                static_cast<float>(sq_sum / static_cast<double>(M));
            invstd = 1.0f / std::sqrt(var + eps);
            if (rm_ptr && rv_ptr) {
              const float unbiased_var =
                  static_cast<float>(sq_sum / static_cast<double>(M - 1));
              rm_ptr[c] = (1.0f - momentum) * rm_ptr[c] + momentum * mean;
              rv_ptr[c] =
                  (1.0f - momentum) * rv_ptr[c] + momentum * unbiased_var;
            }
          } else {
            mean = rm_ptr[c];
            invstd = 1.0f / std::sqrt(rv_ptr[c] + eps);
          }

          sm_ptr[c] = mean;
          si_ptr[c] = invstd;

          const float gamma = w_ptr ? common::cpu::Cast<float>(w_ptr[c]) : 1.0f;
          const float beta = b_ptr ? common::cpu::Cast<float>(b_ptr[c]) : 0.0f;
          const float scale = gamma * invstd;
          const float shift = beta - mean * scale;
          for (int64_t n = 0; n < N; ++n) {
            const T *x_nc = x_ptr + (n * C + c) * HW;
            const T *add_nc = add_ptr ? (add_ptr + (n * C + c) * HW) : nullptr;
            T *y_nc = y_ptr + (n * C + c) * HW;
            for (int64_t hw = 0; hw < HW; ++hw) {
              float raw = common::cpu::Cast<float>(x_nc[hw]) * scale + shift;
              if (add_nc != nullptr) {
                raw += common::cpu::Cast<float>(add_nc[hw]);
              }
              y_nc[hw] = ApplyCpuBnActFwd<T>(raw, act_type);
            }
          }
        }
      },
      "CPU BatchNorm2dForward");

  return {output, save_mean, save_invstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dForward(const std::shared_ptr<Tensor> &input,
                   const std::shared_ptr<Tensor> &weight,
                   const std::shared_ptr<Tensor> &bias,
                   const std::shared_ptr<Tensor> &running_mean,
                   const std::shared_ptr<Tensor> &running_var,
                   const std::shared_ptr<Tensor> &num_batches_tracked,
                   bool training, float momentum, float eps, int32_t act_type) {
  return BatchNorm2dForwardImpl(input, nullptr, weight, bias, running_mean,
                                running_var, num_batches_tracked, training,
                                momentum, eps, act_type);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dAddForward(const std::shared_ptr<Tensor> &input,
                      const std::shared_ptr<Tensor> &add_input,
                      const std::shared_ptr<Tensor> &weight,
                      const std::shared_ptr<Tensor> &bias,
                      const std::shared_ptr<Tensor> &running_mean,
                      const std::shared_ptr<Tensor> &running_var,
                      const std::shared_ptr<Tensor> &num_batches_tracked,
                      bool training, float momentum, float eps,
                      int32_t act_type) {
  return BatchNorm2dForwardImpl(input, add_input, weight, bias, running_mean,
                                running_var, num_batches_tracked, training,
                                momentum, eps, act_type);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dBackward(const std::shared_ptr<Tensor> &input,
                    const std::shared_ptr<Tensor> &weight,
                    const std::shared_ptr<Tensor> &bias,
                    const std::shared_ptr<Tensor> &save_mean,
                    const std::shared_ptr<Tensor> &save_invstd,
                    const std::shared_ptr<Tensor> &grad_output, bool training,
                    float /*eps*/, int32_t act_type) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t N = dims[0];
  const int64_t C = dims[1];
  const int64_t H = dims[2];
  const int64_t W = dims[3];
  const int64_t HW = H * W;
  const int64_t M = N * HW;

  auto grad_out_casted =
      grad_output->Dtype() == input->Dtype()
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(input->Dtype()));
  auto grad_input =
      std::make_shared<Tensor>(dims, input->Dtype(), input->GetDevice());
  std::shared_ptr<Tensor> grad_weight = nullptr;
  std::shared_ptr<Tensor> grad_bias = nullptr;
  if (weight) {
    grad_weight = std::make_shared<Tensor>(weight->Dims(), weight->Dtype(),
                                           weight->GetDevice());
    grad_bias = std::make_shared<Tensor>(weight->Dims(), weight->Dtype(),
                                         weight->GetDevice());
  }

  const DataType weight_dtype =
      weight ? weight->Dtype() : (bias ? bias->Dtype() : DataType::kFLOAT32);

  core::cpu::DispatchCpuFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                             DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {input->Dtype(), weight_dtype},
      [=]<typename T, typename TWeight>() {
        const T *x_ptr = static_cast<const T *>(input->DataPtr());
        const T *dy_ptr = static_cast<const T *>(grad_out_casted->DataPtr());
        const TWeight *w_ptr =
            weight ? static_cast<const TWeight *>(weight->DataPtr()) : nullptr;
        const TWeight *b_ptr =
            bias ? static_cast<const TWeight *>(bias->DataPtr()) : nullptr;
        const float *sm_ptr = static_cast<const float *>(save_mean->DataPtr());
        const float *si_ptr =
            static_cast<const float *>(save_invstd->DataPtr());
        T *dx_ptr = static_cast<T *>(grad_input->DataPtr());
        TWeight *dw_ptr = grad_weight
                              ? static_cast<TWeight *>(grad_weight->DataPtr())
                              : nullptr;
        TWeight *db_ptr =
            grad_bias ? static_cast<TWeight *>(grad_bias->DataPtr()) : nullptr;

#pragma omp parallel for
        for (int64_t c = 0; c < C; ++c) {
          const float mean = sm_ptr[c];
          const float invstd = si_ptr[c];
          const float gamma = w_ptr ? common::cpu::Cast<float>(w_ptr[c]) : 1.0f;
          const float beta = b_ptr ? common::cpu::Cast<float>(b_ptr[c]) : 0.0f;
          const float scale = gamma * invstd;
          const float shift = beta - mean * scale;

          double sum_dy = 0.0;
          double sum_dy_xhat = 0.0;
          for (int64_t n = 0; n < N; ++n) {
            const T *x_nc = x_ptr + (n * C + c) * HW;
            const T *dy_nc = dy_ptr + (n * C + c) * HW;
            for (int64_t hw = 0; hw < HW; ++hw) {
              const float x_f = common::cpu::Cast<float>(x_nc[hw]);
              const float dy = MaskCpuBnActDy<T>(
                  x_f, scale, shift, common::cpu::Cast<float>(dy_nc[hw]),
                  act_type);
              const float x_hat = (x_f - mean) * invstd;
              sum_dy += static_cast<double>(dy);
              sum_dy_xhat += static_cast<double>(dy * x_hat);
            }
          }

          if (dw_ptr && db_ptr) {
            dw_ptr[c] =
                common::cpu::Cast<TWeight>(static_cast<float>(sum_dy_xhat));
            db_ptr[c] = common::cpu::Cast<TWeight>(static_cast<float>(sum_dy));
          }

          const float mean_dy =
              static_cast<float>(sum_dy / static_cast<double>(M));
          const float mean_dy_xhat =
              static_cast<float>(sum_dy_xhat / static_cast<double>(M));

          for (int64_t n = 0; n < N; ++n) {
            const T *x_nc = x_ptr + (n * C + c) * HW;
            const T *dy_nc = dy_ptr + (n * C + c) * HW;
            T *dx_nc = dx_ptr + (n * C + c) * HW;
            for (int64_t hw = 0; hw < HW; ++hw) {
              const float x_f = common::cpu::Cast<float>(x_nc[hw]);
              const float dy = MaskCpuBnActDy<T>(
                  x_f, scale, shift, common::cpu::Cast<float>(dy_nc[hw]),
                  act_type);
              if (training) {
                const float x_hat = (x_f - mean) * invstd;
                dx_nc[hw] = common::cpu::Cast<T>(
                    scale * (dy - mean_dy - x_hat * mean_dy_xhat));
              } else {
                dx_nc[hw] = common::cpu::Cast<T>(scale * dy);
              }
            }
          }
        }
      },
      "CPU BatchNorm2dBackward");

  return {grad_input, grad_weight, grad_bias};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
BatchNorm2dAddActBackward(const std::shared_ptr<Tensor> &input,
                          const std::shared_ptr<Tensor> &output,
                          const std::shared_ptr<Tensor> &weight,
                          const std::shared_ptr<Tensor> &bias,
                          const std::shared_ptr<Tensor> &save_mean,
                          const std::shared_ptr<Tensor> &save_invstd,
                          const std::shared_ptr<Tensor> &grad_output,
                          bool training, float eps, int32_t act_type,
                          bool need_grad_add) {
  auto grad_out_casted =
      grad_output->Dtype() == input->Dtype()
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(input->Dtype()));
  auto masked_dy = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                            input->GetDevice());
  const std::size_t total = masked_dy->NumElements();
  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        const T *y_ptr = static_cast<const T *>(output->DataPtr());
        const T *dy_ptr = static_cast<const T *>(grad_out_casted->DataPtr());
        T *mdy_ptr = static_cast<T *>(masked_dy->DataPtr());
#pragma omp parallel for
        for (int64_t i = 0; i < static_cast<int64_t>(total); ++i) {
          const float y_f = common::cpu::Cast<float>(y_ptr[i]);
          const bool keep = (act_type == 1)
                                ? !(y_f <= 0.0f)
                                : (!(y_f <= 0.0f) && !(y_f >= 6.0f));
          mdy_ptr[i] = keep ? dy_ptr[i] : common::cpu::Cast<T>(0.0f);
        }
      },
      "CPU BatchNorm2dAddActMask");
  auto [grad_input, grad_weight, grad_bias] = BatchNorm2dBackward(
      input, weight, bias, save_mean, save_invstd, masked_dy, training, eps, 0);
  return {grad_input, need_grad_add ? masked_dy : nullptr, grad_weight,
          grad_bias};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
FusedDepthwiseConv3x3BNForward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &dw_weight,
    const std::shared_ptr<Tensor> &bn_weight,
    const std::shared_ptr<Tensor> &bn_bias,
    const std::shared_ptr<Tensor> &running_mean,
    const std::shared_ptr<Tensor> &running_var,
    const std::shared_ptr<Tensor> &num_batches_tracked, int64_t stride,
    bool training, float momentum, float eps, int32_t act_type) {
  const int64_t C = input->Dims()[1];
  const std::shared_ptr<Tensor> no_bias = nullptr;
  auto conv_out = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {Device::DeviceType::kCPU, "Conv2dForward"}, input, dw_weight, no_bias,
      stride, stride, static_cast<int64_t>(1), static_cast<int64_t>(1),
      static_cast<int64_t>(1), static_cast<int64_t>(1), C);
  return BatchNorm2dForward(conv_out, bn_weight, bn_bias, running_mean,
                            running_var, num_batches_tracked, training,
                            momentum, eps, act_type);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
FusedDepthwiseConv3x3BNBackward(const std::shared_ptr<Tensor> &input,
                                const std::shared_ptr<Tensor> &dw_weight,
                                const std::shared_ptr<Tensor> &bn_weight,
                                const std::shared_ptr<Tensor> &bn_bias,
                                const std::shared_ptr<Tensor> &save_mean,
                                const std::shared_ptr<Tensor> &save_invstd,
                                const std::shared_ptr<Tensor> &grad_output,
                                int64_t stride, bool training, float eps,
                                int32_t act_type, bool need_grad_input,
                                bool need_grad_dw_weight) {
  const int64_t C = input->Dims()[1];
  const std::shared_ptr<Tensor> no_bias = nullptr;
  auto conv_out = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {Device::DeviceType::kCPU, "Conv2dForward"}, input, dw_weight, no_bias,
      stride, stride, static_cast<int64_t>(1), static_cast<int64_t>(1),
      static_cast<int64_t>(1), static_cast<int64_t>(1), C);
  auto [grad_conv, grad_bn_weight, grad_bn_bias] =
      BatchNorm2dBackward(conv_out, bn_weight, bn_bias, save_mean, save_invstd,
                          grad_output, training, eps, act_type);
  std::shared_ptr<Tensor> grad_input = nullptr;
  std::shared_ptr<Tensor> grad_dw_weight = nullptr;
  if (need_grad_input) {
    grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCPU, "Conv2dBackwardInput"}, dw_weight, grad_conv,
        input->Dims(), stride, stride, static_cast<int64_t>(1),
        static_cast<int64_t>(1), static_cast<int64_t>(1),
        static_cast<int64_t>(1), C);
  }
  if (need_grad_dw_weight) {
    grad_dw_weight = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCPU, "Conv2dBackwardWeight"}, input, grad_conv,
        dw_weight->Dims(), stride, stride, static_cast<int64_t>(1),
        static_cast<int64_t>(1), static_cast<int64_t>(1),
        static_cast<int64_t>(1), C);
  }
  return {grad_input, grad_dw_weight, grad_bn_weight, grad_bn_bias};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
FusedBNActDepthwiseConv3x3BNForward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &dw_weight,
    const std::shared_ptr<Tensor> &bn1_weight,
    const std::shared_ptr<Tensor> &bn1_bias,
    const std::shared_ptr<Tensor> &running_mean1,
    const std::shared_ptr<Tensor> &running_var1,
    const std::shared_ptr<Tensor> &num_batches_tracked1,
    const std::shared_ptr<Tensor> &bn2_weight,
    const std::shared_ptr<Tensor> &bn2_bias,
    const std::shared_ptr<Tensor> &running_mean2,
    const std::shared_ptr<Tensor> &running_var2,
    const std::shared_ptr<Tensor> &num_batches_tracked2, int64_t stride,
    bool training, float momentum1, float eps1, int32_t act1_type,
    float momentum2, float eps2, int32_t act2_type) {
  auto [bn1_out, save_mean1, save_invstd1] = BatchNorm2dForward(
      input, bn1_weight, bn1_bias, running_mean1, running_var1,
      num_batches_tracked1, training, momentum1, eps1, act1_type);
  auto [output, save_mean2, save_invstd2] = FusedDepthwiseConv3x3BNForward(
      bn1_out, dw_weight, bn2_weight, bn2_bias, running_mean2, running_var2,
      num_batches_tracked2, stride, training, momentum2, eps2, act2_type);
  return {output, save_mean1, save_invstd1, save_mean2, save_invstd2};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
FusedBNActDepthwiseConv3x3BNBackward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &dw_weight,
    const std::shared_ptr<Tensor> &bn1_weight,
    const std::shared_ptr<Tensor> &bn1_bias,
    const std::shared_ptr<Tensor> &bn2_weight,
    const std::shared_ptr<Tensor> &bn2_bias,
    const std::shared_ptr<Tensor> &save_mean1,
    const std::shared_ptr<Tensor> &save_invstd1,
    const std::shared_ptr<Tensor> &save_mean2,
    const std::shared_ptr<Tensor> &save_invstd2,
    const std::shared_ptr<Tensor> &grad_output, int64_t stride, bool training,
    float eps1, int32_t act1_type, float eps2, int32_t act2_type,
    bool need_grad_input, bool need_grad_dw_weight) {
  const auto &dims = input->Dims();
  const int64_t N = dims[0];
  const int64_t C = dims[1];
  const int64_t HW = dims[2] * dims[3];
  auto bn1_out =
      std::make_shared<Tensor>(dims, input->Dtype(), input->GetDevice());
  const DataType w_dtype =
      bn1_weight ? bn1_weight->Dtype()
                 : (bn1_bias ? bn1_bias->Dtype() : DataType::kFLOAT32);
  core::cpu::DispatchCpuFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                             DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {input->Dtype(), w_dtype},
      [=]<typename T, typename TWeight>() {
        const T *x_ptr = static_cast<const T *>(input->DataPtr());
        T *y_ptr = static_cast<T *>(bn1_out->DataPtr());
        const float *m_ptr = static_cast<const float *>(save_mean1->DataPtr());
        const float *is_ptr =
            static_cast<const float *>(save_invstd1->DataPtr());
        const TWeight *g_ptr =
            bn1_weight ? static_cast<const TWeight *>(bn1_weight->DataPtr())
                       : nullptr;
        const TWeight *b_ptr =
            bn1_bias ? static_cast<const TWeight *>(bn1_bias->DataPtr())
                     : nullptr;
#pragma omp parallel for
        for (int64_t c = 0; c < C; ++c) {
          const float mean = m_ptr[c];
          const float invstd = is_ptr[c];
          const float gamma = g_ptr ? common::cpu::Cast<float>(g_ptr[c]) : 1.0f;
          const float beta = b_ptr ? common::cpu::Cast<float>(b_ptr[c]) : 0.0f;
          const float scale = gamma * invstd;
          const float shift = beta - mean * scale;
          for (int64_t n = 0; n < N; ++n) {
            const T *x_nc = x_ptr + (n * C + c) * HW;
            T *y_nc = y_ptr + (n * C + c) * HW;
            for (int64_t hw = 0; hw < HW; ++hw) {
              const float raw =
                  common::cpu::Cast<float>(x_nc[hw]) * scale + shift;
              y_nc[hw] = ApplyCpuBnActFwd<T>(raw, act1_type);
            }
          }
        }
      },
      "CPU FusedBNActDwConv3x3BNRecomputeY1");
  const bool need_dy1 = need_grad_input || (bn1_weight != nullptr);
  auto [grad_bn1_out, grad_dw_weight, grad_bn2_weight, grad_bn2_bias] =
      FusedDepthwiseConv3x3BNBackward(bn1_out, dw_weight, bn2_weight, bn2_bias,
                                      save_mean2, save_invstd2, grad_output,
                                      stride, training, eps2, act2_type,
                                      need_dy1, need_grad_dw_weight);
  std::shared_ptr<Tensor> grad_input = nullptr;
  std::shared_ptr<Tensor> grad_bn1_weight = nullptr;
  std::shared_ptr<Tensor> grad_bn1_bias = nullptr;
  if (need_dy1) {
    auto [dx, dw1, db1] = BatchNorm2dBackward(
        input, bn1_weight, bn1_bias, save_mean1, save_invstd1, grad_bn1_out,
        training, eps1, act1_type);
    if (need_grad_input) {
      grad_input = dx;
    }
    grad_bn1_weight = dw1;
    grad_bn1_bias = db1;
  }
  return {grad_input,    grad_dw_weight,  grad_bn1_weight,
          grad_bn1_bias, grad_bn2_weight, grad_bn2_bias};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
FusedBNReLUConv3x3Forward(const std::shared_ptr<Tensor> &input,
                          const std::shared_ptr<Tensor> &conv_weight,
                          const std::shared_ptr<Tensor> &bn_weight,
                          const std::shared_ptr<Tensor> &bn_bias,
                          const std::shared_ptr<Tensor> &running_mean,
                          const std::shared_ptr<Tensor> &running_var,
                          const std::shared_ptr<Tensor> &num_batches_tracked,
                          bool training, float momentum, float eps) {
  auto [bn_out, save_mean, save_invstd] =
      BatchNorm2dForward(input, bn_weight, bn_bias, running_mean, running_var,
                         num_batches_tracked, training, momentum, eps, 1);
  const std::shared_ptr<Tensor> no_bias = nullptr;
  auto conv_out = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {Device::DeviceType::kCPU, "Conv2dForward"}, bn_out, conv_weight, no_bias,
      static_cast<int64_t>(1), static_cast<int64_t>(1), static_cast<int64_t>(1),
      static_cast<int64_t>(1), static_cast<int64_t>(1), static_cast<int64_t>(1),
      static_cast<int64_t>(1));
  return {conv_out, save_mean, save_invstd, nullptr};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
FusedBNReLUConv3x3Backward(const std::shared_ptr<Tensor> &input,
                           const std::shared_ptr<Tensor> &conv_weight,
                           const std::shared_ptr<Tensor> &bn_weight,
                           const std::shared_ptr<Tensor> &bn_bias,
                           const std::shared_ptr<Tensor> &save_mean,
                           const std::shared_ptr<Tensor> &save_invstd,
                           const std::shared_ptr<Tensor> & /*cached_v*/,
                           const std::shared_ptr<Tensor> &grad_output,
                           bool training, float eps, bool need_grad_input,
                           bool need_grad_conv_weight) {
  const auto &dims = input->Dims();
  const int64_t N = dims[0];
  const int64_t C = dims[1];
  const int64_t HW = dims[2] * dims[3];
  std::shared_ptr<Tensor> grad_conv_weight = nullptr;
  if (need_grad_conv_weight) {
    auto bn_out =
        std::make_shared<Tensor>(dims, input->Dtype(), input->GetDevice());
    const auto w_dtype = bn_weight ? bn_weight->Dtype() : DataType::kFLOAT32;
    core::cpu::DispatchCpuFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
        {input->Dtype(), w_dtype},
        [=]<typename T, typename TWeight>() {
          const T *x_ptr = static_cast<const T *>(input->DataPtr());
          T *y_ptr = static_cast<T *>(bn_out->DataPtr());
          const float *m_ptr = static_cast<const float *>(save_mean->DataPtr());
          const float *is_ptr =
              static_cast<const float *>(save_invstd->DataPtr());
          const TWeight *g_ptr =
              bn_weight ? static_cast<const TWeight *>(bn_weight->DataPtr())
                        : nullptr;
          const TWeight *b_ptr =
              bn_bias ? static_cast<const TWeight *>(bn_bias->DataPtr())
                      : nullptr;
#pragma omp parallel for
          for (int64_t c = 0; c < C; ++c) {
            const float mean = m_ptr[c];
            const float invstd = is_ptr[c];
            const float gamma =
                g_ptr ? common::cpu::Cast<float>(g_ptr[c]) : 1.0f;
            const float beta =
                b_ptr ? common::cpu::Cast<float>(b_ptr[c]) : 0.0f;
            for (int64_t n = 0; n < N; ++n) {
              const T *x_nc = x_ptr + (n * C + c) * HW;
              T *y_nc = y_ptr + (n * C + c) * HW;
              for (int64_t hw = 0; hw < HW; ++hw) {
                const float x_hat =
                    (common::cpu::Cast<float>(x_nc[hw]) - mean) * invstd;
                const float v = x_hat * gamma + beta;
                y_nc[hw] = common::cpu::Cast<T>(v > 0.0f ? v : 0.0f);
              }
            }
          }
        },
        "CPU FusedBNReLUConv3x3RecomputeY");
    grad_conv_weight = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCPU, "Conv2dBackwardWeight"}, bn_out, grad_output,
        conv_weight->Dims(), static_cast<int64_t>(1), static_cast<int64_t>(1),
        static_cast<int64_t>(1), static_cast<int64_t>(1),
        static_cast<int64_t>(1), static_cast<int64_t>(1),
        static_cast<int64_t>(1));
  }
  auto grad_bn_out = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {Device::DeviceType::kCPU, "Conv2dBackwardInput"}, conv_weight,
      grad_output, dims, static_cast<int64_t>(1), static_cast<int64_t>(1),
      static_cast<int64_t>(1), static_cast<int64_t>(1), static_cast<int64_t>(1),
      static_cast<int64_t>(1), static_cast<int64_t>(1));
  auto [grad_input, grad_bn_weight, grad_bn_bias] =
      BatchNorm2dBackward(input, bn_weight, bn_bias, save_mean, save_invstd,
                          grad_bn_out, training, eps, 1);
  return {need_grad_input ? grad_input : nullptr, grad_conv_weight,
          grad_bn_weight, grad_bn_bias};
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_BATCHNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_BATCHNORM_KERNEL(BatchNorm2dForward)
REGISTER_CPU_BATCHNORM_KERNEL(BatchNorm2dAddForward)
REGISTER_CPU_BATCHNORM_KERNEL(BatchNorm2dBackward)
REGISTER_CPU_BATCHNORM_KERNEL(BatchNorm2dAddActBackward)
REGISTER_CPU_BATCHNORM_KERNEL(FusedDepthwiseConv3x3BNForward)
REGISTER_CPU_BATCHNORM_KERNEL(FusedDepthwiseConv3x3BNBackward)
REGISTER_CPU_BATCHNORM_KERNEL(FusedBNActDepthwiseConv3x3BNForward)
REGISTER_CPU_BATCHNORM_KERNEL(FusedBNActDepthwiseConv3x3BNBackward)
REGISTER_CPU_BATCHNORM_KERNEL(FusedBNReLUConv3x3Forward)
REGISTER_CPU_BATCHNORM_KERNEL(FusedBNReLUConv3x3Backward)

#undef REGISTER_CPU_BATCHNORM_KERNEL
