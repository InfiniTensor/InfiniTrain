#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {

int64_t OutputSize(int64_t input, int64_t kernel, int64_t padding,
                   int64_t stride, int64_t dilation) {
  return (input + 2 * padding - dilation * (kernel - 1) - 1) / stride + 1;
}

void Validate(const Tensor &input, const Tensor &weight, int64_t groups) {
  CHECK_EQ(input.Dims().size(), 4);
  CHECK_EQ(weight.Dims().size(), 4);
  CHECK(input.Dtype() == DataType::kFLOAT32);
  CHECK(weight.Dtype() == DataType::kFLOAT32);
  CHECK_EQ(input.Dims()[1], weight.Dims()[1] * groups);
  CHECK_EQ(weight.Dims()[0] % groups, 0);
}

}  // namespace

std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      int64_t stride_h, int64_t stride_w,
                                      int64_t padding_h, int64_t padding_w,
                                      int64_t dilation_h, int64_t dilation_w,
                                      int64_t groups) {
  Validate(*input, *weight, groups);
  const auto &x = input->Dims();
  const auto &w = weight->Dims();
  const int64_t output_h =
      OutputSize(x[2], w[2], padding_h, stride_h, dilation_h);
  const int64_t output_w =
      OutputSize(x[3], w[3], padding_w, stride_w, dilation_w);
  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{x[0], w[0], output_h, output_w}, input->Dtype(),
      input->GetDevice());

  const auto *input_data = static_cast<const float *>(input->DataPtr());
  const auto *weight_data = static_cast<const float *>(weight->DataPtr());
  const auto *bias_data =
      bias ? static_cast<const float *>(bias->DataPtr()) : nullptr;
  auto *output_data = static_cast<float *>(output->DataPtr());
  const int64_t input_channels_per_group = x[1] / groups;
  const int64_t output_channels_per_group = w[0] / groups;

#ifdef USE_OMP
#pragma omp parallel for collapse(2)
#endif
  for (int64_t n = 0; n < x[0]; ++n) {
    for (int64_t oc = 0; oc < w[0]; ++oc) {
      const int64_t group = oc / output_channels_per_group;
      for (int64_t oh = 0; oh < output_h; ++oh) {
        for (int64_t ow = 0; ow < output_w; ++ow) {
          float value = bias_data ? bias_data[oc] : 0.0f;
          for (int64_t icg = 0; icg < input_channels_per_group; ++icg) {
            const int64_t ic = group * input_channels_per_group + icg;
            for (int64_t kh = 0; kh < w[2]; ++kh) {
              const int64_t ih = oh * stride_h - padding_h + kh * dilation_h;
              if (ih < 0 || ih >= x[2]) {
                continue;
              }
              for (int64_t kw = 0; kw < w[3]; ++kw) {
                const int64_t iw = ow * stride_w - padding_w + kw * dilation_w;
                if (iw < 0 || iw >= x[3]) {
                  continue;
                }
                const int64_t input_index =
                    ((n * x[1] + ic) * x[2] + ih) * x[3] + iw;
                const int64_t weight_index =
                    ((oc * input_channels_per_group + icg) * w[2] + kh) * w[3] +
                    kw;
                value += input_data[input_index] * weight_data[weight_index];
              }
            }
          }
          output_data[((n * w[0] + oc) * output_h + oh) * output_w + ow] =
              value;
        }
      }
    }
  }
  return output;
}

std::shared_ptr<Tensor> Conv2dBackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, int64_t stride_h, int64_t stride_w,
    int64_t padding_h, int64_t padding_w, int64_t dilation_h,
    int64_t dilation_w, int64_t groups) {
  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  grad_input->Fill(0.0f);
  const auto &w = weight->Dims();
  const auto &go = grad_output->Dims();
  const auto *weight_data = static_cast<const float *>(weight->DataPtr());
  const auto *grad_output_data =
      static_cast<const float *>(grad_output->DataPtr());
  auto *grad_input_data = static_cast<float *>(grad_input->DataPtr());
  const int64_t input_channels_per_group = input_dims[1] / groups;
  const int64_t output_channels_per_group = w[0] / groups;

  for (int64_t n = 0; n < input_dims[0]; ++n) {
    for (int64_t oc = 0; oc < w[0]; ++oc) {
      const int64_t group = oc / output_channels_per_group;
      for (int64_t oh = 0; oh < go[2]; ++oh) {
        for (int64_t ow = 0; ow < go[3]; ++ow) {
          const float grad =
              grad_output_data[((n * w[0] + oc) * go[2] + oh) * go[3] + ow];
          for (int64_t icg = 0; icg < input_channels_per_group; ++icg) {
            const int64_t ic = group * input_channels_per_group + icg;
            for (int64_t kh = 0; kh < w[2]; ++kh) {
              const int64_t ih = oh * stride_h - padding_h + kh * dilation_h;
              if (ih < 0 || ih >= input_dims[2]) {
                continue;
              }
              for (int64_t kw = 0; kw < w[3]; ++kw) {
                const int64_t iw = ow * stride_w - padding_w + kw * dilation_w;
                if (iw < 0 || iw >= input_dims[3]) {
                  continue;
                }
                const int64_t input_index =
                    ((n * input_dims[1] + ic) * input_dims[2] + ih) *
                        input_dims[3] +
                    iw;
                const int64_t weight_index =
                    ((oc * input_channels_per_group + icg) * w[2] + kh) * w[3] +
                    kw;
                grad_input_data[input_index] +=
                    grad * weight_data[weight_index];
              }
            }
          }
        }
      }
    }
  }
  return grad_input;
}

std::shared_ptr<Tensor> Conv2dBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &weight_dims, int64_t stride_h, int64_t stride_w,
    int64_t padding_h, int64_t padding_w, int64_t dilation_h,
    int64_t dilation_w, int64_t groups) {
  auto grad_weight =
      std::make_shared<Tensor>(weight_dims, input->Dtype(), input->GetDevice());
  grad_weight->Fill(0.0f);
  const auto &x = input->Dims();
  const auto &go = grad_output->Dims();
  const auto *input_data = static_cast<const float *>(input->DataPtr());
  const auto *grad_output_data =
      static_cast<const float *>(grad_output->DataPtr());
  auto *grad_weight_data = static_cast<float *>(grad_weight->DataPtr());
  const int64_t input_channels_per_group = x[1] / groups;
  const int64_t output_channels_per_group = weight_dims[0] / groups;

  for (int64_t oc = 0; oc < weight_dims[0]; ++oc) {
    const int64_t group = oc / output_channels_per_group;
    for (int64_t icg = 0; icg < input_channels_per_group; ++icg) {
      const int64_t ic = group * input_channels_per_group + icg;
      for (int64_t kh = 0; kh < weight_dims[2]; ++kh) {
        for (int64_t kw = 0; kw < weight_dims[3]; ++kw) {
          float value = 0.0f;
          for (int64_t n = 0; n < x[0]; ++n) {
            for (int64_t oh = 0; oh < go[2]; ++oh) {
              const int64_t ih = oh * stride_h - padding_h + kh * dilation_h;
              if (ih < 0 || ih >= x[2]) {
                continue;
              }
              for (int64_t ow = 0; ow < go[3]; ++ow) {
                const int64_t iw = ow * stride_w - padding_w + kw * dilation_w;
                if (iw < 0 || iw >= x[3]) {
                  continue;
                }
                value +=
                    input_data[((n * x[1] + ic) * x[2] + ih) * x[3] + iw] *
                    grad_output_data[((n * weight_dims[0] + oc) * go[2] + oh) *
                                         go[3] +
                                     ow];
              }
            }
          }
          grad_weight_data
              [((oc * input_channels_per_group + icg) * weight_dims[2] + kh) *
                   weight_dims[3] +
               kw] = value;
        }
      }
    }
  }
  return grad_weight;
}

std::shared_ptr<Tensor> Conv2dBackwardBias(
    const std::shared_ptr<Tensor> &grad_output) {
  const auto &dims = grad_output->Dims();
  auto grad_bias =
      std::make_shared<Tensor>(std::vector<int64_t>{dims[1]},
                               grad_output->Dtype(), grad_output->GetDevice());
  const auto *grad_output_data =
      static_cast<const float *>(grad_output->DataPtr());
  auto *grad_bias_data = static_cast<float *>(grad_bias->DataPtr());
  for (int64_t channel = 0; channel < dims[1]; ++channel) {
    float value = 0.0f;
    for (int64_t n = 0; n < dims[0]; ++n) {
      for (int64_t h = 0; h < dims[2]; ++h) {
        for (int64_t w = 0; w < dims[3]; ++w) {
          value += grad_output_data[((n * dims[1] + channel) * dims[2] + h) *
                                        dims[3] +
                                    w];
        }
      }
    }
    grad_bias_data[channel] = value;
  }
  return grad_bias;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_CONV2D_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_CONV2D_KERNEL(Conv2dForward)
REGISTER_CPU_CONV2D_KERNEL(Conv2dBackwardInput)
REGISTER_CPU_CONV2D_KERNEL(Conv2dBackwardWeight)
REGISTER_CPU_CONV2D_KERNEL(Conv2dBackwardBias)

#undef REGISTER_CPU_CONV2D_KERNEL
