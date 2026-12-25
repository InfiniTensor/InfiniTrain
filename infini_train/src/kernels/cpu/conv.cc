#include "infini_train/include/autograd/conv.h"

#include <stdint.h>

#include <memory>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {
using autograd::Conv2dGeometry;

template <typename VisitOutput, typename VisitElement>
void VisitWindows(const Conv2dGeometry &shape, VisitOutput visit_output,
                  VisitElement visit_element) {
  const auto output_per_group = shape.output[1] / shape.groups;
  for (int64_t batch = 0; batch < shape.input[0]; ++batch) {
    for (int64_t channel = 0; channel < shape.output[1]; ++channel) {
      const auto group = channel / output_per_group;
      for (int64_t row = 0; row < shape.output[2]; ++row) {
        for (int64_t col = 0; col < shape.output[3]; ++col) {
          const auto output_index =
              ((batch * shape.output[1] + channel) * shape.output[2] + row) *
                  shape.output[3] +
              col;
          visit_output(output_index, channel);
          for (int64_t local = 0; local < shape.weight[1]; ++local) {
            const auto input_channel = group * shape.weight[1] + local;
            for (int64_t kr = 0; kr < shape.weight[2]; ++kr) {
              const auto ir = row * shape.stride + kr - shape.padding;
              if (ir < 0 || ir >= shape.input[2]) {
                continue;
              }
              for (int64_t kc = 0; kc < shape.weight[3]; ++kc) {
                const auto ic = col * shape.stride + kc - shape.padding;
                if (ic < 0 || ic >= shape.input[3]) {
                  continue;
                }
                const auto input_index =
                    ((batch * shape.input[1] + input_channel) * shape.input[2] +
                     ir) *
                        shape.input[3] +
                    ic;
                const auto weight_index =
                    ((channel * shape.weight[1] + local) * shape.weight[2] +
                     kr) *
                        shape.weight[3] +
                    kc;
                visit_element(output_index, input_index, weight_index);
              }
            }
          }
        }
      }
    }
  }
}

std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      const Conv2dGeometry &shape) {
  auto output = std::make_shared<Tensor>(shape.output, DataType::kFLOAT32);
  const auto *input_data = static_cast<const float *>(input->DataPtr());
  const auto *weight_data = static_cast<const float *>(weight->DataPtr());
  const auto *bias_data =
      bias ? static_cast<const float *>(bias->DataPtr()) : nullptr;
  auto *output_data = static_cast<float *>(output->DataPtr());
  VisitWindows(
      shape,
      [&](auto index, auto channel) {
        output_data[index] = bias_data ? bias_data[channel] : 0.0f;
      },
      [&](auto out, auto in, auto filter) {
        output_data[out] += input_data[in] * weight_data[filter];
      });
  return output;
}

std::vector<std::shared_ptr<Tensor>> Conv2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const Conv2dGeometry &shape, const std::vector<bool> &needs) {
  std::vector<std::shared_ptr<Tensor>> gradients(needs.size());
  const auto allocate = [](const std::vector<int64_t> &dims) {
    auto tensor = std::make_shared<Tensor>(dims, DataType::kFLOAT32);
    tensor->Fill(0.0f);
    return tensor;
  };
  const auto *upstream = static_cast<const float *>(grad_output->DataPtr());
  if (needs.size() == 3 && needs[2]) {
    gradients[2] = allocate({shape.output[1]});
    auto *db = static_cast<float *>(gradients[2]->DataPtr());
    const auto plane = shape.output[2] * shape.output[3];
    for (int64_t idx = 0; idx < grad_output->NumElements(); ++idx) {
      db[idx / plane % shape.output[1]] += upstream[idx];
    }
  }
  if (!needs[0] && !needs[1]) {
    return gradients;
  }
  float *dx = nullptr;
  float *dw = nullptr;
  if (needs[0]) {
    gradients[0] = allocate(shape.input);
    dx = static_cast<float *>(gradients[0]->DataPtr());
  }
  if (needs[1]) {
    gradients[1] = allocate(shape.weight);
    dw = static_cast<float *>(gradients[1]->DataPtr());
  }
  const auto *input_data =
      input ? static_cast<const float *>(input->DataPtr()) : nullptr;
  const auto *weight_data =
      weight ? static_cast<const float *>(weight->DataPtr()) : nullptr;
  VisitWindows(
      shape, [](auto, auto) {},
      [&](auto out, auto in, auto filter) {
        if (dx) {
          dx[in] += upstream[out] * weight_data[filter];
        }
        if (dw) {
          dw[filter] += upstream[out] * input_data[in];
        }
      });
  return gradients;
}
}  // namespace
}  // namespace infini_train::kernels::cpu

REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, Conv2dForward,
                infini_train::kernels::cpu::Conv2dForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, Conv2dBackward,
                infini_train::kernels::cpu::Conv2dBackward)
