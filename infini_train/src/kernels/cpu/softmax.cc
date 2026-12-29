#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/output.h"

namespace infini_train::kernels::cpu {
std::shared_ptr<Tensor> SoftmaxForward(const std::shared_ptr<Tensor> &input,
                                       int64_t dim) {
  dim = dim < 0 ? input->Dims().size() + dim : dim;
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());

  const auto input_read = ReadDense(input.get(), DataType::kFLOAT32);
  WriteOutput(*output, [&](void *ptr) {
    const float *input_data = static_cast<const float *>(input_read.data);
    float *output_data = static_cast<float *>(ptr);

    const auto &dims = input->Dims();
    int outer = 1;
    int axis = dims[dim];
    int inner = 1;

    for (int i = 0; i < dim; ++i) {
      outer *= dims[i];
    }
    for (int i = dim + 1; i < dims.size(); ++i) {
      inner *= dims[i];
    }

    for (int o = 0; o < outer; ++o) {
      for (int i = 0; i < inner; ++i) {
        int offset = o * axis * inner + i;

        // find max value in the axis dimension
        float max_val = input_data[offset];
        for (int j = 1; j < axis; ++j) {
          max_val = std::max(max_val, input_data[offset + j * inner]);
        }

        // compute sum_exp
        float sum_exp = 0.0f;
        for (int j = 0; j < axis; ++j) {
          output_data[offset + j * inner] =
              std::exp(input_data[offset + j * inner] - max_val);
          sum_exp += output_data[offset + j * inner];
        }

        // normalize
        for (int j = 0; j < axis; ++j) {
          output_data[offset + j * inner] /= sum_exp;
        }
      }
    }
  });
  return output;
}

std::shared_ptr<Tensor> SoftmaxBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &output, int64_t dim) {
  dim = dim < 0 ? output->Dims().size() + dim : dim;
  auto grad_input = std::make_shared<Tensor>(output->Dims(), output->Dtype(),
                                             output->GetDevice());
  const auto grad_output_read =
      ReadDense(grad_output.get(), DataType::kFLOAT32);
  const auto output_read = ReadDense(output.get(), DataType::kFLOAT32);
  WriteOutput(*grad_input, [&](void *ptr) {
    const float *grad_output_data =
        static_cast<const float *>(grad_output_read.data);
    const float *output_data = static_cast<const float *>(output_read.data);
    float *grad_input_data = static_cast<float *>(ptr);

    const auto &dims = output->Dims();
    int outer = 1;
    int inner = 1;
    int axis = dims[dim];

    for (int i = 0; i < dim; ++i) {
      outer *= dims[i];
    }
    for (int i = dim + 1; i < dims.size(); ++i) {
      inner *= dims[i];
    }

    for (int o = 0; o < outer; ++o) {
      for (int i = 0; i < inner; ++i) {
        int offset = o * axis * inner + i;

        // dot product: y * dy
        float dot = 0.0f;
        for (int j = 0; j < axis; ++j) {
          dot += output_data[offset + j * inner] *
                 grad_output_data[offset + j * inner];
        }
        for (int j = 0; j < axis; ++j) {
          grad_input_data[offset + j * inner] =
              output_data[offset + j * inner] *
              (grad_output_data[offset + j * inner] - dot);
        }
      }
    }
  });
  return grad_input;
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_SOFTMAX_KERNEL(kernel_name)                       \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_SOFTMAX_KERNEL(SoftmaxForward)
REGISTER_CPU_SOFTMAX_KERNEL(SoftmaxBackward)

#undef REGISTER_CPU_SOFTMAX_KERNEL
