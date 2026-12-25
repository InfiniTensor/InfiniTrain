#include <stdint.h>

#include <cmath>
#include <cstddef>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

std::shared_ptr<Tensor> TrilForward(const std::shared_ptr<Tensor> &input,
                                    int64_t diagonal) {
  CHECK_EQ(input->Dims().size(), 2);

  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  for (int i = 0; i < input->NumElements(); ++i) {
    int64_t row = i / input->Dims()[1];
    int64_t col = i % input->Dims()[1];
    if (row - col + diagonal >= 0) {
      static_cast<float *>(output->DataPtr())[i] =
          static_cast<float *>(input->DataPtr())[i];
    } else {
      static_cast<float *>(output->DataPtr())[i] = 0.0;
    }
  }
  return output;
}

std::shared_ptr<Tensor> TrilBackward(const std::shared_ptr<Tensor> &grad_output,
                                     int64_t diagonal) {
  auto grad_input = std::make_shared<Tensor>(
      grad_output->Dims(), grad_output->Dtype(), grad_output->GetDevice());
  for (int i = 0; i < grad_output->NumElements(); ++i) {
    int64_t row = i / grad_output->Dims()[1];
    int64_t col = i % grad_output->Dims()[1];
    if (row - col + diagonal >= 0) {
      static_cast<float *>(grad_input->DataPtr())[i] =
          static_cast<float *>(grad_output->DataPtr())[i];
    } else {
      static_cast<float *>(grad_input->DataPtr())[i] = 0.0;
    }
  }
  return grad_input;
}

std::shared_ptr<Tensor> TriuForward(const std::shared_ptr<Tensor> &input,
                                    int64_t diagonal) {
  CHECK_EQ(input->Dims().size(), 2);

  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  for (int i = 0; i < input->NumElements(); ++i) {
    int64_t row = i / input->Dims()[1];
    int64_t col = i % input->Dims()[1];
    if (row - col + diagonal <= 0) {
      static_cast<float *>(output->DataPtr())[i] =
          static_cast<float *>(input->DataPtr())[i];
    } else {
      static_cast<float *>(output->DataPtr())[i] = 0.0f;
    }
  }
  return output;
}

std::shared_ptr<Tensor> TriuBackward(const std::shared_ptr<Tensor> &grad_output,
                                     int64_t diagonal) {
  CHECK_EQ(grad_output->Dims().size(), 2);

  auto grad_input = std::make_shared<Tensor>(
      grad_output->Dims(), grad_output->Dtype(), grad_output->GetDevice());
  for (int i = 0; i < grad_output->NumElements(); ++i) {
    int64_t row = i / grad_output->Dims()[1];
    int64_t col = i % grad_output->Dims()[1];
    if (row - col + diagonal <= 0) {
      static_cast<float *>(grad_input->DataPtr())[i] =
          static_cast<float *>(grad_output->DataPtr())[i];
    } else {
      static_cast<float *>(grad_input->DataPtr())[i] = 0.0f;
    }
  }
  return grad_input;
}

std::shared_ptr<Tensor> TransposeForward(const std::shared_ptr<Tensor> &input,
                                         int64_t dim0, int64_t dim1) {
  dim0 = dim0 < 0 ? dim0 + input->Dims().size() : dim0;
  dim1 = dim1 < 0 ? dim1 + input->Dims().size() : dim1;
  CHECK(dim0 >= 0 && dim0 < input->Dims().size() && dim1 >= 0 &&
        dim1 < input->Dims().size());

  auto in_dims = input->Dims();
  std::vector<int64_t> out_dims = in_dims;
  std::swap(out_dims[dim0], out_dims[dim1]);

  auto output =
      std::make_shared<Tensor>(out_dims, input->Dtype(), input->GetDevice());

  const float *in_ptr = static_cast<const float *>(input->DataPtr());
  float *out_ptr = static_cast<float *>(output->DataPtr());

  // compute strides of in_dims and out_dims
  std::vector<int64_t> in_strides(in_dims.size(), 1);
  std::vector<int64_t> out_strides(out_dims.size(), 1);
  for (int i = in_dims.size() - 2; i >= 0; --i) {
    in_strides[i] = in_strides[i + 1] * in_dims[i + 1];
    out_strides[i] = out_strides[i + 1] * out_dims[i + 1];
  }

  for (int64_t idx = 0; idx < output->NumElements(); ++idx) {
    // multi-dimensional indices from flat index of input
    int64_t temp = idx;
    std::vector<int64_t> in_index(in_dims.size());
    for (int i = 0; i < in_dims.size(); ++i) {
      in_index[i] = temp / in_strides[i];
      temp %= in_strides[i];
    }

    // swap indices at dim0 and dim1
    std::swap(in_index[dim0], in_index[dim1]);

    // flat index of output
    int64_t out_idx = 0;
    for (int i = 0; i < out_dims.size(); ++i) {
      out_idx += in_index[i] * out_strides[i];
    }

    out_ptr[out_idx] = in_ptr[idx];
  }

  return output;
}

std::shared_ptr<Tensor> TransposeBackward(
    const std::shared_ptr<Tensor> &grad_output, int64_t dim0, int64_t dim1) {
  return TransposeForward(grad_output, dim1, dim0);
}

std::shared_ptr<Tensor> MaskForward(const std::shared_ptr<Tensor> &input,
                                    const std::shared_ptr<Tensor> &mask,
                                    float value) {
  CHECK_EQ(input->NumElements() % mask->NumElements(), 0);
  CHECK_EQ(static_cast<int>(input->Dtype()), static_cast<int>(mask->Dtype()));
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());

  const float *in_ptr = static_cast<const float *>(input->DataPtr());

  for (int i = 0; i < input->NumElements(); ++i) {
    // TODO(dcj): use bool mask when dtype is enabled.
    if ((std::abs(static_cast<const float *>(
                      mask->DataPtr())[i % mask->NumElements()] -
                  1.0f) < 1e-5)) {
      static_cast<float *>(output->DataPtr())[i] = value;
    } else {
      static_cast<float *>(output->DataPtr())[i] = in_ptr[i];
    }
  }
  return output;
}

std::shared_ptr<Tensor> MaskBackward(const std::shared_ptr<Tensor> &grad_output,
                                     const std::shared_ptr<Tensor> &mask) {
  CHECK_EQ(grad_output->NumElements() % mask->NumElements(), 0);
  CHECK_EQ(static_cast<int>(grad_output->Dtype()),
           static_cast<int>(mask->Dtype()));
  auto grad_input = std::make_shared<Tensor>(
      grad_output->Dims(), grad_output->Dtype(), grad_output->GetDevice());

  for (int i = 0; i < grad_output->NumElements(); ++i) {
    if ((std::abs(static_cast<const float *>(
                      mask->DataPtr())[i % mask->NumElements()] -
                  1.0f) < 1e-5)) {
      static_cast<float *>(grad_input->DataPtr())[i] = 0.0;
    } else {
      static_cast<float *>(grad_input->DataPtr())[i] =
          static_cast<const float *>(grad_output->DataPtr())[i];
    }
  }
  return grad_input;
}

std::shared_ptr<Tensor> RepeatInterleaveForward(
    const std::shared_ptr<Tensor> &input, int64_t repeat, int64_t dim) {
  CHECK_GT(repeat, 0);
  CHECK_GE(dim, 0);
  CHECK_LT(dim, input->Dims().size());

  const auto &input_dims = input->Dims();
  const int64_t outer =
      std::accumulate(input_dims.begin(), input_dims.begin() + dim, 1,
                      std::multiplies<int64_t>());
  const int64_t inner =
      std::accumulate(input_dims.begin() + dim + 1, input_dims.end(), 1,
                      std::multiplies<int64_t>());
  const int64_t dim_size = input_dims[dim];

  std::vector<int64_t> output_dims = input_dims;
  output_dims[dim] = dim_size * repeat;
  auto output =
      std::make_shared<Tensor>(output_dims, input->Dtype(), input->GetDevice());

  const size_t elem_size = kDataTypeToSize.at(input->Dtype());
  const auto *input_ptr = static_cast<const std::byte *>(input->DataPtr());
  auto *output_ptr = static_cast<std::byte *>(output->DataPtr());

  if (input->IsContiguous()) {
    for (int64_t o = 0; o < outer; ++o) {
      for (int64_t i = 0; i < dim_size; ++i) {
        for (int64_t r = 0; r < repeat; ++r) {
          std::memcpy(output_ptr + ((o * dim_size * repeat + i * repeat + r) *
                                    inner * elem_size),
                      input_ptr + ((o * dim_size + i) * inner * elem_size),
                      elem_size * inner);
        }
      }
    }
    return output;
  }

  // Strided input: read each logical element through the layout metadata.
  const auto in_strides = input->Strides();
  const int64_t total = output->NumElements();
  std::vector<int64_t> coord(output_dims.size(), 0);
  for (int64_t out_idx = 0; out_idx < total; ++out_idx) {
    int64_t in_offset = 0;
    for (size_t d = 0; d < output_dims.size(); ++d) {
      const int64_t in_coord =
          static_cast<int64_t>(d) == dim ? coord[d] / repeat : coord[d];
      in_offset += in_coord * in_strides[d];
    }
    std::memcpy(output_ptr + out_idx * elem_size,
                input_ptr + in_offset * elem_size, elem_size);
    for (int64_t d = static_cast<int64_t>(output_dims.size()) - 1; d >= 0;
         --d) {
      if (++coord[d] < output_dims[d]) {
        break;
      }
      coord[d] = 0;
    }
  }

  return output;
}

std::shared_ptr<Tensor> RepeatInterleaveBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, int64_t dim) {
  CHECK_GE(dim, 0);
  CHECK_LT(dim, input_dims.size());

  const int64_t outer =
      std::accumulate(input_dims.begin(), input_dims.begin() + dim, 1,
                      std::multiplies<int64_t>());
  const int64_t inner =
      std::accumulate(input_dims.begin() + dim + 1, input_dims.end(), 1,
                      std::multiplies<int64_t>());
  const int64_t dim_size = input_dims[dim];

  const int64_t repeat = grad_output->Dims()[dim] / dim_size;
  CHECK_EQ(grad_output->Dims()[dim], dim_size * repeat);

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  grad_input->Fill(0.0);

  const float *grad_out_ptr =
      static_cast<const float *>(grad_output->DataPtr());
  float *grad_in_ptr = static_cast<float *>(grad_input->DataPtr());
  const bool grad_contiguous = grad_output->IsContiguous();
  const auto grad_dims = grad_output->Dims();
  const auto grad_strides = grad_output->Strides();
  const auto grad_dense_strides = ComputeStrides(grad_dims);

  for (int64_t o = 0; o < outer; ++o) {
    for (int64_t i = 0; i < dim_size; ++i) {
      for (int64_t j = 0; j < inner; ++j) {
        float sum = 0.0f;
        for (int64_t r = 0; r < repeat; ++r) {
          const int64_t logical =
              ((o * dim_size * repeat + i * repeat + r) * inner) + j;
          int64_t grad_offset = logical;
          if (!grad_contiguous) {
            grad_offset = 0;
            for (size_t d = 0; d < grad_dims.size(); ++d) {
              const int64_t c =
                  (logical / grad_dense_strides[d]) % grad_dims[d];
              grad_offset += c * grad_strides[d];
            }
          }
          sum += grad_out_ptr[grad_offset];
        }
        grad_in_ptr[(o * dim_size + i) * inner + j] = sum;
      }
    }
  }

  return grad_input;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_TRANSFORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_TRANSFORM_KERNEL(TrilForward)
REGISTER_CPU_TRANSFORM_KERNEL(TrilBackward)
REGISTER_CPU_TRANSFORM_KERNEL(TriuForward)
REGISTER_CPU_TRANSFORM_KERNEL(TriuBackward)
REGISTER_CPU_TRANSFORM_KERNEL(TransposeForward)
REGISTER_CPU_TRANSFORM_KERNEL(TransposeBackward)
REGISTER_CPU_TRANSFORM_KERNEL(MaskForward)
REGISTER_CPU_TRANSFORM_KERNEL(MaskBackward)
REGISTER_CPU_TRANSFORM_KERNEL(RepeatInterleaveForward)
REGISTER_CPU_TRANSFORM_KERNEL(RepeatInterleaveBackward)

#undef REGISTER_CPU_TRANSFORM_KERNEL
