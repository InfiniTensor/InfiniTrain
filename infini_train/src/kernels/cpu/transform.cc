#include <stdint.h>

#include <cmath>
#include <cstddef>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/strided_helper.h"

namespace infini_train::kernels::cpu {

std::shared_ptr<Tensor> TrilForward(const std::shared_ptr<Tensor> &input_in,
                                    int64_t diagonal) {
  auto input = strided::EnsureContiguousWithFeedback(input_in, "CpuTrilForward",
                                                     "non_contiguous_input");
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

std::shared_ptr<Tensor> TrilBackward(
    const std::shared_ptr<Tensor> &grad_output_in, int64_t diagonal) {
  auto grad_output = strided::EnsureContiguousWithFeedback(
      grad_output_in, "CpuTrilBackward", "non_contiguous_grad_output");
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

std::shared_ptr<Tensor> TriuForward(const std::shared_ptr<Tensor> &input_in,
                                    int64_t diagonal) {
  auto input = strided::EnsureContiguousWithFeedback(input_in, "CpuTriuForward",
                                                     "non_contiguous_input");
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

std::shared_ptr<Tensor> TriuBackward(
    const std::shared_ptr<Tensor> &grad_output_in, int64_t diagonal) {
  auto grad_output = strided::EnsureContiguousWithFeedback(
      grad_output_in, "CpuTriuBackward", "non_contiguous_grad_output");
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
  const int64_t ndim = static_cast<int64_t>(input->Dims().size());
  dim0 = dim0 < 0 ? dim0 + ndim : dim0;
  dim1 = dim1 < 0 ? dim1 + ndim : dim1;
  if (dim0 < 0 || dim0 >= ndim || dim1 < 0 || dim1 >= ndim) {
    throw std::out_of_range("TransposeForward: dimension out of range");
  }

  std::vector<int64_t> out_dims = input->Dims();
  std::vector<int64_t> out_strides = input->Strides();
  std::swap(out_dims[dim0], out_dims[dim1]);
  std::swap(out_strides[dim0], out_strides[dim1]);
  return std::make_shared<Tensor>(*input, 0, out_dims, out_strides);
}

std::shared_ptr<Tensor> TransposeBackward(
    const std::shared_ptr<Tensor> &grad_output, int64_t dim0, int64_t dim1) {
  return TransposeForward(grad_output, dim1, dim0);
}

std::shared_ptr<Tensor> PermuteForward(const std::shared_ptr<Tensor> &input,
                                       const std::vector<int64_t> &dims) {
  const auto &in_dims = input->Dims();
  const auto &in_strides = input->Strides();
  const int64_t ndim = static_cast<int64_t>(in_dims.size());
  if (static_cast<int64_t>(dims.size()) != ndim) {
    throw std::invalid_argument("PermuteForward: permutation rank mismatch");
  }
  std::vector<int64_t> out_dims(ndim);
  std::vector<int64_t> out_strides(ndim);
  std::vector<bool> seen(ndim, false);
  for (int64_t i = 0; i < ndim; ++i) {
    const int64_t axis = dims[i] < 0 ? dims[i] + ndim : dims[i];
    if (axis < 0 || axis >= ndim) {
      throw std::out_of_range("PermuteForward: dimension out of range");
    }
    if (seen[axis]) {
      throw std::invalid_argument("PermuteForward: repeated axis in permute");
    }
    seen[axis] = true;
    out_dims[i] = in_dims[axis];
    out_strides[i] = in_strides[axis];
  }
  return std::make_shared<Tensor>(*input, 0, out_dims, out_strides);
}

std::shared_ptr<Tensor> PermuteBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &dims) {
  const int64_t ndim = static_cast<int64_t>(dims.size());
  std::vector<int64_t> inv_dims(ndim, 0);
  for (int64_t i = 0; i < ndim; ++i) {
    const int64_t axis = dims[i] < 0 ? dims[i] + ndim : dims[i];
    inv_dims[axis] = i;
  }
  return PermuteForward(grad_output, inv_dims);
}

std::shared_ptr<Tensor> MaskForward(const std::shared_ptr<Tensor> &input_in,
                                    const std::shared_ptr<Tensor> &mask_in,
                                    float value) {
  auto input = strided::EnsureContiguousWithFeedback(input_in, "CpuMaskForward",
                                                     "non_contiguous_input");
  auto mask = strided::EnsureContiguousWithFeedback(mask_in, "CpuMaskForward",
                                                    "non_contiguous_mask");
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

std::shared_ptr<Tensor> MaskBackward(
    const std::shared_ptr<Tensor> &grad_output_in,
    const std::shared_ptr<Tensor> &mask_in) {
  auto grad_output = strided::EnsureContiguousWithFeedback(
      grad_output_in, "CpuMaskBackward", "non_contiguous_grad_output");
  auto mask = strided::EnsureContiguousWithFeedback(mask_in, "CpuMaskBackward",
                                                    "non_contiguous_mask");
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

  const auto &d = input_dims;
  const auto &s = input->Strides();
  const int64_t total_elements = outer * dim_size * repeat * inner;
  for (int64_t idx = 0; idx < total_elements; ++idx) {
    const int64_t j = idx % inner;
    const int64_t tmp = idx / inner;
    const int64_t o = tmp / (dim_size * repeat);
    const int64_t di = (tmp / repeat) % dim_size;
    const int64_t in_linear = (o * dim_size + di) * inner + j;
    const int64_t off = strided::ComputeStridedElementOffset(in_linear, d, s);
    std::memcpy(output_ptr + idx * elem_size, input_ptr + off * elem_size,
                elem_size);
  }

  return output;
}

std::shared_ptr<Tensor> RepeatInterleaveBackward(
    const std::shared_ptr<Tensor> &grad_output_in,
    const std::vector<int64_t> &input_dims, int64_t dim) {
  auto grad_output = strided::EnsureContiguousWithFeedback(
      grad_output_in, "CpuRepeatInterleaveBackward",
      "non_contiguous_grad_output");
  CHECK_GE(dim, 0);
  CHECK_LT(dim, input_dims.size());

  const int64_t outer =
      std::accumulate(input_dims.begin(), input_dims.begin() + dim, 1,
                      std::multiplies<int64_t>());
  const int64_t inner =
      std::accumulate(input_dims.begin() + dim + 1, input_dims.end(), 1,
                      std::multiplies<int64_t>());
  const int64_t dim_size = input_dims[dim];

  int repeat = grad_output->Dims()[dim] / dim_size;
  CHECK_EQ(grad_output->Dims()[dim], dim_size * repeat);

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  grad_input->Fill(0.0);

  const float *grad_out_ptr =
      static_cast<const float *>(grad_output->DataPtr());
  float *grad_in_ptr = static_cast<float *>(grad_input->DataPtr());

  for (int64_t o = 0; o < outer; ++o) {
    for (int64_t i = 0; i < dim_size; ++i) {
      for (int64_t j = 0; j < inner; ++j) {
        float sum = 0.0f;
        for (int r = 0; r < repeat; ++r) {
          sum +=
              grad_out_ptr[((o * dim_size * repeat + i * repeat + r) * inner) +
                           j];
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
REGISTER_CPU_TRANSFORM_KERNEL(PermuteForward)
REGISTER_CPU_TRANSFORM_KERNEL(PermuteBackward)
REGISTER_CPU_TRANSFORM_KERNEL(MaskForward)
REGISTER_CPU_TRANSFORM_KERNEL(MaskBackward)
REGISTER_CPU_TRANSFORM_KERNEL(RepeatInterleaveForward)
REGISTER_CPU_TRANSFORM_KERNEL(RepeatInterleaveBackward)

#undef REGISTER_CPU_TRANSFORM_KERNEL
