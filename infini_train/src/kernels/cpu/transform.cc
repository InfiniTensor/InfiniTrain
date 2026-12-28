#include <stdint.h>

#include <cmath>
#include <cstddef>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <ostream>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train::kernels::cpu {
namespace {

std::vector<int64_t> ComputeBroadcastMaskStrides(
    const std::vector<int64_t> &input_dims,
    const std::vector<int64_t> &mask_dims) {
  CHECK(layout::IsOneWayBroadcastable(input_dims, mask_dims))
      << "CPU Mask: mask shape is not broadcastable to input shape";
  const auto dense_mask_strides = layout::ContiguousStrides(mask_dims);
  std::vector<int64_t> aligned(input_dims.size(), 0);
  const size_t offset = input_dims.size() - mask_dims.size();
  for (size_t i = 0; i < mask_dims.size(); ++i) {
    aligned[offset + i] = mask_dims[i] == 1 ? 0 : dense_mask_strides[i];
  }
  return aligned;
}

}  // namespace

std::shared_ptr<Tensor> TrilForward(const std::shared_ptr<Tensor> &input,
                                    int64_t diagonal) {
  CHECK_EQ(input->Dims().size(), 2);
  CHECK(input->Dtype() == DataType::kFLOAT32)
      << "CPU TrilForward supports FLOAT32 only";

  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  if (input->NumElements() == 0) {
    return output;
  }
  const int64_t cols = input->Dims()[1];
  const auto *in_ptr = static_cast<const float *>(input->DataPtr());
  auto *out_ptr = static_cast<float *>(output->DataPtr());
  for (size_t i = 0; i < input->NumElements(); ++i) {
    int64_t row = static_cast<int64_t>(i) / cols;
    int64_t col = static_cast<int64_t>(i) % cols;
    out_ptr[i] = (row - col + diagonal >= 0) ? in_ptr[i] : 0.0f;
  }
  return output;
}

std::shared_ptr<Tensor> TrilBackward(const std::shared_ptr<Tensor> &grad_output,
                                     int64_t diagonal) {
  CHECK_EQ(grad_output->Dims().size(), 2);
  CHECK(grad_output->Dtype() == DataType::kFLOAT32)
      << "CPU TrilBackward supports FLOAT32 only";
  auto grad_input = std::make_shared<Tensor>(
      grad_output->Dims(), grad_output->Dtype(), grad_output->GetDevice());
  if (grad_output->NumElements() == 0) {
    return grad_input;
  }
  const int64_t cols = grad_output->Dims()[1];
  const auto *go_ptr = static_cast<const float *>(grad_output->DataPtr());
  auto *gi_ptr = static_cast<float *>(grad_input->DataPtr());
  for (size_t i = 0; i < grad_output->NumElements(); ++i) {
    int64_t row = static_cast<int64_t>(i) / cols;
    int64_t col = static_cast<int64_t>(i) % cols;
    gi_ptr[i] = (row - col + diagonal >= 0) ? go_ptr[i] : 0.0f;
  }
  return grad_input;
}

std::shared_ptr<Tensor> TriuForward(const std::shared_ptr<Tensor> &input,
                                    int64_t diagonal) {
  CHECK_EQ(input->Dims().size(), 2);
  CHECK(input->Dtype() == DataType::kFLOAT32)
      << "CPU TriuForward supports FLOAT32 only";

  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  if (input->NumElements() == 0) {
    return output;
  }
  const int64_t cols = input->Dims()[1];
  const auto *in_ptr = static_cast<const float *>(input->DataPtr());
  auto *out_ptr = static_cast<float *>(output->DataPtr());
  for (size_t i = 0; i < input->NumElements(); ++i) {
    int64_t row = static_cast<int64_t>(i) / cols;
    int64_t col = static_cast<int64_t>(i) % cols;
    out_ptr[i] = (row - col + diagonal <= 0) ? in_ptr[i] : 0.0f;
  }
  return output;
}

std::shared_ptr<Tensor> TriuBackward(const std::shared_ptr<Tensor> &grad_output,
                                     int64_t diagonal) {
  CHECK_EQ(grad_output->Dims().size(), 2);
  CHECK(grad_output->Dtype() == DataType::kFLOAT32)
      << "CPU TriuBackward supports FLOAT32 only";

  auto grad_input = std::make_shared<Tensor>(
      grad_output->Dims(), grad_output->Dtype(), grad_output->GetDevice());
  if (grad_output->NumElements() == 0) {
    return grad_input;
  }
  const int64_t cols = grad_output->Dims()[1];
  const auto *go_ptr = static_cast<const float *>(grad_output->DataPtr());
  auto *gi_ptr = static_cast<float *>(grad_input->DataPtr());
  for (size_t i = 0; i < grad_output->NumElements(); ++i) {
    int64_t row = static_cast<int64_t>(i) / cols;
    int64_t col = static_cast<int64_t>(i) % cols;
    gi_ptr[i] = (row - col + diagonal <= 0) ? go_ptr[i] : 0.0f;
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
  if (output->NumElements() == 0) {
    return output;
  }

  const size_t elem_size = kDataTypeToSize.at(input->Dtype());
  const auto *in_ptr = static_cast<const std::byte *>(input->DataPtr());
  auto *out_ptr = static_cast<std::byte *>(output->DataPtr());

  // compute strides of in_dims and out_dims
  std::vector<int64_t> in_strides(in_dims.size(), 1);
  std::vector<int64_t> out_strides(out_dims.size(), 1);
  for (int i = static_cast<int>(in_dims.size()) - 2; i >= 0; --i) {
    in_strides[i] = in_strides[i + 1] * in_dims[i + 1];
    out_strides[i] = out_strides[i + 1] * out_dims[i + 1];
  }

  for (size_t idx = 0; idx < output->NumElements(); ++idx) {
    int64_t temp = static_cast<int64_t>(idx);
    std::vector<int64_t> in_index(in_dims.size());
    for (size_t i = 0; i < in_dims.size(); ++i) {
      in_index[i] = temp / in_strides[i];
      temp %= in_strides[i];
    }

    std::swap(in_index[dim0], in_index[dim1]);

    int64_t out_idx = 0;
    for (size_t i = 0; i < out_dims.size(); ++i) {
      out_idx += in_index[i] * out_strides[i];
    }

    std::memcpy(out_ptr + static_cast<size_t>(out_idx) * elem_size,
                in_ptr + idx * elem_size, elem_size);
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
  CHECK(input->Dtype() == DataType::kFLOAT32)
      << "CPU MaskForward supports FLOAT32 only";
  CHECK(mask->Dtype() == DataType::kFLOAT32)
      << "CPU MaskForward supports FLOAT32 only";
  const auto mask_strides =
      ComputeBroadcastMaskStrides(input->Dims(), mask->Dims());
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  if (input->NumElements() == 0) {
    return output;
  }
  CHECK_GT(mask->NumElements(), 0)
      << "CPU MaskForward: empty mask cannot broadcast to non-empty input";

  const auto &dims = input->Dims();
  const auto in_strides = layout::ContiguousStrides(dims);
  const float *in_ptr = static_cast<const float *>(input->DataPtr());
  const float *mask_ptr = static_cast<const float *>(mask->DataPtr());
  float *out_ptr = static_cast<float *>(output->DataPtr());

  for (size_t i = 0; i < input->NumElements(); ++i) {
    int64_t rem = static_cast<int64_t>(i);
    int64_t m_idx = 0;
    for (size_t d = 0; d < dims.size(); ++d) {
      const int64_t coord = in_strides[d] > 0 ? rem / in_strides[d] : 0;
      if (in_strides[d] > 0) {
        rem %= in_strides[d];
      }
      m_idx += coord * mask_strides[d];
    }
    if (std::abs(mask_ptr[m_idx] - 1.0f) < 1e-5f) {
      out_ptr[i] = value;
    } else {
      out_ptr[i] = in_ptr[i];
    }
  }
  return output;
}

std::shared_ptr<Tensor> MaskBackward(const std::shared_ptr<Tensor> &grad_output,
                                     const std::shared_ptr<Tensor> &mask) {
  CHECK(grad_output->Dtype() == DataType::kFLOAT32)
      << "CPU MaskBackward supports FLOAT32 only";
  CHECK(mask->Dtype() == DataType::kFLOAT32)
      << "CPU MaskBackward supports FLOAT32 only";
  const auto mask_strides =
      ComputeBroadcastMaskStrides(grad_output->Dims(), mask->Dims());
  auto grad_input = std::make_shared<Tensor>(
      grad_output->Dims(), grad_output->Dtype(), grad_output->GetDevice());
  if (grad_output->NumElements() == 0) {
    return grad_input;
  }
  CHECK_GT(mask->NumElements(), 0)
      << "CPU MaskBackward: empty mask cannot broadcast to non-empty gradient";

  const auto &dims = grad_output->Dims();
  const auto out_strides = layout::ContiguousStrides(dims);
  const float *go_ptr = static_cast<const float *>(grad_output->DataPtr());
  const float *mask_ptr = static_cast<const float *>(mask->DataPtr());
  float *gi_ptr = static_cast<float *>(grad_input->DataPtr());

  for (size_t i = 0; i < grad_output->NumElements(); ++i) {
    int64_t rem = static_cast<int64_t>(i);
    int64_t m_idx = 0;
    for (size_t d = 0; d < dims.size(); ++d) {
      const int64_t coord = out_strides[d] > 0 ? rem / out_strides[d] : 0;
      if (out_strides[d] > 0) {
        rem %= out_strides[d];
      }
      m_idx += coord * mask_strides[d];
    }
    if (std::abs(mask_ptr[m_idx] - 1.0f) < 1e-5f) {
      gi_ptr[i] = 0.0f;
    } else {
      gi_ptr[i] = go_ptr[i];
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

  for (int64_t o = 0; o < outer; ++o) {
    for (int64_t i = 0; i < dim_size; ++i) {
      for (int r = 0; r < repeat; ++r) {
        std::memcpy(output_ptr + ((o * dim_size * repeat + i * repeat + r) *
                                  inner * elem_size),
                    input_ptr + ((o * dim_size + i) * inner * elem_size),
                    elem_size * inner);
      }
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
REGISTER_CPU_TRANSFORM_KERNEL(MaskForward)
REGISTER_CPU_TRANSFORM_KERNEL(MaskBackward)
REGISTER_CPU_TRANSFORM_KERNEL(RepeatInterleaveForward)
REGISTER_CPU_TRANSFORM_KERNEL(RepeatInterleaveBackward)

#undef REGISTER_CPU_TRANSFORM_KERNEL
