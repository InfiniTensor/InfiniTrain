#include <stddef.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {
// Every offset is derived from the operand strides, so batched operands may be
// views (transposed, sliced or broadcast) instead of dense buffers.
int64_t BatchOffset(const std::vector<int64_t> &strides,
                    const std::vector<int64_t> &coord) {
  int64_t offset = 0;
  for (size_t i = 0; i < coord.size(); ++i) {
    offset += coord[i] * strides[i];
  }
  return offset;
}

void NextCoord(std::vector<int64_t> &coord, const std::vector<int64_t> &dims) {
  for (int64_t dim = static_cast<int64_t>(coord.size()) - 1; dim >= 0; --dim) {
    if (++coord[dim] < dims[dim]) {
      return;
    }
    coord[dim] = 0;
  }
}
}  // namespace

std::shared_ptr<Tensor> MatmulForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &other) {
  /*
  output[*, m, n] = input[*, m, k] * other[*, k, n]
  */
  // TODO(dcj): support broadcast later
  const auto &input_dims = input->Dims();
  const auto &other_dims = other->Dims();

  CHECK_GE(input_dims.size(), 2);
  CHECK_GE(other_dims.size(), 2);
  CHECK_EQ(input_dims.size(), other_dims.size());

  const size_t ndim = input_dims.size();
  const int64_t m = input_dims[ndim - 2];
  const int64_t k = input_dims[ndim - 1];
  CHECK_EQ(k, other_dims[ndim - 2]);
  const int64_t n = other_dims[ndim - 1];

  const int64_t bs = std::accumulate(input_dims.begin(), input_dims.end() - 2,
                                     1, std::multiplies<int64_t>{});
  for (size_t i = 0; i + 2 < ndim; ++i) {
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  std::vector<int64_t> output_dims = input_dims;
  output_dims[ndim - 1] = n;
  auto output = std::make_shared<Tensor>(output_dims, DataType::kFLOAT32);

  const auto &input_strides = input->Strides();
  const auto &other_strides = other->Strides();
  const float *input_ptr = static_cast<const float *>(input->DataPtr());
  const float *other_ptr = static_cast<const float *>(other->DataPtr());
  float *output_ptr = static_cast<float *>(output->DataPtr());

  std::vector<int64_t> coord(ndim - 2, 0);
  for (int64_t b = 0; b < bs; ++b) {
    const int64_t input_base = BatchOffset(input_strides, coord);
    const int64_t other_base = BatchOffset(other_strides, coord);
    for (int64_t i = 0; i < m; ++i) {
      for (int64_t j = 0; j < n; ++j) {
        float acc = 0.0f;
        for (int64_t p = 0; p < k; ++p) {
          acc += input_ptr[input_base + i * input_strides[ndim - 2] +
                           p * input_strides[ndim - 1]] *
                 other_ptr[other_base + p * other_strides[ndim - 2] +
                           j * other_strides[ndim - 1]];
        }
        output_ptr[(b * m + i) * n + j] = acc;
      }
    }
    NextCoord(coord, input_dims);
  }
  return output;
}

std::shared_ptr<Tensor> MatmulBackwardInput(
    const std::shared_ptr<Tensor> &other,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  /*
  grad_input[*, m, k] = grad_output[*, m, n] * other[*, k, n]^T
  */
  const auto &other_dims = other->Dims();
  const auto &grad_output_dims = grad_output->Dims();

  CHECK_GE(other_dims.size(), 2);
  CHECK_EQ(other_dims.size(), grad_output_dims.size());

  const size_t ndim = grad_output_dims.size();
  const int64_t m = grad_output_dims[ndim - 2];
  const int64_t k = other_dims[ndim - 2];
  const int64_t n = grad_output_dims[ndim - 1];

  const int64_t bs =
      std::accumulate(grad_output_dims.begin(), grad_output_dims.end() - 2, 1,
                      std::multiplies<int64_t>{});
  for (size_t i = 0; i + 2 < ndim; ++i) {
    CHECK_EQ(grad_output_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);
  grad_input->Fill(0.0f);

  const auto &other_strides = other->Strides();
  const auto &grad_strides = grad_output->Strides();
  const float *other_ptr = static_cast<const float *>(other->DataPtr());
  const float *grad_ptr = static_cast<const float *>(grad_output->DataPtr());
  float *grad_input_ptr = static_cast<float *>(grad_input->DataPtr());

  std::vector<int64_t> coord(ndim - 2, 0);
  for (int64_t b = 0; b < bs; ++b) {
    const int64_t other_base = BatchOffset(other_strides, coord);
    const int64_t grad_base = BatchOffset(grad_strides, coord);
    for (int64_t i = 0; i < m; ++i) {
      for (int64_t j = 0; j < n; ++j) {
        const float grad = grad_ptr[grad_base + i * grad_strides[ndim - 2] +
                                    j * grad_strides[ndim - 1]];
        for (int64_t p = 0; p < k; ++p) {
          grad_input_ptr[(b * m + i) * k + p] +=
              grad * other_ptr[other_base + p * other_strides[ndim - 2] +
                               j * other_strides[ndim - 1]];
        }
      }
    }
    NextCoord(coord, grad_output_dims);
  }
  return grad_input;
}

std::shared_ptr<Tensor> MatmulBackwardOther(
    const std::shared_ptr<Tensor> &input1,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &other_dims) {
  /*
  grad_other[*, k, n] = input[*, m, k]^T * grad_output[*, m, n]
  */
  const auto &input_dims = input1->Dims();
  const auto &grad_output_dims = grad_output->Dims();

  CHECK_GE(input_dims.size(), 2);
  CHECK_EQ(input_dims.size(), grad_output_dims.size());

  const size_t ndim = input_dims.size();
  const int64_t m = input_dims[ndim - 2];
  const int64_t k = input_dims[ndim - 1];
  const int64_t n = grad_output_dims[ndim - 1];
  CHECK_EQ(m, grad_output_dims[ndim - 2]);
  CHECK_EQ(k, other_dims[other_dims.size() - 2]);

  const int64_t bs = std::accumulate(input_dims.begin(), input_dims.end() - 2,
                                     1, std::multiplies<int64_t>{});
  for (size_t i = 0; i + 2 < ndim; ++i) {
    CHECK_EQ(input_dims[i], grad_output_dims[i]) << "Batch dims must match";
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto grad_other = std::make_shared<Tensor>(other_dims, DataType::kFLOAT32);
  grad_other->Fill(0.0f);

  const auto &input_strides = input1->Strides();
  const auto &grad_strides = grad_output->Strides();
  const float *input_ptr = static_cast<const float *>(input1->DataPtr());
  const float *grad_ptr = static_cast<const float *>(grad_output->DataPtr());
  float *grad_other_ptr = static_cast<float *>(grad_other->DataPtr());

  std::vector<int64_t> coord(ndim - 2, 0);
  for (int64_t b = 0; b < bs; ++b) {
    const int64_t input_base = BatchOffset(input_strides, coord);
    const int64_t grad_base = BatchOffset(grad_strides, coord);
    for (int64_t i = 0; i < m; ++i) {
      for (int64_t j = 0; j < n; ++j) {
        const float grad = grad_ptr[grad_base + i * grad_strides[ndim - 2] +
                                    j * grad_strides[ndim - 1]];
        for (int64_t p = 0; p < k; ++p) {
          grad_other_ptr[(b * k + p) * n + j] +=
              grad * input_ptr[input_base + i * input_strides[ndim - 2] +
                               p * input_strides[ndim - 1]];
        }
      }
    }
    NextCoord(coord, input_dims);
  }
  return grad_other;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_MATMUL_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_MATMUL_KERNEL(MatmulForward)
REGISTER_CPU_MATMUL_KERNEL(MatmulBackwardInput)
REGISTER_CPU_MATMUL_KERNEL(MatmulBackwardOther)

#undef REGISTER_CPU_MATMUL_KERNEL
