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

int64_t ComputeBatchOffset(int64_t batch_idx, const std::vector<int64_t> &dims,
                           const std::vector<int64_t> &strides,
                           size_t batch_ndim) {
  int64_t offset = 0;
  int64_t rem = batch_idx;
  for (int64_t d = static_cast<int64_t>(batch_ndim) - 1; d >= 0; --d) {
    const int64_t coord = rem % dims[d];
    rem /= dims[d];
    offset += coord * strides[d];
  }
  return offset;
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
  const auto &input_strides = input->Strides();
  const auto &other_strides = other->Strides();

  CHECK_GE(input_dims.size(), 2);
  CHECK_GE(other_dims.size(), 2);
  CHECK_EQ(input_dims.size(), other_dims.size());

  const size_t ndim = input_dims.size();
  const size_t batch_ndim = ndim - 2;
  const int64_t m = input_dims[ndim - 2];
  const int64_t k = input_dims[ndim - 1];
  CHECK_EQ(k, other_dims[ndim - 2]);
  const int64_t n = other_dims[ndim - 1];

  const int64_t bs = std::accumulate(input_dims.rbegin() + 2, input_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  for (size_t i = 0; i < batch_ndim; ++i) {
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  std::vector<int64_t> output_dims = input_dims;
  output_dims[ndim - 1] = n;
  auto output = std::make_shared<Tensor>(output_dims, DataType::kFLOAT32);

  const float *in_ptr = static_cast<const float *>(input->DataPtr());
  const float *ot_ptr = static_cast<const float *>(other->DataPtr());
  float *out_ptr = static_cast<float *>(output->DataPtr());

  const int64_t in_rs = input_strides[ndim - 2];
  const int64_t in_cs = input_strides[ndim - 1];
  const int64_t ot_rs = other_strides[ndim - 2];
  const int64_t ot_cs = other_strides[ndim - 1];

  for (int64_t b = 0; b < bs; ++b) {
    const int64_t in_base =
        ComputeBatchOffset(b, input_dims, input_strides, batch_ndim);
    const int64_t ot_base =
        ComputeBatchOffset(b, other_dims, other_strides, batch_ndim);
    const int64_t out_base = b * m * n;
    for (int64_t i = 0; i < m; ++i) {
      for (int64_t j = 0; j < n; ++j) {
        float acc = 0.0f;
        for (int64_t p = 0; p < k; ++p) {
          acc += in_ptr[in_base + i * in_rs + p * in_cs] *
                 ot_ptr[ot_base + p * ot_rs + j * ot_cs];
        }
        out_ptr[out_base + i * n + j] = acc;
      }
    }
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
  const auto &other_strides = other->Strides();
  const auto &go_strides = grad_output->Strides();

  CHECK_GE(other_dims.size(), 2);
  CHECK_EQ(other_dims.size(), grad_output_dims.size());

  const size_t ndim = grad_output_dims.size();
  const size_t batch_ndim = ndim - 2;
  const int64_t m = grad_output_dims[ndim - 2];
  const int64_t k = other_dims[ndim - 2];
  const int64_t n = grad_output_dims[ndim - 1];

  const int64_t bs =
      std::accumulate(grad_output_dims.rbegin() + 2, grad_output_dims.rend(),
                      int64_t{1}, std::multiplies<int64_t>{});
  for (size_t i = 0; i < batch_ndim; ++i) {
    CHECK_EQ(grad_output_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);
  grad_input->Fill(0.0f);

  const float *go_ptr = static_cast<const float *>(grad_output->DataPtr());
  const float *ot_ptr = static_cast<const float *>(other->DataPtr());
  float *gi_ptr = static_cast<float *>(grad_input->DataPtr());

  const int64_t go_rs = go_strides[ndim - 2];
  const int64_t go_cs = go_strides[ndim - 1];
  const int64_t ot_rs = other_strides[ndim - 2];
  const int64_t ot_cs = other_strides[ndim - 1];

  for (int64_t b = 0; b < bs; ++b) {
    const int64_t go_base =
        ComputeBatchOffset(b, grad_output_dims, go_strides, batch_ndim);
    const int64_t ot_base =
        ComputeBatchOffset(b, other_dims, other_strides, batch_ndim);
    const int64_t gi_base = b * m * k;
    for (int64_t i = 0; i < m; ++i) {
      for (int64_t j = 0; j < n; ++j) {
        const float grad = go_ptr[go_base + i * go_rs + j * go_cs];
        for (int64_t p = 0; p < k; ++p) {
          gi_ptr[gi_base + i * k + p] +=
              grad * ot_ptr[ot_base + p * ot_rs + j * ot_cs];
        }
      }
    }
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
  const auto &input_strides = input1->Strides();
  const auto &go_strides = grad_output->Strides();

  CHECK_GE(input_dims.size(), 2);
  CHECK_EQ(input_dims.size(), grad_output_dims.size());

  const size_t ndim = input_dims.size();
  const size_t batch_ndim = ndim - 2;
  const int64_t m = input_dims[ndim - 2];
  const int64_t k = input_dims[ndim - 1];
  const int64_t n = grad_output_dims[ndim - 1];
  CHECK_EQ(m, grad_output_dims[ndim - 2]);
  CHECK_EQ(k, other_dims[ndim - 2]);

  const int64_t bs = std::accumulate(input_dims.rbegin() + 2, input_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  for (size_t i = 0; i < batch_ndim; ++i) {
    CHECK_EQ(input_dims[i], grad_output_dims[i]) << "Batch dims must match";
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto grad_other = std::make_shared<Tensor>(other_dims, DataType::kFLOAT32);
  grad_other->Fill(0.0f);

  const float *go_ptr = static_cast<const float *>(grad_output->DataPtr());
  const float *in_ptr = static_cast<const float *>(input1->DataPtr());
  float *go_out_ptr = static_cast<float *>(grad_other->DataPtr());

  const int64_t go_rs = go_strides[ndim - 2];
  const int64_t go_cs = go_strides[ndim - 1];
  const int64_t in_rs = input_strides[ndim - 2];
  const int64_t in_cs = input_strides[ndim - 1];

  for (int64_t b = 0; b < bs; ++b) {
    const int64_t go_base =
        ComputeBatchOffset(b, grad_output_dims, go_strides, batch_ndim);
    const int64_t in_base =
        ComputeBatchOffset(b, input_dims, input_strides, batch_ndim);
    const int64_t out_base = b * k * n;
    for (int64_t i = 0; i < m; ++i) {
      for (int64_t j = 0; j < n; ++j) {
        const float grad = go_ptr[go_base + i * go_rs + j * go_cs];
        for (int64_t p = 0; p < k; ++p) {
          go_out_ptr[out_base + p * n + j] +=
              grad * in_ptr[in_base + i * in_rs + p * in_cs];
        }
      }
    }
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
