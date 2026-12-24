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

int64_t ComputeBatchOffset(int64_t linear_batch,
                           const std::vector<int64_t> &dims,
                           const std::vector<int64_t> &strides) {
  int64_t rem = linear_batch;
  int64_t off = 0;
  for (int i = static_cast<int>(dims.size()) - 3; i >= 0; --i) {
    const int64_t d = dims[i];
    const int64_t coord = (d > 1) ? (rem % d) : 0;
    rem = (d > 1) ? (rem / d) : rem;
    off += coord * strides[i];
  }
  return off;
}

}  // namespace

std::shared_ptr<Tensor> MatmulForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &other) {
  /*
  output[*, m, n] = input[*, m, k] * other[*, k, n]
  */
  const auto &input_dims = input->Dims();
  const auto &other_dims = other->Dims();

  CHECK_GE(input_dims.size(), 2);
  CHECK_GE(other_dims.size(), 2);
  CHECK_EQ(input_dims.size(), other_dims.size());

  const int64_t m = input_dims[input_dims.size() - 2];
  const int64_t k = input_dims[input_dims.size() - 1];
  CHECK_EQ(k, other_dims[other_dims.size() - 2]);
  const int64_t n = other_dims[other_dims.size() - 1];

  const int64_t bs = std::accumulate(input_dims.rbegin() + 2, input_dims.rend(),
                                     1LL, std::multiplies<int64_t>{});
  for (int64_t i = 0; i < static_cast<int64_t>(input_dims.size()) - 2; ++i) {
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  std::vector<int64_t> output_dims = input_dims;
  output_dims[output_dims.size() - 1] = n;
  auto output = std::make_shared<Tensor>(output_dims, DataType::kFLOAT32);
  if (bs == 0 || m == 0 || n == 0) {
    return output;
  }
  if (k == 0) {
    output->Fill(0.0f);
    return output;
  }

  const float *in_ptr = static_cast<const float *>(input->DataPtr());
  const float *ot_ptr = static_cast<const float *>(other->DataPtr());
  float *out_ptr = static_cast<float *>(output->DataPtr());

  if (input->IsContiguous() && other->IsContiguous()) {
    for (int64_t b = 0; b < bs; ++b) {
      for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
          float acc = 0.0f;
          for (int64_t p = 0; p < k; ++p) {
            acc += in_ptr[b * m * k + i * k + p] *
                   ot_ptr[b * k * n + p * n + j];
          }
          out_ptr[b * m * n + i * n + j] = acc;
        }
      }
    }
    return output;
  }

  const auto &in_strides = input->Strides();
  const auto &ot_strides = other->Strides();
  const int64_t in_sr = in_strides[in_strides.size() - 2];
  const int64_t in_sc = in_strides[in_strides.size() - 1];
  const int64_t ot_sr = ot_strides[ot_strides.size() - 2];
  const int64_t ot_sc = ot_strides[ot_strides.size() - 1];

  for (int64_t b = 0; b < bs; ++b) {
    const int64_t in_boff = ComputeBatchOffset(b, input_dims, in_strides);
    const int64_t ot_boff = ComputeBatchOffset(b, other_dims, ot_strides);
    for (int64_t i = 0; i < m; ++i) {
      for (int64_t j = 0; j < n; ++j) {
        float acc = 0.0f;
        for (int64_t p = 0; p < k; ++p) {
          acc += in_ptr[in_boff + i * in_sr + p * in_sc] *
                 ot_ptr[ot_boff + p * ot_sr + j * ot_sc];
        }
        out_ptr[b * m * n + i * n + j] = acc;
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

  CHECK_GE(other_dims.size(), 2);
  CHECK_EQ(other_dims.size(), grad_output_dims.size());

  const int64_t m = grad_output_dims[grad_output_dims.size() - 2];
  const int64_t k = other_dims[other_dims.size() - 2];
  const int64_t n = grad_output_dims[grad_output_dims.size() - 1];
  CHECK_EQ(n, other_dims[other_dims.size() - 1]);

  const int64_t bs =
      std::accumulate(grad_output_dims.rbegin() + 2, grad_output_dims.rend(),
                      1LL, std::multiplies<int64_t>{});
  for (int64_t i = 0; i < static_cast<int64_t>(grad_output_dims.size()) - 2;
       ++i) {
    CHECK_EQ(grad_output_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);
  if (bs == 0 || m == 0 || k == 0) {
    return grad_input;
  }
  grad_input->Fill(0.0f);
  if (n == 0) {
    return grad_input;
  }

  const float *go_ptr = static_cast<const float *>(grad_output->DataPtr());
  const float *ot_ptr = static_cast<const float *>(other->DataPtr());
  float *gi_ptr = static_cast<float *>(grad_input->DataPtr());

  if (grad_output->IsContiguous() && other->IsContiguous()) {
    for (int64_t b = 0; b < bs; ++b) {
      for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
          const float grad = go_ptr[b * m * n + i * n + j];
          for (int64_t p = 0; p < k; ++p) {
            gi_ptr[b * m * k + i * k + p] +=
                grad * ot_ptr[b * k * n + p * n + j];
          }
        }
      }
    }
    return grad_input;
  }

  const auto &go_strides = grad_output->Strides();
  const auto &ot_strides = other->Strides();
  const int64_t go_sr = go_strides[go_strides.size() - 2];
  const int64_t go_sc = go_strides[go_strides.size() - 1];
  const int64_t ot_sr = ot_strides[ot_strides.size() - 2];
  const int64_t ot_sc = ot_strides[ot_strides.size() - 1];

  for (int64_t b = 0; b < bs; ++b) {
    const int64_t go_boff =
        ComputeBatchOffset(b, grad_output_dims, go_strides);
    const int64_t ot_boff = ComputeBatchOffset(b, other_dims, ot_strides);
    for (int64_t i = 0; i < m; ++i) {
      for (int64_t j = 0; j < n; ++j) {
        const float grad = go_ptr[go_boff + i * go_sr + j * go_sc];
        for (int64_t p = 0; p < k; ++p) {
          gi_ptr[b * m * k + i * k + p] +=
              grad * ot_ptr[ot_boff + p * ot_sr + j * ot_sc];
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

  CHECK_GE(input_dims.size(), 2);
  CHECK_EQ(input_dims.size(), grad_output_dims.size());

  const int64_t m = input_dims[input_dims.size() - 2];
  const int64_t k = input_dims[input_dims.size() - 1];
  const int64_t n = grad_output_dims[grad_output_dims.size() - 1];
  CHECK_EQ(m, grad_output_dims[grad_output_dims.size() - 2]);
  CHECK_EQ(k, other_dims[other_dims.size() - 2]);

  const int64_t bs = std::accumulate(input_dims.rbegin() + 2, input_dims.rend(),
                                     1LL, std::multiplies<int64_t>{});
  for (int64_t i = 0; i < static_cast<int64_t>(input_dims.size()) - 2; ++i) {
    CHECK_EQ(input_dims[i], grad_output_dims[i]) << "Batch dims must match";
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto grad_other = std::make_shared<Tensor>(other_dims, DataType::kFLOAT32);
  if (bs == 0 || k == 0 || n == 0) {
    return grad_other;
  }
  grad_other->Fill(0.0f);
  if (m == 0) {
    return grad_other;
  }

  const float *go_ptr = static_cast<const float *>(grad_output->DataPtr());
  const float *in_ptr = static_cast<const float *>(input1->DataPtr());
  float *go_out_ptr = static_cast<float *>(grad_other->DataPtr());

  if (grad_output->IsContiguous() && input1->IsContiguous()) {
    for (int64_t b = 0; b < bs; ++b) {
      for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
          const float grad = go_ptr[b * m * n + i * n + j];
          for (int64_t p = 0; p < k; ++p) {
            go_out_ptr[b * k * n + p * n + j] +=
                grad * in_ptr[b * m * k + i * k + p];
          }
        }
      }
    }
    return grad_other;
  }

  const auto &go_strides = grad_output->Strides();
  const auto &in_strides = input1->Strides();
  const int64_t go_sr = go_strides[go_strides.size() - 2];
  const int64_t go_sc = go_strides[go_strides.size() - 1];
  const int64_t in_sr = in_strides[in_strides.size() - 2];
  const int64_t in_sc = in_strides[in_strides.size() - 1];

  for (int64_t b = 0; b < bs; ++b) {
    const int64_t go_boff =
        ComputeBatchOffset(b, grad_output_dims, go_strides);
    const int64_t in_boff = ComputeBatchOffset(b, input_dims, in_strides);
    for (int64_t i = 0; i < m; ++i) {
      for (int64_t j = 0; j < n; ++j) {
        const float grad = go_ptr[go_boff + i * go_sr + j * go_sc];
        for (int64_t p = 0; p < k; ++p) {
          go_out_ptr[b * k * n + p * n + j] +=
              grad * in_ptr[in_boff + i * in_sr + p * in_sc];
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
