#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cpu/common_cpu.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_impl.h"

namespace infini_train::kernels::cpu {
namespace {
int64_t BatchBaseOffset(int64_t batch_idx, const std::vector<int64_t> &dims,
                        const std::vector<int64_t> &strides,
                        const std::vector<int64_t> &batch_contig) {
  const size_t batch_ndim = batch_contig.size();
  int64_t offset = 0;
  for (size_t d = 0; d < batch_ndim; ++d) {
    const int64_t coord = (batch_idx / batch_contig[d]) % dims[d];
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

  CHECK_GE(input_dims.size(), 2);
  CHECK_GE(other_dims.size(), 2);
  CHECK_EQ(input_dims.size(), other_dims.size());

  const int64_t m = input_dims[input_dims.size() - 2];
  const int64_t k = input_dims[input_dims.size() - 1];
  CHECK_EQ(k, other_dims[other_dims.size() - 2]);
  const int64_t n = other_dims[other_dims.size() - 1];

  const int64_t bs = std::accumulate(input_dims.rbegin() + 2, input_dims.rend(),
                                     1, std::multiplies<int64_t>{});
  for (int64_t i = 0; i < static_cast<int64_t>(input_dims.size()) - 2; ++i) {
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  std::vector<int64_t> output_dims = input_dims;
  output_dims[output_dims.size() - 1] = n;
  auto output = std::make_shared<Tensor>(output_dims, DataType::kFLOAT32);

  const float *a_ptr = static_cast<const float *>(input->DataPtr());
  const float *b_ptr = static_cast<const float *>(other->DataPtr());
  float *out_ptr = static_cast<float *>(output->DataPtr());

  if (input->IsContiguous() && other->IsContiguous()) {
    for (int64_t b = 0; b < bs; ++b) {
      for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
          float acc = 0.0f;
          for (int64_t p = 0; p < k; ++p) {
            acc += a_ptr[b * m * k + i * k + p] * b_ptr[b * k * n + p * n + j];
          }
          out_ptr[b * m * n + i * n + j] = acc;
        }
      }
    }
  } else {
    const std::vector<int64_t> batch_dims(input_dims.begin(),
                                          input_dims.end() - 2);
    const auto batch_contig = TensorImpl::ComputeContiguousStrides(batch_dims);
    const auto &a_strides = input->Strides();
    const auto &b_strides = other->Strides();
    const int64_t a_s0 = a_strides[input_dims.size() - 2];
    const int64_t a_s1 = a_strides[input_dims.size() - 1];
    const int64_t b_s0 = b_strides[other_dims.size() - 2];
    const int64_t b_s1 = b_strides[other_dims.size() - 1];
    for (int64_t b = 0; b < bs; ++b) {
      const int64_t a_base =
          BatchBaseOffset(b, input_dims, a_strides, batch_contig);
      const int64_t b_base =
          BatchBaseOffset(b, other_dims, b_strides, batch_contig);
      for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
          float acc = 0.0f;
          for (int64_t p = 0; p < k; ++p) {
            acc += a_ptr[a_base + i * a_s0 + p * a_s1] *
                   b_ptr[b_base + p * b_s0 + j * b_s1];
          }
          out_ptr[b * m * n + i * n + j] = acc;
        }
      }
    }
  }
  return {output};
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

  const int64_t bs =
      std::accumulate(grad_output_dims.rbegin() + 2, grad_output_dims.rend(), 1,
                      std::multiplies<int64_t>{});
  for (int64_t i = 0; i < static_cast<int64_t>(grad_output_dims.size()) - 2;
       ++i) {
    CHECK_EQ(grad_output_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);
  grad_input->Fill(0.0f);

  const float *g_ptr = static_cast<const float *>(grad_output->DataPtr());
  const float *other_ptr = static_cast<const float *>(other->DataPtr());
  float *gi_ptr = static_cast<float *>(grad_input->DataPtr());

  if (grad_output->IsContiguous() && other->IsContiguous()) {
    for (int64_t b = 0; b < bs; ++b) {
      for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
          const float grad = g_ptr[b * m * n + i * n + j];
          for (int64_t p = 0; p < k; ++p) {
            const auto other_idx = b * k * n + p * n + j;
            gi_ptr[b * m * k + i * k + p] += grad * other_ptr[other_idx];
          }
        }
      }
    }
  } else {
    const std::vector<int64_t> batch_dims(grad_output_dims.begin(),
                                          grad_output_dims.end() - 2);
    const auto batch_contig = TensorImpl::ComputeContiguousStrides(batch_dims);
    const auto &g_strides = grad_output->Strides();
    const auto &o_strides = other->Strides();
    const int64_t g_s0 = g_strides[grad_output_dims.size() - 2];
    const int64_t g_s1 = g_strides[grad_output_dims.size() - 1];
    const int64_t o_s0 = o_strides[other_dims.size() - 2];
    const int64_t o_s1 = o_strides[other_dims.size() - 1];
    for (int64_t b = 0; b < bs; ++b) {
      const int64_t g_base =
          BatchBaseOffset(b, grad_output_dims, g_strides, batch_contig);
      const int64_t o_base =
          BatchBaseOffset(b, other_dims, o_strides, batch_contig);
      for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
          const float grad = g_ptr[g_base + i * g_s0 + j * g_s1];
          for (int64_t p = 0; p < k; ++p) {
            gi_ptr[b * m * k + i * k + p] +=
                grad * other_ptr[o_base + p * o_s0 + j * o_s1];
          }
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
                                     1, std::multiplies<int64_t>{});
  for (int64_t i = 0; i < static_cast<int64_t>(input_dims.size()) - 2; ++i) {
    CHECK_EQ(input_dims[i], grad_output_dims[i]) << "Batch dims must match";
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto grad_other = std::make_shared<Tensor>(other_dims, DataType::kFLOAT32);
  grad_other->Fill(0.0f);

  const float *g_ptr = static_cast<const float *>(grad_output->DataPtr());
  const float *in_ptr = static_cast<const float *>(input1->DataPtr());
  float *go_ptr = static_cast<float *>(grad_other->DataPtr());

  if (grad_output->IsContiguous() && input1->IsContiguous()) {
    for (int64_t b = 0; b < bs; ++b) {
      for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
          const float grad = g_ptr[b * m * n + i * n + j];
          for (int64_t p = 0; p < k; ++p) {
            const auto input_idx = b * m * k + i * k + p;
            go_ptr[b * k * n + p * n + j] += grad * in_ptr[input_idx];
          }
        }
      }
    }
  } else {
    const std::vector<int64_t> batch_dims(input_dims.begin(),
                                          input_dims.end() - 2);
    const auto batch_contig = TensorImpl::ComputeContiguousStrides(batch_dims);
    const auto &g_strides = grad_output->Strides();
    const auto &in_strides = input1->Strides();
    const int64_t g_s0 = g_strides[grad_output_dims.size() - 2];
    const int64_t g_s1 = g_strides[grad_output_dims.size() - 1];
    const int64_t in_s0 = in_strides[input_dims.size() - 2];
    const int64_t in_s1 = in_strides[input_dims.size() - 1];
    for (int64_t b = 0; b < bs; ++b) {
      const int64_t g_base =
          BatchBaseOffset(b, grad_output_dims, g_strides, batch_contig);
      const int64_t in_base =
          BatchBaseOffset(b, input_dims, in_strides, batch_contig);
      for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
          const float grad = g_ptr[g_base + i * g_s0 + j * g_s1];
          for (int64_t p = 0; p < k; ++p) {
            go_ptr[b * k * n + p * n + j] +=
                grad * in_ptr[in_base + i * in_s0 + p * in_s1];
          }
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
