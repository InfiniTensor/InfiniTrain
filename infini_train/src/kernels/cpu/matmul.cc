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
#include "infini_train/include/utils/stride_feedback.h"

namespace infini_train::kernels::cpu {

namespace {

int64_t ComputeBatchOffset(int64_t batch_idx,
                           const std::vector<int64_t> &dims,
                           const std::vector<int64_t> &strides) {
  int64_t offset = 0;
  int64_t rem = batch_idx;
  for (int64_t d = static_cast<int64_t>(dims.size()) - 3; d >= 0; --d) {
    const int64_t dim_size = dims[static_cast<size_t>(d)];
    const int64_t coord = rem % dim_size;
    rem /= dim_size;
    offset += coord * strides[static_cast<size_t>(d)];
  }
  return offset;
}

}  // namespace

std::shared_ptr<Tensor> MatmulForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &other) {
  /*
  output[*, m, n] = input[*, m, k] * other[*, k, n]
  */
  const auto &input_dims = input->Dims();
  const auto &other_dims = other->Dims();
  const auto &input_strides = input->Strides();
  const auto &other_strides = other->Strides();

  CHECK_GE(input_dims.size(), 2u);
  CHECK_GE(other_dims.size(), 2u);
  CHECK_EQ(input_dims.size(), other_dims.size());

  const size_t ndim = input_dims.size();
  const int64_t m = input_dims[ndim - 2];
  const int64_t k = input_dims[ndim - 1];
  CHECK_EQ(k, other_dims[ndim - 2]);
  const int64_t n = other_dims[ndim - 1];

  const int64_t bs = std::accumulate(input_dims.rbegin() + 2, input_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  for (size_t i = 0; i + 2 < ndim; ++i) {
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  std::vector<int64_t> output_dims = input_dims;
  output_dims[ndim - 1] = n;
  auto output = std::make_shared<Tensor>(output_dims, DataType::kFLOAT32);

  const float *in_ptr = static_cast<const float *>(input->DataPtr());
  const float *ot_ptr = static_cast<const float *>(other->DataPtr());
  float *out_ptr = static_cast<float *>(output->DataPtr());

  const int64_t in_sm = input_strides[ndim - 2];
  const int64_t in_sk = input_strides[ndim - 1];
  const int64_t ot_sk = other_strides[ndim - 2];
  const int64_t ot_sn = other_strides[ndim - 1];

  for (int64_t b = 0; b < bs; ++b) {
    const int64_t in_boff = ComputeBatchOffset(b, input_dims, input_strides);
    const int64_t ot_boff = ComputeBatchOffset(b, other_dims, other_strides);
    for (int64_t i = 0; i < m; ++i) {
      for (int64_t j = 0; j < n; ++j) {
        float acc = 0.0f;
        for (int64_t p = 0; p < k; ++p) {
          acc += in_ptr[in_boff + i * in_sm + p * in_sk] *
                 ot_ptr[ot_boff + p * ot_sk + j * ot_sn];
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
  const auto &other_strides = other->Strides();
  const auto &grad_strides = grad_output->Strides();

  CHECK_GE(other_dims.size(), 2u);
  CHECK_EQ(other_dims.size(), grad_output_dims.size());

  const size_t ndim = other_dims.size();
  const int64_t m = grad_output_dims[ndim - 2];
  const int64_t k = other_dims[ndim - 2];
  const int64_t n = grad_output_dims[ndim - 1];

  const int64_t bs =
      std::accumulate(grad_output_dims.rbegin() + 2, grad_output_dims.rend(),
                      int64_t{1}, std::multiplies<int64_t>{});
  for (size_t i = 0; i + 2 < ndim; ++i) {
    CHECK_EQ(grad_output_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);
  grad_input->Fill(0.0f);

  const float *ot_ptr = static_cast<const float *>(other->DataPtr());
  const float *go_ptr = static_cast<const float *>(grad_output->DataPtr());
  float *gi_ptr = static_cast<float *>(grad_input->DataPtr());

  const int64_t go_sm = grad_strides[ndim - 2];
  const int64_t go_sn = grad_strides[ndim - 1];
  const int64_t ot_sk = other_strides[ndim - 2];
  const int64_t ot_sn = other_strides[ndim - 1];

  for (int64_t b = 0; b < bs; ++b) {
    const int64_t go_boff =
        ComputeBatchOffset(b, grad_output_dims, grad_strides);
    const int64_t ot_boff = ComputeBatchOffset(b, other_dims, other_strides);
    for (int64_t i = 0; i < m; ++i) {
      for (int64_t j = 0; j < n; ++j) {
        const float grad = go_ptr[go_boff + i * go_sm + j * go_sn];
        for (int64_t p = 0; p < k; ++p) {
          gi_ptr[b * m * k + i * k + p] +=
              grad * ot_ptr[ot_boff + p * ot_sk + j * ot_sn];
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
  const auto &grad_strides = grad_output->Strides();

  CHECK_GE(input_dims.size(), 2u);
  CHECK_EQ(input_dims.size(), grad_output_dims.size());

  const size_t ndim = input_dims.size();
  const int64_t m = input_dims[ndim - 2];
  const int64_t k = input_dims[ndim - 1];
  const int64_t n = grad_output_dims[ndim - 1];
  CHECK_EQ(m, grad_output_dims[ndim - 2]);
  CHECK_EQ(k, other_dims[ndim - 2]);

  const int64_t bs = std::accumulate(input_dims.rbegin() + 2, input_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  for (size_t i = 0; i + 2 < ndim; ++i) {
    CHECK_EQ(input_dims[i], grad_output_dims[i]) << "Batch dims must match";
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto grad_other = std::make_shared<Tensor>(other_dims, DataType::kFLOAT32);
  grad_other->Fill(0.0f);

  const float *in_ptr = static_cast<const float *>(input1->DataPtr());
  const float *go_ptr = static_cast<const float *>(grad_output->DataPtr());
  float *go_dst = static_cast<float *>(grad_other->DataPtr());

  const int64_t in_sm = input_strides[ndim - 2];
  const int64_t in_sk = input_strides[ndim - 1];
  const int64_t go_sm = grad_strides[ndim - 2];
  const int64_t go_sn = grad_strides[ndim - 1];

  for (int64_t b = 0; b < bs; ++b) {
    const int64_t in_boff = ComputeBatchOffset(b, input_dims, input_strides);
    const int64_t go_boff =
        ComputeBatchOffset(b, grad_output_dims, grad_strides);
    for (int64_t i = 0; i < m; ++i) {
      for (int64_t j = 0; j < n; ++j) {
        const float grad = go_ptr[go_boff + i * go_sm + j * go_sn];
        for (int64_t p = 0; p < k; ++p) {
          go_dst[b * k * n + p * n + j] +=
              grad * in_ptr[in_boff + i * in_sm + p * in_sk];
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
REGISTER_STRIDE_CAPABILITY(
    infini_train::Device::DeviceType::kCPU, Matmul,
    infini_train::utils::StrideSupportLevel::kFullStride)

#undef REGISTER_CPU_MATMUL_KERNEL
