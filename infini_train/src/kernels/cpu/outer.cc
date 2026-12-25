#include <cstdint>
#include <memory>
#include <tuple>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
std::shared_ptr<Tensor> OuterForward(const std::shared_ptr<Tensor> &input,
                                     const std::shared_ptr<Tensor> &other) {
  /*
  1D: output[i, j] = input[i] * other[j]
  2D (batched): output[b, i, j] = input[b, i] * other[b, j]
  */
  const auto &in_dims = input->Dims();
  const auto &ot_dims = other->Dims();
  CHECK_EQ(in_dims.size(), ot_dims.size())
      << "CPU OuterForward: input and other must have the same rank";
  CHECK(in_dims.size() == 1u || in_dims.size() == 2u)
      << "CPU OuterForward: only 1D and 2D (batched) tensors are supported";

  const bool batched = (in_dims.size() == 2u);
  const int64_t b_size = batched ? in_dims[0] : 1;
  if (batched) {
    CHECK_EQ(ot_dims[0], b_size)
        << "CPU OuterForward: batch dimensions must match";
  }
  const int64_t m = batched ? in_dims[1] : in_dims[0];
  const int64_t n = batched ? ot_dims[1] : ot_dims[0];

  const std::vector<int64_t> out_shape =
      batched ? std::vector<int64_t>{b_size, m, n} : std::vector<int64_t>{m, n};
  auto output = std::make_shared<Tensor>(out_shape, DataType::kFLOAT32);
  if (b_size == 0 || m == 0 || n == 0) {
    return output;
  }

  const auto *in_ptr = static_cast<const float *>(input->DataPtr());
  const auto *ot_ptr = static_cast<const float *>(other->DataPtr());
  auto *out_ptr = static_cast<float *>(output->DataPtr());
  for (int64_t b = 0; b < b_size; ++b) {
    const float *in_b = in_ptr + b * m;
    const float *ot_b = ot_ptr + b * n;
    float *out_b = out_ptr + b * m * n;
    for (int64_t i = 0; i < m; ++i) {
      const float vi = in_b[i];
      for (int64_t j = 0; j < n; ++j) {
        out_b[i * n + j] = vi * ot_b[j];
      }
    }
  }
  return output;
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> OuterBackward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &other,
    const std::shared_ptr<Tensor> &grad_output) {
  /*
  grad_input[b, i] = sum_j(grad_output[b, i, j] * other[b, j])
  grad_other[b, j] = sum_i(grad_output[b, i, j] * input[b, i])
  */
  const auto &in_dims = input->Dims();
  const auto &ot_dims = other->Dims();
  const auto &go_dims = grad_output->Dims();
  CHECK_EQ(in_dims.size(), ot_dims.size())
      << "CPU OuterBackward: input and other must have the same rank";
  CHECK(in_dims.size() == 1u || in_dims.size() == 2u)
      << "CPU OuterBackward: only 1D and 2D (batched) tensors are supported";

  const bool batched = (in_dims.size() == 2u);
  const int64_t b_size = batched ? in_dims[0] : 1;
  const int64_t m = batched ? in_dims[1] : in_dims[0];
  const int64_t n = batched ? ot_dims[1] : ot_dims[0];
  if (batched) {
    CHECK_EQ(ot_dims[0], b_size)
        << "CPU OuterBackward: batch dimensions must match";
    CHECK_EQ(go_dims.size(), 3u);
    CHECK_EQ(go_dims[0], b_size);
    CHECK_EQ(go_dims[1], m);
    CHECK_EQ(go_dims[2], n);
  } else {
    CHECK_EQ(go_dims.size(), 2u);
    CHECK_EQ(go_dims[0], m);
    CHECK_EQ(go_dims[1], n);
  }

  auto grad_input = std::make_shared<Tensor>(in_dims, DataType::kFLOAT32);
  auto grad_other = std::make_shared<Tensor>(ot_dims, DataType::kFLOAT32);
  grad_input->Fill(0.0);
  grad_other->Fill(0.0);
  if (b_size == 0 || m == 0 || n == 0) {
    return {grad_input, grad_other};
  }

  const auto *in_ptr = static_cast<const float *>(input->DataPtr());
  const auto *ot_ptr = static_cast<const float *>(other->DataPtr());
  const auto *go_ptr = static_cast<const float *>(grad_output->DataPtr());
  auto *gi_ptr = static_cast<float *>(grad_input->DataPtr());
  auto *gt_ptr = static_cast<float *>(grad_other->DataPtr());
  for (int64_t b = 0; b < b_size; ++b) {
    const float *in_b = in_ptr + b * m;
    const float *ot_b = ot_ptr + b * n;
    const float *go_b = go_ptr + b * m * n;
    float *gi_b = gi_ptr + b * m;
    float *gt_b = gt_ptr + b * n;
    for (int64_t i = 0; i < m; ++i) {
      float acc = 0.0f;
      for (int64_t j = 0; j < n; ++j) {
        const float g = go_b[i * n + j];
        acc += g * ot_b[j];
        gt_b[j] += g * in_b[i];
      }
      gi_b[i] = acc;
    }
  }
  return {grad_input, grad_other};
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_OUTER_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_OUTER_KERNEL(OuterForward)
REGISTER_CPU_OUTER_KERNEL(OuterBackward)

#undef REGISTER_CPU_OUTER_KERNEL
