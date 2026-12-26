#include <stdint.h>

#include <algorithm>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

std::shared_ptr<Tensor> ReLUForward(const std::shared_ptr<Tensor> &input) {
  CHECK_EQ(static_cast<int>(input->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  const float *x = static_cast<const float *>(input->DataPtr());
  float *y = static_cast<float *>(output->DataPtr());
  const int64_t numel = static_cast<int64_t>(input->NumElements());

#pragma omp parallel for
  for (int64_t i = 0; i < numel; ++i) {
    y[i] = x[i] > 0.0f ? x[i] : 0.0f;
  }
  return output;
}

std::shared_ptr<Tensor> ReLUBackward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK_EQ(static_cast<int>(input->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  const float *x = static_cast<const float *>(input->DataPtr());
  const float *dy = static_cast<const float *>(grad_output->DataPtr());
  float *dx = static_cast<float *>(grad_input->DataPtr());
  const int64_t numel = static_cast<int64_t>(input->NumElements());

#pragma omp parallel for
  for (int64_t i = 0; i < numel; ++i) {
    dx[i] = x[i] > 0.0f ? dy[i] : 0.0f;
  }
  return grad_input;
}

std::shared_ptr<Tensor> ReLU6Forward(const std::shared_ptr<Tensor> &input) {
  CHECK_EQ(static_cast<int>(input->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  const float *x = static_cast<const float *>(input->DataPtr());
  float *y = static_cast<float *>(output->DataPtr());
  const int64_t numel = static_cast<int64_t>(input->NumElements());

#pragma omp parallel for
  for (int64_t i = 0; i < numel; ++i) {
    y[i] = std::min(std::max(x[i], 0.0f), 6.0f);
  }
  return output;
}

std::shared_ptr<Tensor> ReLU6Backward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK_EQ(static_cast<int>(input->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  const float *x = static_cast<const float *>(input->DataPtr());
  const float *dy = static_cast<const float *>(grad_output->DataPtr());
  float *dx = static_cast<float *>(grad_input->DataPtr());
  const int64_t numel = static_cast<int64_t>(input->NumElements());

#pragma omp parallel for
  for (int64_t i = 0; i < numel; ++i) {
    dx[i] = (x[i] > 0.0f && x[i] < 6.0f) ? dy[i] : 0.0f;
  }
  return grad_input;
}

std::shared_ptr<Tensor> AddReLUForward(const std::shared_ptr<Tensor> &a,
                                       const std::shared_ptr<Tensor> &b) {
  CHECK_EQ(static_cast<int>(a->Dtype()), static_cast<int>(DataType::kFLOAT32));
  CHECK_EQ(static_cast<int>(b->Dtype()), static_cast<int>(DataType::kFLOAT32));
  CHECK(a->Dims() == b->Dims());
  auto output = std::make_shared<Tensor>(a->Dims(), DataType::kFLOAT32);
  const float *ap = static_cast<const float *>(a->DataPtr());
  const float *bp = static_cast<const float *>(b->DataPtr());
  float *y = static_cast<float *>(output->DataPtr());
  const int64_t numel = static_cast<int64_t>(a->NumElements());

#pragma omp parallel for
  for (int64_t i = 0; i < numel; ++i) {
    const float s = ap[i] + bp[i];
    y[i] = s > 0.0f ? s : 0.0f;
  }
  return output;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_ACTIVATION_KERNEL(kernel_name)                    \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_ACTIVATION_KERNEL(ReLUForward)
REGISTER_CPU_ACTIVATION_KERNEL(ReLUBackward)
REGISTER_CPU_ACTIVATION_KERNEL(ReLU6Forward)
REGISTER_CPU_ACTIVATION_KERNEL(ReLU6Backward)
REGISTER_CPU_ACTIVATION_KERNEL(AddReLUForward)

#undef REGISTER_CPU_ACTIVATION_KERNEL
