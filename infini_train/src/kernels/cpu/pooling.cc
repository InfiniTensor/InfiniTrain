#include <cstddef>
#include <memory>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/pooling_geometry.h"

namespace infini_train::kernels::cpu {

std::shared_ptr<Tensor> MaxPool2dForward(std::shared_ptr<Tensor> input,
                                         pooling::Geometry geometry) {
  const auto dims = pooling::OutputDims(input->Dims(), geometry);
  auto output =
      std::make_shared<Tensor>(dims, DataType::kFLOAT32, input->GetDevice());
  const auto *x = static_cast<const float *>(input->DataPtr());
  auto *y = static_cast<float *>(output->DataPtr());
  for (std::size_t i = 0; i < output->NumElements(); ++i) {
    y[i] = x[pooling::MaxIndex(x, i, dims[2], dims[3], geometry)];
  }
  return output;
}

std::shared_ptr<Tensor> MaxPool2dBackward(std::shared_ptr<Tensor> input,
                                          std::shared_ptr<Tensor> grad,
                                          pooling::Geometry geometry) {
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32,
                                         input->GetDevice());
  output->Fill(0.0f);
  const auto *x = static_cast<const float *>(input->DataPtr());
  const auto *dy = static_cast<const float *>(grad->DataPtr());
  auto *dx = static_cast<float *>(output->DataPtr());
  const auto &dims = grad->Dims();
  for (std::size_t i = 0; i < grad->NumElements(); ++i) {
    dx[pooling::MaxIndex(x, i, dims[2], dims[3], geometry)] += dy[i];
  }
  return output;
}

}  // namespace infini_train::kernels::cpu

REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, MaxPool2dForward,
                infini_train::kernels::cpu::MaxPool2dForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, MaxPool2dBackward,
                infini_train::kernels::cpu::MaxPool2dBackward)
