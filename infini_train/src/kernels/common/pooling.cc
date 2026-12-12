#include "infini_train/src/kernels/common/pooling.h"

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels {
Pool2dGeometry::Pool2dGeometry(const std::vector<int64_t> &input_dims,
                               std::array<int64_t, 2> output_size) {
  CHECK_EQ(input_dims.size(), 4);
  for (const auto dim : input_dims) {
    CHECK_GT(dim, 0);
    CHECK_LE(dim, std::numeric_limits<int>::max());
  }
  CHECK_GT(output_size[0], 0);
  CHECK_GT(output_size[1], 0);
  CHECK_LE(output_size[0], std::numeric_limits<int>::max());
  CHECK_LE(output_size[1], std::numeric_limits<int>::max());
  batch = input_dims[0];
  channels = input_dims[1];
  height = input_dims[2];
  width = input_dims[3];
  output_h = output_size[0];
  output_w = output_size[1];
}

Pool2dGeometry::Pool2dGeometry(const std::vector<int64_t> &input_dims,
                               std::array<int64_t, 2> kernel_size,
                               std::array<int64_t, 2> stride,
                               std::array<int64_t, 2> padding)
    : Pool2dGeometry(input_dims, {1, 1}) {
  for (int axis = 0; axis < 2; ++axis) {
    CHECK_GT(kernel_size[axis], 0);
    CHECK_GT(stride[axis], 0);
    CHECK_GE(padding[axis], 0);
    CHECK_LE(kernel_size[axis], std::numeric_limits<int>::max());
    CHECK_LE(padding[axis], kernel_size[axis] / 2);
    CHECK_GE(input_dims[axis + 2] + 2 * padding[axis], kernel_size[axis]);
  }
  kernel_h = kernel_size[0];
  kernel_w = kernel_size[1];
  stride_h = stride[0];
  stride_w = stride[1];
  pad_h = padding[0];
  pad_w = padding[1];
  output_h = (height + 2 * pad_h - kernel_h) / stride_h + 1;
  output_w = (width + 2 * pad_w - kernel_w) / stride_w + 1;
}

std::vector<int64_t> Pool2dGeometry::OutputDims() const {
  return {batch, channels, output_h, output_w};
}

void ValidatePoolTensor(const std::shared_ptr<Tensor> &tensor) {
  CHECK(tensor != nullptr);
  CHECK(tensor->Dtype() == DataType::kFLOAT32 ||
        (tensor->GetDevice().type() == Device::DeviceType::kCUDA &&
         tensor->Dtype() == DataType::kBFLOAT16));
  CHECK(tensor->IsContiguous());
  CHECK_EQ(tensor->Dims().size(), 4);
}

void ValidatePoolGradient(const std::shared_ptr<Tensor> &gradient,
                          const std::shared_ptr<Tensor> &indices) {
  ValidatePoolTensor(gradient);
  CHECK(indices != nullptr);
  CHECK(indices->Dtype() == DataType::kINT64);
  CHECK(indices->GetDevice() == gradient->GetDevice());
  CHECK(indices->Dims() == gradient->Dims());
  CHECK(indices->IsContiguous());
}
}  // namespace infini_train::kernels
