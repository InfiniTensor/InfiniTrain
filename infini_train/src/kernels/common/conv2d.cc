#include "infini_train/src/kernels/common/conv2d.h"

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
Conv2dGeometry::Conv2dGeometry(const std::shared_ptr<Tensor> &input,
                               const std::shared_ptr<Tensor> &weight,
                               std::array<int64_t, 2> stride,
                               std::array<int64_t, 2> padding,
                               int64_t group_count) {
  CHECK(input != nullptr);
  CHECK(weight != nullptr);
  CHECK_EQ(input->Dims().size(), 4);
  CHECK_EQ(weight->Dims().size(), 4);
  CHECK(input->Dtype() == DataType::kFLOAT32 ||
        (input->GetDevice().type() == Device::DeviceType::kCUDA &&
         input->Dtype() == DataType::kBFLOAT16));
  CHECK(weight->Dtype() == input->Dtype());
  CHECK(weight->GetDevice() == input->GetDevice());
  CHECK(input->IsContiguous());
  CHECK(weight->IsContiguous());
  for (int axis = 0; axis < 4; ++axis) {
    CHECK_GT(input->Dims()[axis], 0);
    CHECK_GT(weight->Dims()[axis], 0);
  }
  CHECK_GT(group_count, 0);
  for (int axis = 0; axis < 2; ++axis) {
    CHECK_GT(stride[axis], 0);
    CHECK_GE(padding[axis], 0);
    CHECK_LE(padding[axis], std::numeric_limits<int>::max());
  }
  batch = input->Dims()[0];
  in_channels = input->Dims()[1];
  height = input->Dims()[2];
  width = input->Dims()[3];
  out_channels = weight->Dims()[0];
  kernel_h = weight->Dims()[2];
  kernel_w = weight->Dims()[3];
  stride_h = stride[0];
  stride_w = stride[1];
  pad_h = padding[0];
  pad_w = padding[1];
  groups = group_count;
  CHECK_EQ(in_channels % groups, 0);
  CHECK_EQ(out_channels % groups, 0);
  channels_per_group = in_channels / groups;
  outputs_per_group = out_channels / groups;
  CHECK_EQ(weight->Dims()[1], channels_per_group);
  CHECK_GE(height + 2 * pad_h, kernel_h);
  CHECK_GE(width + 2 * pad_w, kernel_w);
  output_h = (height + 2 * pad_h - kernel_h) / stride_h + 1;
  output_w = (width + 2 * pad_w - kernel_w) / stride_w + 1;
  CHECK_LE(output_h, std::numeric_limits<int>::max() / output_w);
  spatial = output_h * output_w;
  CHECK_LE(batch, std::numeric_limits<int>::max() / spatial);
  columns = batch * spatial;
  receptive = weight->NumElements() / out_channels;
  CHECK_LE(receptive, std::numeric_limits<int>::max());
  CHECK_LE(out_channels, std::numeric_limits<int>::max());
}

std::vector<int64_t> Conv2dGeometry::OutputDims() const {
  return {batch, out_channels, output_h, output_w};
}

void ValidateConv2dBias(const std::shared_ptr<Tensor> &input,
                        const std::shared_ptr<Tensor> &bias, int64_t channels) {
  if (bias) {
    CHECK(bias->Dtype() == input->Dtype());
    CHECK(bias->GetDevice() == input->GetDevice());
    CHECK(bias->IsContiguous());
    CHECK(bias->Dims() == std::vector<int64_t>{channels});
  }
}

void ValidateConv2dGradient(const std::shared_ptr<Tensor> &input,
                            const std::shared_ptr<Tensor> &gradient,
                            const Conv2dGeometry &geometry) {
  CHECK(gradient != nullptr);
  CHECK(gradient->Dtype() == input->Dtype());
  CHECK(gradient->GetDevice() == input->GetDevice());
  CHECK(gradient->IsContiguous());
  CHECK(gradient->Dims() == geometry.OutputDims());
}
}  // namespace infini_train::kernels
