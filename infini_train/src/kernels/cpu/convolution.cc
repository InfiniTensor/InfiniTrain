#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "Eigen/Dense"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/conv2d.h"

namespace infini_train::kernels::cpu {
namespace {
using Matrix =
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using ConstMatrixMap = Eigen::Map<const Matrix>;
using MatrixMap = Eigen::Map<Matrix>;

std::shared_ptr<Tensor> MakeColumns(const std::shared_ptr<Tensor> &input,
                                    const Conv2dGeometry &s) {
  auto columns = std::make_shared<Tensor>(
      std::vector<int64_t>{s.groups, s.receptive, s.columns},
      DataType::kFLOAT32);
  const auto *source = static_cast<const float *>(input->DataPtr());
  auto *destination = static_cast<float *>(columns->DataPtr());
  for (int64_t group = 0; group < s.groups; ++group) {
    for (int64_t row = 0; row < s.receptive; ++row) {
      const int64_t channel =
          group * s.channels_per_group + row / (s.kernel_h * s.kernel_w);
      const int64_t kh = row / s.kernel_w % s.kernel_h;
      const int64_t kw = row % s.kernel_w;
      for (int64_t column = 0; column < s.columns; ++column) {
        const int64_t batch = column / s.spatial;
        const int64_t ih =
            column % s.spatial / s.output_w * s.stride_h - s.pad_h + kh;
        const int64_t iw = column % s.output_w * s.stride_w - s.pad_w + kw;
        const int64_t index = (group * s.receptive + row) * s.columns + column;
        destination[index] =
            ih >= 0 && ih < s.height && iw >= 0 && iw < s.width
                ? source[((batch * s.in_channels + channel) * s.height + ih) *
                             s.width +
                         iw]
                : 0.0f;
      }
    }
  }
  return columns;
}

std::shared_ptr<Tensor> PackOutput(const std::shared_ptr<Tensor> &output,
                                   const Conv2dGeometry &s) {
  auto packed = std::make_shared<Tensor>(
      std::vector<int64_t>{s.out_channels, s.columns}, DataType::kFLOAT32);
  const auto *source = static_cast<const float *>(output->DataPtr());
  auto *destination = static_cast<float *>(packed->DataPtr());
  for (int64_t batch = 0; batch < s.batch; ++batch) {
    for (int64_t channel = 0; channel < s.out_channels; ++channel) {
      for (int64_t position = 0; position < s.spatial; ++position) {
        destination[channel * s.columns + batch * s.spatial + position] =
            source[(batch * s.out_channels + channel) * s.spatial + position];
      }
    }
  }
  return packed;
}
}  // namespace

std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      std::array<int64_t, 2> stride,
                                      std::array<int64_t, 2> padding,
                                      int64_t groups) {
  const Conv2dGeometry s(input, weight, stride, padding, groups);
  ValidateConv2dBias(input, bias, s.out_channels);
  const auto columns = MakeColumns(input, s);
  auto packed = std::make_shared<Tensor>(
      std::vector<int64_t>{s.out_channels, s.columns}, DataType::kFLOAT32);
  const auto *weights = static_cast<const float *>(weight->DataPtr());
  const auto *patches = static_cast<const float *>(columns->DataPtr());
  auto *products = static_cast<float *>(packed->DataPtr());
  for (int64_t group = 0; group < groups; ++group) {
    ConstMatrixMap weights_map(
        weights + group * s.outputs_per_group * s.receptive,
        s.outputs_per_group, s.receptive);
    ConstMatrixMap columns_map(patches + group * s.receptive * s.columns,
                               s.receptive, s.columns);
    MatrixMap output_map(products + group * s.outputs_per_group * s.columns,
                         s.outputs_per_group, s.columns);
    output_map.noalias() = weights_map * columns_map;
  }
  auto output = std::make_shared<Tensor>(s.OutputDims(), DataType::kFLOAT32);
  auto *result = static_cast<float *>(output->DataPtr());
  const auto *bias_data =
      bias ? static_cast<const float *>(bias->DataPtr()) : nullptr;
  for (int64_t batch = 0; batch < s.batch; ++batch) {
    for (int64_t channel = 0; channel < s.out_channels; ++channel) {
      for (int64_t position = 0; position < s.spatial; ++position) {
        result[(batch * s.out_channels + channel) * s.spatial + position] =
            products[channel * s.columns + batch * s.spatial + position] +
            (bias_data ? bias_data[channel] : 0.0f);
      }
    }
  }
  return output;
}

std::vector<std::shared_ptr<Tensor>> Conv2dBackward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output, std::array<int64_t, 2> stride,
    std::array<int64_t, 2> padding, int64_t groups,
    std::array<bool, 3> requested) {
  const Conv2dGeometry s(input, weight, stride, padding, groups);
  ValidateConv2dGradient(input, grad_output, s);
  const auto packed = PackOutput(grad_output, s);
  const auto *gradients = static_cast<const float *>(packed->DataPtr());
  std::vector<std::shared_ptr<Tensor>> result(3);
  if (requested[0]) {
    auto grad_columns = std::make_shared<Tensor>(
        std::vector<int64_t>{s.groups, s.receptive, s.columns},
        DataType::kFLOAT32);
    auto *column_data = static_cast<float *>(grad_columns->DataPtr());
    const auto *weight_data = static_cast<const float *>(weight->DataPtr());
    for (int64_t group = 0; group < groups; ++group) {
      ConstMatrixMap weights_map(
          weight_data + group * s.outputs_per_group * s.receptive,
          s.outputs_per_group, s.receptive);
      ConstMatrixMap gradients_map(
          gradients + group * s.outputs_per_group * s.columns,
          s.outputs_per_group, s.columns);
      MatrixMap columns_map(column_data + group * s.receptive * s.columns,
                            s.receptive, s.columns);
      columns_map.noalias() = weights_map.transpose() * gradients_map;
    }
    auto grad_input =
        std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
    grad_input->Fill(0.0f);
    auto *destination = static_cast<float *>(grad_input->DataPtr());
    for (int64_t group = 0; group < groups; ++group) {
      for (int64_t row = 0; row < s.receptive; ++row) {
        const int64_t channel =
            group * s.channels_per_group + row / (s.kernel_h * s.kernel_w);
        const int64_t kh = row / s.kernel_w % s.kernel_h;
        const int64_t kw = row % s.kernel_w;
        for (int64_t column = 0; column < s.columns; ++column) {
          const int64_t batch = column / s.spatial;
          const int64_t ih =
              column % s.spatial / s.output_w * s.stride_h - s.pad_h + kh;
          const int64_t iw = column % s.output_w * s.stride_w - s.pad_w + kw;
          if (ih >= 0 && ih < s.height && iw >= 0 && iw < s.width) {
            destination[((batch * s.in_channels + channel) * s.height + ih) *
                            s.width +
                        iw] +=
                column_data[(group * s.receptive + row) * s.columns + column];
          }
        }
      }
    }
    result[0] = grad_input;
  }
  if (requested[1]) {
    const auto columns = MakeColumns(input, s);
    const auto *column_data = static_cast<const float *>(columns->DataPtr());
    auto grad_weight =
        std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32);
    auto *destination = static_cast<float *>(grad_weight->DataPtr());
    for (int64_t group = 0; group < groups; ++group) {
      ConstMatrixMap gradients_map(
          gradients + group * s.outputs_per_group * s.columns,
          s.outputs_per_group, s.columns);
      ConstMatrixMap columns_map(column_data + group * s.receptive * s.columns,
                                 s.receptive, s.columns);
      MatrixMap weights_map(
          destination + group * s.outputs_per_group * s.receptive,
          s.outputs_per_group, s.receptive);
      weights_map.noalias() = gradients_map * columns_map.transpose();
    }
    result[1] = grad_weight;
  }
  if (requested[2]) {
    auto grad_bias = std::make_shared<Tensor>(
        std::vector<int64_t>{s.out_channels}, DataType::kFLOAT32);
    auto *destination = static_cast<float *>(grad_bias->DataPtr());
    ConstMatrixMap gradients_map(gradients, s.out_channels, s.columns);
    Eigen::Map<Eigen::VectorXf>(destination, s.out_channels) =
        gradients_map.rowwise().sum();
    result[2] = grad_bias;
  }
  return result;
}
}  // namespace infini_train::kernels::cpu

REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, Conv2dForward,
                infini_train::kernels::cpu::Conv2dForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, Conv2dBackward,
                infini_train::kernels::cpu::Conv2dBackward)
