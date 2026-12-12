#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace infini_train {
class Tensor;
}

namespace infini_train::kernels {
// Columns use [groups, input_channels_per_group * kernel_area,
// batch * output_height * output_width] so each group needs one GEMM.
struct Conv2dGeometry {
  Conv2dGeometry(const std::shared_ptr<Tensor> &input,
                 const std::shared_ptr<Tensor> &weight,
                 std::array<int64_t, 2> stride, std::array<int64_t, 2> padding,
                 int64_t group_count);
  std::vector<int64_t> OutputDims() const;

  int64_t batch;
  int64_t in_channels;
  int64_t out_channels;
  int64_t height;
  int64_t width;
  int64_t kernel_h;
  int64_t kernel_w;
  int64_t stride_h;
  int64_t stride_w;
  int64_t pad_h;
  int64_t pad_w;
  int64_t groups;
  int64_t channels_per_group;
  int64_t outputs_per_group;
  int64_t output_h;
  int64_t output_w;
  int64_t spatial;
  int64_t columns;
  int64_t receptive;
};

void ValidateConv2dBias(const std::shared_ptr<Tensor> &input,
                        const std::shared_ptr<Tensor> &bias, int64_t channels);
void ValidateConv2dGradient(const std::shared_ptr<Tensor> &input,
                            const std::shared_ptr<Tensor> &gradient,
                            const Conv2dGeometry &geometry);
}  // namespace infini_train::kernels
