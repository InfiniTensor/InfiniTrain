#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace infini_train {
class Tensor;
}

namespace infini_train::kernels {
struct Pool2dGeometry {
  Pool2dGeometry(const std::vector<int64_t> &input_dims,
                 std::array<int64_t, 2> output_size);
  Pool2dGeometry(const std::vector<int64_t> &input_dims,
                 std::array<int64_t, 2> kernel_size,
                 std::array<int64_t, 2> stride, std::array<int64_t, 2> padding);
  std::vector<int64_t> OutputDims() const;

  int64_t batch;
  int64_t channels;
  int64_t height;
  int64_t width;
  int64_t output_h;
  int64_t output_w;
  int64_t kernel_h = 0;
  int64_t kernel_w = 0;
  int64_t stride_h = 0;
  int64_t stride_w = 0;
  int64_t pad_h = 0;
  int64_t pad_w = 0;
};

void ValidatePoolTensor(const std::shared_ptr<Tensor> &tensor);
void ValidatePoolGradient(const std::shared_ptr<Tensor> &gradient,
                          const std::shared_ptr<Tensor> &indices);
}  // namespace infini_train::kernels
