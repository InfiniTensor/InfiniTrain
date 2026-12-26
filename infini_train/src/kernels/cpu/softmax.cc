#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {
// Every row excludes one axis. A dense output also supplies the logical
// index of the first element, which can be mapped into any input layout.
template <typename Visit>
void ForSoftmaxRows(const Tensor &dense, int64_t dim, Visit visit) {
  if (dense.NumElements() == 0) return;
  const int64_t width = dense.Dims()[dim];
  const int64_t inner = dense.Strides()[dim];
  const int64_t total = dense.NumElements();
  for (int64_t outer = 0; outer < total; outer += width * inner) {
    for (int64_t i = 0; i < inner; ++i) visit(outer + i, width, inner);
  }
}
}  // namespace

std::shared_ptr<Tensor> SoftmaxForward(const std::shared_ptr<Tensor> &input,
                                       int64_t dim) {
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  dim = layout::NormalizeDim(dim, input->Dims().size());
  const float *src = static_cast<const float *>(input->DataPtr());
  float *dst = static_cast<float *>(output->DataPtr());
  const bool dense = input->IsContiguous();
  const int64_t step = input->Strides()[dim];
  ForSoftmaxRows(*output, dim, [&](int64_t row, int64_t width, int64_t inner) {
    const int64_t base = dense ? row : input->ElementOffset(row);
    float maximum = src[base];
    for (int64_t j = 1; j < width; ++j)
      maximum = std::max(maximum, src[base + j * step]);
    float sum = 0;
    for (int64_t j = 0; j < width; ++j) {
      dst[row + j * inner] = std::exp(src[base + j * step] - maximum);
      sum += dst[row + j * inner];
    }
    for (int64_t j = 0; j < width; ++j) dst[row + j * inner] /= sum;
  });
  return output;
}

std::shared_ptr<Tensor> SoftmaxBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &output, int64_t dim) {
  CHECK(grad_output->Dims() == output->Dims());
  dim = layout::NormalizeDim(dim, output->Dims().size());
  auto result = std::make_shared<Tensor>(output->Dims(), output->Dtype(),
                                         output->GetDevice());
  const float *dy = static_cast<const float *>(grad_output->DataPtr());
  const float *y = static_cast<const float *>(output->DataPtr());
  float *dx = static_cast<float *>(result->DataPtr());
  const bool dense = output->IsContiguous() && grad_output->IsContiguous();
  const int64_t y_step = output->Strides()[dim];
  const int64_t dy_step = grad_output->Strides()[dim];
  ForSoftmaxRows(*result, dim, [&](int64_t row, int64_t width, int64_t inner) {
    const int64_t y_base = dense ? row : output->ElementOffset(row);
    const int64_t dy_base = dense ? row : grad_output->ElementOffset(row);
    float dot = 0;
    for (int64_t j = 0; j < width; ++j)
      dot += y[y_base + j * y_step] * dy[dy_base + j * dy_step];
    for (int64_t j = 0; j < width; ++j)
      dx[row + j * inner] =
          y[y_base + j * y_step] * (dy[dy_base + j * dy_step] - dot);
  });
  return result;
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_SOFTMAX_KERNEL(kernel_name)           \
  REGISTER_KERNEL_WITH_CAPABILITIES(                       \
      infini_train::Device::DeviceType::kCPU, kernel_name, \
      infini_train::kernels::cpu::kernel_name, true, true)

REGISTER_CPU_SOFTMAX_KERNEL(SoftmaxForward)
REGISTER_CPU_SOFTMAX_KERNEL(SoftmaxBackward)

#undef REGISTER_CPU_SOFTMAX_KERNEL
