#include <cstddef>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

void RotatePairs(Tensor *input, Tensor *freqs, Tensor *output, bool interleaved,
                 bool inverse) {
  const auto &dims = input->Dims();
  const size_t time = dims[1], heads = dims[2], width = dims[3];
  const auto *x = static_cast<const float *>(input->DataPtr());
  const auto *table = static_cast<const float *>(freqs->DataPtr());
  auto *out = static_cast<float *>(output->DataPtr());
  const auto &pitch = input->Strides();
  for (size_t row = 0; row < input->NumElements() / width; ++row) {
    const size_t t = (row / heads) % time;
    const size_t origin = (row / heads / time) * pitch[0] + t * pitch[1] +
                          (row % heads) * pitch[2];
    for (size_t i = 0; i < width / 2; ++i) {
      const size_t left = interleaved ? 2 * i : i;
      const size_t right = left + (interleaved ? 1 : width / 2);
      const float a = x[origin + left * pitch[3]];
      const float b = x[origin + right * pitch[3]];
      const float c = table[t * width + 2 * i];
      const float s = table[t * width + 2 * i + 1] * (inverse ? -1.0f : 1.0f);
      out[row * width + left] = a * c - b * s;
      out[row * width + right] = a * s + b * c;
    }
  }
}
}  // namespace infini_train::kernels::cpu

REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, RotatePairs,
                infini_train::kernels::cpu::RotatePairs)
