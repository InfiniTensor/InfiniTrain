#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <ostream>
#include <tuple>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {
struct PoolShape {
  int64_t n, c, h, w, oh, ow, k, stride, padding;
};

PoolShape MakePoolShape(const std::vector<int64_t> &dims, int64_t kernel,
                        int64_t stride, int64_t padding) {
  CHECK_EQ(dims.size(), 4);
  PoolShape s;
  s.n = dims[0];
  s.c = dims[1];
  s.h = dims[2];
  s.w = dims[3];
  s.k = kernel;
  s.stride = stride;
  s.padding = padding;
  s.oh = (s.h + 2 * padding - kernel) / stride + 1;
  s.ow = (s.w + 2 * padding - kernel) / stride + 1;
  CHECK_GT(s.oh, 0);
  CHECK_GT(s.ow, 0);
  return s;
}
}  // namespace

std::shared_ptr<Tensor> ReluForward(const std::shared_ptr<Tensor> &input) {
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32,
                                         input->GetDevice());
  const float *x = static_cast<const float *>(input->DataPtr());
  float *y = static_cast<float *>(output->DataPtr());
  const int64_t numel = input->NumElements();
#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t i = 0; i < numel; ++i) {
    y[i] = x[i] > 0.0f ? x[i] : 0.0f;
  }
  return output;
}

std::shared_ptr<Tensor> ReluBackward(const std::shared_ptr<Tensor> &grad_output,
                                     const std::shared_ptr<Tensor> &input) {
  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32,
                                             input->GetDevice());
  const float *x = static_cast<const float *>(input->DataPtr());
  const float *dy = static_cast<const float *>(grad_output->DataPtr());
  float *dx = static_cast<float *>(grad_input->DataPtr());
  const int64_t numel = input->NumElements();
#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t i = 0; i < numel; ++i) {
    dx[i] = x[i] > 0.0f ? dy[i] : 0.0f;
  }
  return grad_input;
}

std::shared_ptr<Tensor> Relu6Forward(const std::shared_ptr<Tensor> &input) {
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32,
                                         input->GetDevice());
  const float *x = static_cast<const float *>(input->DataPtr());
  float *y = static_cast<float *>(output->DataPtr());
  const int64_t numel = input->NumElements();
#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t i = 0; i < numel; ++i) {
    y[i] = std::min(6.0f, std::max(0.0f, x[i]));
  }
  return output;
}

std::shared_ptr<Tensor> Relu6Backward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input) {
  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32,
                                             input->GetDevice());
  const float *x = static_cast<const float *>(input->DataPtr());
  const float *dy = static_cast<const float *>(grad_output->DataPtr());
  float *dx = static_cast<float *>(grad_input->DataPtr());
  const int64_t numel = input->NumElements();
#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t i = 0; i < numel; ++i) {
    dx[i] = x[i] > 0.0f && x[i] < 6.0f ? dy[i] : 0.0f;
  }
  return grad_input;
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MaxPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t kernel, int64_t stride,
    int64_t padding) {
  const auto s = MakePoolShape(input->Dims(), kernel, stride, padding);
  const std::vector<int64_t> out_dims = {s.n, s.c, s.oh, s.ow};
  auto output = std::make_shared<Tensor>(out_dims, DataType::kFLOAT32,
                                         input->GetDevice());
  auto indices =
      std::make_shared<Tensor>(out_dims, DataType::kINT64, input->GetDevice());
  const float *x = static_cast<const float *>(input->DataPtr());
  float *y = static_cast<float *>(output->DataPtr());
  int64_t *idx = static_cast<int64_t *>(indices->DataPtr());

  for (int64_t n = 0; n < s.n; ++n) {
    for (int64_t c = 0; c < s.c; ++c) {
      const float *plane = x + (n * s.c + c) * s.h * s.w;
      for (int64_t oh = 0; oh < s.oh; ++oh) {
        for (int64_t ow = 0; ow < s.ow; ++ow) {
          float best = -std::numeric_limits<float>::infinity();
          int64_t best_idx = -1;
          for (int64_t r = 0; r < s.k; ++r) {
            const int64_t ih = oh * s.stride - s.padding + r;
            if (ih < 0 || ih >= s.h) {
              continue;
            }
            for (int64_t q = 0; q < s.k; ++q) {
              const int64_t iw = ow * s.stride - s.padding + q;
              if (iw < 0 || iw >= s.w) {
                continue;
              }
              const float value = plane[ih * s.w + iw];
              if (best_idx < 0 || value > best) {
                best = value;
                best_idx = (n * s.c + c) * s.h * s.w + ih * s.w + iw;
              }
            }
          }
          CHECK_GE(best_idx, 0) << "empty pooling window";
          const int64_t out_offset = ((n * s.c + c) * s.oh + oh) * s.ow + ow;
          y[out_offset] = best;
          idx[out_offset] = best_idx;
        }
      }
    }
  }
  return {output, indices};
}

std::shared_ptr<Tensor> MaxPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &indices,
    const std::vector<int64_t> &input_dims, int64_t kernel) {
  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32,
                                             grad_output->GetDevice());
  grad_input->Fill(0.0f);
  const float *dy = static_cast<const float *>(grad_output->DataPtr());
  const int64_t *idx = static_cast<const int64_t *>(indices->DataPtr());
  float *dx = static_cast<float *>(grad_input->DataPtr());
  const int64_t numel = grad_output->NumElements();
  for (int64_t i = 0; i < numel; ++i) {
    dx[idx[i]] += dy[i];
  }
  return grad_input;
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_VISION_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_VISION_KERNEL(ReluForward);
REGISTER_CPU_VISION_KERNEL(ReluBackward);
REGISTER_CPU_VISION_KERNEL(Relu6Forward);
REGISTER_CPU_VISION_KERNEL(Relu6Backward);
REGISTER_CPU_VISION_KERNEL(MaxPool2dForward);
REGISTER_CPU_VISION_KERNEL(MaxPool2dBackward);

#undef REGISTER_CPU_VISION_KERNEL
