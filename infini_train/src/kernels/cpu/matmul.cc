#include <stdint.h>

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/matrix.h"
#include "infini_train/src/kernels/output.h"
#include "infini_train/src/matrix_layout.h"

namespace infini_train::kernels::cpu {
namespace {
// Preserve the scalar FP32 accumulation order. Batched operands are still
// compact here, while a single matrix may have a padded row or column.
void Matmul(const matrix::Product &p, Tensor &output) {
  if (!output.NumElements()) return;
  const auto &l = p.left;
  const auto &r = p.right;
  const int64_t m = p.transpose_left ? l.cols : l.rows;
  const int64_t k = p.transpose_left ? l.rows : l.cols;
  const int64_t n = p.transpose_right ? r.rows : r.cols;
  const auto li = p.transpose_left ? l.col_stride : l.row_stride;
  const auto lk = p.transpose_left ? l.row_stride : l.col_stride;
  const auto rk = p.transpose_right ? r.col_stride : r.row_stride;
  const auto rj = p.transpose_right ? r.row_stride : r.col_stride;
  const auto *a = static_cast<const float *>(l.data);
  const auto *b = static_cast<const float *>(r.data);
  WriteOutput(output, [&](void *ptr) {
    auto *dst = static_cast<float *>(ptr);
    for (int64_t batch = 0; batch < p.batches; ++batch) {
      for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
          float acc = 0.0f;
          for (int64_t h = 0; h < k; ++h)
            acc += a[batch * m * k + i * li + h * lk] *
                   b[batch * k * n + h * rk + j * rj];
          *dst++ = acc;
        }
      }
    }
  });
}
}  // namespace

REGISTER_KERNEL(Device::DeviceType::kCPU, MatmulForward,
                matrix::MatmulForward<Matmul>)
REGISTER_KERNEL(Device::DeviceType::kCPU, MatmulBackwardInput,
                matrix::MatmulBackwardInput<Matmul>)
REGISTER_KERNEL(Device::DeviceType::kCPU, MatmulBackwardOther,
                matrix::MatmulBackwardOther<Matmul>)
}  // namespace infini_train::kernels::cpu
