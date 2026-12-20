#include "infini_train/src/kernels/layernorm.h"

#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/layout_dispatch.h"

namespace infini_train::kernels::cpu {
NormTriple LayerNormForward(const NormTensor &input, const NormTensor &weight,
                            const NormTensor &bias, float eps) {
  LayoutPlan plan("LayerNorm");
  auto [x, w, b] = PrepareLayerNorm(plan, input, weight, bias);
  const auto &dims = x->Dims();
  const int64_t h = dims[2];
  const std::vector<int64_t> rows{dims[0], dims[1]};
  auto output = std::make_shared<Tensor>(dims, DataType::kFLOAT32);
  auto mean = std::make_shared<Tensor>(rows, DataType::kFLOAT32);
  auto rstd = std::make_shared<Tensor>(rows, DataType::kFLOAT32);
  LayoutRead rx(*x), rw(*w), rb(*b);
  auto write_y = output->BeginWrite();
  auto write_m = mean->BeginWrite();
  auto write_s = rstd->BeginWrite();
  const auto *xp = static_cast<const float *>(rx.Data());
  const auto *wp = static_cast<const float *>(rw.Data());
  const auto *bp = static_cast<const float *>(rb.Data());
  auto *y = static_cast<float *>(write_y.MutableDataPtr());
  auto *m = static_cast<float *>(write_m.MutableDataPtr());
  auto *s = static_cast<float *>(write_s.MutableDataPtr());
  const auto &xs = x->Strides();
  const auto ws = w->Strides()[0], bs = b->Strides()[0];
  for (int64_t r = 0; r < dims[0] * dims[1]; ++r) {
    const auto *row = xp + (r / dims[1]) * xs[0] + (r % dims[1]) * xs[1];
    double sum = 0;
    for (int64_t j = 0; j < h; ++j) sum += row[j * xs[2]];
    m[r] = sum / h;
    double variance = 0;
    for (int64_t j = 0; j < h; ++j) {
      const double d = row[j * xs[2]] - m[r];
      variance += d * d;
    }
    s[r] = 1 / std::sqrt(variance / h + eps);
    for (int64_t j = 0; j < h; ++j) {
      const float z = (row[j * xs[2]] - m[r]) * s[r];
      y[r * h + j] = z * wp[j * ws] + bp[j * bs];
    }
  }
  plan.Output(*output);
  plan.Output(*mean);
  plan.Output(*rstd);
  return {output, mean, rstd};
}

NormTriple LayerNormBackward(const NormTensor &input, const NormTensor &weight,
                             const NormTensor &bias, const NormTensor &mean,
                             const NormTensor &rstd,
                             const NormTensor &grad_output) {
  LayoutPlan plan("LayerNorm", true);
  auto [x, w, dy] = PrepareLayerNormBackward(plan, input, weight, bias, mean,
                                             rstd, grad_output);
  const auto &dims = x->Dims();
  const int64_t h = dims[2];
  auto grad_input = std::make_shared<Tensor>(dims, DataType::kFLOAT32);
  auto grad_weight = std::make_shared<Tensor>(w->Dims(), DataType::kFLOAT32);
  auto grad_bias = std::make_shared<Tensor>(bias->Dims(), DataType::kFLOAT32);
  LayoutRead rx(*x), rw(*w), rg(*dy), rm(*mean), rs(*rstd);
  auto write_x = grad_input->BeginWrite();
  auto write_w = grad_weight->BeginWrite();
  auto write_b = grad_bias->BeginWrite();
  const auto *xp = static_cast<const float *>(rx.Data());
  const auto *wp = static_cast<const float *>(rw.Data());
  const auto *gp = static_cast<const float *>(rg.Data());
  const auto *m = static_cast<const float *>(rm.Data());
  const auto *s = static_cast<const float *>(rs.Data());
  auto *dx = static_cast<float *>(write_x.MutableDataPtr());
  auto *dw = static_cast<float *>(write_w.MutableDataPtr());
  auto *db = static_cast<float *>(write_b.MutableDataPtr());
  std::fill_n(dw, h, 0.f);
  std::fill_n(db, h, 0.f);
  const auto &xs = x->Strides();
  const auto &gs = dy->Strides();
  const auto ws = w->Strides()[0];
  for (int64_t r = 0; r < dims[0] * dims[1]; ++r) {
    const auto *row = xp + (r / dims[1]) * xs[0] + (r % dims[1]) * xs[1];
    const auto *g = gp + (r / dims[1]) * gs[0] + (r % dims[1]) * gs[1];
    double sum = 0, dot = 0;
    for (int64_t j = 0; j < h; ++j) {
      const float z = (row[j * xs[2]] - m[r]) * s[r];
      const float grad = g[j * gs[2]];
      const float dz = wp[j * ws] * grad;
      sum += dz;
      dot += dz * z;
      dw[j] += grad * z;
      db[j] += grad;
    }
    for (int64_t j = 0; j < h; ++j) {
      const float z = (row[j * xs[2]] - m[r]) * s[r];
      const float dz = wp[j * ws] * g[j * gs[2]];
      dx[r * h + j] = s[r] * (dz - (sum + z * dot) / h);
    }
  }
  plan.Output(*grad_input);
  plan.Output(*grad_weight);
  plan.Output(*grad_bias);
  return {grad_input, grad_weight, grad_bias};
}
}  // namespace infini_train::kernels::cpu
#define REGISTER_CPU_LAYERNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_LAYERNORM_KERNEL(LayerNormForward)
REGISTER_CPU_LAYERNORM_KERNEL(LayerNormBackward)

#undef REGISTER_CPU_LAYERNORM_KERNEL
