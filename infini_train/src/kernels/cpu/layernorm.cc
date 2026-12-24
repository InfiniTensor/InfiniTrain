#include <stdint.h>

#include <cmath>
#include <memory>
#include <tuple>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
LayerNormForward(const std::shared_ptr<Tensor> &input,
                 const std::shared_ptr<Tensor> &weight,
                 const std::shared_ptr<Tensor> &bias, const float eps) {
  /*
      x: [bs, seq_len, embed_dim]
      -> LayerNorm (w: [embed_dim], b: [embed_dim])
      -> o: [bs, seq_len, embed_dim]
  */
  // TODO(dcj): LayerNorm shall support arbitrary dimensions, not just 3D
  // tensors.
  CHECK_EQ(input->Dims().size(), 3);
  CHECK_LE(input->Dims()[2], weight->Dims()[0]);
  CHECK_LE(input->Dims()[2], bias->Dims()[0]);

  const int64_t batch_size = input->Dims()[0];
  const int64_t max_seqlen = input->Dims()[1];
  const int64_t embed_dim = input->Dims()[2];

  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{batch_size, max_seqlen, embed_dim},
      DataType::kFLOAT32);
  auto mean = std::make_shared<Tensor>(
      std::vector<int64_t>{batch_size, max_seqlen}, DataType::kFLOAT32);
  auto rstd = std::make_shared<Tensor>(
      std::vector<int64_t>{batch_size, max_seqlen}, DataType::kFLOAT32);
  mean->Fill(0.0);
  rstd->Fill(0.0);

  if (batch_size == 0 || max_seqlen == 0 || embed_dim == 0) {
    return {output, mean, rstd};
  }

  const float *in_ptr = static_cast<const float *>(input->DataPtr());
  const float *w_ptr = static_cast<const float *>(weight->DataPtr());
  const float *b_ptr = static_cast<const float *>(bias->DataPtr());
  float *out_ptr = static_cast<float *>(output->DataPtr());
  float *mean_ptr = static_cast<float *>(mean->DataPtr());
  float *rstd_ptr = static_cast<float *>(rstd->DataPtr());

  const auto &in_s = input->Strides();
  const int64_t s0 = in_s[0];
  const int64_t s1 = in_s[1];
  const int64_t s2 = in_s[2];
  const int64_t ws = weight->Strides()[0];
  const int64_t bs = bias->Strides()[0];

  for (int64_t b = 0; b < batch_size; ++b) {
    for (int64_t t = 0; t < max_seqlen; ++t) {
      const int64_t base = b * s0 + t * s1;
      float m = 0.0f;
      for (int64_t i = 0; i < embed_dim; ++i) {
        m += in_ptr[base + i * s2];
      }
      m = m / static_cast<float>(embed_dim);

      float v = 0.0f;
      for (int64_t i = 0; i < embed_dim; ++i) {
        float xshift = in_ptr[base + i * s2] - m;
        v += xshift * xshift;
      }
      v = v / static_cast<float>(embed_dim);

      float s = 1.0f / sqrtf(v + eps);

      const int64_t out_base = (b * max_seqlen + t) * embed_dim;
      for (int64_t i = 0; i < embed_dim; ++i) {
        float n = s * (in_ptr[base + i * s2] - m);
        float o = n * w_ptr[i * ws] + b_ptr[i * bs];
        out_ptr[out_base + i] = o;
      }
      mean_ptr[b * max_seqlen + t] = m;
      rstd_ptr[b * max_seqlen + t] = s;
    }
  }

  return {output, mean, rstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
LayerNormBackward(const std::shared_ptr<Tensor> &input,
                  const std::shared_ptr<Tensor> &weight,
                  const std::shared_ptr<Tensor> &bias,
                  const std::shared_ptr<Tensor> &mean,
                  const std::shared_ptr<Tensor> &rstd,
                  const std::shared_ptr<Tensor> &grad_output) {
  CHECK_EQ(input->Dims().size(), 3);
  CHECK_LE(input->Dims()[2], weight->Dims()[0]);
  CHECK_LE(input->Dims()[2], bias->Dims()[0]);
  CHECK_NE(mean, nullptr);
  CHECK_NE(rstd, nullptr);

  const int64_t batch_size = input->Dims()[0];
  const int64_t max_seqlen = input->Dims()[1];
  const int64_t embed_dim = input->Dims()[2];

  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  auto grad_weight =
      std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32);
  auto grad_bias = std::make_shared<Tensor>(bias->Dims(), DataType::kFLOAT32);

  grad_input->Fill(0.0);
  grad_weight->Fill(0.0);
  grad_bias->Fill(0.0);

  if (batch_size == 0 || max_seqlen == 0 || embed_dim == 0) {
    return {grad_input, grad_weight, grad_bias};
  }

  const float *in_ptr = static_cast<const float *>(input->DataPtr());
  const float *w_ptr = static_cast<const float *>(weight->DataPtr());
  const float *mean_ptr = static_cast<const float *>(mean->DataPtr());
  const float *rstd_ptr = static_cast<const float *>(rstd->DataPtr());
  const float *go_ptr = static_cast<const float *>(grad_output->DataPtr());
  float *gi_ptr = static_cast<float *>(grad_input->DataPtr());
  float *gw_ptr = static_cast<float *>(grad_weight->DataPtr());
  float *gb_ptr = static_cast<float *>(grad_bias->DataPtr());

  const auto &in_s = input->Strides();
  const auto &go_s = grad_output->Strides();
  const auto &m_s = mean->Strides();
  const auto &r_s = rstd->Strides();
  const int64_t ws = weight->Strides()[0];

  for (int64_t b = 0; b < batch_size; ++b) {
    for (int64_t t = 0; t < max_seqlen; ++t) {
      const int64_t in_base = b * in_s[0] + t * in_s[1];
      const int64_t go_base = b * go_s[0] + t * go_s[1];
      const int64_t out_base = (b * max_seqlen + t) * embed_dim;
      const float mean_bt = mean_ptr[b * m_s[0] + t * m_s[1]];
      const float rstd_bt = rstd_ptr[b * r_s[0] + t * r_s[1]];

      float dnorm_mean = 0.0f;
      float dnorm_norm_mean = 0.0f;
      for (int64_t i = 0; i < embed_dim; ++i) {
        const float norm_bti = (in_ptr[in_base + i * in_s[2]] - mean_bt) * rstd_bt;
        const float dnorm_i = w_ptr[i * ws] * go_ptr[go_base + i * go_s[2]];
        dnorm_mean += dnorm_i;
        dnorm_norm_mean += dnorm_i * norm_bti;
      }
      dnorm_mean = dnorm_mean / static_cast<float>(embed_dim);
      dnorm_norm_mean = dnorm_norm_mean / static_cast<float>(embed_dim);

      for (int64_t i = 0; i < embed_dim; ++i) {
        const float go_val = go_ptr[go_base + i * go_s[2]];
        const float norm_bti = (in_ptr[in_base + i * in_s[2]] - mean_bt) * rstd_bt;
        const float dnorm_i = w_ptr[i * ws] * go_val;
        gb_ptr[i] += go_val;
        gw_ptr[i] += norm_bti * go_val;
        float dval = dnorm_i - dnorm_mean - norm_bti * dnorm_norm_mean;
        dval *= rstd_bt;
        gi_ptr[out_base + i] += dval;
      }
    }
  }
  return {grad_input, grad_weight, grad_bias};
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_LAYERNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_LAYERNORM_KERNEL(LayerNormForward)
REGISTER_CPU_LAYERNORM_KERNEL(LayerNormBackward)

#undef REGISTER_CPU_LAYERNORM_KERNEL
