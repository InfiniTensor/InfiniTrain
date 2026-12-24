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

  const int batch_size = input->Dims()[0];
  const int max_seqlen = input->Dims()[1];
  const int embed_dim = input->Dims()[2];

  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{batch_size, max_seqlen, embed_dim},
      DataType::kFLOAT32);
  auto mean = std::make_shared<Tensor>(
      std::vector<int64_t>{batch_size, max_seqlen}, DataType::kFLOAT32);
  auto rstd = std::make_shared<Tensor>(
      std::vector<int64_t>{batch_size, max_seqlen}, DataType::kFLOAT32);
  mean->Fill(0.0);
  rstd->Fill(0.0);

  const auto *in_ptr = static_cast<const float *>(input->DataPtr());
  const auto *w_ptr = static_cast<const float *>(weight->DataPtr());
  const auto *b_ptr = static_cast<const float *>(bias->DataPtr());
  auto *out_ptr = static_cast<float *>(output->DataPtr());
  auto *mean_ptr = static_cast<float *>(mean->DataPtr());
  auto *rstd_ptr = static_cast<float *>(rstd->DataPtr());

  const auto &in_strides = input->Strides();
  const int64_t in_s0 = in_strides[0];
  const int64_t in_s1 = in_strides[1];
  const int64_t in_s2 = in_strides[2];
  const int64_t w_s = weight->Strides()[0];
  const int64_t b_s = bias->Strides()[0];

  for (int b = 0; b < batch_size; ++b) {
    for (int t = 0; t < max_seqlen; ++t) {
      const int64_t row_base = b * in_s0 + t * in_s1;
      float m = 0.0f;
      for (int i = 0; i < embed_dim; ++i) {
        m += in_ptr[row_base + i * in_s2];
      }
      m = m / embed_dim;

      float v = 0.0f;
      for (int i = 0; i < embed_dim; ++i) {
        float xshift = in_ptr[row_base + i * in_s2] - m;
        v += xshift * xshift;
      }
      v = v / embed_dim;

      float s = 1.0f / sqrtf(v + eps);

      for (int i = 0; i < embed_dim; ++i) {
        float n = (s * (in_ptr[row_base + i * in_s2] - m));  // normalize
        float o = n * w_ptr[i * w_s] + b_ptr[i * b_s];       // scale and shift
        out_ptr[b * max_seqlen * embed_dim + t * embed_dim + i] = o;  // write
      }
      // cache the mean and rstd for the backward pass later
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

  const int batch_size = input->Dims()[0];
  const int max_seqlen = input->Dims()[1];
  const int embed_dim = input->Dims()[2];

  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  auto grad_weight =
      std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32);
  auto grad_bias = std::make_shared<Tensor>(bias->Dims(), DataType::kFLOAT32);

  grad_input->Fill(0.0);
  grad_weight->Fill(0.0);
  grad_bias->Fill(0.0);

  const auto *in_ptr = static_cast<const float *>(input->DataPtr());
  const auto *w_ptr = static_cast<const float *>(weight->DataPtr());
  const auto *g_ptr = static_cast<const float *>(grad_output->DataPtr());
  const auto *mean_ptr = static_cast<const float *>(mean->DataPtr());
  const auto *rstd_ptr = static_cast<const float *>(rstd->DataPtr());
  auto *gi_ptr = static_cast<float *>(grad_input->DataPtr());
  auto *gw_ptr = static_cast<float *>(grad_weight->DataPtr());
  auto *gb_ptr = static_cast<float *>(grad_bias->DataPtr());

  const auto &in_strides = input->Strides();
  const auto &g_strides = grad_output->Strides();
  const auto &m_strides = mean->Strides();
  const auto &r_strides = rstd->Strides();
  const int64_t in_s0 = in_strides[0], in_s1 = in_strides[1],
                in_s2 = in_strides[2];
  const int64_t g_s0 = g_strides[0], g_s1 = g_strides[1], g_s2 = g_strides[2];
  const int64_t w_s = weight->Strides()[0];
  const int64_t m_s0 = m_strides[0], m_s1 = m_strides[1];
  const int64_t r_s0 = r_strides[0], r_s1 = r_strides[1];

  for (int b = 0; b < batch_size; ++b) {
    for (int t = 0; t < max_seqlen; ++t) {
      float mean_bt = mean_ptr[b * m_s0 + t * m_s1];
      float rstd_bt = rstd_ptr[b * r_s0 + t * r_s1];
      const int64_t in_base = b * in_s0 + t * in_s1;
      const int64_t g_base = b * g_s0 + t * g_s1;

      // first: two reduce operations
      float dnorm_mean = 0.0f;
      float dnorm_norm_mean = 0.0f;
      for (int i = 0; i < embed_dim; ++i) {
        float norm_bti = (in_ptr[in_base + i * in_s2] - mean_bt) * rstd_bt;
        float dnorm_i = w_ptr[i * w_s] * g_ptr[g_base + i * g_s2];
        dnorm_mean += dnorm_i;
        dnorm_norm_mean += dnorm_i * norm_bti;
      }
      dnorm_mean = dnorm_mean / embed_dim;
      dnorm_norm_mean = dnorm_norm_mean / embed_dim;

      // now iterate again and accumulate all the gradients
      for (int i = 0; i < embed_dim; ++i) {
        float g_val = g_ptr[g_base + i * g_s2];
        float norm_bti = (in_ptr[in_base + i * in_s2] - mean_bt) * rstd_bt;
        float dnorm_i = w_ptr[i * w_s] * g_val;
        // gradient contribution to bias
        gb_ptr[i] += g_val;
        // gradient contribution to weight
        gw_ptr[i] += norm_bti * g_val;
        // gradient contribution to input
        float dval = 0.0f;
        dval += dnorm_i;                     // term 1
        dval -= dnorm_mean;                  // term 2
        dval -= norm_bti * dnorm_norm_mean;  // term 3
        dval *= rstd_bt;                     // final scale
        gi_ptr[b * max_seqlen * embed_dim + t * embed_dim + i] += dval;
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
