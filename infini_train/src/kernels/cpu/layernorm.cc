#include <stdint.h>

#include <cmath>
#include <functional>
#include <memory>
#include <numeric>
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
  const auto &dims = input->Dims();
  CHECK_GE(dims.size(), 2u);
  const int64_t embed_dim = dims.back();
  CHECK_LE(embed_dim, weight->Dims()[0]);
  CHECK_LE(embed_dim, bias->Dims()[0]);
  std::vector<int64_t> leading_dims(dims.begin(), dims.end() - 1);
  const int64_t num_tokens =
      std::accumulate(leading_dims.begin(), leading_dims.end(), int64_t{1},
                      std::multiplies<int64_t>{});

  auto output = std::make_shared<Tensor>(dims, DataType::kFLOAT32);
  auto mean = std::make_shared<Tensor>(leading_dims, DataType::kFLOAT32);
  auto rstd = std::make_shared<Tensor>(leading_dims, DataType::kFLOAT32);
  if (num_tokens == 0 || embed_dim == 0) {
    return {output, mean, rstd};
  }
  mean->Fill(0.0);
  rstd->Fill(0.0);

  const auto *in_ptr = static_cast<const float *>(input->DataPtr());
  const auto *w_ptr = static_cast<const float *>(weight->DataPtr());
  const auto *b_ptr = static_cast<const float *>(bias->DataPtr());
  auto *out_ptr = static_cast<float *>(output->DataPtr());
  auto *mean_ptr = static_cast<float *>(mean->DataPtr());
  auto *rstd_ptr = static_cast<float *>(rstd->DataPtr());

  for (int64_t tok = 0; tok < num_tokens; ++tok) {
    const int64_t base = tok * embed_dim;
    float m = 0.0f;
    for (int64_t i = 0; i < embed_dim; ++i) {
      m += in_ptr[base + i];
    }
    m /= static_cast<float>(embed_dim);

    float v = 0.0f;
    for (int64_t i = 0; i < embed_dim; ++i) {
      const float xshift = in_ptr[base + i] - m;
      v += xshift * xshift;
    }
    v /= static_cast<float>(embed_dim);

    const float s = 1.0f / sqrtf(v + eps);
    for (int64_t i = 0; i < embed_dim; ++i) {
      const float n = s * (in_ptr[base + i] - m);
      out_ptr[base + i] = n * w_ptr[i] + b_ptr[i];
    }
    mean_ptr[tok] = m;
    rstd_ptr[tok] = s;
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
  const auto &dims = input->Dims();
  CHECK_GE(dims.size(), 2u);
  const int64_t embed_dim = dims.back();
  CHECK_LE(embed_dim, weight->Dims()[0]);
  CHECK_LE(embed_dim, bias->Dims()[0]);
  CHECK_NE(mean, nullptr);
  CHECK_NE(rstd, nullptr);
  std::vector<int64_t> leading_dims(dims.begin(), dims.end() - 1);
  CHECK(mean->Dims() == leading_dims);
  CHECK(rstd->Dims() == leading_dims);
  const int64_t num_tokens =
      std::accumulate(leading_dims.begin(), leading_dims.end(), int64_t{1},
                      std::multiplies<int64_t>{});

  auto grad_input = std::make_shared<Tensor>(dims, DataType::kFLOAT32);
  auto grad_weight =
      std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32);
  auto grad_bias = std::make_shared<Tensor>(bias->Dims(), DataType::kFLOAT32);

  grad_input->Fill(0.0);
  grad_weight->Fill(0.0);
  grad_bias->Fill(0.0);
  if (num_tokens == 0 || embed_dim == 0) {
    return {grad_input, grad_weight, grad_bias};
  }

  const auto *in_ptr = static_cast<const float *>(input->DataPtr());
  const auto *w_ptr = static_cast<const float *>(weight->DataPtr());
  const auto *m_ptr = static_cast<const float *>(mean->DataPtr());
  const auto *r_ptr = static_cast<const float *>(rstd->DataPtr());
  const auto *go_ptr = static_cast<const float *>(grad_output->DataPtr());
  auto *gi_ptr = static_cast<float *>(grad_input->DataPtr());
  auto *gw_ptr = static_cast<float *>(grad_weight->DataPtr());
  auto *gb_ptr = static_cast<float *>(grad_bias->DataPtr());

  for (int64_t tok = 0; tok < num_tokens; ++tok) {
    const int64_t base = tok * embed_dim;
    const float mean_tok = m_ptr[tok];
    const float rstd_tok = r_ptr[tok];

    float dnorm_mean = 0.0f;
    float dnorm_norm_mean = 0.0f;
    for (int64_t i = 0; i < embed_dim; ++i) {
      const float norm_i = (in_ptr[base + i] - mean_tok) * rstd_tok;
      const float dnorm_i = w_ptr[i] * go_ptr[base + i];
      dnorm_mean += dnorm_i;
      dnorm_norm_mean += dnorm_i * norm_i;
    }
    dnorm_mean /= static_cast<float>(embed_dim);
    dnorm_norm_mean /= static_cast<float>(embed_dim);

    for (int64_t i = 0; i < embed_dim; ++i) {
      const float go_val = go_ptr[base + i];
      const float norm_i = (in_ptr[base + i] - mean_tok) * rstd_tok;
      const float dnorm_i = w_ptr[i] * go_val;
      gb_ptr[i] += go_val;
      gw_ptr[i] += norm_i * go_val;
      gi_ptr[base + i] +=
          (dnorm_i - dnorm_mean - norm_i * dnorm_norm_mean) * rstd_tok;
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
