#include <cmath>
#include <cstdint>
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
namespace {

int64_t ComputeOuterOffset(int64_t token_idx, const std::vector<int64_t> &dims,
                           const std::vector<int64_t> &strides) {
  int64_t offset = 0;
  int64_t rem = token_idx;
  for (int64_t d = static_cast<int64_t>(dims.size()) - 2; d >= 0; --d) {
    const int64_t coord = rem % dims[d];
    rem /= dims[d];
    offset += coord * strides[d];
  }
  return offset;
}

}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
LayerNormForward(const std::shared_ptr<Tensor> &input,
                 const std::shared_ptr<Tensor> &weight,
                 const std::shared_ptr<Tensor> &bias, const float eps) {
  /*
      x: [*, embed_dim] (rank >= 2)
      -> LayerNorm (w: [embed_dim], b: [embed_dim])
      -> o: [*, embed_dim], mean: [*], rstd: [*]
  */
  const auto &dims = input->Dims();
  CHECK_GE(dims.size(), 2);
  const int64_t embed_dim = dims.back();
  CHECK_LE(embed_dim, weight->Dims()[0]);
  CHECK_LE(embed_dim, bias->Dims()[0]);

  std::vector<int64_t> outer_dims(dims.begin(), dims.end() - 1);
  const int64_t num_tokens = std::accumulate(
      outer_dims.begin(), outer_dims.end(), int64_t{1}, std::multiplies<>());

  auto output = std::make_shared<Tensor>(dims, DataType::kFLOAT32);
  auto mean = std::make_shared<Tensor>(outer_dims, DataType::kFLOAT32);
  auto rstd = std::make_shared<Tensor>(outer_dims, DataType::kFLOAT32);
  mean->Fill(0.0);
  rstd->Fill(0.0);

  if (num_tokens == 0 || embed_dim == 0) {
    return {output, mean, rstd};
  }

  const auto &in_strides = input->Strides();
  const int64_t in_inner_stride = in_strides.back();
  const int64_t w_stride = weight->Strides()[0];
  const int64_t b_stride = bias->Strides()[0];

  const float *in_ptr = static_cast<const float *>(input->DataPtr());
  const float *w_ptr = static_cast<const float *>(weight->DataPtr());
  const float *b_ptr = static_cast<const float *>(bias->DataPtr());
  float *out_ptr = static_cast<float *>(output->DataPtr());
  float *mean_ptr = static_cast<float *>(mean->DataPtr());
  float *rstd_ptr = static_cast<float *>(rstd->DataPtr());

  for (int64_t t = 0; t < num_tokens; ++t) {
    const int64_t in_base = ComputeOuterOffset(t, dims, in_strides);
    const int64_t out_base = t * embed_dim;

    float m = 0.0f;
    for (int64_t i = 0; i < embed_dim; ++i) {
      m += in_ptr[in_base + i * in_inner_stride];
    }
    m = m / static_cast<float>(embed_dim);

    float v = 0.0f;
    for (int64_t i = 0; i < embed_dim; ++i) {
      float xshift = in_ptr[in_base + i * in_inner_stride] - m;
      v += xshift * xshift;
    }
    v = v / static_cast<float>(embed_dim);

    float s = 1.0f / std::sqrt(v + eps);

    for (int64_t i = 0; i < embed_dim; ++i) {
      float n = s * (in_ptr[in_base + i * in_inner_stride] - m);
      float o = n * w_ptr[i * w_stride] + b_ptr[i * b_stride];
      out_ptr[out_base + i] = o;
    }
    mean_ptr[t] = m;
    rstd_ptr[t] = s;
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
  CHECK_GE(dims.size(), 2);
  const int64_t embed_dim = dims.back();
  CHECK_LE(embed_dim, weight->Dims()[0]);
  CHECK_LE(embed_dim, bias->Dims()[0]);
  CHECK_NE(mean, nullptr);
  CHECK_NE(rstd, nullptr);

  const int64_t num_tokens = std::accumulate(dims.begin(), dims.end() - 1,
                                             int64_t{1}, std::multiplies<>());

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

  const auto &in_strides = input->Strides();
  const auto &go_strides = grad_output->Strides();
  const int64_t in_inner_stride = in_strides.back();
  const int64_t go_inner_stride = go_strides.back();
  const int64_t w_stride = weight->Strides()[0];

  const float *in_ptr = static_cast<const float *>(input->DataPtr());
  const float *w_ptr = static_cast<const float *>(weight->DataPtr());
  const float *go_ptr = static_cast<const float *>(grad_output->DataPtr());
  const float *mean_ptr = static_cast<const float *>(mean->DataPtr());
  const float *rstd_ptr = static_cast<const float *>(rstd->DataPtr());
  float *gi_ptr = static_cast<float *>(grad_input->DataPtr());
  float *gw_ptr = static_cast<float *>(grad_weight->DataPtr());
  float *gb_ptr = static_cast<float *>(grad_bias->DataPtr());

  for (int64_t t = 0; t < num_tokens; ++t) {
    const int64_t in_base = ComputeOuterOffset(t, dims, in_strides);
    const int64_t go_base = ComputeOuterOffset(t, dims, go_strides);
    const int64_t gi_base = t * embed_dim;
    const float mean_t = mean_ptr[t];
    const float rstd_t = rstd_ptr[t];

    float dnorm_mean = 0.0f;
    float dnorm_norm_mean = 0.0f;
    for (int64_t i = 0; i < embed_dim; ++i) {
      float norm_i = (in_ptr[in_base + i * in_inner_stride] - mean_t) * rstd_t;
      float dnorm_i =
          w_ptr[i * w_stride] * go_ptr[go_base + i * go_inner_stride];
      dnorm_mean += dnorm_i;
      dnorm_norm_mean += dnorm_i * norm_i;
    }
    dnorm_mean = dnorm_mean / static_cast<float>(embed_dim);
    dnorm_norm_mean = dnorm_norm_mean / static_cast<float>(embed_dim);

    for (int64_t i = 0; i < embed_dim; ++i) {
      float go_val = go_ptr[go_base + i * go_inner_stride];
      float norm_i = (in_ptr[in_base + i * in_inner_stride] - mean_t) * rstd_t;
      float dnorm_i = w_ptr[i * w_stride] * go_val;

      gb_ptr[i] += go_val;
      gw_ptr[i] += norm_i * go_val;

      float dval = (dnorm_i - dnorm_mean - norm_i * dnorm_norm_mean) * rstd_t;
      gi_ptr[gi_base + i] += dval;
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
