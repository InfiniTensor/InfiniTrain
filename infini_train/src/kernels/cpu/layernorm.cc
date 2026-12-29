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
#include "infini_train/include/utils/strided_feedback.h"

#include "infini_train/src/kernels/common/strided_helper.h"

namespace infini_train::kernels::cpu {
std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
LayerNormForward(const std::shared_ptr<Tensor> &input_in,
                 const std::shared_ptr<Tensor> &weight_in,
                 const std::shared_ptr<Tensor> &bias_in, const float eps) {
  /*
      x: [bs, seq_len, embed_dim]
      -> LayerNorm (w: [embed_dim], b: [embed_dim])
      -> o: [bs, seq_len, embed_dim]
  */
  // TODO(dcj): LayerNorm shall support arbitrary dimensions, not just 3D
  // tensors.
  CHECK_EQ(input_in->Dims().size(), 3);
  CHECK_LE(input_in->Dims()[2], weight_in->Dims()[0]);
  CHECK_LE(input_in->Dims()[2], bias_in->Dims()[0]);

  std::shared_ptr<Tensor> input = input_in;
  std::shared_ptr<Tensor> weight = weight_in;
  std::shared_ptr<Tensor> bias = bias_in;
  const bool has_strided = !input->IsContiguous() || !weight->IsContiguous() ||
                           !bias->IsContiguous();
  if (has_strided && utils::StridedForceFallback()) {
    input = strided::EnsureContiguousWithFeedback(input, "CpuLayerNormForward",
                                                  "force_contiguous_fallback");
    weight = strided::EnsureContiguousWithFeedback(
        weight, "CpuLayerNormForward", "force_contiguous_fallback");
    bias = strided::EnsureContiguousWithFeedback(bias, "CpuLayerNormForward",
                                                 "force_contiguous_fallback");
  } else if (has_strided) {
    utils::StridedFeedback::Instance().RecordHit(
        "CpuLayerNormForward", input->Dims(), input->Strides());
  }

  const int batch_size = input->Dims()[0];
  const int max_seqlen = input->Dims()[1];
  const int embed_dim = input->Dims()[2];
  const auto &in_strides = input->Strides();
  const int64_t in_s0 = in_strides[0];
  const int64_t in_s1 = in_strides[1];
  const int64_t in_s2 = in_strides[2];
  const int64_t w_s0 = weight->Strides()[0];
  const int64_t b_s0 = bias->Strides()[0];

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

  for (int b = 0; b < batch_size; ++b) {
    for (int t = 0; t < max_seqlen; ++t) {
      const int64_t base = b * in_s0 + t * in_s1;
      float m = 0.0f;
      for (int i = 0; i < embed_dim; ++i) {
        m += in_ptr[base + i * in_s2];
      }
      m = m / embed_dim;

      float v = 0.0f;
      for (int i = 0; i < embed_dim; ++i) {
        const float xshift = in_ptr[base + i * in_s2] - m;
        v += xshift * xshift;
      }
      v = v / embed_dim;

      const float s = 1.0f / sqrtf(v + eps);

      for (int i = 0; i < embed_dim; ++i) {
        const float n = s * (in_ptr[base + i * in_s2] - m);
        const float o = n * w_ptr[i * w_s0] + b_ptr[i * b_s0];
        out_ptr[b * max_seqlen * embed_dim + t * embed_dim + i] = o;
      }
      mean_ptr[b * max_seqlen + t] = m;
      rstd_ptr[b * max_seqlen + t] = s;
    }
  }

  return {output, mean, rstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
LayerNormBackward(const std::shared_ptr<Tensor> &input_in,
                  const std::shared_ptr<Tensor> &weight_in,
                  const std::shared_ptr<Tensor> &bias_in,
                  const std::shared_ptr<Tensor> &mean_in,
                  const std::shared_ptr<Tensor> &rstd_in,
                  const std::shared_ptr<Tensor> &grad_output_in) {
  CHECK_EQ(input_in->Dims().size(), 3);
  CHECK_LE(input_in->Dims()[2], weight_in->Dims()[0]);
  CHECK_LE(input_in->Dims()[2], bias_in->Dims()[0]);
  CHECK_NE(mean_in, nullptr);
  CHECK_NE(rstd_in, nullptr);

  std::shared_ptr<Tensor> input = input_in;
  std::shared_ptr<Tensor> weight = weight_in;
  std::shared_ptr<Tensor> bias = bias_in;
  std::shared_ptr<Tensor> mean = mean_in;
  std::shared_ptr<Tensor> rstd = rstd_in;
  std::shared_ptr<Tensor> grad_output = grad_output_in;
  const bool has_strided = !input->IsContiguous() || !weight->IsContiguous() ||
                           !bias->IsContiguous() || !mean->IsContiguous() ||
                           !rstd->IsContiguous() ||
                           !grad_output->IsContiguous();
  if (has_strided && utils::StridedForceFallback()) {
    input = strided::EnsureContiguousWithFeedback(input, "CpuLayerNormBackward",
                                                  "force_contiguous_fallback");
    weight = strided::EnsureContiguousWithFeedback(
        weight, "CpuLayerNormBackward", "force_contiguous_fallback");
    bias = strided::EnsureContiguousWithFeedback(bias, "CpuLayerNormBackward",
                                                 "force_contiguous_fallback");
    mean = strided::EnsureContiguousWithFeedback(mean, "CpuLayerNormBackward",
                                                 "force_contiguous_fallback");
    rstd = strided::EnsureContiguousWithFeedback(rstd, "CpuLayerNormBackward",
                                                 "force_contiguous_fallback");
    grad_output = strided::EnsureContiguousWithFeedback(
        grad_output, "CpuLayerNormBackward", "force_contiguous_fallback");
  } else if (has_strided) {
    utils::StridedFeedback::Instance().RecordHit(
        "CpuLayerNormBackward", input->Dims(), input->Strides());
  }

  const int batch_size = input->Dims()[0];
  const int max_seqlen = input->Dims()[1];
  const int embed_dim = input->Dims()[2];
  const auto &in_strides = input->Strides();
  const auto &go_strides = grad_output->Strides();
  const auto &m_strides = mean->Strides();
  const auto &r_strides = rstd->Strides();
  const int64_t in_s0 = in_strides[0];
  const int64_t in_s1 = in_strides[1];
  const int64_t in_s2 = in_strides[2];
  const int64_t go_s0 = go_strides[0];
  const int64_t go_s1 = go_strides[1];
  const int64_t go_s2 = go_strides[2];
  const int64_t w_s0 = weight->Strides()[0];
  const int64_t m_s0 = m_strides[0], m_s1 = m_strides[1];
  const int64_t r_s0 = r_strides[0], r_s1 = r_strides[1];

  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  auto grad_weight =
      std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32);
  auto grad_bias = std::make_shared<Tensor>(bias->Dims(), DataType::kFLOAT32);

  grad_input->Fill(0.0);
  grad_weight->Fill(0.0);
  grad_bias->Fill(0.0);

  const auto *in_ptr = static_cast<const float *>(input->DataPtr());
  const auto *w_ptr = static_cast<const float *>(weight->DataPtr());
  const auto *m_ptr = static_cast<const float *>(mean->DataPtr());
  const auto *r_ptr = static_cast<const float *>(rstd->DataPtr());
  const auto *go_ptr = static_cast<const float *>(grad_output->DataPtr());
  auto *gi_ptr = static_cast<float *>(grad_input->DataPtr());
  auto *gw_ptr = static_cast<float *>(grad_weight->DataPtr());
  auto *gb_ptr = static_cast<float *>(grad_bias->DataPtr());

  for (int b = 0; b < batch_size; ++b) {
    for (int t = 0; t < max_seqlen; ++t) {
      const int64_t in_base = b * in_s0 + t * in_s1;
      const int64_t go_base = b * go_s0 + t * go_s1;
      const float mean_bt = m_ptr[b * m_s0 + t * m_s1];
      const float rstd_bt = r_ptr[b * r_s0 + t * r_s1];

      float dnorm_mean = 0.0f;
      float dnorm_norm_mean = 0.0f;
      for (int i = 0; i < embed_dim; ++i) {
        const float norm_bti =
            (in_ptr[in_base + i * in_s2] - mean_bt) * rstd_bt;
        const float dnorm_i = w_ptr[i * w_s0] * go_ptr[go_base + i * go_s2];
        dnorm_mean += dnorm_i;
        dnorm_norm_mean += dnorm_i * norm_bti;
      }
      dnorm_mean = dnorm_mean / embed_dim;
      dnorm_norm_mean = dnorm_norm_mean / embed_dim;

      for (int i = 0; i < embed_dim; ++i) {
        const float norm_bti =
            (in_ptr[in_base + i * in_s2] - mean_bt) * rstd_bt;
        const float go_val = go_ptr[go_base + i * go_s2];
        const float dnorm_i = w_ptr[i * w_s0] * go_val;
        gb_ptr[i] += go_val;
        gw_ptr[i] += norm_bti * go_val;
        float dval = dnorm_i - dnorm_mean - norm_bti * dnorm_norm_mean;
        dval *= rstd_bt;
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
