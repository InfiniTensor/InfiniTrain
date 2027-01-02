#include <stdint.h>

#include <cmath>
#include <memory>
#include <tuple>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {

void RecordNative(const char *op, const Tensor &layout_source) {
  auto &feedback = feedback::StrideFeedback::Instance();
  if (!feedback.enabled()) {
    return;
  }
  feedback.Record(op, feedback::StrideSupport::kNative,
                  "native strided layernorm",
                  feedback::DescribeLayout(layout_source));
}

}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
LayerNormForward(const std::shared_ptr<Tensor> &input,
                 const std::shared_ptr<Tensor> &weight,
                 const std::shared_ptr<Tensor> &bias, const float eps) {
  CHECK_EQ(input->Dims().size(), 3);
  CHECK_EQ(weight->Dims().size(), 1);
  CHECK_EQ(bias->Dims().size(), 1);
  CHECK_LE(input->Dims()[2], weight->Dims()[0]);
  CHECK_LE(input->Dims()[2], bias->Dims()[0]);

  const int64_t batch_size = input->Dims()[0];
  const int64_t max_seqlen = input->Dims()[1];
  const int64_t embed_dim = input->Dims()[2];

  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{batch_size, max_seqlen, embed_dim},
      DataType::kFLOAT32, input->GetDevice());
  auto mean =
      std::make_shared<Tensor>(std::vector<int64_t>{batch_size, max_seqlen},
                               DataType::kFLOAT32, input->GetDevice());
  auto rstd =
      std::make_shared<Tensor>(std::vector<int64_t>{batch_size, max_seqlen},
                               DataType::kFLOAT32, input->GetDevice());

  const auto &in_strides = input->Strides();
  const auto &w_strides = weight->Strides();
  const auto &b_strides = bias->Strides();
  const float *in_data = static_cast<const float *>(input->DataPtr());
  const float *w_data = static_cast<const float *>(weight->DataPtr());
  const float *b_data = static_cast<const float *>(bias->DataPtr());
  float *out_data = static_cast<float *>(output->DataPtr());
  float *mean_data = static_cast<float *>(mean->DataPtr());
  float *rstd_data = static_cast<float *>(rstd->DataPtr());

  for (int64_t b = 0; b < batch_size; ++b) {
    for (int64_t t = 0; t < max_seqlen; ++t) {
      const int64_t token_base = b * in_strides[0] + t * in_strides[1];
      float m = 0.0f;
      for (int64_t i = 0; i < embed_dim; ++i) {
        m += in_data[token_base + i * in_strides[2]];
      }
      m /= static_cast<float>(embed_dim);

      float v = 0.0f;
      for (int64_t i = 0; i < embed_dim; ++i) {
        const float xshift = in_data[token_base + i * in_strides[2]] - m;
        v += xshift * xshift;
      }
      v /= static_cast<float>(embed_dim);
      const float s = 1.0f / sqrtf(v + eps);

      for (int64_t i = 0; i < embed_dim; ++i) {
        const float n = s * (in_data[token_base + i * in_strides[2]] - m);
        const float o = n * w_data[i * w_strides[0]] + b_data[i * b_strides[0]];
        const int64_t out_offset = (b * max_seqlen + t) * embed_dim + i;
        out_data[out_offset] = o;
      }
      const int64_t stat_offset = b * max_seqlen + t;
      mean_data[stat_offset] = m;
      rstd_data[stat_offset] = s;
    }
  }

  RecordNative("LayerNormForward", *input);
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
  CHECK_EQ(weight->Dims().size(), 1);
  CHECK_EQ(bias->Dims().size(), 1);
  CHECK_LE(input->Dims()[2], weight->Dims()[0]);
  CHECK_LE(input->Dims()[2], bias->Dims()[0]);
  CHECK_NE(mean, nullptr);
  CHECK_NE(rstd, nullptr);

  const int64_t batch_size = input->Dims()[0];
  const int64_t max_seqlen = input->Dims()[1];
  const int64_t embed_dim = input->Dims()[2];

  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32,
                                             input->GetDevice());
  auto grad_weight = std::make_shared<Tensor>(
      weight->Dims(), DataType::kFLOAT32, input->GetDevice());
  auto grad_bias = std::make_shared<Tensor>(bias->Dims(), DataType::kFLOAT32,
                                            input->GetDevice());

  grad_input->Fill(0.0f);
  grad_weight->Fill(0.0f);
  grad_bias->Fill(0.0f);

  const auto &in_strides = input->Strides();
  const auto &w_strides = weight->Strides();
  const auto &go_strides = grad_output->Strides();
  const auto &mean_strides = mean->Strides();
  const auto &rstd_strides = rstd->Strides();
  const float *in_data = static_cast<const float *>(input->DataPtr());
  const float *w_data = static_cast<const float *>(weight->DataPtr());
  const float *go_data = static_cast<const float *>(grad_output->DataPtr());
  const float *mean_data = static_cast<const float *>(mean->DataPtr());
  const float *rstd_data = static_cast<const float *>(rstd->DataPtr());
  float *gi_data = static_cast<float *>(grad_input->DataPtr());
  float *gw_data = static_cast<float *>(grad_weight->DataPtr());
  float *gb_data = static_cast<float *>(grad_bias->DataPtr());

  for (int64_t b = 0; b < batch_size; ++b) {
    for (int64_t t = 0; t < max_seqlen; ++t) {
      const int64_t stat_offset = b * mean_strides[0] + t * mean_strides[1];
      const int64_t rstd_offset = b * rstd_strides[0] + t * rstd_strides[1];
      const float mean_bt = mean_data[stat_offset];
      const float rstd_bt = rstd_data[rstd_offset];
      const int64_t in_token = b * in_strides[0] + t * in_strides[1];
      const int64_t go_token = b * go_strides[0] + t * go_strides[1];

      float dnorm_mean = 0.0f;
      float dnorm_norm_mean = 0.0f;
      for (int64_t i = 0; i < embed_dim; ++i) {
        const float norm_bti =
            (in_data[in_token + i * in_strides[2]] - mean_bt) * rstd_bt;
        const float dnorm_i =
            w_data[i * w_strides[0]] * go_data[go_token + i * go_strides[2]];
        dnorm_mean += dnorm_i;
        dnorm_norm_mean += dnorm_i * norm_bti;
      }
      dnorm_mean /= static_cast<float>(embed_dim);
      dnorm_norm_mean /= static_cast<float>(embed_dim);

      const int64_t out_token = (b * max_seqlen + t) * embed_dim;
      for (int64_t i = 0; i < embed_dim; ++i) {
        const float norm_bti =
            (in_data[in_token + i * in_strides[2]] - mean_bt) * rstd_bt;
        const float go_val = go_data[go_token + i * go_strides[2]];
        const float dnorm_i = w_data[i * w_strides[0]] * go_val;
        gb_data[i] += go_val;
        gw_data[i] += norm_bti * go_val;
        const float dval =
            (dnorm_i - dnorm_mean - norm_bti * dnorm_norm_mean) * rstd_bt;
        gi_data[out_token + i] += dval;
      }
    }
  }

  RecordNative("LayerNormBackward", *input);
  return {grad_input, grad_weight, grad_bias};
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_LAYERNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_LAYERNORM_KERNEL(LayerNormForward)
REGISTER_CPU_LAYERNORM_KERNEL(LayerNormBackward)

#undef REGISTER_CPU_LAYERNORM_KERNEL
