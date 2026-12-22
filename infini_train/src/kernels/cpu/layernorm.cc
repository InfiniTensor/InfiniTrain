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

  for (int b = 0; b < batch_size; ++b) {
    for (int t = 0; t < max_seqlen; ++t) {
      float m = 0.0f;
      for (int i = 0; i < embed_dim; ++i) {
        m += static_cast<float *>(
            input->DataPtr())[b * max_seqlen * embed_dim + t * embed_dim + i];
      }
      m = m / embed_dim;

      float v = 0.0f;
      for (int i = 0; i < embed_dim; ++i) {
        float xshift =
            static_cast<float *>(input->DataPtr())[b * max_seqlen * embed_dim +
                                                   t * embed_dim + i] -
            m;
        v += xshift * xshift;
      }
      v = v / embed_dim;

      float s = 1.0f / sqrtf(v + eps);

      for (int i = 0; i < embed_dim; ++i) {
        float n = (s * (static_cast<float *>(
                            input->DataPtr())[b * max_seqlen * embed_dim +
                                              t * embed_dim + i] -
                        m));  // normalize
        float o = n * static_cast<float *>(weight->DataPtr())[i] +
                  static_cast<float *>(bias->DataPtr())[i];  // scale and shift
        static_cast<float *>(
            output->DataPtr())[b * max_seqlen * embed_dim + t * embed_dim + i] =
            o;  // write
      }
      // cache the mean and rstd for the backward pass later
      static_cast<float *>(mean->DataPtr())[b * max_seqlen + t] = m;
      static_cast<float *>(rstd->DataPtr())[b * max_seqlen + t] = s;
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

  for (int b = 0; b < batch_size; ++b) {
    for (int t = 0; t < max_seqlen; ++t) {
      float mean_bt = static_cast<float *>(mean->DataPtr())[b * max_seqlen + t];
      float rstd_bt = static_cast<float *>(rstd->DataPtr())[b * max_seqlen + t];

      // first: two reduce operations
      float dnorm_mean = 0.0f;
      float dnorm_norm_mean = 0.0f;
      for (int i = 0; i < embed_dim; ++i) {
        float norm_bti =
            (static_cast<float *>(input->DataPtr())[b * max_seqlen * embed_dim +
                                                    t * embed_dim + i] -
             mean_bt) *
            rstd_bt;
        float dnorm_i = static_cast<float *>(weight->DataPtr())[i] *
                        static_cast<float *>(
                            grad_output->DataPtr())[b * max_seqlen * embed_dim +
                                                    t * embed_dim + i];
        dnorm_mean += dnorm_i;
        dnorm_norm_mean += dnorm_i * norm_bti;
      }
      dnorm_mean = dnorm_mean / embed_dim;
      dnorm_norm_mean = dnorm_norm_mean / embed_dim;

      // now iterate again and accumulate all the gradients
      for (int i = 0; i < embed_dim; ++i) {
        float norm_bti =
            (static_cast<float *>(input->DataPtr())[b * max_seqlen * embed_dim +
                                                    t * embed_dim + i] -
             mean_bt) *
            rstd_bt;
        float dnorm_i = static_cast<float *>(weight->DataPtr())[i] *
                        static_cast<float *>(
                            grad_output->DataPtr())[b * max_seqlen * embed_dim +
                                                    t * embed_dim + i];
        // gradient contribution to bias
        static_cast<float *>(grad_bias->DataPtr())[i] += static_cast<float *>(
            grad_output
                ->DataPtr())[b * max_seqlen * embed_dim + t * embed_dim + i];
        // gradient contribution to weight
        static_cast<float *>(grad_weight->DataPtr())[i] +=
            norm_bti * static_cast<float *>(
                           grad_output->DataPtr())[b * max_seqlen * embed_dim +
                                                   t * embed_dim + i];
        // gradient contribution to input
        float dval = 0.0f;
        dval += dnorm_i;                     // term 1
        dval -= dnorm_mean;                  // term 2
        dval -= norm_bti * dnorm_norm_mean;  // term 3
        dval *= rstd_bt;                     // final scale
        static_cast<float *>(grad_input->DataPtr())[b * max_seqlen * embed_dim +
                                                    t * embed_dim + i] += dval;
      }
    }
  }
  return {grad_input, grad_weight, grad_bias};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> RMSNormForward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const float eps) {
  CHECK(!input->Dims().empty());
  const int64_t embed_dim = input->Dims().back();
  CHECK_GE(weight->Dims().size(), 1);
  CHECK_LE(embed_dim, weight->Dims()[0]);
  CHECK(input->Dtype() == DataType::kFLOAT32 &&
        weight->Dtype() == DataType::kFLOAT32);

  const int64_t num_tokens =
      embed_dim > 0 ? static_cast<int64_t>(input->NumElements()) / embed_dim
                    : 0;
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  auto rstd = std::make_shared<Tensor>(std::vector<int64_t>{num_tokens},
                                       DataType::kFLOAT32);
  if (num_tokens == 0 || embed_dim == 0) {
    return {output, rstd};
  }

  const auto in_c =
      input->IsContiguous() ? input : input->Detach()->Contiguous();
  const auto w_c =
      weight->IsContiguous() ? weight : weight->Detach()->Contiguous();
  const auto *in_ptr = static_cast<const float *>(in_c->DataPtr());
  const auto *w_ptr = static_cast<const float *>(w_c->DataPtr());
  auto *out_ptr = static_cast<float *>(output->DataPtr());
  auto *rstd_ptr = static_cast<float *>(rstd->DataPtr());

  for (int64_t t = 0; t < num_tokens; ++t) {
    const float *x_row = in_ptr + t * embed_dim;
    float *y_row = out_ptr + t * embed_dim;
    float sqsum = 0.0f;
    for (int64_t i = 0; i < embed_dim; ++i) {
      sqsum += x_row[i] * x_row[i];
    }
    const float inv_rms = 1.0f / std::sqrt(sqsum / embed_dim + eps);
    rstd_ptr[t] = inv_rms;
    for (int64_t i = 0; i < embed_dim; ++i) {
      y_row[i] = x_row[i] * inv_rms * w_ptr[i];
    }
  }
  return {output, rstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> RMSNormBackward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &rstd,
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK(!input->Dims().empty());
  const int64_t embed_dim = input->Dims().back();
  CHECK_GE(weight->Dims().size(), 1);
  CHECK_LE(embed_dim, weight->Dims()[0]);
  CHECK_NE(rstd, nullptr);
  CHECK(input->Dtype() == DataType::kFLOAT32 &&
        weight->Dtype() == DataType::kFLOAT32 &&
        grad_output->Dtype() == DataType::kFLOAT32 &&
        rstd->Dtype() == DataType::kFLOAT32);

  const int64_t num_tokens =
      embed_dim > 0 ? static_cast<int64_t>(input->NumElements()) / embed_dim
                    : 0;
  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  auto grad_weight =
      std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32);
  grad_weight->Fill(0.0);
  if (num_tokens == 0 || embed_dim == 0) {
    grad_input->Fill(0.0);
    return {grad_input, grad_weight};
  }

  const auto in_c =
      input->IsContiguous() ? input : input->Detach()->Contiguous();
  const auto w_c =
      weight->IsContiguous() ? weight : weight->Detach()->Contiguous();
  const auto go_c = grad_output->IsContiguous()
                        ? grad_output
                        : grad_output->Detach()->Contiguous();
  const auto *in_ptr = static_cast<const float *>(in_c->DataPtr());
  const auto *w_ptr = static_cast<const float *>(w_c->DataPtr());
  const auto *go_ptr = static_cast<const float *>(go_c->DataPtr());
  const auto *rstd_ptr = static_cast<const float *>(rstd->DataPtr());
  auto *gi_ptr = static_cast<float *>(grad_input->DataPtr());
  auto *gw_ptr = static_cast<float *>(grad_weight->DataPtr());

  for (int64_t t = 0; t < num_tokens; ++t) {
    const float *x_row = in_ptr + t * embed_dim;
    const float *go_row = go_ptr + t * embed_dim;
    float *gi_row = gi_ptr + t * embed_dim;
    const float r = rstd_ptr[t];

    float dot = 0.0f;
    for (int64_t i = 0; i < embed_dim; ++i) {
      dot += go_row[i] * w_ptr[i] * x_row[i];
    }
    const float coeff = dot * r * r / static_cast<float>(embed_dim);
    for (int64_t i = 0; i < embed_dim; ++i) {
      gw_ptr[i] += go_row[i] * x_row[i] * r;
      gi_row[i] = r * (go_row[i] * w_ptr[i] - x_row[i] * coeff);
    }
  }
  return {grad_input, grad_weight};
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_LAYERNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_LAYERNORM_KERNEL(LayerNormForward)
REGISTER_CPU_LAYERNORM_KERNEL(LayerNormBackward)
REGISTER_CPU_LAYERNORM_KERNEL(RMSNormForward)
REGISTER_CPU_LAYERNORM_KERNEL(RMSNormBackward)

#undef REGISTER_CPU_LAYERNORM_KERNEL
