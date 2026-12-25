#include "infini_train/include/nn/modules/transformer/causal_self_attention.h"

#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <ostream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/lora/lora_parallel_linear.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/transformer/transformer_config.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/nn/parallel/context_parallel.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"
#include "infini_train/include/nn/parallel/tensor_parallel.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/strided_feedback.h"

namespace infini_train::nn {
namespace {
class MatmulBTHD final : public autograd::Function {
 public:
  static constexpr char kType[] = "MatmulBTHDFunction";
  MatmulBTHD() : autograd::Function(kType) {}
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    auto dev = inputs[0]->GetDevice().type();
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {dev, "MatmulForwardBTHD"}, inputs[0], inputs[1])};
  }
  void SetupContext(const std::vector<std::shared_ptr<Tensor>> &inputs,
                    const std::vector<std::shared_ptr<Tensor>> &) override {
    bool n0 = !ctx_.needs_input_grad().empty() && ctx_.needs_input_grad()[0];
    bool n1 = ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];
    ctx_.SaveForBackward({n1 ? inputs[0] : nullptr, n0 ? inputs[1] : nullptr});
    d0_ = inputs[0]->Dims();
    d1_ = inputs[1]->Dims();
  }
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override {
    auto saved = ctx_.GetSavedTensors();
    auto go_bhtd = grad_outputs[0]->Transpose(1, 2);
    auto dev = go_bhtd->GetDevice().type();
    bool n0 = !ctx_.needs_input_grad().empty() && ctx_.needs_input_grad()[0];
    bool n1 = ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];
    std::shared_ptr<Tensor> g0 = nullptr, g1 = nullptr;
    if (n0) {
      g0 = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {dev, "MatmulBackwardInput"}, saved[1], go_bhtd, d0_);
    }
    if (n1) {
      g1 = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {dev, "MatmulBackwardOther"}, saved[0], go_bhtd, d1_);
    }
    return {g0, g1};
  }

 private:
  std::vector<int64_t> d0_, d1_;
};
}  // namespace

CausalSelfAttention::CausalSelfAttention(const TransformerConfig &config)
    : CloneableModule(kType), config_(config) {
  SetupAttention(config);

  if (config_.qk_layernorm) {
    modules_[kQNormLayerName] =
        std::make_shared<nn::RMSNorm>(head_dim_, config_.norm_eps);
    modules_[kKNormLayerName] =
        std::make_shared<nn::RMSNorm>(head_dim_, config_.norm_eps);
    // NOTE(zbl): In Qwen3-8B, Q/K norm sees full sequences and TP-local heads.
    //            So we only need to finalize its replicated weights across TP
    //            regardless of SP.
    modules_[kQNormLayerName]
        ->parameter(RMSNorm::kParamWeightName)
        ->set_sequence_parallel(false);
    modules_[kKNormLayerName]
        ->parameter(RMSNorm::kParamWeightName)
        ->set_sequence_parallel(false);
  }

  int64_t qkv_dim = (config.n_head + 2 * n_kv_head_) * head_dim_;
  // qkv: ColumnParallel (do not gather output)
  modules_[kCAttnLayerName] = std::make_shared<
      nn::parallel::ColumnParallelLinear>(
      /*in_features=*/n_embd_,
      /*out_features=*/qkv_dim,
      /*bias=*/config_.add_bias_linear,
      /*gather_output=*/false,
      /*input_is_parallel=*/false,
      /*skip_bias_add=*/false,
      /*sequence_parallel=*/nn::parallel::global::GetSequenceParallelEnabled(),
      /*disable_tp_comm_pipeline=*/
      nn::parallel::global::GetModelParallelConfig()
          .tp_comm_overlap_disable_qkv);

  // proj: RowParallel (input is parallel and output is full)
  modules_[kCProjLayerName] = std::make_shared<nn::parallel::RowParallelLinear>(
      /*in_features=*/n_embd_,
      /*out_features=*/n_embd_,
      /*bias=*/config_.add_bias_linear,
      /*reduce_output=*/true,
      /*input_is_parallel=*/true,
      /*skip_bias_add=*/false,
      /*sequence_parallel=*/nn::parallel::global::GetSequenceParallelEnabled());

  // FIXME(zbl): Decouple causal-mask ownership from position embedding. For
  // now, only learned-absolute models use
  //             this precomputed buffer; RoPE callers provide a runtime-sized
  //             mask.
  if (config_.position_embedding_type ==
      PositionEmbeddingType::kLearnedAbsolute) {
    buffers_[kParamBiasName] =
        function::Tril(
            nn::function::Ones({config_.block_size, config_.block_size}))
            ->View({1, 1, config_.block_size, config_.block_size});
  }
}

void CausalSelfAttention::SetupAttention(const TransformerConfig &config) {
  auto tp_world_size = nn::parallel::global::GetTensorParallelSize();

  CHECK_EQ(config.n_embd % config.n_head, 0)
      << "n_embd must be divisible by n_head";
  CHECK_EQ(config.n_head % tp_world_size, 0)
      << "n_head must be divisible by TP world size";

  n_head_ = config.n_head;
  n_embd_ = config.n_embd;
  head_dim_ = config.n_embd / config.n_head;
  local_n_head_ = n_head_ / tp_world_size;

  // For GQA, set n_kv_head and n_rep
  if (config.UseGQA()) {
    CHECK_EQ(config.n_head % config.n_kv_head, 0)
        << "n_head must be divisible by n_kv_head for GQA";
    CHECK_EQ(config.n_kv_head % tp_world_size, 0)
        << "n_kv_head must be divisible by TP world size for GQA";

    n_kv_head_ = config.n_kv_head;
    n_rep_ = n_head_ / n_kv_head_;
  } else {
    n_kv_head_ = n_head_;
    n_rep_ = 1;
  }

  // Validate CP attn heads requirements
  const int cp_size = parallel::global::GetContextParallelSize();
  const int64_t local_kv_heads = n_kv_head_ / tp_world_size;
  CHECK_EQ(local_n_head_ % local_kv_heads, 0)
      << "Local query heads must be divisible by local KV heads";
  int64_t head_shards = 0;
  const auto comm_type = parallel::global::GetContextParallelCommType();
  if (comm_type == parallel::ContextParallelCommType::kA2A) {
    head_shards = cp_size;
  } else if (comm_type == parallel::ContextParallelCommType::kA2AP2P) {
    const auto &hierarchy =
        parallel::global::GetHierarchicalContextParallelSizes();
    CHECK_EQ(hierarchy.size(), 2);
    head_shards = hierarchy[0];
  }
  if (head_shards > 1) {
    CHECK_EQ(local_n_head_ % head_shards, 0)
        << "A2A CP requires local query heads divisible by its subgroup size";
    CHECK_EQ(local_kv_heads % head_shards, 0)
        << "A2A CP requires local KV heads divisible by its subgroup size";
  }
}

ShardedStateDict CausalSelfAttention::BuildShardedStateDict(
    const ShardedStateDictBuildContext &context) const {
  auto state = Module::BuildShardedStateDict(context);
  const int tp_size = parallel::global::GetTensorParallelSize();
  const int rank = parallel::tp_rank;
  const int64_t q_global = n_head_ * head_dim_;
  const int64_t kv_global = n_kv_head_ * head_dim_;
  const int64_t q_local = q_global / tp_size;
  const int64_t kv_local = kv_global / tp_size;

  // FIXME(jym): Transformer should not depend on LoRA just to identify lora_B.
  // Move the packed-QKV segment layout into a dedicated sharding abstraction
  // shared by the base attention weight and LoRA parameters.
  const auto c_attn_prefix =
      context.logical_prefix.empty()
          ? kCAttnLayerName
          : context.logical_prefix + "." + kCAttnLayerName;
  auto set_qkv_segments = [&](const std::string &parameter_name) {
    const auto key = c_attn_prefix + "." + parameter_name;
    auto it = state.tensors.find(key);
    if (it == state.tensors.end()) {
      return;
    }
    auto &tensor = it->second;
    tensor.global_offset.assign(tensor.global_shape.size(), 0);
    tensor.segments = {
        {.global_offset = rank * q_local, .local_offset = 0, .length = q_local},
        {.global_offset = q_global + rank * kv_local,
         .local_offset = q_local,
         .length = kv_local},
        {.global_offset = q_global + kv_global + rank * kv_local,
         .local_offset = q_local + kv_local,
         .length = kv_local},
    };
  };

  set_qkv_segments(parallel::ColumnParallelLinear::kParamWeightName);
  if (config_.add_bias_linear) {
    set_qkv_segments(parallel::ColumnParallelLinear::kParamBiasName);
  }
  set_qkv_segments(lora::LoRAColumnParallelLinear::kParamLoraBName);
  return state;
}

std::vector<std::shared_ptr<infini_train::Tensor>> CausalSelfAttention::Forward(
    const std::vector<std::shared_ptr<infini_train::Tensor>> &x) {
  const auto B = x[0]->Dims()[0];  // bs
  const auto C = x[0]->Dims()[2];  // n_embd

  const auto tp_size = nn::parallel::global::GetTensorParallelSize();

  const auto C_local = C / tp_size;
  const auto H_local = local_n_head_;
  const auto KV_local = n_kv_head_ / tp_size;
  const auto D = head_dim_;  // n_embd / n_head

  const auto freqs_cis = x.size() > 1 ? x[1] : nullptr;
  const auto start_pos = x.size() > 2 ? x[2] : nullptr;
  auto mask = x.size() > 3 ? x[3] : nullptr;
  if (config_.position_embedding_type == PositionEmbeddingType::kRoPE) {
    CHECK(freqs_cis != nullptr) << "freqs_cis is null.";
  }

  // (B, T, C) -> (B, T, (H + 2 * n_kv_head) * D)
  auto qkv = (*modules_[kCAttnLayerName])({x[0]})[0];
  // NOTE(zbl): Acquire full T after AllGather is performed in
  // ColumnParallelLinear
  const auto T = qkv->Dims()[1];
  const bool use_context_parallel =
      parallel::global::GetContextParallelSize() > 1;
  if (use_context_parallel && !mask) {
    mask = parallel::MakeCausalMaskAlongCPRegionFunc(T, x[0]->GetDevice());
  }
  // NOTE(zbl): torch script uses torch.split({...}, dim) to split tensors into
  // sub-tensors in different sizes
  //            use Slice() to work around here
  const int64_t q_size_local = H_local * D;
  const int64_t kv_size_local = KV_local * D;
  // -> Split into q, k, v
  // q: (B, T, H_local, D)
  auto q = qkv->Slice(2, 0, q_size_local)->View({B, T, H_local, D});
  // k: (B, T, KV_local, D)
  auto k = qkv->Slice(2, q_size_local, q_size_local + kv_size_local)
               ->View({B, T, KV_local, D});
  // v: (B, T, KV_local, D)
  auto v = qkv->Slice(2, q_size_local + kv_size_local,
                      q_size_local + 2 * kv_size_local)
               ->View({B, T, KV_local, D});
  if (config_.qk_layernorm) {
    auto q_shape = q->Dims();
    q = (*modules_[kQNormLayerName])({q->View({B * T * H_local, D})})[0]->View(
        q_shape);

    auto k_shape = k->Dims();
    k = (*modules_[kKNormLayerName])({k->View({B * T * KV_local, D})})[0]->View(
        k_shape);
  }

  if (config_.position_embedding_type == PositionEmbeddingType::kRoPE) {
    // q: (B, T, H_local, D), k: (B, T, KV_local, D)
    std::tie(q, k) =
        ApplyRotaryEmbedding(q, k, freqs_cis, config_.rotary_interleaved);
  }

  // TODO(zbl): use kv cache during inference
  // if (use_kv_) { ... }

  // (B, T, H_local, D) -> (B, H_local, T, D)
  q = q->Transpose(1, 2);
  k = k->Transpose(1, 2);

  if (!use_context_parallel) {
    // align n_head in GQA
    k = RepeatKVHeads(k, n_rep_);
    if (n_rep_ > 1 && v->GetDevice().IsCUDA() &&
        !utils::StridedForceFallback()) {
      // Repeat V in [B, T, KV, D] before Transpose(1, 2) so backward produces
      // contiguous [B, T, KV, D], eliminating the final V-branch copy at
      // no_op.cu:279 (80 -> 0 in Llama-3.2-1B BF16 5 steps).
      v = v->View({B, T, KV_local, 1, D})
              ->RepeatInterleave(n_rep_, 3)
              ->View({B, T, H_local, D})
              ->Transpose(1, 2);
    } else {
      v = RepeatKVHeads(v->Transpose(1, 2), n_rep_);
    }
  } else {
    v = v->Transpose(1, 2);
  }

  // TODO(zbl): support flash attention later
  // if (flash_) { ... }

  std::shared_ptr<Tensor> y;
  if (use_context_parallel) {
    y = parallel::AttnForwardFuncWithCP(q, k, v, mask)
            ->Transpose(1, 2)
            ->Contiguous()
            ->View({B, T, C_local});
  } else {
    // Keep the non-CP path equivalent to the original attention
    // implementation; the shared helper is only for CP backends.
    auto att = q->Matmul(k->Transpose(-2, -1)) *
               (1.0f / std::sqrt(static_cast<float>(D)));
    if (mask) {
      att = att->MaskedFill(mask, std::numeric_limits<float>::lowest());
    } else {
      auto causal_mask = buffers_[kParamBiasName]->Slice(
          {0, 0, 0, 0}, {1, 1, T, T}, {1, 1, 1, 1});
      att = att->MaskedFill(causal_mask == 0,
                            -std::numeric_limits<float>::infinity());
    }
    att = nn::function::Softmax(att, -1);
    if (att->GetDevice().IsCUDA() && !utils::StridedForceFallback()) {
      y = std::make_shared<MatmulBTHD>()->Apply({att, v})[0]->View(
          {B, T, C_local});
    } else {
      y = att->Matmul(v)->Transpose(1, 2)->Contiguous()->View({B, T, C_local});
    }
  }
  // output projection
  // (B, T, C_local) -> RowParallelLinear(C, C) -> (B, T, C)
  y = (*modules_[kCProjLayerName])({y})[0];
  // (B, H, C) == (bs, seq_len, n_embd)
  return {y};
}

}  // namespace infini_train::nn
