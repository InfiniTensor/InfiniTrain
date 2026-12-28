#include "infini_train/include/nn/modules/transformer/causal_self_attention.h"

#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <ostream>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/attention_ultra.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/autograd/view_ops.h"
#include "infini_train/include/core/privateuse1_backend.h"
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
#include "infini_train/include/view_mode.h"

namespace infini_train::nn {
namespace {

// The LoRA projection produces [T,B,Q+K+V]. Its three consumers need
// contiguous dense rows. The adjoint of concatenate unpacks all three
// partitions in one pass, even for unequal GQA widths.
class UnpackQKV final : public autograd::Function {
 public:
  using Tensors = std::vector<std::shared_ptr<Tensor>>;
  UnpackQKV(int64_t query, int64_t kv)
      : Function("UnpackQKVFunction"),
        query_(query),
        kv_(kv),
        gradient_({query, kv, kv}, 2) {}

  Tensors Forward(const Tensors &inputs) override {
    CHECK_EQ(inputs.size(), 1);
    const auto &packed = inputs.front();
    const auto &dims = packed->Dims();
    CHECK_EQ(dims.size(), 3);
    CHECK_EQ(dims[2], query_ + 2 * kv_);
    const std::vector<std::vector<int64_t>> parts{{dims[0], dims[1], query_},
                                                  {dims[0], dims[1], kv_},
                                                  {dims[0], dims[1], kv_}};
    return Dispatcher::Instance().Call<Tensors>(
        {packed->GetDevice().type(), "ConcatBackward"}, packed, parts,
        int64_t{2});
  }

  void SetupContext(const Tensors &inputs, const Tensors &outputs) override {
    gradient_.SetupContext(inputs, outputs);
  }

  Tensors Backward(const Tensors &grad_outputs) override {
    // Reuse SplitView's handling of missing and mixed-dtype gradients.
    return gradient_.Backward(grad_outputs);
  }

 private:
  int64_t query_;
  int64_t kv_;
  autograd::SplitView gradient_;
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
  const auto &ultra_ctx = autograd::GetChunkUltraContext();
  if (ultra_ctx.active) {
    const auto T = ultra_ctx.seq_len;
    const auto B = ultra_ctx.batch_size;
    CHECK_EQ(x[0]->Dims()[0], T);
    CHECK_EQ(x[0]->Dims()[1], B);
    CHECK_EQ(x[0]->Dims()[2], n_embd_);
    const auto H_local = local_n_head_;
    const auto KV_local =
        n_kv_head_ / parallel::global::GetTensorParallelSize();
    const auto D = head_dim_;
    using Projection = parallel::ColumnParallelLinear;
    const auto *c_attn =
        dynamic_cast<const Projection *>(modules_.at(kCAttnLayerName).get());
    CHECK(c_attn);
    std::vector<std::shared_ptr<Tensor>> qkv;
    if (dynamic_cast<const lora::LoRAColumnParallelLinear *>(c_attn)) {
      // The adapter and its base share one packed gradient. Split after
      // combining both projections, so backward concatenates exactly once.
      auto packed = (*modules_.at(kCAttnLayerName))({x[0]})[0];
      if (packed->IsContiguous() && packed->NumElements() > 0 &&
          packed->NumElements() <= std::numeric_limits<int>::max() &&
          Dispatcher::Instance().HasKernel(
              {packed->GetDevice().type(), "ConcatBackward"})) {
        qkv = std::make_shared<UnpackQKV>(H_local * D, KV_local * D)
                  ->Apply({packed});
      } else {
        qkv = packed->SplitWithSizes({H_local * D, KV_local * D, KV_local * D},
                                     2);
      }
      for (auto &part : qkv) {
        // The current interleaved GQA GEMMs require a dense batch stride.
        part = part->Contiguous()->View({T, B, part->Dims()[2] / D, D});
      }
    } else {
      auto x_in = c_attn->input_is_parallel()
                      ? x[0]
                      : parallel::CopyToTPRegionFunc(x[0])[0];
      std::vector<std::shared_ptr<Tensor>> inputs{
          x_in, c_attn->parameter(Projection::kParamWeightName)};
      if (c_attn->bias()) {
        inputs.push_back(c_attn->parameter(Projection::kParamBiasName));
      }
      qkv = std::make_shared<autograd::SplitQKVLinear>(H_local, KV_local, D)
                ->Apply(inputs);
    }
    auto q = qkv[0], k = qkv[1], v = qkv[2];
    if (config_.qk_layernorm) {
      const auto q_shape = q->Dims();
      q = (*modules_[kQNormLayerName])({q->View({T * B * H_local, D})})[0]
              ->View(q_shape);
      const auto k_shape = k->Dims();
      k = (*modules_[kKNormLayerName])({k->View({T * B * KV_local, D})})[0]
              ->View(k_shape);
    }
    if (config_.position_embedding_type == PositionEmbeddingType::kRoPE) {
      auto rot = std::make_shared<autograd::BatchedTRoPE>(
                     ultra_ctx.rope_r_f32, ultra_ctx.rope_r_bf16,
                     ultra_ctx.freqs_cis, ultra_ctx.rotary_interleaved)
                     ->Apply({q, k});
      q = rot[0];
      k = rot[1];
    }
    const float scale = 1.f / std::sqrt(static_cast<float>(D));
    auto att =
        std::make_shared<autograd::InterleavedGqaQK>(scale)->Apply({q, k})[0];
    att = att->MaskedFill(ultra_ctx.causal_mask, ultra_ctx.mask_fill_value);
    att = nn::function::Softmax(att, -1);
    auto y = std::make_shared<autograd::InterleavedGqaPV>(B, H_local)
                 ->Apply({att, v})[0];
    return {(*modules_[kCProjLayerName])({y->View({T, B, H_local * D})})[0]};
  }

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
  // Preserve the original packed projection and the exact order of both
  // attention GEMMs. Hoist the packing work shared by all three tensors.
  static const int packing = [] {
    const auto *value = std::getenv("INFINITRAIN_MACA_PACK_QKV");
    if (!value) return 0;
    const std::string_view mode(value);
    return mode == "1" ? 1 : mode == "2" ? 2 : 0;
  }();
  const bool pack = packing && H_local == KV_local && !config_.qk_layernorm &&
                    config_.position_embedding_type ==
                        PositionEmbeddingType::kLearnedAbsolute &&
                    !use_context_parallel && !config_.use_kv &&
                    !config_.flash && B > 0 && T > 0 &&
                    qkv->GetDevice().IsPrivateUse1() && IsStridedViewMode() &&
                    qkv->IsContiguous() && qkv->Dims().size() == 3 &&
                    qkv->Dims()[0] == B && qkv->Dims()[2] == 3 * q_size_local &&
                    core::GetPrivateUse1BackendName() == "maca" &&
                    Dispatcher::Instance().HasKernel(
                        {qkv->GetDevice().type(), "StackForward"});
  std::shared_ptr<Tensor> q, k, v;
  if (pack) {
    // [B*T,3,H*D] -> [3,B,T,H,D], then optionally [3,B,H,T,D].
    auto packed = qkv->View({B * T, 3, q_size_local})
                      ->Transpose(0, 1)
                      ->Contiguous()
                      ->View({3, B, T, H_local, D});
    if (packing == 2) packed = packed->Transpose(2, 3)->Contiguous();
    auto parts = packed->Unbind(0);
    q = parts[0];
    k = parts[1];
    v = parts[2];
  } else {
    // -> Split into q, k, v
    // q: (B, T, H_local, D)
    q = qkv->Slice(2, 0, q_size_local)->View({B, T, H_local, D});
    // k: (B, T, KV_local, D)
    k = qkv->Slice(2, q_size_local, q_size_local + kv_size_local)
            ->View({B, T, KV_local, D});
    // v: (B, T, KV_local, D)
    v = qkv->Slice(2, q_size_local + kv_size_local,
                   q_size_local + 2 * kv_size_local)
            ->View({B, T, KV_local, D});
  }
  if (config_.qk_layernorm) {
    auto q_shape = q->Dims();
    q = (*modules_[kQNormLayerName])({q->Reshape({B * T * H_local, D})})[0]
            ->View(q_shape);

    auto k_shape = k->Dims();
    k = (*modules_[kKNormLayerName])({k->Reshape({B * T * KV_local, D})})[0]
            ->View(k_shape);
  }

  if (config_.position_embedding_type == PositionEmbeddingType::kRoPE) {
    // q: (B, T, H_local, D), k: (B, T, KV_local, D)
    std::tie(q, k) =
        ApplyRotaryEmbedding(q, k, freqs_cis, config_.rotary_interleaved);
  }

  // TODO(zbl): use kv cache during inference
  // if (use_kv_) { ... }

  // Repeat the value heads in token order when the strided path can consume
  // the result. The adjoint then reduces straight into [B,T,KV,D] without
  // a transpose copy before flattening the projection gradient.
  const bool repeat_values_first = !use_context_parallel && n_rep_ > 1 &&
                                   IsStridedViewMode() &&
                                   v->GetDevice().IsCUDA();
  if (repeat_values_first) {
    v = v->RepeatInterleave(n_rep_, 2);
  }
  // (B, T, H_local, D) -> (B, H_local, T, D)
  if (!pack || packing != 2) {
    q = q->Transpose(1, 2);
    k = k->Transpose(1, 2);
    v = v->Transpose(1, 2);
  }
  if (!use_context_parallel) {
    // align n_head in GQA
    k = RepeatKVHeads(k, n_rep_);
    if (!repeat_values_first) {
      v = RepeatKVHeads(v, n_rep_);
    }
  }

  // TODO(zbl): support flash attention later
  // if (flash_) { ... }

  std::shared_ptr<Tensor> y;
  if (use_context_parallel) {
    y = parallel::AttnForwardFuncWithCP(q, k, v, mask);
  } else {
    // Keep the non-CP path equivalent to the original attention
    // implementation; the shared helper is only for CP backends.
    // A contiguous Q plus a transposed K can select a different GEMM
    // implementation. Preserve the existing dense matrix product.
    auto keys = k->Transpose(-2, -1);
    if (pack && packing == 2) keys = keys->Contiguous();
    using Product = autograd::Matmul;
    auto att = std::make_shared<Product>(Product::HeadLayout::kScores)
                   ->Apply({q, keys})[0] *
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
    y = std::make_shared<Product>(Product::HeadLayout::kValues)
            ->Apply({att, v})[0];
  }
  // (B, H_local, T, D) -> Transpose(1, 2) -> (B, T, H_local, D) -> (B, T,
  // C_local)
  y = y->Transpose(1, 2)->Contiguous()->View({B, T, C_local});
  // output projection
  // (B, T, C_local) -> RowParallelLinear(C, C) -> (B, T, C)
  y = (*modules_[kCProjLayerName])({y})[0];
  // (B, H, C) == (bs, seq_len, n_embd)
  return {y};
}

}  // namespace infini_train::nn
