#include "infini_train/include/nn/modules/transformer/causal_self_attention.h"

#include <cmath>
#include <cstdlib>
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

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/datatype.h"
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

namespace infini_train::nn {

namespace {
// The grouped outputs are sibling views of fresh storage. Their shared
// version counter protects all saved aliases, even when K/V broadcast.
class GroupedRotary final : public autograd::Function {
  using Ptr = std::shared_ptr<Tensor>;
  using List = std::vector<Ptr>;

 public:
  GroupedRotary() : Function("GroupedRotaryFunction") {}
  List Forward(const List &a) override {
    return Dispatcher::Instance().Call<List>(
        {a[0]->GetDevice().type(), "GroupedRotaryForward"}, a[0], a[1]);
  }
  void SetupContext(const List &a, const List &) override {
    ctx_.SaveForBackward({a[1]});
  }
  List Backward(const List &g) override {
    auto linear = std::dynamic_pointer_cast<autograd::Linear>(InputFunction(0));
    const bool direct = IsExecutingBackward() && linear &&
                        linear->CanUseBf16GradOutput() && !HasBackwardHooks() &&
                        !std::getenv("INFINITRAIN_DISABLE_DIRECT");
    return {Dispatcher::Instance().Call<Ptr>(
                {g[0]->GetDevice().type(), "GroupedRotaryBackward"}, g,
                ctx_.GetSavedTensors().at(0), direct),
            nullptr};
  }
};
// Only called with the three fresh GroupedRotary siblings. Save the
// rounded probability matrix rather than recomputing attention in backward.
class FusedGqa64 final : public autograd::Function {
  using Ptr = std::shared_ptr<Tensor>;
  using List = std::vector<Ptr>;

 public:
  FusedGqa64() : Function("FusedGqa64Function") {}
  bool SupportsStridedInput(const Tensor &) const override { return true; }
  List Forward(const List &a) override {
    CHECK(a[0]->SharesStorageWith(*a[1]) && a[0]->SharesStorageWith(*a[2]));
    return Dispatcher::Instance().Call<List>(
        {a[0]->GetDevice().type(), "FusedGqaForward"}, a[0], a[3]);
  }
  void SetupContext(const List &a, const List &y) override {
    ctx_.MarkNonDifferentiable({y[1]});
    ctx_.SaveForBackward({a[0], a[1], a[2], a[3], y[1]});
  }
  List Backward(const List &g) override {
    const auto a = ctx_.GetSavedTensors();
    const auto &shape = a[0]->Dims();
    const auto device = a[0]->GetDevice().type();
    const auto dy =
        g[0]->View({shape[0], 64, 8, 4, 64})->Permute({0, 2, 3, 1, 4});
    auto gy = std::make_shared<Tensor>(dy->ToData(DataType::kBFLOAT16));
    auto gemm = [&](const char *name, const Ptr &x, const Ptr &grad) {
      return Dispatcher::Instance().Call<Ptr>({device, name}, x, grad, shape);
    };
    auto dp = gemm("MatmulBackwardInput", a[2], gy);
    auto dv = gemm("MatmulBackwardOther", a[4], gy);
    auto ds = Dispatcher::Instance().Call<Ptr>({device, "AttentionGrad64"}, dp,
                                               a[4], a[3]);
    dp.reset();
    return {gemm("MatmulBackwardInputTransposedOther", a[1], ds),
            gemm("MatmulBackwardOtherTransposedOther", a[0], ds), dv, nullptr};
  }
};
// Private to the BF16 QK -> scores -> PV chain. Only QK backward reads
// dScores, so apply its BF16 input conversion after all FP32 derivatives.
class ScaledAttention64 final : public autograd::Function {
  using Ptr = std::shared_ptr<Tensor>;
  using List = std::vector<Ptr>;

 public:
  ScaledAttention64() : Function("ScaledAttention64") {}
  List Forward(const List &args) override {
    return {Dispatcher::Instance().Call<Ptr>(
        {args[0]->GetDevice().type(), "AttentionProb64"}, args[0], args[1])};
  }
  void SetupContext(const List &args, const List &out) override {
    ctx_.SaveForBackward({out[0], args[1]});
  }
  List Backward(const List &grads) override {
    auto saved = ctx_.GetSavedTensors();
    return {Dispatcher::Instance().Call<Ptr>(
                {grads[0]->GetDevice().type(), "AttentionGrad64"}, grads[0],
                saved[0], saved[1]),
            nullptr};
  }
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
  autograd::LayoutRegion stage("qkv");
  auto qkv = (*modules_[kCAttnLayerName])({x[0]})[0];
  // NOTE(zbl): Acquire full T after AllGather is performed in
  // ColumnParallelLinear
  const auto T = qkv->Dims()[1];
  const bool use_context_parallel =
      parallel::global::GetContextParallelSize() > 1;
  if (use_context_parallel && !mask) {
    mask = parallel::MakeCausalMaskAlongCPRegionFunc(T, x[0]->GetDevice());
  }
  // A head is contiguous within a token. Moving to the next token skips
  // the other projections in the packed QKV row.
  const auto q_width = H_local * D;
  const auto kv_width = KV_local * D;
  const bool use_strided_heads =
      !use_context_parallel && qkv->GetDevice().IsCUDA() &&
      config_.position_embedding_type == PositionEmbeddingType::kRoPE &&
      !config_.qk_layernorm;
  const bool interleave_bmm_output =
      use_strided_heads &&
      !std::getenv("INFINITRAIN_DISABLE_INTERLEAVED_BMM_OUTPUT");
  const bool use_grouped_kv = use_strided_heads && n_rep_ > 1 &&
                              !std::getenv("INFINITRAIN_DISABLE_GROUPED_KV");
  const auto mode = GetCurrentAutocastContext();
  const bool packed =
      use_grouped_kv && T == 64 && D == 64 && n_rep_ == 4 && B > 0 &&
      KV_local > 0 && qkv->NumElements() <= (1ull << 30) &&
      qkv->IsContiguous() && qkv->Dtype() == DataType::kBFLOAT16 &&
      qkv->Dims() == std::vector<int64_t>({B, T, 6 * KV_local * 64}) &&
      config_.rotary_interleaved && mode.enabled &&
      mode.device_type == Device::DeviceType::kCUDA &&
      mode.autocast_dtype == DataType::kBFLOAT16 && freqs_cis->IsContiguous() &&
      freqs_cis->NumElements() == 4096 && !freqs_cis->requires_grad() &&
      freqs_cis->Dtype() == DataType::kFLOAT32 &&
      freqs_cis->GetDevice() == qkv->GetDevice() &&
      !std::getenv("INFINITRAIN_DISABLE_GROUPED_ROPE");
  std::shared_ptr<Tensor> q, k, v;
  if (packed) {
    stage.Set("rope");
    auto heads = std::make_shared<GroupedRotary>()->Apply({qkv, freqs_cis});
    q = heads[0];
    k = heads[1];
    v = heads[2];
  } else {
    auto projections = qkv->Split({q_width, kv_width, kv_width}, -1);
    q = projections[0]->View({B, T, H_local, D});
    k = projections[1]->View({B, T, KV_local, D});
    v = projections[2]->View({B, T, KV_local, D});
    if (config_.qk_layernorm) {
      q = (*modules_[kQNormLayerName])({q})[0];
      k = (*modules_[kKNormLayerName])({k})[0];
    }

    stage.Set("rope");
    if (config_.position_embedding_type == PositionEmbeddingType::kRoPE) {
      // q: (B, T, H_local, D), k: (B, T, KV_local, D)
      const auto amp = GetCurrentAutocastContext();
      // Q and K flow directly to a BF16 autocast matmul. Round at the
      // final store, preserving both FP32 products and the FP32 sum.
      const bool project = amp.enabled &&
                           amp.device_type == Device::DeviceType::kCUDA &&
                           amp.autocast_dtype == DataType::kBFLOAT16 &&
                           !use_context_parallel && !config_.qk_layernorm &&
                           !std::getenv("INFINITRAIN_DISABLE_ROPE_CAST");
      std::tie(q, k) = ApplyRotaryEmbedding(
          q, k, freqs_cis, config_.rotary_interleaved, project);
    }

    stage.Set("heads");
    // TODO(zbl): use kv cache during inference
    // if (use_kv_) { ... }

    // (B, T, H_local, D) -> (B, H_local, T, D)
    if (use_strided_heads && n_rep_ > 1 && !use_grouped_kv) {
      k = k->RepeatInterleave(n_rep_, 2);
      v = v->RepeatInterleave(n_rep_, 2);
    }
    q = q->Transpose(1, 2);
    k = k->Transpose(1, 2);
    if (use_grouped_kv) {
      // Reduce the expanded gradient in token-major order so the QKV split
      // can consume dV directly, without packing the transpose in View
      // backward.
      v = v->View({B, T, KV_local, 1, D})
              ->Expand({B, T, KV_local, n_rep_, D})
              ->Permute({0, 2, 3, 1, 4});
    } else {
      v = v->Transpose(1, 2);
    }
    if (!use_strided_heads && !use_context_parallel) {
      k = RepeatKVHeads(k, n_rep_);
      v = RepeatKVHeads(v, n_rep_);
    }
  }
  // TODO(zbl): support flash attention later
  // if (flash_) { ... }

  stage.Set("qk");
  std::shared_ptr<Tensor> y;
  const bool fused = packed && KV_local == 8 && interleave_bmm_output && mask &&
                     mask->IsContiguous() && !mask->requires_grad() &&
                     mask->GetDevice() == q->GetDevice() &&
                     mask->Dtype() == DataType::kFLOAT32 &&
                     mask->Dims() == std::vector<int64_t>({1, 1, 64, 64}) &&
                     !std::getenv("INFINITRAIN_DISABLE_FUSED_GQA") &&
                     !std::getenv("INFINITRAIN_DISABLE_ATTN64") &&
                     Dispatcher::Instance().Call<bool>(
                         {q->GetDevice().type(), "SupportsFusedGqa"}, q.get());
  if (fused) {
    stage.Set("gqa");
    y = std::make_shared<FusedGqa64>()->Apply({q, k, v, mask})[0];
  } else if (use_context_parallel) {
    y = parallel::AttnForwardFuncWithCP(q->Contiguous(), k->Contiguous(),
                                        v->Contiguous(), mask);
  } else {
    // Keep the non-CP path equivalent to the original attention
    // implementation; the shared helper is only for CP backends.
    const std::vector<int64_t> group_shape{B, KV_local, n_rep_, T, D};
    if (use_grouped_kv && !packed) {
      q = q->View(group_shape);
      k = k->View({B, KV_local, 1, T, D})->Expand(group_shape);
    }
    auto scores = packed ? q->Matmul(k, true) : q->Matmul(k->Transpose(-2, -1));
    if (use_grouped_kv) scores = scores->View({B, H_local, T, T});
    std::shared_ptr<Tensor> att;
    if (use_grouped_kv && T == 64 && D == 64 && B > 0 && mask &&
        !mask->requires_grad() && mask->GetDevice() == scores->GetDevice() &&
        mask->Dtype() == DataType::kFLOAT32 &&
        mask->Dims() == std::vector<int64_t>({1, 1, 64, 64}) &&
        scores->Dtype() == DataType::kBFLOAT16 &&
        scores->NumElements() <= (1ull << 35) &&
        !std::getenv("INFINITRAIN_DISABLE_ATTN64")) {
      att = std::make_shared<ScaledAttention64>()->Apply({scores, mask})[0];
    } else {
      att = scores * (1.0f / std::sqrt(static_cast<float>(D)));
      if (mask) {
        att = att->MaskedFill(mask, std::numeric_limits<float>::lowest());
      } else {
        auto causal_mask = buffers_[kParamBiasName]->Slice(
            {0, 0, 0, 0}, {1, 1, T, T}, {1, 1, 1, 1});
        att = att->MaskedFill(causal_mask == 0,
                              -std::numeric_limits<float>::infinity());
      }
      att = nn::function::Softmax(att, -1);
    }
    stage.Set("pv");
    if (use_grouped_kv) {
      y = att->View({B, KV_local, n_rep_, T, T})
              ->Matmul(v, /*transpose_other=*/false, interleave_bmm_output)
              ->View({B, H_local, T, D});
    } else {
      y = att->Matmul(v, /*transpose_other=*/false, interleave_bmm_output);
    }
  }
  stage.Set("output");
  // (B, H_local, T, D) -> Transpose(1, 2) -> (B, T, H_local, D) -> (B, T,
  // C_local)
  if (!fused) y = y->Transpose(1, 2)->Reshape({B, T, C_local});
  // output projection
  // (B, T, C_local) -> RowParallelLinear(C, C) -> (B, T, C)
  y = (*modules_[kCProjLayerName])({y})[0];
  // (B, H, C) == (bs, seq_len, n_embd)
  return {y};
}

}  // namespace infini_train::nn
