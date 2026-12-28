#include "infini_train/include/nn/modules/transformer/causal_self_attention.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <tuple>
#include <typeinfo>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/flash_attention.h"
#include "infini_train/include/autograd/softmax.h"
#include "infini_train/include/autograd/transform.h"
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
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/stride_utils.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/precision_check_config.h"

namespace infini_train::nn {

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
  const bool precision_off =
      !StrideFeedback::Instance().PureViewOnly() &&
      utils::PrecisionCheckEnv::Instance().GetConfig().level ==
          utils::PrecisionCheckLevel::kOff;
  const bool no_hooks = !HasHooks();
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  auto is_aligned_16 = [](const std::shared_ptr<Tensor> &t) {
    return (reinterpret_cast<std::uintptr_t>(t->DataPtr()) & 15U) == 0U;
  };
  auto fa_strides_ok = [](const std::shared_ptr<Tensor> &t) {
    const auto &st = t->Strides();
    return st.size() == 4 && st[3] == 1 && (st[0] % 8) == 0 &&
           (st[1] % 8) == 0 && (st[2] % 8) == 0;
  };
  const auto bias_it_fa = buffers_.find(kParamBiasName);
  const bool has_valid_causal_source_fa =
      config_.position_embedding_type == PositionEmbeddingType::kRoPE ||
      (config_.position_embedding_type ==
           PositionEmbeddingType::kLearnedAbsolute &&
       bias_it_fa != buffers_.end() && bias_it_fa->second &&
       bias_it_fa->second->GetDevice() == qkv->GetDevice() &&
       bias_it_fa->second->Dims().size() == 4 &&
       bias_it_fa->second->Dims()[2] >= T &&
       bias_it_fa->second->Dims()[3] >= T);
  {
    auto &disp = Dispatcher::Instance();
    if (!use_context_parallel && !mask && precision_off && no_hooks &&
        !config_.qk_layernorm &&
        config_.position_embedding_type != PositionEmbeddingType::kRoPE &&
        qkv->GetDevice().IsCUDA() && qkv->Dtype() == DataType::kBFLOAT16 &&
        qkv->IsContiguous() && (D == 64 || D == 128) &&
        (H_local % KV_local == 0) && has_valid_causal_source_fa &&
        is_aligned_16(qkv) &&
        disp.HasKernel(
            {Device::DeviceType::kCUDA, "FlashAttentionForwardPacked"}) &&
        disp.HasKernel(
            {Device::DeviceType::kCUDA, "FlashAttentionBackwardPacked"})) {
      auto y = std::make_shared<autograd::FlashAttention>(
                   H_local, KV_local, D, scale, /*is_causal=*/true)
                   ->Apply({qkv})[0]
                   ->View({B, T, C_local});
      y = (*modules_[kCProjLayerName])({y})[0];
      return {y};
    }
    const auto ac_fa = GetCurrentAutocastContext();
    const bool rope_out_bf16 = ac_fa.enabled &&
                               ac_fa.device_type == Device::DeviceType::kCUDA &&
                               ac_fa.autocast_dtype == DataType::kBFLOAT16;
    if (!use_context_parallel && !mask && precision_off && no_hooks &&
        config_.position_embedding_type == PositionEmbeddingType::kRoPE &&
        qkv->GetDevice().IsCUDA() && qkv->Dtype() == DataType::kBFLOAT16 &&
        qkv->IsContiguous() && (D == 64 || D == 128) &&
        (H_local % KV_local == 0) && is_aligned_16(qkv) && rope_out_bf16 &&
        !freqs_cis->requires_grad() &&
        freqs_cis->GetDevice() == qkv->GetDevice() &&
        freqs_cis->Dtype() == DataType::kFLOAT32 && is_aligned_16(freqs_cis) &&
        disp.HasKernel(
            {Device::DeviceType::kCUDA, "RotaryFlashAttentionForward"}) &&
        disp.HasKernel(
            {Device::DeviceType::kCUDA, "RotaryFlashAttentionBackward"})) {
      auto f_strides = ComputeViewStrides(freqs_cis->Dims(),
                                          freqs_cis->Strides(), {T, D / 2, 2});
      const bool freqs_ok = f_strides.has_value() && (*f_strides)[2] == 1 &&
                            (*f_strides)[1] == 2 &&
                            (T <= 1 || (*f_strides)[0] == D);
      if (freqs_ok) {
        if (!config_.qk_layernorm) {
          auto y = std::make_shared<autograd::RotaryFlashAttention>(
                       H_local, KV_local, D, scale, config_.norm_eps,
                       config_.rotary_interleaved, /*is_causal=*/true)
                       ->Apply({qkv, freqs_cis})[0]
                       ->View({B, T, C_local});
          y = (*modules_[kCProjLayerName])({y})[0];
          return {y};
        }
        const auto &q_norm_mod = modules_[kQNormLayerName];
        const auto &k_norm_mod = modules_[kKNormLayerName];
        if (q_norm_mod && k_norm_mod && !q_norm_mod->HasHooks() &&
            !k_norm_mod->HasHooks() &&
            typeid(*q_norm_mod) == typeid(nn::RMSNorm) &&
            typeid(*k_norm_mod) == typeid(nn::RMSNorm)) {
          auto qw = q_norm_mod->parameter(nn::RMSNorm::kParamWeightName);
          auto kw = k_norm_mod->parameter(nn::RMSNorm::kParamWeightName);
          const auto dev = qkv->GetDevice();
          if (qw && kw && qw->GetDevice() == dev && kw->GetDevice() == dev &&
              qw->Dtype() == DataType::kFLOAT32 &&
              kw->Dtype() == DataType::kFLOAT32 && qw->IsContiguous() &&
              kw->IsContiguous() && qw->Dims().size() == 1 &&
              qw->Dims()[0] == D && kw->Dims().size() == 1 &&
              kw->Dims()[0] == D && is_aligned_16(qw) && is_aligned_16(kw)) {
            auto y = std::make_shared<autograd::RotaryFlashAttention>(
                         H_local, KV_local, D, scale, config_.norm_eps,
                         config_.rotary_interleaved, /*is_causal=*/true)
                         ->Apply({qkv, freqs_cis, qw, kw})[0]
                         ->View({B, T, C_local});
            y = (*modules_[kCProjLayerName])({y})[0];
            return {y};
          }
        }
      }
    }
  }
  const int64_t q_size_local = H_local * D;
  const int64_t kv_size_local = KV_local * D;
  // Zero-copy Split into q, k, v so backward writes directly into a single
  // grad_qkv buffer without 3x Fill(0) + AccumulateGrad overhead.
  auto qkv_chunks = qkv->Split({q_size_local, kv_size_local, kv_size_local}, 2);
  // q: (B, T, H_local, D)
  auto q = qkv_chunks[0]->View({B, T, H_local, D});
  // k: (B, T, KV_local, D)
  auto k = qkv_chunks[1]->View({B, T, KV_local, D});
  // v: (B, T, KV_local, D)
  auto v = qkv_chunks[2]->View({B, T, KV_local, D});
  const auto ac = GetCurrentAutocastContext();
  bool rope_transposed = false;
  bool fused_qk_norm_rope = false;
  if (config_.qk_layernorm &&
      config_.position_embedding_type == PositionEmbeddingType::kRoPE &&
      !use_context_parallel && precision_off && no_hooks &&
      q->GetDevice().IsCUDA() && D >= 2 && (D % 2) == 0 &&
      !freqs_cis->requires_grad()) {
    const auto &q_norm_mod = modules_[kQNormLayerName];
    const auto &k_norm_mod = modules_[kKNormLayerName];
    auto is_fp = [](DataType dt) {
      return dt == DataType::kFLOAT32 || dt == DataType::kBFLOAT16 ||
             dt == DataType::kFLOAT16;
    };
    auto &disp = Dispatcher::Instance();
    if (q_norm_mod && k_norm_mod && !q_norm_mod->HasHooks() &&
        !k_norm_mod->HasHooks() && typeid(*q_norm_mod) == typeid(nn::RMSNorm) &&
        typeid(*k_norm_mod) == typeid(nn::RMSNorm) &&
        disp.HasKernel(
            {Device::DeviceType::kCUDA, "RMSNormRotaryEmbeddingForward"}) &&
        disp.HasKernel(
            {Device::DeviceType::kCUDA, "RMSNormRotaryEmbeddingBackward"})) {
      auto qw = q_norm_mod->parameter(nn::RMSNorm::kParamWeightName);
      auto kw = k_norm_mod->parameter(nn::RMSNorm::kParamWeightName);
      const auto dev = q->GetDevice();
      const bool autocast_parity_ok =
          qw && kw &&
          (q->Dtype() == DataType::kFLOAT32 ||
           qw->Dtype() == DataType::kFLOAT32 || !ac.enabled) &&
          (k->Dtype() == DataType::kFLOAT32 ||
           kw->Dtype() == DataType::kFLOAT32 || !ac.enabled);
      if (autocast_parity_ok && k->GetDevice() == dev &&
          qw->GetDevice() == dev && kw->GetDevice() == dev &&
          freqs_cis->GetDevice() == dev && qw->Dims().size() == 1 &&
          qw->Dims()[0] == D && kw->Dims().size() == 1 && kw->Dims()[0] == D &&
          is_fp(q->Dtype()) && is_fp(k->Dtype()) && is_fp(qw->Dtype()) &&
          is_fp(kw->Dtype()) && is_fp(freqs_cis->Dtype()) &&
          ComputeViewStrides(freqs_cis->Dims(), freqs_cis->Strides(),
                             {T, D / 2, 2})
              .has_value()) {
        std::optional<DataType> rope_out_dtype;
        if (ac.enabled && ac.device_type == Device::DeviceType::kCUDA &&
            (ac.autocast_dtype == DataType::kBFLOAT16 ||
             ac.autocast_dtype == DataType::kFLOAT16)) {
          rope_out_dtype = ac.autocast_dtype;
        }
        q = std::make_shared<autograd::RMSNormRotaryEmbedding>(
                config_.norm_eps, config_.rotary_interleaved, rope_out_dtype,
                /*transpose_th=*/true)
                ->Apply({q, qw, freqs_cis})[0];
        k = std::make_shared<autograd::RMSNormRotaryEmbedding>(
                config_.norm_eps, config_.rotary_interleaved, rope_out_dtype,
                /*transpose_th=*/true)
                ->Apply({k, kw, freqs_cis})[0];
        rope_transposed = true;
        fused_qk_norm_rope = true;
      }
    }
  }
  if (!fused_qk_norm_rope) {
    if (config_.qk_layernorm) {
      q = (*modules_[kQNormLayerName])({q})[0];
      k = (*modules_[kKNormLayerName])({k})[0];
    }
    if (config_.position_embedding_type == PositionEmbeddingType::kRoPE) {
      // q: (B, T, H_local, D), k: (B, T, KV_local, D)
      if (!use_context_parallel && precision_off && no_hooks &&
          q->GetDevice().IsCUDA()) {
        std::optional<DataType> rope_out_dtype;
        if (ac.enabled && ac.device_type == Device::DeviceType::kCUDA &&
            (ac.autocast_dtype == DataType::kBFLOAT16 ||
             ac.autocast_dtype == DataType::kFLOAT16)) {
          rope_out_dtype = ac.autocast_dtype;
        }
        std::tie(q, k) = ApplyRotaryEmbedding(
            q, k, freqs_cis, config_.rotary_interleaved, rope_out_dtype,
            /*transpose_th=*/true);
        rope_transposed = true;
      } else {
        std::tie(q, k) =
            ApplyRotaryEmbedding(q, k, freqs_cis, config_.rotary_interleaved);
      }
    }
  }

  // TODO(zbl): use kv cache during inference
  // if (use_kv_) { ... }

  // (B, T, H_local, D) -> (B, H_local, T, D)
  if (!rope_transposed) {
    q = q->Transpose(1, 2);
    k = k->Transpose(1, 2);
  }
  v = v->Transpose(1, 2);

  // TODO(zbl): support flash attention later
  // if (flash_) { ... }

  std::shared_ptr<Tensor> y;
  bool fa_bthd_out = false;
  if (use_context_parallel) {
    y = parallel::AttnForwardFuncWithCP(q, k, v, mask);
  } else {
    auto &disp = Dispatcher::Instance();
    const bool can_use_fa =
        !mask && precision_off && no_hooks && q->GetDevice().IsCUDA() &&
        q->Dtype() == DataType::kBFLOAT16 && k->GetDevice() == q->GetDevice() &&
        v->GetDevice() == q->GetDevice() && k->Dtype() == DataType::kBFLOAT16 &&
        v->Dtype() == DataType::kBFLOAT16 && (D == 64 || D == 128) &&
        (H_local % KV_local == 0) && has_valid_causal_source_fa &&
        fa_strides_ok(q) && fa_strides_ok(k) && fa_strides_ok(v) &&
        is_aligned_16(q) && is_aligned_16(k) && is_aligned_16(v) &&
        disp.HasKernel({Device::DeviceType::kCUDA, "FlashAttentionForward"}) &&
        disp.HasKernel({Device::DeviceType::kCUDA, "FlashAttentionBackward"});
    if (can_use_fa) {
      y = std::make_shared<autograd::FlashAttention>(H_local, KV_local, D,
                                                     scale, /*is_causal=*/true)
              ->Apply({q, k, v})[0];
      fa_bthd_out = true;
    } else {
      std::shared_ptr<Tensor> att;
      std::shared_ptr<Tensor> v_for_attn;
      const bool use_external_repeat_kv =
          n_rep_ > 1 && !q->GetDevice().IsCPU() && !q->GetDevice().IsCUDA();
      if (use_external_repeat_kv) {
        // Avoid 5D Expand + CubSumOp backward on external backends whose
        // Reduction kernels require contiguous input and alter FP32 sum order.
        auto k_rep = RepeatKVHeads(k, n_rep_);
        v_for_attn = RepeatKVHeads(v, n_rep_);
        att = q->Matmul(k_rep->Transpose(-2, -1));
      } else if (n_rep_ > 1) {
        // Zero-copy GQA: expand KV heads via stride-0 broadcast instead of
        // materializing RepeatInterleave + Contiguous copies.
        auto q_gqa = q->View({B, KV_local, n_rep_, T, D});
        auto k_t_gqa = k->Transpose(-2, -1)->Unsqueeze(2)->Expand(
            {B, KV_local, n_rep_, D, T});
        v_for_attn = v->Unsqueeze(2)->Expand({B, KV_local, n_rep_, T, D});
        att = q_gqa->Matmul(k_t_gqa)->View({B, H_local, T, T});
      } else {
        att = q->Matmul(k->Transpose(-2, -1));
        v_for_attn = v;
      }
      auto is_sms_in_dtype = [](DataType dt) {
        return dt == DataType::kFLOAT32 || dt == DataType::kBFLOAT16 ||
               dt == DataType::kFLOAT16;
      };
      auto is_sms_mask_dtype = [](DataType dt) {
        return dt == DataType::kFLOAT32 || dt == DataType::kBFLOAT16 ||
               dt == DataType::kFLOAT16 || dt == DataType::kUINT8 ||
               dt == DataType::kINT32 || dt == DataType::kINT64;
      };
      auto &disp = Dispatcher::Instance();
      const bool has_sms_kernels =
          disp.HasKernel(
              {Device::DeviceType::kCUDA, "ScaledMaskedSoftmaxForward"}) &&
          disp.HasKernel(
              {Device::DeviceType::kCUDA, "ScaledMaskedSoftmaxBackward"});
      const auto bias_it = buffers_.find(kParamBiasName);
      const bool has_valid_causal_source =
          config_.position_embedding_type == PositionEmbeddingType::kRoPE ||
          (config_.position_embedding_type ==
               PositionEmbeddingType::kLearnedAbsolute &&
           bias_it != buffers_.end() && bias_it->second &&
           bias_it->second->GetDevice() == att->GetDevice() &&
           bias_it->second->Dims().size() == 4 &&
           bias_it->second->Dims()[2] >= T && bias_it->second->Dims()[3] >= T);
      const bool use_implicit_causal =
          !mask && precision_off && no_hooks && att->GetDevice().IsCUDA() &&
          is_sms_in_dtype(att->Dtype()) && has_sms_kernels &&
          has_valid_causal_source;
      if (use_implicit_causal) {
        att = std::make_shared<autograd::ScaledMaskedSoftmax>(
                  scale, -std::numeric_limits<float>::infinity(),
                  /*invert_mask=*/false, /*is_causal=*/true)
                  ->Apply({att})[0];
      } else {
        std::shared_ptr<Tensor> causal_mask;
        if (!mask) {
          if (config_.position_embedding_type == PositionEmbeddingType::kRoPE) {
            auto ones = std::make_shared<Tensor>(
                nn::function::Ones({T, T})->To(att->GetDevice()));
            mask = nn::function::Triu(ones, 1)->View({1, 1, T, T});
          } else {
            causal_mask = buffers_[kParamBiasName]->Slice(
                {0, 0, 0, 0}, {1, 1, T, T}, {1, 1, 1, 1});
          }
        }
        const auto &mask_ref = mask ? mask : causal_mask;
        const bool can_fuse_sms =
            precision_off && no_hooks && att->GetDevice().IsCUDA() &&
            is_sms_in_dtype(att->Dtype()) && mask_ref &&
            !mask_ref->requires_grad() &&
            mask_ref->GetDevice() == att->GetDevice() &&
            is_sms_mask_dtype(mask_ref->Dtype()) && att->Dims().size() <= 8 &&
            mask_ref->Dims().size() <= att->Dims().size() && has_sms_kernels;
        if (can_fuse_sms) {
          const bool invert_mask = (mask == nullptr);
          const float fill_val = invert_mask
                                     ? -std::numeric_limits<float>::infinity()
                                     : std::numeric_limits<float>::lowest();
          att = std::make_shared<autograd::ScaledMaskedSoftmax>(scale, fill_val,
                                                                invert_mask)
                    ->Apply({att, mask_ref})[0];
        } else {
          att = att * scale;
          if (mask) {
            att = att->MaskedFill(mask, std::numeric_limits<float>::lowest());
          } else {
            att = att->MaskedFill(causal_mask == 0,
                                  -std::numeric_limits<float>::infinity());
          }
          att = nn::function::Softmax(att, -1);
        }
      }
      if (n_rep_ > 1 && !use_external_repeat_kv) {
        y = att->View({B, KV_local, n_rep_, T, T})
                ->Matmul(v_for_attn)
                ->View({B, H_local, T, D});
      } else {
        y = att->Matmul(v_for_attn);
      }
    }
  }
  // (B, H_local, T, D) -> Transpose(1, 2) -> (B, T, H_local, D) -> (B, T,
  // C_local)
  if (fa_bthd_out) {
    y = y->View({B, T, C_local});
  } else {
    y = y->Transpose(1, 2)->Contiguous()->View({B, T, C_local});
  }
  // output projection
  // (B, T, C_local) -> RowParallelLinear(C, C) -> (B, T, C)
  y = (*modules_[kCProjLayerName])({y})[0];
  // (B, H, C) == (bs, seq_len, n_embd)
  return {y};
}

}  // namespace infini_train::nn
