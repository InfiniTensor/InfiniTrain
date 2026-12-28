#include "infini_train/include/nn/modules/transformer/transformer.h"

#include <stdint.h>

#include <algorithm>
#include <cstdio>
#include <map>
#include <optional>
#include <ostream>
#include <string>
#include <typeinfo>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/sparse.h"
#include "infini_train/include/nn/modules/transformer/causal_self_attention.h"
#include "infini_train/include/nn/modules/transformer/mlp.h"
#include "infini_train/include/nn/modules/transformer/moe/moe_layer.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/nn/parallel/context_parallel.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/rank.h"
#include "infini_train/include/nn/parallel/tensor_parallel.h"
#include "infini_train/include/nn/parallel/utils.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/checkpoint.h"
#include "infini_train/include/utils/precision_check_config.h"

namespace infini_train::nn {
namespace {
bool IsSupportedNormFp(DataType dtype) {
  return dtype == DataType::kFLOAT32 || dtype == DataType::kBFLOAT16 ||
         dtype == DataType::kFLOAT16;
}

std::optional<DataType> GetAutocastNarrowDtype() {
  const auto ac = GetCurrentAutocastContext();
  if (ac.enabled && ac.device_type == Device::DeviceType::kCUDA &&
      (ac.autocast_dtype == DataType::kBFLOAT16 ||
       ac.autocast_dtype == DataType::kFLOAT16)) {
    return ac.autocast_dtype;
  }
  return std::nullopt;
}

bool IsStandardColParallelLinear(const Module &mod) {
  return typeid(mod) == typeid(parallel::ColumnParallelLinear) &&
         !mod.HasHooks();
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> ApplyResidualNorm(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &pending_residual,
    const std::shared_ptr<Module> &norm_mod, std::optional<DataType> out_dtype,
    bool return_residual, bool precision_off) {
  const bool no_norm_hooks = precision_off && norm_mod && !norm_mod->HasHooks();
  const bool is_rms = no_norm_hooks && typeid(*norm_mod) == typeid(RMSNorm);
  const bool is_ln =
      no_norm_hooks && typeid(*norm_mod) == typeid(nn::LayerNorm);
  const auto &disp = Dispatcher::Instance();
  const auto dev = input->GetDevice();

  if (pending_residual) {
    const bool same_dev_shape = pending_residual->GetDevice() == dev &&
                                pending_residual->Dims() == input->Dims() &&
                                !input->Dims().empty() &&
                                IsSupportedNormFp(input->Dtype()) &&
                                IsSupportedNormFp(pending_residual->Dtype());
    if (same_dev_shape && dev.IsCUDA() && is_rms) {
      auto *rms = static_cast<RMSNorm *>(norm_mod.get());
      const auto &weight = norm_mod->parameter(RMSNorm::kParamWeightName);
      const DataType res_dtype =
          PromoteDataTypes(input->Dtype(), pending_residual->Dtype());
      const bool autocast_ok =
          out_dtype.has_value() || res_dtype == DataType::kFLOAT32 ||
          (weight && weight->Dtype() == DataType::kFLOAT32) ||
          !GetCurrentAutocastContext().enabled;
      if (weight && weight->GetDevice() == dev && weight->Dims().size() == 1U &&
          weight->Dims()[0] == input->Dims().back() &&
          IsSupportedNormFp(weight->Dtype()) && autocast_ok &&
          disp.HasKernel({dev.type(), "ResidualAddRMSNormForward"}) &&
          disp.HasKernel({dev.type(), "ResidualAddRMSNormBackward"})) {
        auto outs = std::make_shared<autograd::ResidualAddRMSNorm>(
                        rms->eps(), out_dtype, return_residual)
                        ->Apply({input, pending_residual, weight});
        return {outs[0], outs[1]};
      }
    }
    if (same_dev_shape && dev.IsCUDA() && is_ln) {
      auto *ln = static_cast<nn::LayerNorm *>(norm_mod.get());
      const auto &weight = norm_mod->parameter(nn::LayerNorm::kParamWeightName);
      const auto &bias = norm_mod->parameter(nn::LayerNorm::kParamBiasName);
      const DataType res_dtype =
          PromoteDataTypes(input->Dtype(), pending_residual->Dtype());
      const bool autocast_ok =
          out_dtype.has_value() || res_dtype == DataType::kFLOAT32 ||
          (weight && weight->Dtype() == DataType::kFLOAT32) ||
          (bias && bias->Dtype() == DataType::kFLOAT32) ||
          !GetCurrentAutocastContext().enabled;
      if (weight && bias && weight->GetDevice() == dev &&
          bias->GetDevice() == dev && weight->Dims().size() == 1U &&
          bias->Dims().size() == 1U && input->Dims().size() >= 2U &&
          input->Dims().back() <= weight->Dims()[0] &&
          input->Dims().back() <= bias->Dims()[0] &&
          IsSupportedNormFp(weight->Dtype()) &&
          IsSupportedNormFp(bias->Dtype()) && autocast_ok &&
          disp.HasKernel({dev.type(), "ResidualAddLayerNormForward"}) &&
          disp.HasKernel({dev.type(), "ResidualAddLayerNormBackward"})) {
        auto outs = std::make_shared<autograd::ResidualAddLayerNorm>(
                        ln->eps(), out_dtype, return_residual)
                        ->Apply({input, pending_residual, weight, bias});
        return {outs[0], outs[1]};
      }
    }
    auto summed = input + pending_residual;
    if (out_dtype.has_value() && dev.IsCUDA() && is_rms) {
      return {summed, static_cast<RMSNorm *>(norm_mod.get())
                          ->ForwardWithDtype(summed, out_dtype)};
    }
    if (out_dtype.has_value() && dev.IsCUDA() && is_ln) {
      return {summed, static_cast<nn::LayerNorm *>(norm_mod.get())
                          ->ForwardWithDtype(summed, out_dtype)};
    }
    return {summed, (*norm_mod)({summed})[0]};
  }

  if (out_dtype.has_value() && dev.IsCUDA() && is_rms) {
    return {input, static_cast<RMSNorm *>(norm_mod.get())
                       ->ForwardWithDtype(input, out_dtype)};
  }
  if (out_dtype.has_value() && dev.IsCUDA() && is_ln) {
    return {input, static_cast<nn::LayerNorm *>(norm_mod.get())
                       ->ForwardWithDtype(input, out_dtype)};
  }
  return {input, (*norm_mod)({input})[0]};
}

std::vector<std::shared_ptr<Tensor>> RunTransformerLayers(
    const std::shared_ptr<nn::ModuleList> &layers, size_t start, size_t end,
    const std::vector<std::shared_ptr<Tensor>> &inputs,
    bool return_pending = false) {
  const bool precision_off =
      !StrideFeedback::Instance().PureViewOnly() &&
      utils::PrecisionCheckEnv::Instance().GetConfig().level ==
          utils::PrecisionCheckLevel::kOff;
  const bool allow_pending_chain = precision_off && layers &&
                                   !layers->HasHooks() &&
                                   inputs[0]->GetDevice().IsCUDA();
  auto hidden = inputs[0];
  std::shared_ptr<Tensor> pending;
  auto layer_inputs = inputs;
  for (size_t layer_idx = start; layer_idx < end; ++layer_idx) {
    const auto &layer_mod = (*layers)[layer_idx];
    const bool is_std_layer = allow_pending_chain &&
                              typeid(*layer_mod) == typeid(TransformerLayer) &&
                              !layer_mod->HasHooks();
    if (is_std_layer) {
      layer_inputs[0] = hidden;
      auto outs = static_cast<TransformerLayer *>(layer_mod.get())
                      ->ForwardWithResidual(layer_inputs, pending,
                                            /*return_pending=*/true);
      hidden = std::move(outs[0]);
      pending = std::move(outs[1]);
    } else {
      if (pending) {
        hidden = hidden + pending;
        pending.reset();
      }
      layer_inputs[0] = hidden;
      hidden = (*layer_mod)(layer_inputs)[0];
    }
  }
  if (return_pending && pending) {
    return {hidden, pending};
  }
  if (pending) {
    hidden = hidden + pending;
  }
  return {hidden};
}

std::vector<std::shared_ptr<Tensor>> CheckpointTransformerLayers(
    const std::shared_ptr<nn::ModuleList> &layers, size_t start, size_t end,
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  auto forward_fn =
      [layers, start,
       end](const std::vector<std::shared_ptr<Tensor>> &checkpoint_inputs) {
        return RunTransformerLayers(layers, start, end, checkpoint_inputs);
      };
  constexpr bool kUseReentrant = false;
  // FIXME(zbl): RNG state preservation is not implemented. Checkpointed layers
  //             must not use Dropout or other random ops that need identical
  //             replay.
  constexpr bool kPreserveRngState = false;
  return utils::checkpoint::Checkpoint(forward_fn, inputs, kUseReentrant,
                                       kPreserveRngState);
}

bool ShouldUseLayerRecompute(const TransformerConfig &config) {
  if (!config.RecomputeEnabled() || !autograd::GradMode::IsEnabled()) {
    return false;
  }
  if (config.recompute_granularity ==
      ActivationRecomputeGranularity::kSelective) {
    LOG(FATAL) << "Selective activation recompute is not implemented yet. Use "
                  "full layer recompute.";
  }
  return config.recompute_granularity == ActivationRecomputeGranularity::kFull;
}

size_t GetRecomputeNumLayers(const TransformerConfig &config) {
  if (config.recompute_method == ActivationRecomputeMethod::kNone) {
    return 1;
  }
  CHECK_GE(config.recompute_num_layers, 1)
      << "recompute_num_layers must be >= 1 when recompute_method is uniform "
         "or block.";
  return static_cast<size_t>(config.recompute_num_layers);
}
}  // namespace

TransformerFirstStage::TransformerFirstStage(const TransformerConfig &config)
    : CloneableModule(kType), config_(config) {
  modules_[kWTELayerName] = std::make_shared<parallel::VocabParallelEmbedding>(
      config_.vocab_size, config_.n_embd,
      parallel::global::GetSequenceParallelEnabled());

  // Only learned absolute position embedding uses a trainable WPE table.
  if (config_.position_embedding_type ==
      PositionEmbeddingType::kLearnedAbsolute) {
    modules_[kWPELayerName] =
        std::make_shared<Embedding>(config_.block_size, config_.n_embd);
    if (parallel::global::GetSequenceParallelEnabled()) {
      modules_[kWPELayerName]
          ->parameter(Embedding::kParamWeightName)
          ->set_sequence_parallel(true);
    }
  } else if (config_.position_embedding_type != PositionEmbeddingType::kRoPE) {
    LOG(FATAL) << "Unsupported position embedding type";
  }
}

std::vector<std::shared_ptr<Tensor>> TransformerFirstStage::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input) {
  // (B, T)
  auto x1 = input[0];
  CHECK_LE(x1->Dims()[1], config_.block_size)
      << "Cannot forward sequence of length " << x1->Dims()[1]
      << ", block size is only " << config_.block_size;
  const auto device = x1->GetDevice();

  // (B, T) -> Embedding(V_local, C) -> (B, T, C)
  auto tok_emb = (*modules_[kWTELayerName])({x1});

  // Add position embedding only for models that use learned absolute position
  // encoding.
  if (modules_.contains(kWPELayerName)) {
    // (T_local)
    // NOTE(zbl): Slice pos sequence when SP is enabled
    auto tp_world_size = nn::parallel::global::GetTensorParallelSize();
    auto sequence_parallel_enabled =
        nn::parallel::global::GetSequenceParallelEnabled();
    int tp_rank = 0;
    if (tp_world_size > 1) {
      auto tp_group = nn::parallel::ProcessGroupFactory::Instance()->Get(
          nn::parallel::GetTensorParallelProcessGroupName(
              device.Rank().GlobalRank()));
      tp_rank = tp_group->GetGroupRank(device.Rank().GlobalRank());
    }
    const int64_t full_t =
        x1->Dims()[1] * nn::parallel::global::GetContextParallelSize();
    int64_t t_local = sequence_parallel_enabled ? x1->Dims()[1] / tp_world_size
                                                : x1->Dims()[1];
    auto pos = nn::parallel::SliceAlongCPRegionFunc(
        nn::init::Arange(0, full_t, infini_train::DataType::kINT64, device), 0);
    if (sequence_parallel_enabled) {
      pos = pos->Slice(0, tp_rank * t_local, (tp_rank + 1) * t_local);
    }

    // (T) -> Embedding(T_max, C) -> (T, C)
    auto pos_emb = (*modules_[kWPELayerName])({pos});
    // (B, T, C)
    return {tok_emb[0] + pos_emb[0]};
  } else {
    // For RoPE-based models (LLaMA3), no absolute position embedding is needed.
    // (B, T, C)
    return tok_emb;
  }
}

TransformerLayer::TransformerLayer(const nn::TransformerConfig &config)
    : CloneableModule(kType) {
  switch (config.norm_type) {
    case NormType::kLayerNorm:
      modules_[kLn1LayerName] =
          std::make_shared<nn::LayerNorm>(std::vector<int64_t>{config.n_embd});
      modules_[kLn2LayerName] =
          std::make_shared<nn::LayerNorm>(std::vector<int64_t>{config.n_embd});
      break;
    case NormType::kRMSNorm:
      modules_[kLn1LayerName] =
          std::make_shared<RMSNorm>(config.n_embd, config.norm_eps);
      modules_[kLn2LayerName] =
          std::make_shared<RMSNorm>(config.n_embd, config.norm_eps);
      break;
    default:
      LOG(FATAL) << "Unsupported norm type";
  }

  modules_[kAttnLayerName] = std::make_shared<CausalSelfAttention>(config);
  if (config.ffn_type == FFNType::kMoE) {
    modules_[kMlpLayerName] = std::make_shared<moe::MoELayer>(config);
  } else {
    modules_[kMlpLayerName] = std::make_shared<MLP>(config);
  }
}

std::vector<std::shared_ptr<Tensor>> TransformerLayer::ForwardWithResidual(
    const std::vector<std::shared_ptr<Tensor>> &x,
    const std::shared_ptr<Tensor> &pending_residual, bool return_pending) {
  const bool precision_off =
      !StrideFeedback::Instance().PureViewOnly() &&
      utils::PrecisionCheckEnv::Instance().GetConfig().level ==
          utils::PrecisionCheckLevel::kOff;
  const auto ac_narrow =
      precision_off ? GetAutocastNarrowDtype() : std::optional<DataType>{};

  const auto &ln1_mod = modules_[kLn1LayerName];
  const auto &attn_mod = modules_[kAttnLayerName];
  const auto &ln2_mod = modules_[kLn2LayerName];
  const auto &mlp_mod = modules_[kMlpLayerName];

  std::optional<DataType> ln1_out_dtype;
  if (ac_narrow.has_value() &&
      typeid(*attn_mod) == typeid(CausalSelfAttention) &&
      !attn_mod->HasHooks() &&
      IsStandardColParallelLinear(
          attn_mod->module(CausalSelfAttention::kCAttnLayerName))) {
    ln1_out_dtype = ac_narrow;
  }

  auto [res1, ln1_out] =
      ApplyResidualNorm(x[0], pending_residual, ln1_mod, ln1_out_dtype,
                        /*return_residual=*/true, precision_off);

  std::vector<std::shared_ptr<Tensor>> attn_input = {ln1_out};
  if (x.size() > 1) {
    attn_input.push_back(x[1]);  // freqs_cis
  }
  if (x.size() > 2) {
    attn_input.push_back(x[2]);  // start_pos
  }
  if (x.size() > 3) {
    attn_input.push_back(x[3]);  // mask
  }

  auto attn_out = (*attn_mod)(attn_input)[0];

  std::optional<DataType> ln2_out_dtype;
  if (ac_narrow.has_value() && typeid(*mlp_mod) == typeid(MLP) &&
      !mlp_mod->HasHooks() &&
      IsStandardColParallelLinear(mlp_mod->module(MLP::kCFcLayerName))) {
    ln2_out_dtype = ac_narrow;
  }

  auto [res2, ln2_out] =
      ApplyResidualNorm(res1, attn_out, ln2_mod, ln2_out_dtype,
                        /*return_residual=*/true, precision_off);
  auto mlp_out = (*mlp_mod)({ln2_out})[0];
  if (return_pending) {
    return {res2, mlp_out};
  }
  return {res2 + mlp_out};
}

std::vector<std::shared_ptr<Tensor>> TransformerLayer::Forward(
    const std::vector<std::shared_ptr<Tensor>> &x) {
  return ForwardWithResidual(x, /*pending_residual=*/nullptr,
                             /*return_pending=*/false);
}

TransformerChunk::TransformerChunk(const TransformerConfig &config,
                                   int start_layer, int end_layer)
    : CloneableModule(kType), config_(config) {
  std::vector<std::shared_ptr<nn::Module>> h;
  for (int64_t i = start_layer; i < end_layer; ++i) {
    auto layer = std::make_shared<TransformerLayer>(config);
    h.push_back(layer);
  }
  modules_[kHLayerName] = std::make_shared<nn::ModuleList>(std::move(h));
}

std::vector<std::shared_ptr<Tensor>> TransformerChunk::ForwardWithResidual(
    const std::vector<std::shared_ptr<Tensor>> &x, bool return_pending) {
  auto x1 = x[0];
  auto layers =
      std::dynamic_pointer_cast<nn::ModuleList>(modules_[kHLayerName]);
  CHECK(layers);

  // Check if we need to pass RoPE parameters (for LLaMA3 style models).
  std::vector<std::shared_ptr<Tensor>> layer_inputs = {x1};
  if (config_.position_embedding_type == PositionEmbeddingType::kRoPE) {
    // For RoPE models, we need to prepare freqs_cis and potentially other
    // parameters
    const auto device = x1->GetDevice();

    // Init freqs_cis on device only once
    if (buffers_[kFreqsCisName] == nullptr) {
      int64_t head_dim = config_.n_embd / config_.n_head;
      autograd::NoGradGuard no_grad;
      buffers_[kFreqsCisName] = PrecomputeFreqsCis(
          head_dim, config_.block_size * 2, config_.rope_theta,
          config_.use_scaled_rope, device);
    }

    const auto local_t =
        x1->Dims()[1] * nn::parallel::global::GetSequenceParallelSize();
    const auto full_t =
        local_t * nn::parallel::global::GetContextParallelSize();

    auto freqs_view = nn::parallel::SliceAlongCPRegionFunc(
        buffers_[kFreqsCisName]->Slice(0, 0, full_t, 1), 0);

    std::shared_ptr<Tensor> mask;
    if (nn::parallel::global::GetContextParallelSize() == 1) {
      const bool precision_off =
          utils::PrecisionCheckEnv::Instance().GetConfig().level ==
          utils::PrecisionCheckLevel::kOff;
      auto &disp = Dispatcher::Instance();
      bool can_skip_mask = precision_off && device.IsCUDA() &&
                           IsSupportedNormFp(x1->Dtype()) && !HasHooks() &&
                           !layers->HasHooks() &&
                           disp.HasKernel({Device::DeviceType::kCUDA,
                                           "ScaledMaskedSoftmaxForward"}) &&
                           disp.HasKernel({Device::DeviceType::kCUDA,
                                           "ScaledMaskedSoftmaxBackward"});
      if (can_skip_mask) {
        for (const auto &layer_mod : *layers) {
          if (!layer_mod || typeid(*layer_mod) != typeid(TransformerLayer) ||
              layer_mod->HasHooks()) {
            can_skip_mask = false;
            break;
          }
          const auto &attn_mod =
              layer_mod->module(TransformerLayer::kAttnLayerName);
          if (typeid(attn_mod) != typeid(CausalSelfAttention) ||
              attn_mod.HasHooks()) {
            can_skip_mask = false;
            break;
          }
        }
      }
      if (!can_skip_mask) {
        auto ones = std::make_shared<Tensor>(
            nn::function::Ones({local_t, local_t})->To(device));
        mask = nn::function::Triu(ones, 1)->View({1, 1, local_t, local_t});
      }
    } else {
      mask = nn::parallel::MakeCausalMaskAlongCPRegionFunc(local_t, device);
    }

    std::shared_ptr<Tensor> start_pos_ptr = nullptr;

    layer_inputs = {x1, freqs_view, start_pos_ptr, mask};
  } else if (config_.position_embedding_type !=
             PositionEmbeddingType::kLearnedAbsolute) {
    LOG(FATAL) << "Unsupported position embedding type";
  }

  if (!ShouldUseLayerRecompute(config_)) {
    return RunTransformerLayers(
        layers, 0, static_cast<size_t>(layers->end() - layers->begin()),
        layer_inputs, return_pending);
  }

  const size_t num_layers =
      static_cast<size_t>(layers->end() - layers->begin());
  const size_t recompute_num_layers = GetRecomputeNumLayers(config_);
  switch (config_.recompute_method) {
    case ActivationRecomputeMethod::kNone: {
      for (size_t layer_idx = 0; layer_idx < num_layers; ++layer_idx) {
        layer_inputs[0] = x1;
        x1 = CheckpointTransformerLayers(layers, layer_idx, layer_idx + 1,
                                         layer_inputs)[0];
      }
      break;
    }
    case ActivationRecomputeMethod::kUniform: {
      size_t layer_idx = 0;
      while (layer_idx < num_layers) {
        auto chunk_end = std::min(layer_idx + recompute_num_layers, num_layers);
        layer_inputs[0] = x1;
        x1 = CheckpointTransformerLayers(layers, layer_idx, chunk_end,
                                         layer_inputs)[0];
        layer_idx = chunk_end;
      }
      break;
    }
    case ActivationRecomputeMethod::kBlock: {
      const size_t checkpoint_layers =
          std::min(recompute_num_layers, num_layers);
      for (size_t layer_idx = 0; layer_idx < num_layers; ++layer_idx) {
        layer_inputs[0] = x1;
        if (layer_idx < checkpoint_layers) {
          x1 = CheckpointTransformerLayers(layers, layer_idx, layer_idx + 1,
                                           layer_inputs)[0];
        } else {
          x1 = RunTransformerLayers(layers, layer_idx, layer_idx + 1,
                                    layer_inputs)[0];
        }
      }
      break;
    }
    default:
      LOG(FATAL) << "Unsupported activation recompute method.";
  }

  return {x1};
}

std::vector<std::shared_ptr<Tensor>> TransformerChunk::Forward(
    const std::vector<std::shared_ptr<Tensor>> &x) {
  return ForwardWithResidual(x, /*return_pending=*/false);
}

TransformerLastStage::TransformerLastStage(const TransformerConfig &config)
    : CloneableModule(kType), config_(config) {
  switch (config.norm_type) {
    case NormType::kLayerNorm:
      modules_[kLnFLayerName] =
          std::make_shared<nn::LayerNorm>(std::vector<int64_t>{config_.n_embd});
      break;
    case NormType::kRMSNorm:
      modules_[kLnFLayerName] =
          std::make_shared<RMSNorm>(config.n_embd, config.norm_eps);
      break;
    default:
      LOG(FATAL) << "Unsupported norm type";
  }
  // NOTE(zbl): weight-tying is possible but torch script did not do so
  modules_[kLMHeadLayerName] = std::make_shared<parallel::ColumnParallelLinear>(
      /*in_features=*/config_.n_embd, /*out_features=*/config_.vocab_size,
      /*bias=*/config_.add_bias_lm_head,
      // NOTE(zbl): each rank would get sharded [B, T, V_local] as logits
      /*gather_output=*/false,
      /*input_is_parallel=*/false,
      /*skip_bias_add=*/false,
      /*sequence_parallel=*/nn::parallel::global::GetSequenceParallelEnabled());
}

std::vector<std::shared_ptr<Tensor>> TransformerLastStage::ForwardWithResidual(
    const std::vector<std::shared_ptr<Tensor>> &x,
    const std::shared_ptr<Tensor> &pending_residual) {
  const bool precision_off =
      utils::PrecisionCheckEnv::Instance().GetConfig().level ==
      utils::PrecisionCheckLevel::kOff;
  const auto &lnf_mod = modules_[kLnFLayerName];
  const auto &lm_head_mod = modules_[kLMHeadLayerName];
  std::optional<DataType> lnf_out_dtype;
  if (precision_off && IsStandardColParallelLinear(*lm_head_mod)) {
    lnf_out_dtype = GetAutocastNarrowDtype();
  }
  auto [_, lnf_out] =
      ApplyResidualNorm(x[0], pending_residual, lnf_mod, lnf_out_dtype,
                        /*return_residual=*/false, precision_off);
  return (*lm_head_mod)({lnf_out});
}

std::vector<std::shared_ptr<Tensor>> TransformerLastStage::Forward(
    const std::vector<std::shared_ptr<Tensor>> &x) {
  return ForwardWithResidual(x, /*pending_residual=*/nullptr);
}

TransformerModel::TransformerModel(const TransformerConfig config)
    : CloneableModule(kType),
      config_(config),
      stage_info_(nn::parallel::PipelineParallel::GetStageInfo(
          config_.n_layer, nn::parallel::global::GetPipelineParallelSize(),
          nn::parallel::pp_rank,
          nn::parallel::global::GetVirtualPipelineParallelSize())) {
  auto tp_world_size = nn::parallel::global::GetTensorParallelSize();

  // NOTE(zbl): VocabParallelEmbedding requires vocab_size % tp_size == 0
  //            Megatron-LM has an optional argument
  //            `--make-vocab-size-divisible-by`, would do padding to vocab Here
  //            we introduce padding by default, might need modify Tokenizer
  //            correspondingly later
  CHECK_EQ(config.vocab_size % tp_world_size, 0)
      << "Vocab size should be divisible by TP world size";

  std::unordered_map<std::string, std::shared_ptr<nn::Module>> transformer;
  if (stage_info_.is_first_stage) {
    modules_[kPPFirstStageName] =
        std::make_shared<TransformerFirstStage>(config_);
    transformer[TransformerFirstStage::kWTELayerName] =
        modules_[kPPFirstStageName]->mutable_module(
            TransformerFirstStage::kWTELayerName);
    if (config_.position_embedding_type ==
        PositionEmbeddingType::kLearnedAbsolute) {
      transformer[TransformerFirstStage::kWPELayerName] =
          modules_[kPPFirstStageName]->mutable_module(
              TransformerFirstStage::kWPELayerName);
    }
  }

  {
    std::map<int, std::pair<int, std::shared_ptr<TransformerChunk>>>
        start_layer_to_layer_size_and_chunk;
    for (int chunk_idx = 0;
         chunk_idx < stage_info_.layer_ranges_per_chunk.size(); ++chunk_idx) {
      const auto [start_layer, end_layer] =
          stage_info_.layer_ranges_per_chunk[chunk_idx];
      auto chunk =
          std::make_shared<TransformerChunk>(config_, start_layer, end_layer);
      start_layer_to_layer_size_and_chunk[start_layer] =
          std::make_pair(end_layer - start_layer, chunk);
    }
    std::unordered_map<std::string, std::shared_ptr<nn::Module>> h;
    int chunk_idx = 0;
    for (auto &[start_layer, layer_size_and_chunk] :
         start_layer_to_layer_size_and_chunk) {
      auto [layer_size, chunk] = layer_size_and_chunk;
      for (int local_layer = 0; local_layer < layer_size; ++local_layer) {
        const auto global_layer = start_layer + local_layer;
        h[std::to_string(global_layer)] =
            chunk->mutable_module(TransformerChunk::kHLayerName)
                ->mutable_module(std::to_string(local_layer));
      }
      modules_[kPPChunkNamePrefix + std::to_string(chunk_idx)] =
          std::move(chunk);
      ++chunk_idx;
    }
    transformer[TransformerChunk::kHLayerName] =
        std::make_shared<nn::ModuleDict>(std::move(h));
  }

  if (stage_info_.is_last_stage) {
    modules_[kPPLastStageName] =
        std::make_shared<TransformerLastStage>(config_);
    transformer[TransformerLastStage::kLnFLayerName] =
        modules_[kPPLastStageName]->mutable_module(
            TransformerLastStage::kLnFLayerName);
    modules_[TransformerLastStage::kLMHeadLayerName] =
        modules_[kPPLastStageName]->mutable_module(
            TransformerLastStage::kLMHeadLayerName);
  }
  modules_[kTransformerModelName] =
      std::make_shared<nn::ModuleDict>(std::move(transformer));

  // FIXME(jym): Assigning the parameter values of wte to LMHead, which is not
  // real tying operation
  // TODO: Implement real GPT-2 weight tying: make lm_head.weight share the
  // exact same Parameter/Tensor (same shared_ptr/storage) as
  // transformer.wte.weight (pointer aliasing, not value copy), and ensure the
  // tie is applied after loading weights so it won't be overwritten. Also fix
  // GPT2::FromLLMC() loading logic to respect weight tying (do not create/load
  // a separate lm_head.weight tensor; load once into the tied weight) so
  // parameter counting matches PyTorch/PEFT.
  // FIXME(jym): A checkpoint saved with PP > 1 contains independent wte.weight
  // and lm_head.weight tensors. Loading it with PP == 1 aliases both keys to
  // the same destination Tensor, so Module::LoadStateDict copies both values
  // and the final result depends on unordered-map iteration order. Canonicalize
  // tied checkpoint keys, or reject PP > 1 to PP == 1 resharding for tied
  // models until cross-stage weight tying is supported.
  if (config_.tie_weights &&
      nn::parallel::global::GetPipelineParallelSize() == 1) {
    // https://paperswithcode.com/method/weight-tying
    *mutable_module(kTransformerModelName)
         ->mutable_module(TransformerFirstStage::kWTELayerName)
         ->mutable_parameter(
             nn::parallel::VocabParallelEmbedding::kParamWeightName) =
        module(TransformerLastStage::kLMHeadLayerName)
            .parameter(nn::parallel::ColumnParallelLinear::kParamWeightName);
  }
}

ShardedStateDict TransformerModel::BuildShardedStateDict(
    const ShardedStateDictBuildContext &context) const {
  auto state = Module::BuildShardedStateDict(context);
  if (stage_info_.is_last_stage) {
    const auto lm_head_prefix =
        context.logical_prefix.empty()
            ? TransformerLastStage::kLMHeadLayerName
            : context.logical_prefix + "." +
                  TransformerLastStage::kLMHeadLayerName;
    const auto weight_key =
        lm_head_prefix + "." + parallel::ColumnParallelLinear::kParamWeightName;
    state.tensors.at(weight_key).allow_shape_mismatch = true;
  }
  return state;
}

std::vector<std::shared_ptr<Tensor>> TransformerModel::Forward(
    const std::vector<std::shared_ptr<Tensor>> &x) {
  auto x1 = (*modules_[kPPFirstStageName])(x);
  const bool precision_off =
      utils::PrecisionCheckEnv::Instance().GetConfig().level ==
      utils::PrecisionCheckLevel::kOff;
  if (precision_off && stage_info_.is_last_stage &&
      stage_info_.layer_ranges_per_chunk.size() == 1U &&
      !ShouldUseLayerRecompute(config_) && x1.size() == 1U && x1[0] &&
      x1[0]->GetDevice().IsCUDA()) {
    const auto &chunk_mod = modules_[kPPChunkNamePrefix + std::string("0")];
    const auto &last_stage_mod = modules_[kPPLastStageName];
    if (chunk_mod && last_stage_mod &&
        typeid(*chunk_mod) == typeid(TransformerChunk) &&
        !chunk_mod->HasHooks() &&
        typeid(*last_stage_mod) == typeid(TransformerLastStage) &&
        !last_stage_mod->HasHooks()) {
      auto chunk_out = static_cast<TransformerChunk *>(chunk_mod.get())
                           ->ForwardWithResidual(x1, /*return_pending=*/true);
      std::shared_ptr<Tensor> pending =
          chunk_out.size() == 2U ? chunk_out[1] : nullptr;
      return static_cast<TransformerLastStage *>(last_stage_mod.get())
          ->ForwardWithResidual({chunk_out[0]}, pending);
    }
  }
  for (int chunk_idx = 0; chunk_idx < stage_info_.layer_ranges_per_chunk.size();
       ++chunk_idx) {
    x1 = (*modules_[kPPChunkNamePrefix + std::to_string(chunk_idx)])(x1);
  }

  auto res = (*modules_[kPPLastStageName])(x1);
  return res;
}

const TransformerConfig &TransformerModel::Config() const { return config_; }

}  // namespace infini_train::nn
