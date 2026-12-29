#include "infini_train/include/nn/modules/transformer/moe/moe_utils.h"

#include <algorithm>
#include <cstddef>
#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/autograd/scatter.h"
#include "infini_train/include/autograd/scatter_add.h"
#include "infini_train/include/autograd/topk.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn::moe {

std::vector<std::shared_ptr<Tensor>> TopkRoutingWithScoreFunction(
    const std::shared_ptr<Tensor> &logits, int64_t topk, bool use_pre_softmax,
    std::optional<float> scaling_factor,
    const MoEConfig::RouterScoreFunction &score_function) {
  // Megatron TopKRouter returns dense tensors:
  //   routing_probs: [num_tokens, num_experts]
  //   routing_map:   [num_tokens, num_experts], bool
  std::shared_ptr<Tensor> top_probs;
  std::shared_ptr<Tensor> top_indices;

  if (score_function == MoEConfig::RouterScoreFunction::kSoftmax) {
    if (use_pre_softmax) {
      auto scores = function::Softmax(logits, -1);
      auto topk_function = std::make_shared<autograd::TopK>(topk);
      auto topk_outputs = topk_function->Apply({scores});
      top_probs = topk_outputs[0];
      top_indices = topk_outputs[1];
    } else {
      auto topk_function = std::make_shared<autograd::TopK>(topk);
      auto topk_outputs = topk_function->Apply({logits});
      auto top_scores = topk_outputs[0];
      top_indices = topk_outputs[1];
      top_probs = function::Softmax(top_scores, -1);
    }
  } else if (score_function == MoEConfig::RouterScoreFunction::kSigmoid) {
    auto sigmoid_scores = function::Sigmoid(logits);
    auto topk_function = std::make_shared<autograd::TopK>(topk);
    auto topk_outputs = topk_function->Apply({sigmoid_scores});
    top_probs = topk_outputs[0];
    top_indices = topk_outputs[1];
    if (topk > 1) {
      top_probs = top_probs / (top_probs->Sum(-1, true) + 1e-20f);
    }
  } else {
    LOG(FATAL) << "Unsupported MoE router score function";
  }

  if (scaling_factor.has_value()) {
    top_probs = top_probs * scaling_factor.value();
  }

  auto routing_probs = std::make_shared<autograd::Scatter>(logits->Dims())
                           ->Apply({top_probs, top_indices})[0];
  auto routing_map_values = std::make_shared<Tensor>(
      top_indices->Equals(top_indices)->To(DataType::kBOOL));
  auto routing_map = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {logits->GetDevice().type(), "ScatterForward"}, routing_map_values,
      top_indices, logits->Dims());
  return {routing_probs, routing_map};
}

const MoEConfig &RequireMoEConfig(const TransformerConfig &config) {
  CHECK(config.moe_config.has_value())
      << "MoE layer requires TransformerConfig::moe_config";
  return config.moe_config.value();
}

PermutationMetadata BuildPermutationMetadata(
    const std::shared_ptr<Tensor> &routing_map) {
  CHECK(routing_map->Dtype() == DataType::kBOOL);
  CHECK_EQ(routing_map->Dims().size(), 2);

  const int64_t num_tokens = routing_map->Dims()[0];
  const int64_t num_experts = routing_map->Dims()[1];
  CHECK_GT(num_tokens, 0);
  CHECK_GT(num_experts, 0);

  // A same-device transfer preserves the stride of a local CPU slice.
  const Tensor routing_map_cpu = routing_map->Contiguous()->To(Device());
  const auto *routing_map_ptr =
      static_cast<const bool *>(routing_map_cpu.DataPtr());

  std::vector<int64_t> sorted_indices_host;
  std::vector<int64_t> selected_probs_indices_host;
  std::vector<int64_t> tokens_per_expert;
  sorted_indices_host.reserve(routing_map->NumElements());
  selected_probs_indices_host.reserve(routing_map->NumElements());
  tokens_per_expert.reserve(num_experts);

  for (int64_t expert_idx = 0; expert_idx < num_experts; ++expert_idx) {
    int64_t tokens_for_expert = 0;
    for (int64_t token_idx = 0; token_idx < num_tokens; ++token_idx) {
      if (routing_map_ptr[token_idx * num_experts + expert_idx]) {
        sorted_indices_host.push_back(token_idx);
        selected_probs_indices_host.push_back(token_idx * num_experts +
                                              expert_idx);
        ++tokens_for_expert;
      }
    }
    tokens_per_expert.push_back(tokens_for_expert);
  }

  const int64_t num_dispatched_tokens =
      static_cast<int64_t>(sorted_indices_host.size());
  auto sorted_indices_cpu = std::make_shared<Tensor>(
      std::vector<int64_t>{num_dispatched_tokens}, DataType::kINT64, Device());
  auto selected_probs_indices_cpu = std::make_shared<Tensor>(
      std::vector<int64_t>{num_dispatched_tokens}, DataType::kINT64, Device());
  auto expanded_sorted_indices_cpu =
      std::make_shared<Tensor>(std::vector<int64_t>{num_dispatched_tokens, 1},
                               DataType::kINT64, Device());
  auto tokens_per_expert_cpu = std::make_shared<Tensor>(
      std::vector<int64_t>{num_experts}, DataType::kINT64, Device());
  if (num_dispatched_tokens > 0) {
    const size_t dispatched_bytes =
        static_cast<size_t>(num_dispatched_tokens) * sizeof(int64_t);
    sorted_indices_cpu->CopyFromHost(sorted_indices_host.data(),
                                     dispatched_bytes);
    selected_probs_indices_cpu->CopyFromHost(selected_probs_indices_host.data(),
                                             dispatched_bytes);
    expanded_sorted_indices_cpu->CopyFromHost(sorted_indices_host.data(),
                                              dispatched_bytes);
  }
  tokens_per_expert_cpu->CopyFromHost(
      tokens_per_expert.data(), tokens_per_expert.size() * sizeof(int64_t));
  auto to_device = [&](const std::shared_ptr<Tensor> &cpu_tensor)
      -> std::shared_ptr<Tensor> {
    if (routing_map->GetDevice().type() == Device::DeviceType::kCPU) {
      return cpu_tensor;
    }
    return std::make_shared<Tensor>(cpu_tensor->To(routing_map->GetDevice()));
  };

  return {to_device(sorted_indices_cpu), to_device(expanded_sorted_indices_cpu),
          to_device(selected_probs_indices_cpu), tokens_per_expert_cpu};
}

PermutationResult Permute(const std::shared_ptr<Tensor> &tokens,
                          const std::shared_ptr<Tensor> &probs,
                          const std::shared_ptr<Tensor> &routing_map) {
  CHECK_EQ(tokens->Dims().size(), 2);
  CHECK(probs->Dims() == routing_map->Dims());
  CHECK(routing_map->Dtype() == DataType::kBOOL);

  const int64_t hidden_size = tokens->Dims()[1];
  auto metadata = BuildPermutationMetadata(routing_map);
  const int64_t num_dispatched_tokens = metadata.sorted_indices->Dims()[0];

  std::shared_ptr<Tensor> permuted_input;
  std::shared_ptr<Tensor> permuted_probs;
  if (num_dispatched_tokens == 0) {
    permuted_input =
        std::make_shared<Tensor>(std::vector<int64_t>{0, hidden_size},
                                 tokens->Dtype(), tokens->GetDevice());
    permuted_probs = std::make_shared<Tensor>(
        std::vector<int64_t>{0}, probs->Dtype(), probs->GetDevice());
  } else {
    auto expanded_sorted_indices = metadata.expanded_sorted_indices;
    if (hidden_size != 1) {
      expanded_sorted_indices =
          metadata.expanded_sorted_indices->RepeatInterleave(hidden_size, 1);
    }
    permuted_input = tokens->Gather(0, expanded_sorted_indices);
    // Gather uses dense indices into the local expert columns. Flattening
    // one column alone can still leave a strided vector.
    permuted_probs = probs->Contiguous()->View({-1})->Gather(
        0, metadata.selected_probs_indices);
  }

  return {permuted_input, permuted_probs, metadata};
}

std::shared_ptr<Tensor> Unpermute(
    const std::shared_ptr<Tensor> &permuted_tokens,
    const PermutationMetadata &metadata,
    const std::vector<int64_t> &restore_shape) {
  CHECK_EQ(permuted_tokens->Dims().size(), 2);
  CHECK_EQ(restore_shape.size(), 2);
  auto scatter_indices = metadata.expanded_sorted_indices;
  const int64_t hidden_size = restore_shape[1];
  if (hidden_size != 1) {
    scatter_indices =
        metadata.expanded_sorted_indices->RepeatInterleave(hidden_size, 1);
  }
  return std::make_shared<autograd::ScatterAdd>(0, restore_shape)
      ->Apply({permuted_tokens, scatter_indices})[0];
}

}  // namespace infini_train::nn::moe
