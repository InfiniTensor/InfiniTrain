#pragma once

#include <stdint.h>

#include <memory>
#include <vector>

#include "infini_train/include/nn/lora/lora_config.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/parallel/tensor_parallel.h"
#include "infini_train/include/shard_spec.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::nn::lora {

namespace detail {
// Rank-major, contiguous LoRA-A column shards for ProcessGroup::Scatter.
std::vector<std::shared_ptr<Tensor>> SplitLoRAColumnsForScatter(
    const std::shared_ptr<Tensor> &weight, int64_t local_columns);
}  // namespace detail

// LoRA wrapper for ColumnParallelLinear
// Weight shape: [out_features_per_partition, in_features]
// LoRA A: [rank, in_features] - replicated across TP ranks (implemented as
// Linear) LoRA B: [out_features_per_partition, rank] - sharded like base weight
// (implemented as ColumnParallelLinear with gather_output)
class LoRAColumnParallelLinear : public nn::parallel::ColumnParallelLinear {
 public:
  using Module::BuildShardedStateDict;
  static constexpr char kType[] = "LoRAColumnParallelLinear";

  static constexpr char kParamLoraAName[] = "lora_A";
  static constexpr char kParamLoraBName[] = "lora_B";

  // Constructor wrapping existing ColumnParallelLinear
  LoRAColumnParallelLinear(
      std::shared_ptr<parallel::ColumnParallelLinear> base_module,
      const LoRAConfig &config, int64_t in_features, int64_t out_features);

  // Constructor wrapping existing ColumnParallelLinear (auto-infer dimensions
  // from weight)
  LoRAColumnParallelLinear(
      std::shared_ptr<parallel::ColumnParallelLinear> base_module,
      const LoRAConfig &config);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

  ShardedStateDict BuildShardedStateDict(
      const ShardedStateDictBuildContext &context) const override;

  void MergeWeights();
  void UnmergeWeights();
  bool IsMerged() const;

  std::vector<std::shared_ptr<Tensor>> LoRAParameters() const;

  int64_t in_features() const;
  int64_t out_features() const;
  int64_t rank() const;

 private:
  void InitLoRAWeights();
  void FreezeBaseWeights();

  LoRAConfig config_;
  int64_t in_features_ = 0;
  int64_t out_features_ = 0;
  int64_t out_features_per_partition_ = 0;
  bool merged_ = false;
};

// LoRA wrapper for RowParallelLinear
// Weight shape: [out_features, in_features_per_partition]
// LoRA A: [rank, in_features_per_partition] - sharded like base weight
// (implemented as RowParallelLinear with input_is_parallel) LoRA B:
// [out_features, rank] - replicated (implemented as Linear)
class LoRARowParallelLinear : public nn::parallel::RowParallelLinear {
 public:
  using Module::BuildShardedStateDict;
  static constexpr char kType[] = "LoRARowParallelLinear";
  static constexpr char kParamLoraAName[] = "lora_A";
  static constexpr char kParamLoraBName[] = "lora_B";

  // Constructor wrapping existing RowParallelLinear
  LoRARowParallelLinear(
      std::shared_ptr<parallel::RowParallelLinear> base_module,
      const LoRAConfig &config, int64_t in_features, int64_t out_features);

  // Constructor wrapping existing RowParallelLinear (auto-infer dimensions from
  // weight)
  LoRARowParallelLinear(
      std::shared_ptr<parallel::RowParallelLinear> base_module,
      const LoRAConfig &config);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

  ShardedStateDict BuildShardedStateDict(
      const ShardedStateDictBuildContext &context) const override;

  void MergeWeights();
  void UnmergeWeights();
  bool IsMerged() const;

  std::vector<std::shared_ptr<Tensor>> LoRAParameters() const;

  int64_t in_features() const;
  int64_t out_features() const;
  int64_t rank() const;

 private:
  void InitLoRAWeights();
  void FreezeBaseWeights();

  LoRAConfig config_;
  int64_t in_features_ = 0;
  int64_t out_features_ = 0;
  int64_t in_features_per_partition_ = 0;
  bool merged_ = false;
};

}  // namespace infini_train::nn::lora
