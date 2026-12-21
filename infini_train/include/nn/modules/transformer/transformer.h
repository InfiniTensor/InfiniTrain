#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/transformer/transformer_config.h"
#include "infini_train/include/nn/parallel/pp/pipeline_parallel.h"
#include "infini_train/include/shard_spec.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
class Device;
enum class DataType : int8_t;
}  // namespace infini_train

namespace infini_train::nn {
class TransformerLayer : public CloneableModule<TransformerLayer> {
 public:
  static constexpr char kType[] = "Layer";
  static constexpr char kLn1LayerName[] = "ln_1";
  static constexpr char kAttnLayerName[] = "attn";
  static constexpr char kLn2LayerName[] = "ln_2";
  static constexpr char kMlpLayerName[] = "mlp";

  explicit TransformerLayer(const TransformerConfig &config);

  std::vector<std::shared_ptr<infini_train::Tensor>> Forward(
      const std::vector<std::shared_ptr<infini_train::Tensor>> &x) override;
};

class TransformerFirstStage : public CloneableModule<TransformerFirstStage> {
 public:
  static constexpr char kType[] = "TransformerFirstStage";
  static constexpr char kWTELayerName[] = "wte";
  static constexpr char kWPELayerName[] = "wpe";

  explicit TransformerFirstStage(const TransformerConfig &config);

  std::vector<std::shared_ptr<infini_train::Tensor>> Forward(
      const std::vector<std::shared_ptr<infini_train::Tensor>> &x) override;

 private:
  TransformerConfig config_;
};

class TransformerChunk : public CloneableModule<TransformerChunk> {
 public:
  static constexpr char kType[] = "TransformerChunk";
  static constexpr char kHLayerName[] = "h";
  static constexpr char kFreqsCisName[] = "freqs_cis";

  TransformerChunk(const TransformerConfig &config, int start_layer,
                   int end_layer);
  TransformerChunk(const TransformerChunk &other);

  void To(Device device) override;
  void To(DataType dtype) override;

  std::vector<std::shared_ptr<infini_train::Tensor>> Forward(
      const std::vector<std::shared_ptr<infini_train::Tensor>> &x) override;

 private:
  void ResetRotaryCache();
  std::shared_ptr<Tensor> EnsureRotaryDevice(Device device);

  // Derived constants stay out of checkpoints. Keep a detached source view
  // to detect storage rebinding, device moves and in-place updates.
  std::shared_ptr<Tensor> rotary_source_, rotary_rows_;
  uint64_t rotary_version_ = 0;
  const TransformerConfig config_;
};

class TransformerLastStage : public CloneableModule<TransformerLastStage> {
 public:
  static constexpr char kType[] = "TransformerLastStage";
  static constexpr char kLnFLayerName[] = "ln_f";
  static constexpr char kLMHeadLayerName[] = "lm_head";

  explicit TransformerLastStage(const TransformerConfig &config);

  std::vector<std::shared_ptr<infini_train::Tensor>> Forward(
      const std::vector<std::shared_ptr<infini_train::Tensor>> &x) override;

 private:
  const TransformerConfig config_;
};

class TransformerModel : public CloneableModule<TransformerModel> {
 public:
  using Module::BuildShardedStateDict;
  static constexpr char kType[] = "Transformer";
  static constexpr char kTransformerModelName[] = "transformer";

  explicit TransformerModel(const TransformerConfig config);

  std::vector<std::shared_ptr<infini_train::Tensor>> Forward(
      const std::vector<std::shared_ptr<infini_train::Tensor>> &x) override;

  const TransformerConfig &Config() const;

  ShardedStateDict BuildShardedStateDict(
      const ShardedStateDictBuildContext &context) const override;

 private:
  const TransformerConfig config_;
  const infini_train::nn::parallel::StageInfo stage_info_;
};

}  // namespace infini_train::nn
