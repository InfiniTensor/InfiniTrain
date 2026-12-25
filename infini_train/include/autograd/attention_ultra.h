#pragma once

#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::autograd {

bool IsPathAUltraEnabled();
bool IsRoPEPrecisionFirstEnabled();
DataType GradientType(DataType dtype);

struct ChunkUltraContext {
  bool active = false;
  int64_t batch_size = 0;
  int64_t seq_len = 0;
  std::shared_ptr<Tensor> rope_r_f32;
  std::shared_ptr<Tensor> rope_r_bf16;
  std::shared_ptr<Tensor> freqs_cis;
  bool rotary_interleaved = true;
  std::shared_ptr<Tensor> causal_mask;
  float mask_fill_value = std::numeric_limits<float>::lowest();
};

class ChunkUltraContextGuard {
 public:
  explicit ChunkUltraContextGuard(const ChunkUltraContext &context);
  ~ChunkUltraContextGuard();
  ChunkUltraContextGuard(const ChunkUltraContextGuard &) = delete;
  ChunkUltraContextGuard &operator=(const ChunkUltraContextGuard &) = delete;

 private:
  ChunkUltraContext previous_;
};

const ChunkUltraContext &GetChunkUltraContext();

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
GetOrBuildRoPEMatrices(const std::shared_ptr<Tensor> &freqs_cis,
                       int64_t seq_len, int64_t head_dim, float theta,
                       bool use_scaled, bool interleaved, Device device);
std::shared_ptr<Tensor> GetOrBuildCausalMask(int64_t seq_len, Device device);
std::shared_ptr<Tensor> GetOrBuildOnesVector(int64_t n, DataType dtype,
                                             Device device);

// Transposes between batch-major [B, T, C] and sequence-major [T, B, C] once
// at TransformerChunk entry/exit so all layers keep [T, B, H, D] layout and
// eliminate per-layer Q/K/V/O layout-reordering copies.
class ChunkLayoutTranspose : public Function {
 public:
  static constexpr char kType[] = "ChunkLayoutTransposeFunction";
  ChunkLayoutTranspose();

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

// Fuses packed QKV projection with split into contiguous [T, B, H, D] /
// [T, B, KV, D] tensors so attention consumes Q/K/V directly without Slice or
// Transpose materialization.
class SplitQKVLinear : public Function {
 public:
  static constexpr char kType[] = "SplitQKVLinearFunction";
  SplitQKVLinear(int64_t q_heads, int64_t kv_heads, int64_t head_dim);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &inputs,
      const std::vector<std::shared_ptr<Tensor>> &outputs) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  int64_t q_heads_ = 0;
  int64_t kv_heads_ = 0;
  int64_t head_dim_ = 0;
  int64_t seq_len_ = 0;
  int64_t batch_size_ = 0;
  int64_t channels_ = 0;
  DataType compute_dtype_ = DataType::kFLOAT32;
  Device device_;
  bool has_bias_ = false;
};

// Applies rotary position embeddings in-place on [T, B, H, D] layouts via
// fused CUDA kernels when registered (matching upstream non-FMA FP32 math),
// falling back to cached batched rotation GEMMs on other backends.
class BatchedTRoPE : public Function {
 public:
  static constexpr char kType[] = "BatchedTRoPEFunction";
  BatchedTRoPE(std::shared_ptr<Tensor> r_f32, std::shared_ptr<Tensor> r_bf16,
               std::shared_ptr<Tensor> freqs_cis = nullptr,
               bool interleaved = true);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &inputs,
      const std::vector<std::shared_ptr<Tensor>> &outputs) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  std::shared_ptr<Tensor> r_f32_, r_bf16_, freqs_cis_;
  bool interleaved_ = true;
  bool used_fused_ = false;
  bool fast_q_ = false;
  bool fast_k_ = false;
};

// Computes scaled Q @ K^T scores [R, B*G, T, T] directly over [T, B, H, D] and
// [T, B, G, D] using large-LD strided batched GEMMs without RepeatInterleave.
class InterleavedGqaQK : public Function {
 public:
  static constexpr char kType[] = "InterleavedGqaQKFunction";
  explicit InterleavedGqaQK(float scale);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &inputs,
      const std::vector<std::shared_ptr<Tensor>> &outputs) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  float scale_ = 1.0f;
  int64_t seq_len_ = 0;
  int64_t batch_size_ = 0;
  int64_t q_heads_ = 0;
  int64_t kv_heads_ = 0;
  int64_t head_dim_ = 0;
  DataType compute_dtype_ = DataType::kFLOAT32;
};

// Projects attention weights P [R, B*G, T, T] with V [T, B, G, D] directly
// into contiguous [T, B, H, D] output without RepeatInterleave or Transpose.
class InterleavedGqaPV : public Function {
 public:
  static constexpr char kType[] = "InterleavedGqaPVFunction";
  InterleavedGqaPV(int64_t batch_size, int64_t q_heads);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &inputs,
      const std::vector<std::shared_ptr<Tensor>> &outputs) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  int64_t batch_size_ = 0;
  int64_t q_heads_ = 0;
  int64_t seq_len_ = 0;
  int64_t kv_heads_ = 0;
  int64_t head_dim_ = 0;
  DataType compute_dtype_ = DataType::kFLOAT32;
};

}  // namespace infini_train::autograd
