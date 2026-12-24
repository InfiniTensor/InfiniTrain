#pragma once

#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/device.h"

namespace infini_train {
class Tensor;
enum class DataType : int8_t;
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

class ChunkLayoutTranspose : public Function {
 public:
  static constexpr char kType[] = "ChunkLayoutTransposeFunction";
  ChunkLayoutTranspose();

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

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
  int64_t q_heads_, kv_heads_, head_dim_;
  int64_t seq_len_, batch_size_, channels_;
  DataType compute_dtype_;
  Device device_;
  bool has_bias_;
};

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
  float scale_;
  int64_t seq_len_, batch_size_, q_heads_, kv_heads_, head_dim_;
  DataType compute_dtype_;
};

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
  int64_t batch_size_, q_heads_, seq_len_, kv_heads_, head_dim_;
  DataType compute_dtype_;
};

}  // namespace infini_train::autograd
