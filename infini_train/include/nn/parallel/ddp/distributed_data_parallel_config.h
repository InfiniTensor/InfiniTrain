#pragma once

#include <cstddef>

namespace infini_train::nn::parallel {
namespace {
// Default bucket size in alignment with PyTorch
constexpr int kFirstBucketCapMB = 1;
constexpr int kNormalBucketCapMB = 25;
}  // namespace

class DistributedDataParallelConfig {
 public:
  // ======================================================
  // Reducer-related args
  // Ref:
  // https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html
  // ======================================================
  // Max capacity for each bucket(in MB).
  size_t first_bucket_cap_mb = kFirstBucketCapMB;
  size_t normal_bucket_cap_mb = kNormalBucketCapMB;
  // Optional byte-granular overrides (> 0 takes precedence over *_mb).
  size_t first_bucket_cap_bytes = 0;
  size_t normal_bucket_cap_bytes = 0;

  // When set true, map param.grad directly to the slice of bucket.flat(same
  // address in memory) instead of memcpy.
  bool gradient_as_bucket_view = true;

  // Whether to enable gradient bucketing.
  bool gradient_bucketing_enabled = true;

  // Handle unused parameters (e.g., sparsely routed MoE experts, even with
  // EP=1). Does not traverse the autograd graph to detect unused parameters.
  // Requires overlap_grad_reduce=false; supports ZeRO-0/1/2.
  // ZeRO-0 synchronizes all gradients in a fixed order at FinishGradSync(),
  // treating missing gradients as zero.
  bool handle_unused_parameters = false;

  // ======================================================
  // DistributedOptimizer-related args
  // Ref:
  // https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/distributed/distributed_data_parallel_config.py
  // ======================================================
  // Whether to overlap gradient reduce-scatter/all-reduce with backward
  // compute. In this case, grad reduce is triggered immediately when a grad is
  // ready or till all grads are ready.
  bool overlap_grad_reduce = true;

  // ZeRO-DP stage for memory optimization.
  //   ZeRO-0: Disabled; use the classic DDP reducer path.
  //   ZeRO-1: Optimizer states partitioning
  //   ZeRO-2: Gradients partitioning
  //   ZeRO-3: Parameters partitioning
  int zero_stage = 0;

  // Whether to overlap parameter all-gather with forward compute.
  bool overlap_param_gather = true;

  // Whether to average values inside collectives (divide by world size) instead
  // of summing.
  bool average_in_collective = true;

  // Whether to check NaNs/Infs/unusually large in gradients before collectives.
  // TODO(zbl): Unused by now, to be implemented in
  // ParamAndGradBucketGroup::StartGradSync()
  bool check_for_nan_in_grad = false;
  bool check_for_large_grads = false;

  // Number of DistributedOptimizer instances.
  // Multiple DistOpt is used for building hierarchical collective groups for
  // param/grad.
  // TODO(zbl): Unused by now, to be implemented in ParamAndGradBucketGroup
  int num_distributed_optimizer_instances = 1;

  // Maximum number of parameters in each ParamAndGradBucket.
  // NOTE(zbl): This is distinct from DDP Reducer's MB-based bucket caps.
  size_t bucket_size_in_elements = 1000000;

  // Whether to pad bucket sizes to improve NCCL bus bandwidth utilization.
  bool pad_buckets_for_high_nccl_busbw = false;

  // Whether to broadcast module buffers (e.g., BatchNorm running statistics)
  // from rank 0 in the dense data-parallel group before each training forward.
  bool broadcast_buffers = false;
};
}  // namespace infini_train::nn::parallel
