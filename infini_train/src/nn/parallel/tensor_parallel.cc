#include "infini_train/include/nn/parallel/tensor_parallel.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <ostream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/sparse.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/rank.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/nn/parallel/utils.h"
#include "infini_train/include/nn/parallel/work.h"
#include "infini_train/include/shard_spec.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/linear_validation.h"
#include "infini_train/src/stride_feedback_internal.h"
#include "infini_train/src/tensor_access.h"
#include "infini_train/src/view_geometry.h"

namespace infini_train::nn::parallel {

// NOTE(zbl): Reserved for VocabParallelEmbedding, since rank is needed in its
// constructor before any Device exists
//            On other occasions, should use Device::Rank()
thread_local int tp_rank = 0;

std::shared_ptr<Tensor> GatherTensorParallelShard(
    const std::shared_ptr<Tensor>& tensor, int64_t dim) {
  const int tp_size = global::GetTensorParallelSize();
  CHECK_GT(tp_size, 0) << "Tensor Parallel group not initialized";
  if (tp_size == 1) {
    return tensor;
  }

  auto device = tensor->GetDevice();
  auto* tp_group =
      ProcessGroupFactory::Instance(device.type())
          ->Get(GetTensorParallelProcessGroupName(device.Rank().GlobalRank()));
  return AllGatherAlongDim(tensor, dim, tp_group);
}

std::shared_ptr<Tensor> SequenceChunk(const std::shared_ptr<Tensor>& tensor,
                                      int rank, int tp_size) {
  CHECK_GT(tp_size, 0);
  CHECK_GE(rank, 0);
  CHECK_LT(rank, tp_size);
  auto dims = tensor->Dims();
  CHECK(!dims.empty());
  CHECK_GE(dims[0], 0);
  CHECK_EQ(dims[0] % tp_size, 0);
  dims[0] /= tp_size;
  if (!tensor->NumElements())
    return TensorAccess::Alias(*tensor, dims, layout::ContiguousStrides(dims));
  if (tensor->IsContiguous()) {
    // AllGather and GEMM write into these slots, including in legacy mode.
    return std::make_shared<Tensor>(
        *tensor, rank * (tensor->SizeInBytes() / tp_size), dims);
  }
  // ReduceScatter reads shards of a sequence-major transpose. Its first
  // dimension need not span consecutive rows in the underlying storage.
  const auto& strides = tensor->Strides();
  const size_t start = rank * dims[0];
  return TensorAccess::Alias(*tensor, dims, strides,
                             RelativeElementOffset{start * strides[0]});
}

namespace {
// Comm Kernel Call Functions
std::shared_ptr<Tensor> GatherAlongFirstDim(
    const std::shared_ptr<Tensor>& tensor) {
  return GatherTensorParallelShard(tensor, 0);
}

std::shared_ptr<Tensor> GatherAlongLastDim(
    const std::shared_ptr<Tensor>& tensor) {
  return GatherTensorParallelShard(tensor, -1);
}

std::shared_ptr<Tensor> SplitAlongLastDim(
    const std::shared_ptr<Tensor>& tensor) {
  int world_size = global::GetTensorParallelSize();
  CHECK_GT(world_size, 0) << "Tensor Parallel group not initialized";
  if (world_size == 1) {
    // Bypass the function if we are using only 1 GPU.
    return tensor;
  }

  auto device = tensor->GetDevice();
  auto tp_group =
      ProcessGroupFactory::Instance(device.type())
          ->Get(GetTensorParallelProcessGroupName(device.Rank().GlobalRank()));
  auto rank = tp_group->GetGroupRank(device.Rank().GlobalRank());

  auto last_dim_size = tensor->Dims().back() / world_size;
  auto shards = tensor->Split(last_dim_size, -1);
  return shards[rank]->Contiguous();
}

std::shared_ptr<Tensor> Reduce(std::shared_ptr<Tensor> tensor) {
  int world_size = global::GetTensorParallelSize();
  CHECK_GT(world_size, 0) << "Tensor Parallel group not initialized";
  if (world_size == 1) {
    // Bypass the function if we are using only 1 GPU.
    return tensor;
  }

  auto device = tensor->GetDevice();
  auto tp_group =
      ProcessGroupFactory::Instance(device.type())
          ->Get(GetTensorParallelProcessGroupName(device.Rank().GlobalRank()));

  if (tensor.use_count() == 1 && tensor->IsContiguous() &&
      !tensor->requires_grad() && TensorAccess::HasUniqueStorage(*tensor)) {
    tp_group->AllReduce(tensor, comm::ReduceOpType::kSum, false);
    return tensor;
  }
  auto output =
      std::make_shared<Tensor>(tensor->Dims(), tensor->Dtype(), device);
  output->CopyFrom(*tensor);
  if (!tensor->IsContiguous())
    infini_train::detail::RecordStrideEvent("TPReduce", *tensor,
                                            StrideFallbackReason::kCommBoundary,
                                            tensor->SizeInBytes());
  tp_group->AllReduce(output, comm::ReduceOpType::kSum, false);
  return output;
}

std::shared_ptr<Tensor> ReduceScatterAlongFirstDim(
    const std::shared_ptr<Tensor>& tensor) {
  int world_size = global::GetTensorParallelSize();
  CHECK_GT(world_size, 0) << "Tensor Parallel group not initialized";
  if (world_size == 1) {
    // Bypass the function if we are using only 1 GPU.
    return tensor;
  }

  auto device = tensor->GetDevice();
  auto tp_group =
      ProcessGroupFactory::Instance(device.type())
          ->Get(GetTensorParallelProcessGroupName(device.Rank().GlobalRank()));
  return infini_train::nn::parallel::ReduceScatterAlongFirstDim(
      tensor, comm::ReduceOpType::kSum, tp_group);
}

// Autograd Function definitions
class CopyToTPRegion : public autograd::Function {
 public:
  static constexpr char kType[] = "CopyToTPRegionFunction";

  explicit CopyToTPRegion() : autograd::Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>>& input_tensors) override {
    // Each rank should get the same `input`
    // No need to perform Broadcast-like copy
    return {input_tensors[0]->Detach()};
  };

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>>& grad_outputs) override {
    auto grad = grad_outputs[0];
    ReleaseBackwardInputs(grad_outputs);
    return {Reduce(std::move(grad))};
  };
};

class GatherFromTPRegion : public autograd::Function {
 public:
  static constexpr char kType[] = "GatherFromTPRegionFunction";

  explicit GatherFromTPRegion() : autograd::Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>>& input_tensors) override {
    return {GatherAlongLastDim(input_tensors[0])};
  };

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>>& grad_outputs) override {
    // Each rank should get the same `full_grad_output`
    // Perform local split to get corresponding shard
    return {SplitAlongLastDim(grad_outputs[0])};
  };
};

class ScatterToTPRegion : public autograd::Function {
 public:
  static constexpr char kType[] = "ScatterToTPRegionFunction";

  explicit ScatterToTPRegion() : autograd::Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>>& input_tensors) override {
    // Each rank should get the same `input`
    // Perform local split to get corresponding shard
    return {SplitAlongLastDim(input_tensors[0])};
  };

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>>& grad_outputs) override {
    return {GatherAlongLastDim(grad_outputs[0])};
  };
};

class ReduceFromTPRegion : public autograd::Function {
 public:
  static constexpr char kType[] = "ReduceFromTPRegionFunction";

  explicit ReduceFromTPRegion() : autograd::Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>>& input_tensors) override {
    // Perform AllReduceSum to get full output
    return {Reduce(input_tensors[0])};
  };

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>>& grad_outputs) override {
    return {grad_outputs[0]->Detach()};
  };
};

class ReduceScatterToSPRegion : public autograd::Function {
 public:
  static constexpr char kType[] = "ReduceScatterToSPRegionFunction";

  explicit ReduceScatterToSPRegion() : autograd::Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>>& input_tensors) override {
    // FIXME(zbl): Megatron-LM keeps tensor as [S, B, H] by default
    return {ReduceScatterAlongFirstDim(input_tensors[0]->Transpose(0, 1))
                ->Transpose(0, 1)};
  };

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>>& grad_outputs) override {
    // FIXME(zbl): Megatron-LM keeps tensor as [S, B, H] by default
    return {
        GatherAlongFirstDim(grad_outputs[0]->Transpose(0, 1))->Transpose(0, 1)};
  };
};

class GatherFromSPRegion : public autograd::Function {
 public:
  static constexpr char kType[] = "GatherFromSPRegionFunction";

  explicit GatherFromSPRegion() : autograd::Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>>& input_tensors) override {
    // FIXME(zbl): Megatron-LM keeps tensor as [S, B, H] by default
    return {GatherAlongFirstDim(input_tensors[0]->Transpose(0, 1))
                ->Transpose(0, 1)};
  };

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>>& grad_outputs) override {
    // FIXME(zbl): Megatron-LM keeps tensor as [S, B, H] by default
    return {ReduceScatterAlongFirstDim(grad_outputs[0]->Transpose(0, 1))
                ->Transpose(0, 1)};
  };
};

void LinearResetParameters(std::shared_ptr<Tensor> weight,
                           std::shared_ptr<Tensor> bias = nullptr) {
  init::KaimingUniform(weight, sqrt(5.0f));
  if (bias) {
    const auto [fan_in, _] = init::CalculateFanInAndFanOut(weight);
    const float bound = fan_in > 0 ? 1.0 / sqrt(fan_in) : 0.0;
    init::Uniform(bias, -bound, bound);
  }
}

const ProcessGroup* GetTPGroup(const Device& device) {
  return ProcessGroupFactory::Instance(device.type())
      ->Get(GetTensorParallelProcessGroupName(device.Rank().GlobalRank()));
}

std::shared_ptr<Tensor> GatherSequenceMajor(
    const std::shared_ptr<Tensor>& local_sequence_major,
    const ProcessGroup* tp_group, std::shared_ptr<Work>* work = nullptr) {
  const int tp_size = global::GetTensorParallelSize();
  auto gathered_dims = local_sequence_major->Dims();
  gathered_dims[0] *= tp_size;
  auto gathered =
      std::make_shared<Tensor>(gathered_dims, local_sequence_major->Dtype(),
                               local_sequence_major->GetDevice());
  auto gather_work =
      tp_group->AllGather(gathered, local_sequence_major, work != nullptr);
  if (work) {
    *work = gather_work;
  }
  return gathered;
}

// Pipeline ring AllGather with Column forward or Row dgrad GEMMs.
// Row wgrad also consumes the completed gathered tensor.
template <typename Gemm>
std::shared_ptr<Tensor> AllGatherWhileGemm(const std::shared_ptr<Tensor>& local,
                                           const ProcessGroup* group,
                                           std::shared_ptr<Tensor>& gathered,
                                           int64_t out_features,
                                           DataType output_dtype, Gemm gemm) {
  const int size = global::GetTensorParallelSize();
  const int rank = group->GetGroupRank(local->GetDevice().Rank().GlobalRank());
  auto dims = local->Dims();
  dims[0] *= size;
  gathered = std::make_shared<Tensor>(dims, local->Dtype(), local->GetDevice());
  // Keep shards in rank order even though the ring visits them cyclically.
  SequenceChunk(gathered, rank, size)->CopyFrom(local);
  dims.back() = out_features;
  auto output =
      std::make_shared<Tensor>(dims, output_dtype, local->GetDevice());
  for (int step = 0; step < size; ++step) {
    const int shard = (rank + size - step) % size;
    auto input_chunk = SequenceChunk(gathered, shard, size);
    std::shared_ptr<Work> work;
    if (step + 1 < size) {
      // Send the ready shard and receive the next one on the communication
      // stream. BatchSendRecv waits for this shard's producer, but is issued
      // before its GEMM so the transfer can overlap that computation.
      work = group->BatchSendRecv(
          {{P2POpType::kSend, input_chunk, (rank + 1) % size},
           {P2POpType::kRecv,
            SequenceChunk(gathered, (shard + size - 1) % size, size),
            (rank + size - 1) % size}},
          true);
    }
    gemm(SequenceChunk(output, shard, size), input_chunk);
    if (work) {
      // Queue the compute-stream wait after the current GEMM, just before
      // the next iteration consumes the received shard; the CPU does not wait.
      work->WaitNonBlocking();
    }
  }
  return output;
}

// Pipeline GEMMs with one rooted Reduce per destination sequence shard.
// Together, these reductions produce the same partitioned result as RS.
template <typename Gemm>
std::shared_ptr<Tensor> GemmWhileReduceScatter(
    const std::shared_ptr<Tensor>& input, const ProcessGroup* group,
    std::vector<std::shared_ptr<Tensor>>& partials, std::shared_ptr<Work>& work,
    Gemm gemm) {
  const int size = global::GetTensorParallelSize();
  const int rank = group->GetGroupRank(input->GetDevice().Rank().GlobalRank());
  for (int shard = 0; shard < size; ++shard) {
    auto partial = gemm(SequenceChunk(input, shard, size));
    // Only the last Work is returned. Keep all partials through the final
    // wait so earlier reductions can overlap subsequent GEMMs.
    partials.push_back(partial);
    // Reduce waits for this GEMM's output on the communication stream. Do not
    // wait here: the next shard's GEMM can overlap the current reduction.
    work =
        group->Reduce(partial, partial, shard, comm::ReduceOpType::kSum, true);
  }
  // Reductions share one ordered stream, so waiting for the last Work covers
  // all shards. The caller joins it before consuming the result, optionally
  // after independent wgrad computation to also overlap the communication tail.
  return partials[rank];
}

// One SP Linear Function owns the collectives for both Column/Row projections.
class LinearWithGradAccumulationAndAsyncCommunication
    : public autograd::Function {
 public:
  static constexpr char kType[] =
      "LinearWithGradAccumulationAndAsyncCommunicationFunction";

  LinearWithGradAccumulationAndAsyncCommunication(bool bias,
                                                  bool column_parallel,
                                                  bool disable_pipeline,
                                                  const ProcessGroup* tp_group)
      : autograd::Function(kType),
        bias_(bias),
        column_parallel_(column_parallel),
        disable_pipeline_(disable_pipeline),
        tp_group_(tp_group) {
    CHECK_NOTNULL(tp_group_);
    CHECK(column_parallel_ || !bias_)
        << "Row bias must be added after ReduceScatter";
  }

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>>& inputs) override {
    CHECK_EQ(inputs.size(), bias_ ? 3 : 2);
    // FIXME(zbl): Megatron-LM keeps tensor as [S, B, H] by default
    const auto input_sequence_major = inputs[0]->Transpose(0, 1);
    const auto& weight = inputs[1];
    const auto bias = bias_ ? inputs[2] : nullptr;
    const auto& config = global::GetModelParallelConfig();
    auto gemm = [&](const std::shared_ptr<Tensor>& input) {
      return autograd::linear::Forward(input, weight, /*transpose=*/true, bias);
    };
    std::shared_ptr<Tensor> output;
    if (column_parallel_) {
      std::shared_ptr<Tensor> gathered;
      if (config.tp_comm_overlap && config.tp_comm_overlap_ag &&
          !disable_pipeline_) {
        output = AllGatherWhileGemm(
            input_sequence_major, tp_group_, gathered, weight->Dims()[0],
            input_sequence_major->Dtype(),
            [&](const auto& dst, const auto& src) {
              autograd::linear::ForwardInto(dst, src, weight, true, bias);
            });
      } else {
        gathered = GatherSequenceMajor(input_sequence_major, tp_group_);
        output = gemm(gathered);
      }
    } else if (config.tp_comm_overlap && config.tp_comm_overlap_rs) {
      std::vector<std::shared_ptr<Tensor>> partials;
      std::shared_ptr<Work> work;
      output = GemmWhileReduceScatter(input_sequence_major, tp_group_, partials,
                                      work, gemm);
      work->WaitNonBlocking();
    } else {
      output = ReduceScatterAlongFirstDim(gemm(input_sequence_major));
    }
    // FIXME(zbl): Megatron-LM keeps tensor as [S, B, H] by default
    return {output->Transpose(0, 1)};
  }

  void SetupContext(const std::vector<std::shared_ptr<Tensor>>& inputs,
                    const std::vector<std::shared_ptr<Tensor>>&) override {
    const auto& needs_input_grad = ctx_.needs_input_grad();
    if (needs_input_grad.empty()) {
      return;
    }
    const bool need_input = needs_input_grad[0];
    const bool need_weight = needs_input_grad[1];
    ctx_.SaveForBackward(
        {need_weight ? inputs[0] : nullptr, need_input ? inputs[1] : nullptr});
    in_features_ = inputs[1]->Dims()[1];
    out_features_ = inputs[1]->Dims()[0];
    input_sequence_major_dims_ = inputs[0]->Dims();
    // FIXME(zbl): Megatron-LM keeps tensor as [S, B, H] by default
    std::swap(input_sequence_major_dims_[0], input_sequence_major_dims_[1]);
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>>& grad_outputs) override {
    CHECK_EQ(grad_outputs.size(), 1);
    // FIXME(zbl): Megatron-LM keeps tensor as [S, B, H] by default
    auto grad_output_sequence_major = grad_outputs[0]->Transpose(0, 1);
    const auto saved = ctx_.GetSavedTensors();
    const auto& saved_input = saved[0];
    const auto& weight = saved[1];
    const bool need_input = ctx_.needs_input_grad()[0];
    const bool need_weight = ctx_.needs_input_grad()[1];
    const bool need_bias = bias_ && ctx_.needs_input_grad()[2];
    const auto& config = global::GetModelParallelConfig();

    auto dgrad = [&](const std::shared_ptr<Tensor>& grad_output) {
      auto dims = grad_output->Dims();
      dims.back() = in_features_;
      return autograd::linear::BackwardInput(weight, grad_output,
                                             /*transpose=*/true, in_features_,
                                             out_features_, dims);
    };

    std::shared_ptr<Tensor> grad_input;
    if (!column_parallel_) {
      if (need_input && config.tp_comm_overlap && config.tp_comm_overlap_ag) {
        std::shared_ptr<Tensor> gathered;
        grad_input = AllGatherWhileGemm(
            grad_output_sequence_major, tp_group_, gathered, in_features_,
            infini_train::detail::LinearInputGradDtype(weight),
            [&](const auto& dst, const auto& src) {
              autograd::linear::BackwardInputInto(dst, weight, src, true,
                                                  in_features_, out_features_,
                                                  dst->Dims());
            });
        grad_output_sequence_major = gathered;
      } else if (need_input || need_weight) {
        grad_output_sequence_major =
            GatherSequenceMajor(grad_output_sequence_major, tp_group_);
        if (need_input) {
          grad_input = dgrad(grad_output_sequence_major);
        }
      }
    }

    // Both wgrad operands must enumerate tokens in the same order. Using
    // batch-major lets the cast (or the smaller dY pack) absorb the transpose.
    // Keep the sequence-major reduction order for pure FP32.
    const bool batch_major_wgrad =
        !column_parallel_ && need_weight && saved_input &&
        saved_input->IsContiguous() &&
        (grad_output_sequence_major->Dtype() != saved_input->Dtype() ||
         (saved_input->Dtype() != DataType::kFLOAT32 &&
          out_features_ < in_features_));
    // Retain the original rank's input until the asynchronous gather is joined.
    const auto local_input = need_weight && !batch_major_wgrad
                                 ? saved_input->Transpose(0, 1)
                                 : saved_input;
    auto wgrad_input = local_input;
    std::shared_ptr<Work> input_gather_work;
    if (need_weight && column_parallel_) {
      wgrad_input = GatherSequenceMajor(
          local_input, tp_group_,
          config.tp_comm_overlap && config.tp_comm_bulk_dgrad
              ? &input_gather_work
              : nullptr);
    }

    auto grad_output_compute = grad_output_sequence_major;
    if (column_parallel_ && need_input && need_weight && saved_input &&
        weight && saved_input->Dtype() == weight->Dtype() &&
        grad_output_sequence_major->Dtype() != weight->Dtype()) {
      grad_output_compute = std::make_shared<Tensor>(
          grad_output_sequence_major->To(weight->Dtype()));
    }

    std::shared_ptr<Tensor> grad_input_full;
    // On unwinding, destroy the outstanding Work before its partials.
    std::vector<std::shared_ptr<Tensor>> partials;
    std::shared_ptr<Work> reduce_scatter_work;
    if (need_input && column_parallel_) {
      const bool bulk_rs = config.tp_comm_overlap &&
                           config.tp_comm_bulk_wgrad &&
                           (need_weight || need_bias);
      if (config.tp_comm_overlap && config.tp_comm_overlap_rs_dgrad &&
          !disable_pipeline_) {
        grad_input =
            GemmWhileReduceScatter(grad_output_compute, tp_group_, partials,
                                   reduce_scatter_work, dgrad);
        if (!bulk_rs) {
          reduce_scatter_work->WaitNonBlocking();
          reduce_scatter_work.reset();
        }
      } else {
        grad_input_full = dgrad(grad_output_compute);
        grad_input = std::make_shared<Tensor>(input_sequence_major_dims_,
                                              grad_input_full->Dtype(),
                                              grad_input_full->GetDevice());
        reduce_scatter_work = tp_group_->ReduceScatter(
            grad_input, grad_input_full, comm::ReduceOpType::kSum, bulk_rs);
      }
    }

    if (input_gather_work) {
      input_gather_work->WaitNonBlocking();
    }

    std::shared_ptr<Tensor> grad_weight;
    if (need_weight) {
      if (batch_major_wgrad)
        grad_output_compute = grad_output_sequence_major->Transpose(0, 1);
      grad_weight = autograd::linear::BackwardWeight(
          wgrad_input, grad_output_compute, /*transpose=*/true, in_features_,
          out_features_);
    }
    grad_output_compute.reset();
    auto grad_bias = need_bias ? autograd::linear::BackwardBias(
                                     grad_output_sequence_major, out_features_)
                               : nullptr;
    if (reduce_scatter_work) {
      reduce_scatter_work->WaitNonBlocking();
    }
    if (grad_input) {
      // FIXME(zbl): Megatron-LM keeps tensor as [S, B, H] by default
      grad_input = grad_input->Transpose(0, 1);
    }
    return bias_
               ? std::vector<std::shared_ptr<Tensor>>{grad_input, grad_weight,
                                                      grad_bias}
               : std::vector<std::shared_ptr<Tensor>>{grad_input, grad_weight};
  }

 private:
  bool bias_ = false;
  bool column_parallel_;
  bool disable_pipeline_;
  const ProcessGroup* tp_group_ = nullptr;
  int64_t in_features_ = 0;
  int64_t out_features_ = 0;
  std::vector<int64_t> input_sequence_major_dims_;
};

}  // namespace

// TP/SP Communication Helper Functions (defined in utils.h)
std::vector<std::shared_ptr<Tensor>> CopyToTPRegionFunc(
    const std::shared_ptr<Tensor>& input) {
  return std::make_shared<CopyToTPRegion>()->Apply({input});
}

std::vector<std::shared_ptr<Tensor>> ScatterToTPRegionFunc(
    const std::shared_ptr<Tensor>& input) {
  return std::make_shared<ScatterToTPRegion>()->Apply({input});
}

std::vector<std::shared_ptr<Tensor>> ReduceFromTPRegionFunc(
    const std::shared_ptr<Tensor>& input) {
  return std::make_shared<ReduceFromTPRegion>()->Apply({input});
}

std::vector<std::shared_ptr<Tensor>> GatherFromTPRegionFunc(
    const std::shared_ptr<Tensor>& input) {
  return std::make_shared<GatherFromTPRegion>()->Apply({input});
}

std::vector<std::shared_ptr<Tensor>> ReduceScatterToSPRegionFunc(
    const std::shared_ptr<Tensor>& input) {
  return std::make_shared<ReduceScatterToSPRegion>()->Apply({input});
}

std::vector<std::shared_ptr<Tensor>> GatherFromSPRegionFunc(
    const std::shared_ptr<Tensor>& input) {
  return std::make_shared<GatherFromSPRegion>()->Apply({input});
}

ColumnParallelLinear::ColumnParallelLinear(
    int64_t in_features, int64_t out_features, bool bias, bool gather_output,
    bool input_is_parallel, bool skip_bias_add, bool sequence_parallel,
    bool disable_tp_comm_pipeline)
    : CloneableModule(kType),
      bias_(bias),
      gather_output_(gather_output),
      input_is_parallel_(input_is_parallel),
      skip_bias_add_(skip_bias_add),
      sequence_parallel_(sequence_parallel),
      disable_tp_comm_pipeline_(disable_tp_comm_pipeline) {
  auto tp_size = global::GetTensorParallelSize();
  CHECK_GT(tp_size, 0) << "No available devices found";
  CHECK_EQ(out_features % tp_size, 0)
      << "out_features must be divisible by TP world size for ColumnParallel";

  output_size_per_partition_ = out_features / tp_size;

  // init params shards on local rank
  parameters_[kParamWeightName] =
      std::make_shared<Tensor>(
          std::vector<int64_t>{output_size_per_partition_, in_features},
          DataType::kFLOAT32, device_)
          ->RequiresGrad();
  if (bias) {
    parameters_[kParamBiasName] =
        std::make_shared<Tensor>(
            std::vector<int64_t>{output_size_per_partition_},
            DataType::kFLOAT32, device_)
            ->RequiresGrad();
  }

  LinearResetParameters(parameters_[kParamWeightName],
                        bias ? parameters_[kParamBiasName] : nullptr);
}

std::vector<std::shared_ptr<Tensor>> ColumnParallelLinear::Forward(
    const std::vector<std::shared_ptr<Tensor>>& input_tensors) {
  CHECK_EQ(input_tensors.size(), 1)
      << "ColumnParallelLinear takes exactly one input";

  auto input = (input_is_parallel_ || sequence_parallel_)
                   ? input_tensors[0]
                   : CopyToTPRegionFunc(input_tensors[0])[0];

  const auto bias =
      (bias_ && !skip_bias_add_) ? parameters_[kParamBiasName] : nullptr;
  std::vector<std::shared_ptr<Tensor>> linear_inputs{
      input, parameters_.at(kParamWeightName)};
  if (bias) {
    linear_inputs.push_back(bias);
  }
  std::shared_ptr<Tensor> sharded_output;
  if (sequence_parallel_ && global::GetTensorParallelSize() > 1) {
    const auto* tp_group = GetTPGroup(input->GetDevice());
    sharded_output =
        std::make_shared<LinearWithGradAccumulationAndAsyncCommunication>(
            bias != nullptr, /*column_parallel=*/true,
            disable_tp_comm_pipeline_, tp_group)
            ->Apply(linear_inputs)[0];
  } else {
    sharded_output =
        std::make_shared<autograd::Linear>()->Apply(linear_inputs)[0];
  }

  std::shared_ptr<Tensor> output =
      gather_output_ ? GatherFromTPRegionFunc(sharded_output)[0]
                     : sharded_output;

  return skip_bias_add_
             ? std::vector<std::shared_ptr<Tensor>>{output,
                                                    bias_ ? parameters_.at(
                                                                kParamBiasName)
                                                          : nullptr}
             : std::vector<std::shared_ptr<Tensor>>{output};
}

// ColumnParallelLinear getters
bool ColumnParallelLinear::bias() const { return bias_; }
bool ColumnParallelLinear::gather_output() const { return gather_output_; }
bool ColumnParallelLinear::input_is_parallel() const {
  return input_is_parallel_;
}
bool ColumnParallelLinear::skip_bias_add() const { return skip_bias_add_; }
bool ColumnParallelLinear::sequence_parallel() const {
  return sequence_parallel_;
}

ShardedStateDict ColumnParallelLinear::BuildShardedStateDict(
    const ShardedStateDictBuildContext& context) const {
  ShardedStateDict sd;
  int tp_size = global::GetTensorParallelSize();

  auto& weight = parameter(kParamWeightName);
  ShardedTensor w;
  w.key = context.logical_prefix.empty()
              ? kParamWeightName
              : context.logical_prefix + "." + kParamWeightName;
  w.local_key = context.local_prefix.empty()
                    ? kParamWeightName
                    : context.local_prefix + "." + kParamWeightName;
  w.local_tensor = weight.get();
  w.dtype = weight->Dtype();
  w.global_shape = {output_size_per_partition_ * tp_size, weight->Dims()[1]};
  w.local_shape = weight->Dims();
  w.global_offset = {output_size_per_partition_ * tp_rank, 0};
  w.axis_fragmentations = {tp_size, 1};
  sd.tensors[w.key] = std::move(w);

  // Bias is also split along dim=0
  if (bias_) {
    auto& bias = parameter(kParamBiasName);
    ShardedTensor b;
    b.key = context.logical_prefix.empty()
                ? kParamBiasName
                : context.logical_prefix + "." + kParamBiasName;
    b.local_key = context.local_prefix.empty()
                      ? kParamBiasName
                      : context.local_prefix + "." + kParamBiasName;
    b.local_tensor = bias.get();
    b.dtype = bias->Dtype();
    b.global_shape = {
        static_cast<int64_t>(output_size_per_partition_ * tp_size)};
    b.local_shape = bias->Dims();
    b.global_offset = {output_size_per_partition_ * tp_rank};
    b.axis_fragmentations = {tp_size};
    sd.tensors[b.key] = std::move(b);
  }

  return sd;
}

bool ColumnParallelLinear::disable_tp_comm_pipeline() const {
  return disable_tp_comm_pipeline_;
}

RowParallelLinear::RowParallelLinear(int64_t in_features, int64_t out_features,
                                     bool bias, bool reduce_output,
                                     bool input_is_parallel, bool skip_bias_add,
                                     bool sequence_parallel)
    : CloneableModule(kType),
      bias_(bias),
      reduce_output_(reduce_output),
      input_is_parallel_(input_is_parallel),
      skip_bias_add_(skip_bias_add),
      sequence_parallel_(sequence_parallel) {
  auto tp_size = global::GetTensorParallelSize();
  CHECK_GT(tp_size, 0) << "No available devices found";
  CHECK_EQ(in_features % tp_size, 0)
      << "in_features must be divisible by TP world size for RowParallel";
  input_size_per_partition_ = in_features / tp_size;

  if (!input_is_parallel_ && sequence_parallel_) {
    LOG(FATAL)
        << "To enable `sequence_parallel`, `input_is_parallel` must be `True`";
  }

  // init params shards on local rank
  parameters_[kParamWeightName] =
      std::make_shared<Tensor>(
          std::vector<int64_t>{out_features, input_size_per_partition_},
          DataType::kFLOAT32, device_)
          ->RequiresGrad();
  if (bias) {
    parameters_[kParamBiasName] =
        std::make_shared<Tensor>(std::vector<int64_t>{out_features},
                                 DataType::kFLOAT32, device_)
            ->RequiresGrad();
    if (sequence_parallel_) {
      parameters_[kParamBiasName]->set_sequence_parallel(true);
    }
  }

  LinearResetParameters(parameters_[kParamWeightName],
                        bias ? parameters_[kParamBiasName] : nullptr);
}

std::vector<std::shared_ptr<Tensor>> RowParallelLinear::Forward(
    const std::vector<std::shared_ptr<Tensor>>& input_tensors) {
  CHECK_EQ(input_tensors.size(), 1)
      << "RowParallelLinear takes exactly one input";

  auto input = input_is_parallel_ ? input_tensors[0]
                                  : ScatterToTPRegionFunc(input_tensors[0])[0];
  std::shared_ptr<Tensor> output;
  if (sequence_parallel_ && reduce_output_ &&
      global::GetTensorParallelSize() > 1) {
    output = std::make_shared<LinearWithGradAccumulationAndAsyncCommunication>(
                 /*bias=*/false, /*column_parallel=*/false,
                 /*disable_pipeline=*/false, GetTPGroup(input->GetDevice()))
                 ->Apply({input, parameters_.at(kParamWeightName)})[0];
  } else {
    auto sharded_output = std::make_shared<autograd::Linear>()->Apply(
        std::vector<std::shared_ptr<Tensor>>{
            input, parameters_.at(kParamWeightName)})[0];
    // A reducing SP layer only reaches this branch when TP=1.
    output = reduce_output_ && global::GetTensorParallelSize() > 1
                 ? ReduceFromTPRegionFunc(sharded_output)[0]
                 : sharded_output;
  }

  if (bias_ && !skip_bias_add_) {
    output = output->Add(parameters_[kParamBiasName]);
  }

  return skip_bias_add_
             ? std::vector<std::shared_ptr<Tensor>>{output,
                                                    bias_ ? parameters_.at(
                                                                kParamBiasName)
                                                          : nullptr}
             : std::vector<std::shared_ptr<Tensor>>{output};
}

// RowParallelLinear getters
bool RowParallelLinear::bias() const { return bias_; }
bool RowParallelLinear::reduce_output() const { return reduce_output_; }
bool RowParallelLinear::input_is_parallel() const { return input_is_parallel_; }
bool RowParallelLinear::skip_bias_add() const { return skip_bias_add_; }
bool RowParallelLinear::sequence_parallel() const { return sequence_parallel_; }

ShardedStateDict RowParallelLinear::BuildShardedStateDict(
    const ShardedStateDictBuildContext& context) const {
  ShardedStateDict sd;
  int tp_size = global::GetTensorParallelSize();

  auto& weight = parameter(kParamWeightName);
  ShardedTensor w;
  w.key = context.logical_prefix.empty()
              ? kParamWeightName
              : context.logical_prefix + "." + kParamWeightName;
  w.local_key = context.local_prefix.empty()
                    ? kParamWeightName
                    : context.local_prefix + "." + kParamWeightName;
  w.local_tensor = weight.get();
  w.dtype = weight->Dtype();
  w.global_shape = {weight->Dims()[0], input_size_per_partition_ * tp_size};
  w.local_shape = weight->Dims();
  w.global_offset = {0, input_size_per_partition_ * tp_rank};
  w.axis_fragmentations = {1, tp_size};
  sd.tensors[w.key] = std::move(w);

  // Bias is NOT sharded in RowParallelLinear
  if (bias_) {
    auto& bias = parameter(kParamBiasName);
    const auto key = context.logical_prefix.empty()
                         ? kParamBiasName
                         : context.logical_prefix + "." + kParamBiasName;
    auto b = MakeShardedTensor(key, bias->Dtype(), bias->Dims());
    b.local_key = context.local_prefix.empty()
                      ? kParamBiasName
                      : context.local_prefix + "." + kParamBiasName;
    b.local_tensor = bias.get();
    sd.tensors[b.key] = std::move(b);
  }

  return sd;
}

VocabParallelEmbedding::VocabParallelEmbedding(int64_t num_embeddings,
                                               int64_t embedding_dim,
                                               bool reduce_scatter_embeddings)
    : CloneableModule(kType),
      vocab_size_global_(num_embeddings),
      embedding_dim_(embedding_dim),
      reduce_scatter_embeddings_(reduce_scatter_embeddings) {
  auto tp_size = global::GetTensorParallelSize();
  CHECK_GT(tp_size, 0)
      << "No available devices found for VocabParallelEmbedding";
  CHECK_GT(num_embeddings, 0);
  CHECK_GT(embedding_dim, 0);
  // NOTE(zbl): Assume num_embeddings already been padded to multiple of world
  // size as in Megatron-LM
  CHECK_EQ(num_embeddings % tp_size, 0)
      << "num_embeddings must be divisible by TP world size for "
         "VocabParallelEmbedding";

  vocab_size_per_partition_ = num_embeddings / tp_size;
  vocab_start_index_ =
      static_cast<int64_t>(tp_rank) * vocab_size_per_partition_;
  vocab_end_index_ = vocab_start_index_ + vocab_size_per_partition_;

  parameters_[kParamWeightName] =
      std::make_shared<Tensor>(
          std::vector<int64_t>{vocab_size_per_partition_, embedding_dim_},
          DataType::kFLOAT32, device_)
          ->RequiresGrad();
}

std::vector<std::shared_ptr<Tensor>> VocabParallelEmbedding::Forward(
    const std::vector<std::shared_ptr<Tensor>>& input_tensors) {
  CHECK_EQ(input_tensors.size(), 1)
      << "VocabParallelEmbedding takes exactly one input (token ids)";
  auto tokens = input_tensors[0];

  CHECK(tokens->Dtype() == DataType::kINT64 ||
        tokens->Dtype() == DataType::kINT32)
      << "VocabParallelEmbedding expects integer token ids";

  auto tp_size = global::GetTensorParallelSize();
  auto masked_input = tokens;
  std::shared_ptr<Tensor> input_mask = nullptr;
  if (tp_size > 1) {
    // TODO(zbl): BinaryScalar only support float scalars now
    // input_mask: same shape as input [B, T]
    input_mask = (tokens < static_cast<float>(vocab_start_index_)) |
                 (tokens >= static_cast<float>(vocab_end_index_));
    masked_input = tokens - static_cast<float>(vocab_start_index_);
    masked_input = masked_input->MaskedFill(input_mask, 0);
  }

  auto local_output = std::make_shared<autograd::Embedding>()->Apply(
      {masked_input, parameters_[kParamWeightName]})[0];

  if (tp_size > 1) {
    // NOTE(zbl): Already extend MaskedFill to support row-wise mask
    //            Same as `local_output[input_mask, :] = 0.0`
    local_output = local_output->MaskedFill(
        std::make_shared<Tensor>(input_mask->To(local_output->Dtype())), 0.0f);
  }

  auto output = reduce_scatter_embeddings_
                    ? ReduceScatterToSPRegionFunc(local_output)[0]
                    : ReduceFromTPRegionFunc(local_output)[0];

  return {output};
}

ShardedStateDict VocabParallelEmbedding::BuildShardedStateDict(
    const ShardedStateDictBuildContext& context) const {
  ShardedStateDict sd;
  int tp_size = global::GetTensorParallelSize();

  auto& weight = parameter(kParamWeightName);
  ShardedTensor w;
  w.key = context.logical_prefix.empty()
              ? kParamWeightName
              : context.logical_prefix + "." + kParamWeightName;
  w.local_key = context.local_prefix.empty()
                    ? kParamWeightName
                    : context.local_prefix + "." + kParamWeightName;
  w.local_tensor = weight.get();
  w.dtype = weight->Dtype();
  w.global_shape = {vocab_size_global_, embedding_dim_};
  w.local_shape = weight->Dims();
  w.global_offset = {vocab_start_index_, 0};
  w.axis_fragmentations = {tp_size, 1};
  w.allow_shape_mismatch = true;
  sd.tensors[w.key] = std::move(w);

  return sd;
}

std::vector<std::shared_ptr<Tensor>> VocabParallelCrossEntropy::Forward(
    const std::vector<std::shared_ptr<Tensor>>& input_tensors) {
  CHECK_EQ(input_tensors.size(), 2) << kType << " expects {logits, target}";
  // NOTE(zbl): CrossEntropy requires FP32 under autocast. Upcast logits here
  // as in Megatron-LM at e07c4a4450b6, in
  // megatron/core/tensor_parallel/cross_entropy.py, line 28.
  auto logits =
      std::make_shared<Tensor>(input_tensors[0]->To(DataType::kFLOAT32));
  auto target = input_tensors[1];

  auto device = logits->GetDevice();

  CHECK(target->Dtype() == DataType::kINT64) << "target must be int64";
  CHECK_GE(label_smoothing_, 0.0f);
  CHECK_LT(label_smoothing_, 1.0f);

  int tp_size = global::GetTensorParallelSize();
  const ProcessGroup* tp_group = nullptr;
  int rank = 0;
  if (tp_size > 1) {
    tp_group = ProcessGroupFactory::Instance(device.type())
                   ->Get(GetTensorParallelProcessGroupName(
                       device.Rank().GlobalRank()));
    rank = tp_group->GetGroupRank(device.Rank().GlobalRank());
  }

  vocab_size_local_ = logits->Dims().back();
  vocab_size_global_ = static_cast<int64_t>(vocab_size_local_) * tp_size;
  vocab_size_original_ =
      vocab_size_original_ == 0 ? vocab_size_global_ : vocab_size_original_;
  CHECK_LE(vocab_size_original_, vocab_size_global_)
      << "Original vocab size should be <= padded vocab size";

  // rows = product of all dims except last
  rows_ = logits->NumElements() / vocab_size_local_;

  const int64_t vocab_start = static_cast<int64_t>(rank) * vocab_size_local_;
  const int64_t vocab_end = vocab_start + vocab_size_local_;
  const bool has_padding = vocab_end > vocab_size_original_;
  std::shared_ptr<Tensor> valid_mask_local = nullptr;
  std::shared_ptr<Tensor> logits_masked;
  if (has_padding) {
    auto col_ids =
        nn::init::Arange(0, vocab_size_local_, DataType::kINT64, device);
    auto global_ids =
        tp_size > 1 ? col_ids->Add(static_cast<float>(vocab_start)) : col_ids;
    valid_mask_local =
        std::make_shared<Tensor>(
            (global_ids < static_cast<float>(vocab_size_original_))
                ->To(logits->Dtype()))
            ->View({1, vocab_size_local_});
    logits_masked = logits->MaskedFill(1 - valid_mask_local,
                                       -std::numeric_limits<float>::infinity());
    logits.reset();
  } else {
    logits_masked = std::move(logits);
    // External backward kernels may unconditionally read the local mask.
    if (!device.IsCUDA()) {
      valid_mask_local =
          std::make_shared<Tensor>(std::vector<int64_t>{1, vocab_size_local_},
                                   logits_masked->Dtype(), device);
      valid_mask_local->Fill(1.0f);
    }
  }

  auto global_max = logits_masked->Max(-1);
  if (tp_size > 1) {
    tp_group->AllReduce(global_max, comm::ReduceOpType::kMax, false);
  }
  auto shifted = logits_masked->Sub(global_max->Unsqueeze(-1));
  logits_masked.reset();

  std::shared_ptr<Tensor> target_mask;
  std::shared_ptr<Tensor> masked_target;
  if (tp_size > 1) {
    target_mask = (target < static_cast<float>(vocab_start)) |
                  (target >= static_cast<float>(vocab_end));
    masked_target = target - static_cast<float>(vocab_start);
    masked_target = masked_target->MaskedFill(target_mask, 0);
  } else {
    target_mask = std::make_shared<Tensor>(target->Dims(), DataType::kINT64,
                                           target->GetDevice());
    target_mask->Fill(0);
    masked_target = target;
  }

  auto predicted =
      shifted->Gather(-1, masked_target->Unsqueeze(-1))->Squeeze(-1);
  if (tp_size > 1) {
    predicted = predicted->MaskedFill(
        std::make_shared<Tensor>(target_mask->To(predicted->Dtype())), 0.0f);
    tp_group->AllReduce(predicted, comm::ReduceOpType::kSum, false);
  }

  std::shared_ptr<Tensor> sum_shifted_valid;
  if (label_smoothing_ > 0.0f) {
    auto shifted2d = shifted->View({rows_, vocab_size_local_});
    if (!has_padding) {
      sum_shifted_valid = shifted2d->Sum(-1);
    } else {
      // Exclude padded -inf logits before summing the smoothing term.
      const int64_t valid_cols = std::clamp<int64_t>(
          vocab_size_original_ - vocab_start, 0, vocab_size_local_);
      if (valid_cols > 0) {
        sum_shifted_valid = shifted2d->Narrow(1, 0, valid_cols)->Sum(-1);
      } else {
        sum_shifted_valid = std::make_shared<Tensor>(
            std::vector<int64_t>{rows_}, shifted->Dtype(), device);
        sum_shifted_valid->Fill(0.0f);
      }
    }
    if (tp_size > 1) {
      tp_group->AllReduce(sum_shifted_valid, comm::ReduceOpType::kSum, false);
    }
  }

  auto exp_local = shifted->Exp();
  shifted.reset();
  auto sum_exp = exp_local->Sum(-1);
  if (tp_size > 1) {
    tp_group->AllReduce(sum_exp, comm::ReduceOpType::kSum, false);
  }
  auto softmax_local = exp_local->Div(sum_exp->Unsqueeze(-1));
  exp_local.reset();

  auto log_sum_exp = sum_exp->Log();
  auto loss = log_sum_exp->Sub(predicted);
  if (label_smoothing_ > 0.0f) {
    auto mean_logp = sum_shifted_valid->View(log_sum_exp->Dims())
                         ->Mul(1.f / static_cast<float>(vocab_size_original_))
                         ->Sub(log_sum_exp);
    loss = loss->Mul(1.0f - label_smoothing_)
               ->Sub(mean_logp->Mul(label_smoothing_));
  }

  ctx_.SaveForBackward(
      {softmax_local, target_mask, masked_target, valid_mask_local});

  return {loss};
}

std::vector<std::shared_ptr<Tensor>> VocabParallelCrossEntropy::Backward(
    const std::vector<std::shared_ptr<Tensor>>& grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);

  auto grad_output = grad_outputs[0];
  auto saved_tensors = ctx_.GetSavedTensors();
  auto softmax_local = saved_tensors[0];
  auto target_mask =
      std::make_shared<Tensor>(saved_tensors[1]->To(softmax_local->Dtype()));
  auto masked_target = saved_tensors[2];
  auto valid_mask_local = saved_tensors[3];

  auto device = grad_output->GetDevice().type();
  auto grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "VocabParallelCrossEntropyBackward"}, grad_output, softmax_local,
      target_mask, masked_target, valid_mask_local, vocab_size_local_,
      vocab_size_original_, label_smoothing_);
  return {grad_input, nullptr};
}

std::vector<std::shared_ptr<Tensor>> VocabParallelCrossEntropyLoss::Forward(
    const std::vector<std::shared_ptr<Tensor>>& input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  auto logits = input_tensors[0];
  auto target = input_tensors[1];

  auto loss_tensor =
      std::make_shared<VocabParallelCrossEntropy>(vocab_size_original_,
                                                  label_smoothing_)
          ->Apply(std::vector<std::shared_ptr<Tensor>>{logits, target})[0];
  // NOTE(zbl): loss should be a scalar
  std::shared_ptr<Tensor> scalar =
      loss_tensor->View({static_cast<int64_t>(loss_tensor->NumElements())})
          ->Mean(0);
  return {scalar};
}
}  // namespace infini_train::nn::parallel
