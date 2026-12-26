#include "infini_train/src/nn/parallel/cp/cp_common.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/core/runtime/stream_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/rank.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/nn/parallel/utils.h"
#include "infini_train/include/nn/parallel/work.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/autograd/gradient_accumulation.h"
#include "infini_train/src/kernels/common/strided_blas.h"
#include "infini_train/src/tensor_access.h"
#include "infini_train/src/view_geometry.h"

namespace infini_train::nn::parallel::detail {

// Select a rank's sequence region, retaining the global order within each half.
std::shared_ptr<Tensor> SliceCPRank(const std::shared_ptr<Tensor> &input,
                                    int64_t dim, int rank, int cp_size) {
  if (dim < 0) {
    dim += static_cast<int64_t>(input->Dims().size());
  }
  CHECK_GE(dim, 0);
  CHECK_LT(dim, static_cast<int64_t>(input->Dims().size()));
  CHECK_GT(cp_size, 0);
  CHECK_GE(rank, 0);
  CHECK_LT(rank, cp_size);
  const bool zigzag = global::GetAttentionCPLayout() == "zigzag" && cp_size > 1;
  const int chunks = cp_size * (zigzag ? 2 : 1);
  CHECK_EQ(input->Dims()[dim] % chunks, 0)
      << "Sequence dimension must be divisible by CP size (2 * CP for zigzag)";
  const int64_t chunk_size = input->Dims()[dim] / chunks;
  auto first = input->Slice(dim, rank * chunk_size, (rank + 1) * chunk_size);
  if (!zigzag) {
    return first;
  }
  const int last = chunks - rank - 1;
  return nn::function::Concat(
      {first, input->Slice(dim, last * chunk_size, (last + 1) * chunk_size)},
      dim);
}

// Rank-major pairs [0, 2C-1, 1, 2C-2, ...] <-> sequence order [0, 1, ...].
// For a hierarchical A2A subgroup, this joins its adjacent front chunks and
// reversed back chunks into the two halves consumed by the outer P2P ring.
std::shared_ptr<Tensor> ReorderCPSequence(const std::shared_ptr<Tensor> &input,
                                          int64_t dim, int cp_size,
                                          bool to_sequence_order) {
  if (global::GetAttentionCPLayout() != "zigzag" || cp_size == 1) {
    return input;
  }
  CHECK_EQ(input->Dims()[dim] % (2 * cp_size), 0);
  const int64_t chunk_size = input->Dims()[dim] / (2 * cp_size);
  std::vector<std::shared_ptr<Tensor>> chunks;
  chunks.reserve(2 * cp_size);
  if (to_sequence_order) {
    for (int rank = 0; rank < cp_size; ++rank) {
      chunks.push_back(input->Slice(dim, 2 * rank * chunk_size,
                                    (2 * rank + 1) * chunk_size));
    }
    for (int rank = cp_size - 1; rank >= 0; --rank) {
      chunks.push_back(input->Slice(dim, (2 * rank + 1) * chunk_size,
                                    (2 * rank + 2) * chunk_size));
    }
  } else {
    for (int rank = 0; rank < cp_size; ++rank) {
      chunks.push_back(
          input->Slice(dim, rank * chunk_size, (rank + 1) * chunk_size));
      chunks.push_back(input->Slice(dim, (2 * cp_size - rank - 1) * chunk_size,
                                    (2 * cp_size - rank) * chunk_size));
    }
  }
  return nn::function::Concat(chunks, dim);
}

const ProcessGroup *GetCPGroup(const std::shared_ptr<Tensor> &tensor) {
  auto cp_size = global::GetContextParallelSize();
  CHECK_GT(cp_size, 0);
  return ProcessGroupFactory::Instance(tensor->GetDevice().type())
      ->Get(GetContextParallelProcessGroupName(
          tensor->GetDevice().Rank().GlobalRank()));
}

// Comm Kernel Call Functions
std::shared_ptr<Tensor> GatherAlongFirstDim(
    const std::shared_ptr<Tensor> &tensor, const ProcessGroup *cp_group) {
  const int cp_size = cp_group->GetGroupSize();
  CHECK_GT(cp_size, 0) << "Context Parallel group not initialized";
  if (cp_size == 1) {
    return tensor;
  }

  auto output_shape = tensor->Dims();
  output_shape[0] *= cp_size;
  auto output = std::make_shared<Tensor>(output_shape, tensor->Dtype(),
                                         tensor->GetDevice());
  cp_group->AllGather(output, tensor, false);
  return output;
}

std::shared_ptr<Tensor> ReduceScatterAlongFirstDim(
    const std::shared_ptr<Tensor> &tensor) {
  const int cp_size = global::GetContextParallelSize();
  CHECK_GT(cp_size, 0) << "Context Parallel group not initialized";
  if (cp_size == 1) {
    return tensor;
  }

  auto cp_group = GetCPGroup(tensor);
  auto output_shape = tensor->Dims();
  CHECK_EQ(output_shape[0] % cp_size, 0)
      << "First dimension must be divisible by CP size";
  output_shape[0] /= cp_size;
  auto output = std::make_shared<Tensor>(output_shape, tensor->Dtype(),
                                         tensor->GetDevice());
  cp_group->ReduceScatter(output, tensor, comm::ReduceOpType::kSum, false);
  return output;
}

std::shared_ptr<Tensor> AllToAllAlongFirstDim(
    const std::shared_ptr<Tensor> &tensor, const ProcessGroup *cp_group) {
  // Tensor P is split along first dim in [P0 | P1 | ... | Pn]
  // Each rank j sends Pj to every other rank and receive the rest of P from
  // every other rank
  const int cp_size = cp_group->GetGroupSize();
  CHECK_GT(cp_size, 0) << "Context Parallel group not initialized";
  if (cp_size == 1) {
    return tensor;
  }

  auto output_shape = tensor->Dims();
  CHECK_EQ(output_shape[0] % cp_size, 0)
      << "First dimension must be divisible by CP size";
  auto output = std::make_shared<Tensor>(output_shape, tensor->Dtype(),
                                         tensor->GetDevice());
  cp_group->AlltoAll(output, tensor, false);
  return output;
}

std::shared_ptr<Tensor> AllToAllSeqToHead(const std::shared_ptr<Tensor> &input,
                                          const ProcessGroup *cp_group) {
  if (cp_group->GetGroupSize() == 1) {
    return input;
  }

  const int cp_size = cp_group->GetGroupSize();
  const auto &shape = input->Dims();
  CHECK_EQ(shape.size(), 4);
  const int64_t B = shape[0], H = shape[1], T_l = shape[2], D = shape[3];
  CHECK_EQ(H % cp_size, 0)
      << "A2A CP requires head dimension divisible by CP size";
  const int64_t H_per_cp = H / cp_size;

  // input: (B, H, T_l, D)
  // send_input: (H, B, T_l, D), split dim 0 into CP chunks of H_per_cp heads.
  auto send_input = input->Transpose(0, 1)->Contiguous();
  // exchanged: (H, B, T_l, D), dim 0 chunks are ordered by source
  // sequence-owner rank.
  auto exchanged = AllToAllAlongFirstDim(send_input, cp_group);
  // output: (B, H_per_cp, T_g, D)
  auto output =
      exchanged->View({cp_size, H_per_cp, B, T_l, D})
          ->Transpose(0, 2)
          ->Contiguous()
          ->View({B, H_per_cp, static_cast<int64_t>(cp_size) * T_l, D});
  return ReorderCPSequence(output, 2, cp_size, /*to_sequence_order=*/true);
}

std::shared_ptr<Tensor> AllToAllHeadToSeq(const std::shared_ptr<Tensor> &input,
                                          const ProcessGroup *cp_group) {
  if (cp_group->GetGroupSize() == 1) {
    return input;
  }

  const int cp_size = cp_group->GetGroupSize();
  const auto &shape = input->Dims();
  CHECK_EQ(shape.size(), 4);
  const int64_t B = shape[0], H_per_cp = shape[1], T_g = shape[2], D = shape[3];
  CHECK_EQ(T_g % cp_size, 0)
      << "A2A CP requires sequence dimension divisible by CP size";
  const int64_t T_l = T_g / cp_size;

  // input: (B, H_per_cp, T_g, D)
  // send_input: (CP * H_per_cp, B, T_l, D), split dim 0 into CP sequence-owner
  // chunks.
  auto send_input =
      ReorderCPSequence(input, 2, cp_size, /*to_sequence_order=*/false)
          ->View({B, H_per_cp, cp_size, T_l, D})
          ->Transpose(0, 2)
          ->Contiguous()
          ->View({static_cast<int64_t>(cp_size) * H_per_cp, B, T_l, D});
  // exchanged: (CP * H_per_cp, B, T_l, D), dim 0 chunks are ordered by source
  // head-owner rank.
  auto exchanged = AllToAllAlongFirstDim(send_input, cp_group);
  // output: (B, CP * H_per_cp, T_l, D)
  return exchanged->View({cp_size, H_per_cp, B, T_l, D})
      ->Transpose(1, 2)
      ->Transpose(0, 1)
      ->Contiguous()
      ->View({B, static_cast<int64_t>(cp_size) * H_per_cp, T_l, D});
}

// Attention Helper Functions
std::shared_ptr<Tensor> NewZeroTensorLike(const std::shared_ptr<Tensor> &tensor,
                                          DataType dtype) {
  auto output =
      std::make_shared<Tensor>(tensor->Dims(), dtype, tensor->GetDevice());
  output->Fill(0.0f);
  return output;
}

std::shared_ptr<Tensor> NewZeroTensorLike(
    const std::shared_ptr<Tensor> &tensor) {
  return NewZeroTensorLike(tensor, tensor->Dtype());
}

core::Stream *GetCPComputeStream(Device device) {
  struct DeviceHash {
    size_t operator()(const Device &device) const {
      return std::hash<int>()(static_cast<int>(device.type())) ^
             (std::hash<int>()(device.index()) << 1);
    }
  };
  thread_local std::unordered_map<Device, std::unique_ptr<core::Stream>,
                                  DeviceHash>
      cp_compute_streams;
  auto [it, inserted] = cp_compute_streams.emplace(device, nullptr);
  if (inserted) {
    it->second.reset(
        core::GetDeviceGuardImpl(device.type())->CreateStream(device));
  }
  return it->second.get();
}

std::vector<std::shared_ptr<Work>> P2PCommunicate(
    int rank, const std::vector<std::shared_ptr<Tensor>> &send_tensors,
    int send_dst, const std::vector<std::shared_ptr<Tensor>> &recv_tensors,
    int recv_src, const ProcessGroup *cp_group, bool batch_p2p_comm) {
  // NOTE(zbl): Sanity checks for Send/Recv calls, in case of comm hanging.
  CHECK_EQ(send_tensors.size(), recv_tensors.size());
  for (size_t i = 0; i < send_tensors.size(); ++i) {
    CHECK_NOTNULL(send_tensors[i]);
    CHECK_NOTNULL(recv_tensors[i]);
    CHECK_EQ(send_tensors[i]->NumElements(), recv_tensors[i]->NumElements())
        << "P2P send/recv tensor numel mismatch at slot " << i;
    const auto send_dtype = send_tensors[i]->Dtype();
    const auto recv_dtype = recv_tensors[i]->Dtype();
    CHECK(send_dtype == recv_dtype)
        << "P2P send/recv tensor dtype mismatch at slot " << i
        << ", send=" << kDataTypeToDesc.at(send_dtype)
        << ", recv=" << kDataTypeToDesc.at(recv_dtype);
  }

  std::vector<P2POp> ops;
  ops.reserve(send_tensors.size() + recv_tensors.size());
  std::vector<std::shared_ptr<Work>> works;

  if (rank % 2 == 0) {
    if (batch_p2p_comm) {
      for (const auto &tensor : send_tensors) {
        ops.push_back({P2POpType::kSend, tensor, send_dst});
      }
      for (const auto &tensor : recv_tensors) {
        ops.push_back({P2POpType::kRecv, tensor, recv_src});
      }
    } else {
      works.push_back(cp_group->Send(send_tensors, send_dst, true));
      works.push_back(cp_group->Recv(recv_tensors, recv_src, true));
    }
  } else {
    if (batch_p2p_comm) {
      for (const auto &tensor : recv_tensors) {
        ops.push_back({P2POpType::kRecv, tensor, recv_src});
      }
      for (const auto &tensor : send_tensors) {
        ops.push_back({P2POpType::kSend, tensor, send_dst});
      }
    } else {
      works.push_back(cp_group->Recv(recv_tensors, recv_src, true));
      works.push_back(cp_group->Send(send_tensors, send_dst, true));
    }
  }
  if (batch_p2p_comm) {
    works.push_back(cp_group->BatchSendRecv(ops, true));
  }
  return works;
}

namespace {

// Keep the same GEMM operands for forward and backward recomputation. The
// softmax still sees one 4D row per query head in either layout.
struct RingAttentionBlock {
  RingAttentionBlock(const std::shared_ptr<Tensor> &query,
                     const std::shared_ptr<Tensor> &k_chunk,
                     const std::shared_ptr<Tensor> &v_chunk, int64_t n_rep,
                     bool use_five_dims)
      : repeats(n_rep), five(use_five_dims) {
    q = GroupHeads(query);
    if (five) {
      auto expand = [n_rep](const std::shared_ptr<Tensor> &x) {
        const auto &d = x->Dims();
        return x->Unsqueeze(2)->Expand({d[0], d[1], n_rep, d[2], d[3]});
      };
      k_t = expand(nn::AutocastGQAOperand(k_chunk)->Transpose(-2, -1));
      v = expand(nn::AutocastGQAOperand(v_chunk));
    } else {
      k_t = RepeatKVHeads(k_chunk, n_rep)->Transpose(-2, -1);
      v = RepeatKVHeads(v_chunk, n_rep);
    }
  }

  std::shared_ptr<Tensor> GroupHeads(const std::shared_ptr<Tensor> &x) const {
    if (!five) return x;
    const auto &d = x->Dims();
    return x->View({d[0], d[1] / repeats, repeats, d[2], d[3]});
  }

  std::shared_ptr<Tensor> MergeHeads(const std::shared_ptr<Tensor> &x) const {
    if (!five) return x;
    const auto &d = x->Dims();
    return x->View({d[0], d[1] * repeats, d[3], d[4]});
  }

  std::shared_ptr<Tensor> ReduceKVGrad(
      const std::shared_ptr<Tensor> &gradient) const {
    if (repeats == 1) return gradient;
    const auto &d = gradient->Dims();
    if (!five) {
      return gradient->View({d[0], d[1] / repeats, repeats, d[2], d[3]})
          ->Sum(2);
    }
    const std::vector<int64_t> target{d[0], d[1], 1, d[3], d[4]};
#ifndef USE_CUDA
    if (gradient->GetDevice().IsPrivateUse1()) {
      return kernels::common::ReduceExpandedGradient(gradient, target)
          ->View({d[0], d[1], d[3], d[4]});
    }
#endif
    return Dispatcher::Instance()
        .Call<std::shared_ptr<Tensor>>(
            {gradient->GetDevice().type(), "ExpandBackward"}, gradient, target)
        ->View({d[0], d[1], d[3], d[4]});
  }

  const int64_t repeats;
  const bool five;
  std::shared_ptr<Tensor> q, k_t, v;
};

void AccumulateSequenceGrad(const std::shared_ptr<Tensor> &grad, int64_t start,
                            std::shared_ptr<Tensor> &target) {
  auto &dispatcher = Dispatcher::Instance();
  const Dispatcher::LookupKey key{target->GetDevice().type(), "AccumulateGrad"};
  const bool partial = grad->Dims()[2] != target->Dims()[2];
  if (dispatcher.HasKernel(key)) {
    const auto &kernel = dispatcher.GetKernel(key);
    if (!partial) {
      autograd::AccumulateInto(kernel, grad, 1.0f, target);
      return;
    }
    if (kernel.Capabilities().SupportsStridedArgument(2) &&
        kernel.Capabilities().MutatesArgument(2) &&
        dispatcher.SupportsLayoutViews(key.first, target->Dtype())) {
      // Legacy Slice materializes. Keep the write on the original storage
      // even when running the 4D reference path.
      const RelativeElementOffset offset{static_cast<size_t>(start) *
                                         target->Strides()[2]};
      auto destination =
          TensorAccess::Alias(*target, grad->Dims(), target->Strides(), offset);
      autograd::AccumulateInto(kernel, grad, 1.0f, destination);
      return;
    }
  }
  // Backends without strided gradient writes keep the dense zigzag update.
  auto contribution = grad;
  if (partial) {
    auto zeros = NewZeroTensorLike(grad);
    contribution = start ? nn::function::Concat({zeros, grad}, 2)
                         : nn::function::Concat({grad, zeros}, 2);
  }
  target = target + contribution;
}

}  // namespace

// Autograd Function Definitions
class GatherFromCPRegion : public autograd::Function {
 public:
  static constexpr char kType[] = "GatherFromCPRegionFunction";

  explicit GatherFromCPRegion() : autograd::Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override {
    auto input = input_tensors[0];
    // FIXME(zbl): Megatron keeps sequence as dim 0. We uses [B, H, S, D], so
    //             move only the seq dim to dim 0 before the CP gather.
    auto gathered =
        GatherAlongFirstDim(input->Transpose(0, 2), GetCPGroup(input))
            ->Transpose(0, 2)
            ->Contiguous();
    return {ReorderCPSequence(gathered, 2, global::GetContextParallelSize(),
                              /*to_sequence_order=*/true)};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override {
    // FIXME(zbl): Megatron keeps sequence as dim 0. We uses [B, H, S, D], so
    //             move only the seq dim to dim 0 before the CP gather.
    auto rank_order =
        ReorderCPSequence(grad_outputs[0], 2, global::GetContextParallelSize(),
                          /*to_sequence_order=*/false);
    return {ReduceScatterAlongFirstDim(rank_order->Transpose(0, 2))
                ->Transpose(0, 2)
                ->Contiguous()};
  }
};

class AllToAllSeqToHeadCPRegion : public autograd::Function {
 public:
  static constexpr char kType[] = "AllToAllSeqToHeadCPRegionFunction";

  explicit AllToAllSeqToHeadCPRegion(const ProcessGroup *cp_group)
      : autograd::Function(kType), cp_group_(cp_group) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override {
    return {AllToAllSeqToHead(input_tensors[0], cp_group_)};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override {
    return {AllToAllHeadToSeq(grad_outputs[0], cp_group_)};
  }

 private:
  const ProcessGroup *cp_group_;
};

class AllToAllHeadToSeqCPRegion : public autograd::Function {
 public:
  static constexpr char kType[] = "AllToAllHeadToSeqCPRegionFunction";

  explicit AllToAllHeadToSeqCPRegion(const ProcessGroup *cp_group)
      : autograd::Function(kType), cp_group_(cp_group) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override {
    return {AllToAllHeadToSeq(input_tensors[0], cp_group_)};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override {
    return {AllToAllSeqToHead(grad_outputs[0], cp_group_)};
  }

 private:
  const ProcessGroup *cp_group_;
};

class AttnWithCPAndKVP2P : public autograd::Function {
 public:
  static constexpr char kType[] = "AttnWithCPAndKVP2PFunction";

  explicit AttnWithCPAndKVP2P(const ProcessGroup *cp_group)
      : autograd::Function(kType), cp_group_(cp_group) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override {
    CHECK_EQ(input_tensors.size(), 4);
    // Shape notation:
    // - B: batch size
    // - H_q: local query heads after TP
    // - H_kv: local KV heads before GQA repeat
    // - T_l: CP-local sequence length
    // - T_g: global sequence length
    // - D: head dimension.

    // q: (B, H_q, T_l, D)
    const auto &q = input_tensors[0];
    // k_local: (B, H_kv, T_l, D)
    const auto &k_local = input_tensors[1];
    // v_local: (B, H_kv, T_l, D)
    const auto &v_local = input_tensors[2];
    // mask: (1, 1, T_l, T_g), true values are invalid attention locations.
    const auto &mask = input_tensors[3];
    const int cp_size = cp_group_->GetGroupSize();
    CHECK_GT(cp_size, 1);
    CHECK(mask) << "CP ring attention expects a causal mask.";

    auto cp_group = cp_group_;
    CHECK_NOTNULL(cp_group);
    const int rank = cp_group->GetGroupRank(q->GetDevice().Rank().GlobalRank());
    const int send_to = (rank + 1) % cp_size;
    const int recv_from = (rank - 1 + cp_size) % cp_size;
    // NOTE(zbl): Megatron-LM enables batched P2P by default for CP=2 on
    //            pre-Blackwell GPUs.
    const bool batch_p2p_comm = (cp_size == 2);

    const int64_t local_t = q->Dims()[2];
    const bool zigzag = global::GetAttentionCPLayout() == "zigzag";
    if (zigzag) {
      CHECK_EQ(local_t % 2, 0)
          << "Zigzag ring attention requires two equal local halves";
    }
    CHECK_EQ(mask->Dims()[2], local_t);
    CHECK_EQ(mask->Dims().back(), local_t * cp_size);
    CHECK_EQ(k_local->Dims()[2], local_t);
    CHECK_EQ(v_local->Dims()[2], local_t);
    CHECK_EQ(k_local->Dims()[1], v_local->Dims()[1]);
    CHECK_EQ(q->Dims()[1] % k_local->Dims()[1], 0);
    const int64_t n_rep = q->Dims()[1] / k_local->Dims()[1];
    const bool five = n_rep > 1 && nn::UseFiveDimensionalGQA(*q);
    const float scale = static_cast<float>(
        1.0 / std::sqrt(static_cast<double>(q->Dims().back())));

    // current_k: (B, H_kv, T_l, D), owned by rank `(rank - step + cp_size) %
    // cp_size`, init with step=0. current_v: (B, H_kv, T_l, D), owned by rank
    // `(rank - step + cp_size) % cp_size`, init with step=0. K/V can be
    // transposed views after attention input layout conversion. Make sure K/V
    // are contiguous for P2P.
    auto current_k = k_local->Contiguous();
    auto current_v = v_local->Contiguous();
    const auto &needs_grad = ctx_.needs_input_grad();
    if (std::find(needs_grad.begin(), needs_grad.end(), true) !=
        needs_grad.end()) {
      saved_kv_ = {current_k, current_v};
    }
    auto *runtime_impl = core::GetDeviceGuardImpl(q->GetDevice().type());
    auto *main_compute_stream = runtime_impl->GetStream(q->GetDevice());
    auto *cp_compute_stream = GetCPComputeStream(q->GetDevice());
    core::Event *inputs_ready_event = nullptr;
    runtime_impl->EventCreateWithFlags(&inputs_ready_event,
                                       core::EventFlag::kDisableTiming);
    runtime_impl->EventRecord(inputs_ready_event, main_compute_stream);
    runtime_impl->StreamWaitEvent(cp_compute_stream, inputs_ready_event, 0);

    std::vector<std::shared_ptr<Tensor>> chunk_maxs;
    std::vector<std::shared_ptr<Tensor>> chunk_sums;
    std::vector<std::shared_ptr<Tensor>> chunk_outs;
    chunk_maxs.reserve(cp_size);
    chunk_sums.reserve(cp_size);
    chunk_outs.reserve(cp_size);

    std::shared_ptr<Tensor> next_k;
    std::shared_ptr<Tensor> next_v;
    std::vector<std::shared_ptr<Work>> p2p_works;
    // Retain each stream's KV inputs until that stream is reused. TensorBuffer
    // frees on the current stream, so replacing current_k/v on the other stream
    // must not retire a still-running chunk's inputs.
    std::array<std::shared_ptr<Tensor>, 4> kv_compute_inputs;

    // Perform `cp_size` rounds to circulate K/V chunks across all CP ranks.
    for (int step = 0; step < cp_size; ++step) {
      auto *compute_stream =
          step % 2 == 0 ? main_compute_stream : cp_compute_stream;
      core::StreamGuard stream_guard(q->GetDevice(), compute_stream);

      if (!p2p_works.empty()) {
        for (const auto &work : p2p_works) {
          work->WaitNonBlocking();
        }
        p2p_works.clear();
        current_k = next_k;
        current_v = next_v;
      }

      kv_compute_inputs[2 * (step % 2)] = current_k;
      kv_compute_inputs[2 * (step % 2) + 1] = current_v;

      // Only performs `cp_size - 1` times of ring P2P, no comm is needed for
      // the final round
      if (step + 1 < cp_size) {
        // next_k: (B, H_kv, T_l, D)
        next_k = std::make_shared<Tensor>(k_local->Dims(), k_local->Dtype(),
                                          k_local->GetDevice());
        // next_v: (B, H_kv, T_l, D)
        next_v = std::make_shared<Tensor>(v_local->Dims(), v_local->Dtype(),
                                          v_local->GetDevice());
        p2p_works = P2PCommunicate(rank, {current_k, current_v}, send_to,
                                   {next_k, next_v}, recv_from, cp_group,
                                   batch_p2p_comm);
      }

      // Rank of owner of current K/V chunk in this step
      const int owner = (rank - step + cp_size) % cp_size;
      // Contiguous shards skip future owners. Zigzag shards always have a
      // contribution: earlier owners supply only their front KV half, while
      // later owners contribute only to the back Q half.
      const bool chunk_fully_masked = !zigzag && owner > rank;
      const int64_t query_start = zigzag && owner > rank ? local_t / 2 : 0;
      const int64_t kv_length = zigzag && owner < rank ? local_t / 2 : local_t;
      // FIXME(cx): Stack and online-softmax merging should promote mixed dtypes
      // generically. For now, keep masked statistics in the FP32 dtype used by
      // active BF16 chunks to avoid reinterpreting a BF16 buffer as FP32.
      const auto stats_dtype =
          q->Dtype() == DataType::kBFLOAT16 ? DataType::kFLOAT32 : q->Dtype();

      std::shared_ptr<Tensor> chunk_max;
      std::shared_ptr<Tensor> chunk_sum;
      std::shared_ptr<Tensor> chunk_out;

      if (chunk_fully_masked) {
        auto stats_shape = q->Dims();
        stats_shape.back() = 1;
        // chunk_max: (B, H_q, T_l, 1)
        chunk_max =
            std::make_shared<Tensor>(stats_shape, stats_dtype, q->GetDevice());
        chunk_max->Fill(std::numeric_limits<float>::lowest());
        // chunk_sum: (B, H_q, T_l, 1)
        chunk_sum =
            std::make_shared<Tensor>(stats_shape, stats_dtype, q->GetDevice());
        chunk_sum->Fill(0.0f);
        // chunk_out: (B, H_q, T_l, D)
        chunk_out = NewZeroTensorLike(q);
      } else {
        // Active T_q/T_k can be local_t/2 for a zigzag block.
        auto query = query_start == 0 ? q : q->Slice(2, query_start, local_t);
        auto k_chunk = kv_length == local_t ? current_k
                                            : current_k->Slice(2, 0, kv_length);
        auto v_chunk = kv_length == local_t ? current_v
                                            : current_v->Slice(2, 0, kv_length);
        const RingAttentionBlock block(query, k_chunk, v_chunk, n_rep, five);
        auto scores = block.MergeHeads(block.q->Matmul(block.k_t)) * scale;
        // invalid_mask: (1, 1, T_q, T_k), assume true values are invalid
        // attention locations
        auto invalid_mask = SliceCPRank(mask, -1, owner, cp_size);
        if (query_start > 0) {
          invalid_mask = invalid_mask->Slice(2, query_start, local_t);
        }
        if (kv_length < local_t) {
          invalid_mask = invalid_mask->Slice(-1, 0, kv_length);
        }
        scores = scores->MaskedFill(invalid_mask,
                                    std::numeric_limits<float>::lowest());

        // Match Softmax's FP32 statistics. Casting only inside Exp would
        // already have rounded scores - max and the online rescaling in BF16.
        const auto compute_dtype = scores->Dtype();
        if (compute_dtype == DataType::kBFLOAT16) {
          scores = std::make_shared<Tensor>(scores->To(DataType::kFLOAT32));
        }
        // chunk_max: (B, H_q, T_q, 1)
        chunk_max = scores->Max(-1, true);
        // probs: (B, H_q, T_q, T_k)
        auto probs = (scores - chunk_max)->Exp();
        // chunk_sum: (B, H_q, T_q, 1)
        chunk_sum = probs->Sum(-1, true);
        // FIXME: BF16 local probabilities and PV outputs are rounded before
        // the online merge, unlike dense globally normalized probabilities.
        // Keep one KV traversal; validate a fused CP backend for alignment.
        // Keep PV in the forward GEMM dtype, including without autocast.
        if (probs->Dtype() != compute_dtype) {
          probs = std::make_shared<Tensor>(probs->To(compute_dtype));
        }
        // chunk_out: (B, H_q, T_q, D)
        chunk_out = block.MergeHeads(block.GroupHeads(probs)->Matmul(block.v));
      }

      if (query_start > 0) {
        // This block has no contribution to the front Q half. Keep zero
        // statistics/output there so the existing full-row softmax merge
        // applies.
        auto empty_max = NewZeroTensorLike(chunk_max);
        empty_max->Fill(std::numeric_limits<float>::lowest());
        chunk_max = nn::function::Concat({empty_max, chunk_max}, 2);
        chunk_sum =
            nn::function::Concat({NewZeroTensorLike(chunk_sum), chunk_sum}, 2);
        chunk_out =
            nn::function::Concat({NewZeroTensorLike(chunk_out), chunk_out}, 2);
      }
      chunk_maxs.push_back(chunk_max);
      chunk_sums.push_back(chunk_sum);
      chunk_outs.push_back(chunk_out);
    }

    core::Event *cp_compute_done_event = nullptr;
    runtime_impl->EventCreateWithFlags(&cp_compute_done_event,
                                       core::EventFlag::kDisableTiming);
    runtime_impl->EventRecord(cp_compute_done_event, cp_compute_stream);
    runtime_impl->StreamWaitEvent(main_compute_stream, cp_compute_done_event,
                                  0);
    runtime_impl->EventDestroy(inputs_ready_event);
    runtime_impl->EventDestroy(cp_compute_done_event);

    // Online Softmax variables
    // running_max: (B, H_q, T_l, 1)
    auto running_max = chunk_maxs[0];
    // running_sum: (B, H_q, T_l, 1)
    auto running_sum = chunk_sums[0];
    // running_out: (B, H_q, T_l, D)
    auto running_out = chunk_outs[0];
    for (int step = 1; step < cp_size; ++step) {
      // Update Online Softmax variables
      // new_max: (B, H_q, T_l, 1)
      auto new_max = nn::function::Stack(
                         std::vector<std::shared_ptr<Tensor>>{running_max,
                                                              chunk_maxs[step]},
                         -1)
                         ->Max(-1);
      // old_scale: (B, H_q, T_l, 1)
      auto old_scale = (running_max - new_max)->Exp();
      // new_scale: (B, H_q, T_l, 1)
      auto new_scale = (chunk_maxs[step] - new_max)->Exp();
      running_sum = running_sum * old_scale + chunk_sums[step] * new_scale;
      running_out = running_out * old_scale + chunk_outs[step] * new_scale;
      running_max = new_max;
    }

    // output: (B, H_q, T_l, D)
    // running_max: (B, H_q, T_l, 1)
    // running_sum: (B, H_q, T_l, 1)
    return {running_out / running_sum, running_max, running_sum};
  }

  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override {
    CHECK_EQ(output_tensors.size(), 3);
    const auto &output = output_tensors[0];
    const auto &softmax_max = output_tensors[1];
    const auto &softmax_sum = output_tensors[2];
    ctx_.MarkNonDifferentiable({softmax_max, softmax_sum});
    if (!saved_kv_[0]) return;

    // A compact P2P copy has its own version counter. Watch the source's
    // version domain without retaining the packed QKV.
    for (size_t i = 0; i < saved_kv_.size(); ++i) {
      const auto &source = input_tensors[i + 1];
      if (source.get() != saved_kv_[i].get()) {
        source_versions_[i] = {TensorAccess::VersionCounter(*source),
                               source->Version()};
      }
    }
    ctx_.SaveForBackward({input_tensors[0], saved_kv_[0], saved_kv_[1],
                          input_tensors[3], output, softmax_max, softmax_sum});
    saved_kv_ = {};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override {
    // Shape notation:
    // - B: batch size
    // - H_q: local query heads after TP
    // - H_kv: local KV heads before GQA repeat
    // - T_l: CP-local sequence length
    // - T_g: global sequence length
    // - D: head dimension.

    CHECK_GE(grad_outputs.size(), 1);
    for (const auto &source : source_versions_) {
      if (source.counter && source.counter->load() != source.version) {
        throw std::runtime_error(
            "Tensor saved for backward was modified in-place");
      }
    }
    source_versions_ = {};
    auto saved_tensors = ctx_.GetSavedTensors();
    CHECK_EQ(saved_tensors.size(), 7);

    // q: (B, H_q, T_l, D)
    auto q = saved_tensors[0];
    // k_local: (B, H_kv, T_l, D)
    auto k_local = saved_tensors[1];
    // v_local: (B, H_kv, T_l, D)
    auto v_local = saved_tensors[2];
    // mask: (1, 1, T_l, T_g), true values are invalid attention locations
    const auto &mask = saved_tensors[3];
    // output: (B, H_q, T_l, D)
    const auto &output = saved_tensors[4];
    // softmax_max: (B, H_q, T_l, 1)
    const auto &softmax_max = saved_tensors[5];
    // softmax_sum: (B, H_q, T_l, 1)
    const auto &softmax_sum = saved_tensors[6];
    // grad_output: (B, H_q, T_l, D)
    auto grad_output = grad_outputs[0];

    // NOTE(zbl): Backward recomputes per-chunk scores/probs instead of saving
    //            the full attn matrix. Saving probs would require activation
    //            memory of O(B * H_q * T_l * T_g) and is against the purpose
    //            of context parallel ring attention. Therefore, we need to
    //            restore the autocast context used in forward.
    auto forward_autocast_context = ctx_.forward_autocast_context();
    AutocastGuard autocast_guard(forward_autocast_context);
    // FIXME(zbl): Share compute-input preparation with Matmul autograd when a
    //             common custom-backward API is available. Direct backward
    //             dispatch does not apply autocast to saved inputs, including
    //             FP32 Q/K produced by RoPE. Recreate the operands used by the
    //             forward QK and PV GEMMs explicitly.
    forward_autocast_context.Autocast("Matmul", q, k_local, v_local);
    if (grad_output->Dtype() != v_local->Dtype()) {
      grad_output = std::make_shared<Tensor>(grad_output->To(v_local->Dtype()));
    }

    const int cp_size = cp_group_->GetGroupSize();
    CHECK_GT(cp_size, 1);

    auto cp_group = cp_group_;
    CHECK_NOTNULL(cp_group);
    const int rank = cp_group->GetGroupRank(q->GetDevice().Rank().GlobalRank());
    const int send_to = (rank + 1) % cp_size;
    const int recv_from = (rank - 1 + cp_size) % cp_size;
    // NOTE(zbl): Megatron-LM enables batched P2P by default for CP=2 on
    //            pre-Blackwell GPUs.
    const bool batch_p2p_comm = (cp_size == 2);

    const int64_t local_t = q->Dims()[2];
    const bool zigzag = global::GetAttentionCPLayout() == "zigzag";
    if (zigzag) {
      CHECK_EQ(local_t % 2, 0)
          << "Zigzag ring attention requires two equal local halves";
    }
    CHECK_EQ(mask->Dims()[2], local_t);
    CHECK_EQ(mask->Dims().back(), local_t * cp_size);
    CHECK_EQ(k_local->Dims()[2], local_t);
    CHECK_EQ(v_local->Dims()[2], local_t);
    CHECK_EQ(k_local->Dims()[1], v_local->Dims()[1]);
    CHECK_EQ(q->Dims()[1] % k_local->Dims()[1], 0);
    const int64_t n_rep = q->Dims()[1] / k_local->Dims()[1];
    const bool five = n_rep > 1 && nn::UseFiveDimensionalGQA(*q);
    const float scale = static_cast<float>(
        1.0 / std::sqrt(static_cast<double>(q->Dims().back())));

    // Saved K/V are already compact. Hooks can supply a different layout.
    auto current_k = k_local->Contiguous();
    auto current_v = v_local->Contiguous();
    // current_grad_k: (B, H_kv, T_l, D)
    // current_grad_v: (B, H_kv, T_l, D)
    const auto grad_acc_dtype =
        q->Dtype() == DataType::kBFLOAT16 ? DataType::kFLOAT32 : q->Dtype();
    auto current_grad_k = NewZeroTensorLike(k_local, grad_acc_dtype);
    auto current_grad_v = NewZeroTensorLike(v_local, grad_acc_dtype);
    // softmax_delta: (B, H_q, T_l, 1)
    // MatmulBackward rounds dO to the PV compute dtype. Use that same dO for
    // delta, but accumulate in FP32; otherwise even a single visible key can
    // produce nonzero dQ/dK because dP and delta no longer cancel.
    auto delta_grad = grad_output;
    if (delta_grad->Dtype() == DataType::kBFLOAT16) {
      delta_grad = std::make_shared<Tensor>(delta_grad->To(DataType::kFLOAT32));
    }
    // FIXME: Rounded per-block PV outputs make this delta differ from
    // sum(P * dP) using the globally normalized probabilities recomputed below.
    // Resolve the BF16 rounding contract in a fused single-pass CP backend.
    const auto softmax_delta = (delta_grad * output)->Sum(-1, true);
    const auto device = grad_output->GetDevice().type();
    auto *runtime_impl = core::GetDeviceGuardImpl(device);
    auto *main_compute_stream = runtime_impl->GetStream(q->GetDevice());
    auto *cp_compute_stream = GetCPComputeStream(q->GetDevice());
    core::Event *inputs_ready_event = nullptr;
    runtime_impl->EventCreateWithFlags(&inputs_ready_event,
                                       core::EventFlag::kDisableTiming);
    runtime_impl->EventRecord(inputs_ready_event, main_compute_stream);
    runtime_impl->StreamWaitEvent(cp_compute_stream, inputs_ready_event, 0);

    std::vector<std::shared_ptr<Work>> pending_grad_p2p_works;
    std::vector<std::shared_ptr<Tensor>> pending_grad_send_tensors;
    std::vector<std::shared_ptr<Work>> kv_p2p_works;
    std::shared_ptr<Tensor> next_k;
    std::shared_ptr<Tensor> next_v;
    // Alternating streams can compute dQ concurrently until the final join.
    std::array<std::shared_ptr<Tensor>, 2> stream_grad_q;
    std::array<std::shared_ptr<Tensor>, 4> kv_compute_inputs;

    for (int step = 0; step < cp_size; ++step) {
      auto *compute_stream =
          step % 2 == 0 ? main_compute_stream : cp_compute_stream;
      core::StreamGuard stream_guard(q->GetDevice(), compute_stream);

      if (!kv_p2p_works.empty()) {
        for (const auto &work : kv_p2p_works) {
          work->WaitNonBlocking();
        }
        kv_p2p_works.clear();
        current_k = next_k;
        current_v = next_v;
      }

      kv_compute_inputs[2 * (step % 2)] = current_k;
      kv_compute_inputs[2 * (step % 2) + 1] = current_v;

      const int owner = (rank - step + cp_size) % cp_size;
      const bool chunk_fully_masked = !zigzag && owner > rank;
      const int64_t query_start = zigzag && owner > rank ? local_t / 2 : 0;
      const int64_t kv_length = zigzag && owner < rank ? local_t / 2 : local_t;

      if (step + 1 < cp_size) {
        // NOTE(zbl): For compute-comm overlap purposes, prefetch the next K/V
        //            chunk before computing the current one.
        // next_k: (B, H_kv, T_l, D)
        next_k = std::make_shared<Tensor>(k_local->Dims(), k_local->Dtype(),
                                          k_local->GetDevice());
        // next_v: (B, H_kv, T_l, D)
        next_v = std::make_shared<Tensor>(v_local->Dims(), v_local->Dtype(),
                                          v_local->GetDevice());
        kv_p2p_works = P2PCommunicate(rank, {current_k, current_v}, send_to,
                                      {next_k, next_v}, recv_from, cp_group,
                                      batch_p2p_comm);
      }

      // Owner-local gradients cover only the active KV tokens in this block.
      std::shared_ptr<Tensor> local_grad_k;
      std::shared_ptr<Tensor> local_grad_v;

      // If chunk is fully masked, all grads are zero.
      if (!chunk_fully_masked) {
        // Recompute attention scores
        // Active T_q/T_k can be local_t/2 for a zigzag block.
        auto query = query_start == 0 ? q : q->Slice(2, query_start, local_t);
        auto k_chunk = kv_length == local_t ? current_k
                                            : current_k->Slice(2, 0, kv_length);
        auto v_chunk = kv_length == local_t ? current_v
                                            : current_v->Slice(2, 0, kv_length);
        const RingAttentionBlock block(query, k_chunk, v_chunk, n_rep, five);
        auto scores = block.MergeHeads(block.q->Matmul(block.k_t)) * scale;
        // invalid_mask: (1, 1, T_q, T_k), assume true values are invalid
        // attention locations
        auto invalid_mask = SliceCPRank(mask, -1, owner, cp_size);
        if (query_start > 0) {
          invalid_mask = invalid_mask->Slice(2, query_start, local_t);
        }
        if (kv_length < local_t) {
          invalid_mask = invalid_mask->Slice(-1, 0, kv_length);
        }
        scores = scores->MaskedFill(invalid_mask,
                                    std::numeric_limits<float>::lowest());

        // probs: (B, H_q, T_q, T_k)
        auto row_max = query_start == 0
                           ? softmax_max
                           : softmax_max->Slice(2, query_start, local_t);
        auto row_sum = query_start == 0
                           ? softmax_sum
                           : softmax_sum->Slice(2, query_start, local_t);
        auto probs = (scores - row_max)->Exp() / row_sum;
        auto grad_output_chunk =
            query_start == 0 ? grad_output
                             : grad_output->Slice(2, query_start, local_t);
        auto row_delta = query_start == 0
                             ? softmax_delta
                             : softmax_delta->Slice(2, query_start, local_t);
        if (probs->Dtype() != scores->Dtype()) {
          // NOTE(zbl): Online softmax is decomposed into FP32-policy ops such
          //            as Exp, while standard SoftmaxForward returns the same
          //            dtype as its input scores. Cast back before using Matmul
          //            backward kernels.
          probs = std::make_shared<Tensor>(probs->To(scores->Dtype()));
        }
        auto &dispatcher = Dispatcher::Instance();
        const auto call_matmul_bw_input =
            [&](const std::shared_ptr<Tensor> &rhs,
                const std::shared_ptr<Tensor> &grad,
                const std::vector<int64_t> &target_dims) {
#ifndef USE_CUDA
              if (rhs && grad &&
                  kernels::common::ShouldUsePrivateUse1MatmulGemm(
                      grad->GetDevice(), rhs->Dtype(), "MatmulBackwardInput")) {
                return kernels::common::MatmulBackwardInput(rhs, grad,
                                                            target_dims);
              }
#endif
              return dispatcher.Call<std::shared_ptr<Tensor>>(
                  {device, "MatmulBackwardInput"}, rhs, grad, target_dims);
            };
        const auto call_matmul_bw_other =
            [&](const std::shared_ptr<Tensor> &lhs,
                const std::shared_ptr<Tensor> &grad,
                const std::vector<int64_t> &target_dims) {
#ifndef USE_CUDA
              if (lhs && grad &&
                  kernels::common::ShouldUsePrivateUse1MatmulGemm(
                      grad->GetDevice(), lhs->Dtype(), "MatmulBackwardOther")) {
                return kernels::common::MatmulBackwardOther(lhs, grad,
                                                            target_dims);
              }
#endif
              return dispatcher.Call<std::shared_ptr<Tensor>>(
                  {device, "MatmulBackwardOther"}, lhs, grad, target_dims);
            };
        auto gemm_probs = block.GroupHeads(probs);
        auto gemm_grad_out = block.GroupHeads(grad_output_chunk);
        local_grad_v = block.ReduceKVGrad(
            call_matmul_bw_other(gemm_probs, gemm_grad_out, block.v->Dims()));
        auto grad_probs = block.MergeHeads(
            call_matmul_bw_input(block.v, gemm_grad_out, gemm_probs->Dims()));
        auto grad_scores = (probs * (grad_probs - row_delta)) * scale;
        if (query->Dtype() == k_chunk->Dtype() &&
            grad_scores->Dtype() != query->Dtype()) {
          grad_scores =
              std::make_shared<Tensor>(grad_scores->To(query->Dtype()));
        }
        auto gemm_grad_scores = block.GroupHeads(grad_scores);
        auto grad_q_chunk = block.MergeHeads(
            call_matmul_bw_input(block.k_t, gemm_grad_scores, block.q->Dims()));
        auto &grad_q = stream_grad_q[step % 2];
        if (!grad_q && query_start == 0) {
          grad_q = grad_q_chunk;
        } else {
          if (!grad_q) grad_q = NewZeroTensorLike(q, grad_q_chunk->Dtype());
          AccumulateSequenceGrad(grad_q_chunk, query_start, grad_q);
        }
        auto grad_k_t =
            call_matmul_bw_other(block.q, gemm_grad_scores, block.k_t->Dims());
        // ExpandBackward reads dense GEMM rows before the transpose; the
        // repeated-head fallback reduces the original (T_k, D) layout.
        local_grad_k = five ? block.ReduceKVGrad(grad_k_t)->Transpose(-2, -1)
                            : block.ReduceKVGrad(grad_k_t->Transpose(-2, -1));
      }

      std::shared_ptr<Tensor> next_grad_k;
      std::shared_ptr<Tensor> next_grad_v;

      // NOTE(zbl): The pass of accumulated dK/dV for this chunk was launched at
      //            the end of the previous step. For compute-comm overlap
      //            purposes, wait here before we are about to add into it.
      for (const auto &work : pending_grad_p2p_works) {
        work->WaitNonBlocking();
      }
      pending_grad_p2p_works.clear();
      pending_grad_send_tensors.clear();

      if (local_grad_k) {
        AccumulateSequenceGrad(local_grad_k, 0, current_grad_k);
        AccumulateSequenceGrad(local_grad_v, 0, current_grad_v);
      }

      // NOTE(zbl): For compute-comm overlap purposes, after dK/dV is
      //            accumulated, launch the pass of dK/dV.
      // next_grad_k: (B, H_kv, T_l, D), same dtype as current_grad_k.
      next_grad_k = std::make_shared<Tensor>(k_local->Dims(), grad_acc_dtype,
                                             k_local->GetDevice());
      // next_grad_v: (B, H_kv, T_l, D), same dtype as current_grad_v.
      next_grad_v = std::make_shared<Tensor>(v_local->Dims(), grad_acc_dtype,
                                             v_local->GetDevice());
      pending_grad_send_tensors = {current_grad_k, current_grad_v};
      pending_grad_p2p_works = P2PCommunicate(
          rank, pending_grad_send_tensors, send_to, {next_grad_k, next_grad_v},
          recv_from, cp_group, batch_p2p_comm);
      current_grad_k = next_grad_k;
      current_grad_v = next_grad_v;
    }

    core::Event *cp_compute_done_event = nullptr;
    runtime_impl->EventCreateWithFlags(&cp_compute_done_event,
                                       core::EventFlag::kDisableTiming);
    runtime_impl->EventRecord(cp_compute_done_event, cp_compute_stream);
    runtime_impl->StreamWaitEvent(main_compute_stream, cp_compute_done_event,
                                  0);
    runtime_impl->EventDestroy(inputs_ready_event);
    runtime_impl->EventDestroy(cp_compute_done_event);

    // NOTE(zbl): For compute-comm overlap purposes, wait for the last round of
    //            dK/dV pass before return.
    for (const auto &work : pending_grad_p2p_works) {
      work->WaitNonBlocking();
    }
    pending_grad_p2p_works.clear();
    pending_grad_send_tensors.clear();

    auto grad_q = stream_grad_q[0];
    if (!grad_q) {
      grad_q = stream_grad_q[1] ? stream_grad_q[1]
                                : NewZeroTensorLike(q, grad_acc_dtype);
    } else if (stream_grad_q[1]) {
      AccumulateSequenceGrad(stream_grad_q[1], 0, grad_q);
    }

    // Input is {q, k, v, mask}
    return {grad_q, current_grad_k, current_grad_v, nullptr};
  }

 private:
  struct SourceVersion {
    std::shared_ptr<const std::atomic<uint64_t>> counter;
    uint64_t version = 0;
  };

  const ProcessGroup *cp_group_;
  std::array<std::shared_ptr<Tensor>, 2> saved_kv_;
  std::array<SourceVersion, 2> source_versions_;
};

std::shared_ptr<Tensor> AllToAllSeqToHeadCPRegionFunc(
    const std::shared_ptr<Tensor> &input, const ProcessGroup *cp_group) {
  return std::make_shared<AllToAllSeqToHeadCPRegion>(cp_group)->Apply(
      {input})[0];
}

std::shared_ptr<Tensor> AllToAllHeadToSeqCPRegionFunc(
    const std::shared_ptr<Tensor> &input, const ProcessGroup *cp_group) {
  return std::make_shared<AllToAllHeadToSeqCPRegion>(cp_group)->Apply(
      {input})[0];
}

std::shared_ptr<Tensor> GatherFromCPRegionFunc(
    const std::shared_ptr<Tensor> &input) {
  if (global::GetContextParallelSize() == 1) {
    return input;
  }
  return std::make_shared<GatherFromCPRegion>()->Apply({input})[0];
}

std::shared_ptr<Tensor> ApplyAttnWithCPAndKVP2P(
    const std::shared_ptr<Tensor> &q, const std::shared_ptr<Tensor> &k,
    const std::shared_ptr<Tensor> &v, const std::shared_ptr<Tensor> &mask,
    const ProcessGroup *cp_group) {
  return std::make_shared<AttnWithCPAndKVP2P>(cp_group)->Apply(
      {q, k, v, mask})[0];
}

}  // namespace infini_train::nn::parallel::detail
