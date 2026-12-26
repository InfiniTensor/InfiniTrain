#include "infini_train/include/nn/parallel/process_group.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <ostream>
#include <ranges>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/ccl/ccl.h"
#include "infini_train/include/core/ccl/ccl_utils.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/rank.h"
#include "infini_train/include/nn/parallel/work.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/stride_feedback_internal.h"
#include "infini_train/src/tensor_access.h"

namespace infini_train::nn::parallel {
namespace {
Device CommDevice(const std::shared_ptr<Tensor> &tensor,
                  Device::DeviceType backend) {
  if (!tensor || tensor->GetDevice().type() != backend) {
    throw std::invalid_argument("Collective tensor does not match backend");
  }
  return tensor->GetDevice();
}

std::shared_ptr<Tensor> PackCommInput(const std::shared_ptr<Tensor> &input,
                                      bool force_pack = false) {
  CHECK_NOTNULL(input);
  if (!force_pack && input->IsContiguous()) return input;
  core::DeviceGuard guard(input->GetDevice());
  auto packed = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  packed->CopyFrom(*input);
  infini_train::detail::RecordStrideEvent("ProcessGroup", *input,
                                          StrideFallbackReason::kCommBoundary,
                                          input->SizeInBytes());
  return packed;
}

void KeepAlive(Work &work, const std::shared_ptr<Tensor> &tensor,
               bool async_op) {
  if (async_op && tensor->NumElements()) {
    work.KeepAlive(tensor);
  }
}

void *CommSendBuffer(const std::shared_ptr<Tensor> &input, Work &work,
                     bool async_op, bool force_pack = false) {
  KeepAlive(work, input, async_op);
  auto packed = PackCommInput(input, force_pack);
  // Even synchronous submissions return after a stream wait. The caller
  // owns the original tensor, but only Work can retain a temporary pack.
  if (packed.get() != input.get()) {
    work.KeepAlive(packed);
  }
  return packed->DataPtr();
}

int64_t CheckedMulInt64(int64_t count, int world_size) {
  int64_t result;
  if (__builtin_mul_overflow(count, world_size, &result)) {
    throw std::overflow_error("Collective element count exceeds int64");
  }
  return result;
}

void ValidateShard(const ProcessGroup &group,
                   const std::shared_ptr<Tensor> &full,
                   const std::shared_ptr<Tensor> &shard) {
  if (!full || !shard || full->GetDevice().type() != group.backend() ||
      full->GetDevice() != shard->GetDevice() ||
      full->Dtype() != shard->Dtype()) {
    throw std::invalid_argument(
        "Collective tensors must share device and dtype");
  }
  const auto required =
      CheckedMulInt64(shard->NumElements(), group.GetGroupSize());
  if (full->NumElements() != static_cast<size_t>(required)) {
    throw std::invalid_argument(
        "Collective tensor must contain one shard per rank");
  }
  if (!required || !TensorAccess::StorageRangesOverlap(*full, *shard)) {
    return;
  }

  // NCCL permits in-place AllGather and ReduceScatter only when the
  // smaller buffer is exactly this rank's slice of the larger buffer.
  const auto rank = group.GetGroupRank(full->GetDevice().Rank().GlobalRank());
  if (!full->IsContiguous() || !shard->IsContiguous() ||
      shard->StorageOffset() < full->StorageOffset() ||
      shard->StorageOffset() - full->StorageOffset() !=
          rank * shard->NumElements()) {
    throw std::invalid_argument(
        "Collective buffers overlap outside the local shard");
  }
}

// DataParallel submits a group on each device's current stream. Declare this
// before CclGroupGuard so completion is recorded only after GroupEnd enqueues
// the transfers, including when the group spans several local devices.
class LocalCollectiveBuffers {
 public:
  explicit LocalCollectiveBuffers(core::DeviceGuardImpl *runtime)
      : runtime_(runtime) {}

  void Retain(const std::shared_ptr<Tensor> &tensor) {
    if (!tensor->NumElements()) {
      return;
    }
    const auto device = tensor->GetDevice();
    core::DeviceGuard guard(device);
    auto &work = works_[device.index()];
    if (!work) {
      work = std::make_unique<Work>(device);
    }
    work->KeepAlive(tensor);
  }

  std::shared_ptr<Tensor> Pack(const std::shared_ptr<Tensor> &input) {
    Retain(input);
    auto packed = PackCommInput(input);
    if (packed.get() != input.get()) {
      Retain(packed);
    }
    return packed;
  }

  void Output(const std::shared_ptr<Tensor> &output) {
    Retain(output);
    TensorAccess::BumpVersion(*output);
  }

  ~LocalCollectiveBuffers() {
    for (const auto &[index, work] : works_) {
      const Device device(runtime_->Type(), index);
      core::DeviceGuard guard(device);
      runtime_->EventRecord(work->done_event(), runtime_->GetStream(device));
      work->WaitNonBlocking();
    }
  }

 private:
  core::DeviceGuardImpl *runtime_;
  std::unordered_map<int, std::unique_ptr<Work>> works_;
};

std::mutex g_process_group_factory_mutex;
std::unique_ptr<ProcessGroupFactory> g_process_group_factory_instance = nullptr;
}  // namespace

int ProcessGroup::GetGroupRank(int global_rank) const {
  return global_group_rank_map_.at(global_rank);
}

Device::DeviceType ProcessGroup::backend() const { return backend_; }
int ProcessGroup::GetGroupSize() const { return world_size_; }

ProcessGroup::ProcessGroup(int world_size, const std::string &name)
    : world_size_(world_size), name_(name) {}

ProcessGroup::ProcessGroup(Device::DeviceType backend,
                           const std::string &process_group_name,
                           const std::vector<int> &ranks)
    : backend_(backend),
      runtime_impl_(core::GetDeviceGuardImpl(backend)),
      ccl_impl_(core::GetCclImpl(backend)),
      world_size_(ranks.size()),
      name_(process_group_name) {
  CHECK_GT(world_size_, 0);
  if (global::GetNnodes() == 1 && global::GetNprocPerNode() == 1) {
    InitSingleProcess(ranks);
  } else {
    InitMultiProcess(ranks);
  }
  InitStreams();
}

ProcessGroup::~ProcessGroup() {
  if (is_main_process_) {
    core::CleanupUniqueIdFile(name_);
  }

  // NOTE(zbl): The destruction could happen after GPU runtime is destroyed,
  //            so do not explicitly destroy streams or comms here
}

void ProcessGroup::InitSingleProcess(const std::vector<int> &ranks) {
  comms_.clear();
  comms_.reserve(world_size_);

  std::vector<core::CclComm *> comm_ptrs(static_cast<size_t>(world_size_),
                                         nullptr);
  ccl_impl_->CommInitAll(comm_ptrs.data(), world_size_, ranks.data());

  for (int i = 0; i < ranks.size(); ++i) {
    auto *comm_raw = comm_ptrs[static_cast<size_t>(i)];
    CHECK_NOTNULL(comm_raw);
    comms_.emplace_back(comm_raw);

    auto device = Device(backend_, ranks[i]);
    devices_.push_back(device);

    device_comm_map_[device.index()] = comm_raw;
    global_group_rank_map_[device.Rank().GlobalRank()] = i;
  }
}

void ProcessGroup::InitMultiProcess(const std::vector<int> &ranks) {
  int n_threads = global::GetNthreadPerProc();
  int global_proc_rank = global::GetGlobalProcRank();
  int lower_rank = global_proc_rank * n_threads;
  int upper_rank = (global_proc_rank + 1) * n_threads;

  core::CclUniqueId *unique_id_raw = nullptr;
  ccl_impl_->GetUniqueId(&unique_id_raw);
  std::unique_ptr<core::CclUniqueId> unique_id(unique_id_raw);

  int min_rank = std::ranges::min(ranks);
  if (min_rank < upper_rank && min_rank >= lower_rank) {
    is_main_process_ = true;
    core::WriteUniqueIdFile(*unique_id, name_);
  } else {
    core::ReadUniqueIdFile(unique_id.get(), name_);
  }

  const auto local_rank_count =
      std::ranges::count_if(ranks, [lower_rank, upper_rank](int rank) {
        return rank >= lower_rank && rank < upper_rank;
      });
  std::unique_ptr<core::CclGroupGuard> ccl_group_guard;
  // Grouped init is only required when this process initializes multiple
  // communicators sequentially.
  if (local_rank_count > 1) {
    ccl_group_guard = std::make_unique<core::CclGroupGuard>(backend_);
  }

  for (int i = 0; i < n_threads; ++i) {
    int global_thread_rank = lower_rank + i;
    auto it = std::ranges::find(ranks, global_thread_rank);
    if (it != ranks.end()) {
      auto device = Device(backend_, global::GetDeviceIndex(i));
      core::DeviceGuard guard(device);

      core::CclComm *comm_raw = nullptr;
      int group_rank = std::distance(ranks.begin(), it);
      ccl_impl_->CommInitRank(&comm_raw, world_size_, *unique_id, group_rank);
      CHECK_NOTNULL(comm_raw);
      comms_.emplace_back(comm_raw);

      global_group_rank_map_[device.Rank().GlobalRank()] = group_rank;
      devices_.push_back(device);
      device_comm_map_[device.index()] = comm_raw;
    }
  }
}

void ProcessGroup::InitStreams() {
  for (const auto &device : devices_) {
    core::DeviceGuard guard(device);
    int low, high;
    runtime_impl_->GetStreamPriorityRange(&low, &high);
    device_stream_map_[device.index()].reset(
        runtime_impl_->CreateStreamWithPriority(device, high));
  }
}

std::shared_ptr<Work> ProcessGroup::AllReduce(
    const std::shared_ptr<Tensor> &tensor, comm::ReduceOpType reduce_op,
    bool async_op) const {
  const auto device = CommDevice(tensor, backend_);
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  const auto &owned_stream = device_stream_map_.at(device.index());
  auto *comm_stream = owned_stream.get();
  auto comm = device_comm_map_.at(device.index());

  auto work = std::make_shared<Work>(device, comm, owned_stream);
  CHECK(tensor->IsContiguous())
      << "In-place AllReduce requires contiguous storage";
  KeepAlive(*work, tensor, async_op);
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  TensorAccess::BumpVersion(*tensor);
  if (tensor->NumElements()) {
    ccl_impl_->AllReduce(tensor->DataPtr(), tensor->DataPtr(),
                         tensor->NumElements(), tensor->Dtype(), reduce_op,
                         comm, comm_stream);
  }
  runtime_impl_->EventRecord(work->done_event(), comm_stream);

  if (async_op) {
    return work;
  } else {
    work->WaitNonBlocking();
    return nullptr;
  }
}

std::shared_ptr<Work> ProcessGroup::Reduce(
    const std::shared_ptr<Tensor> &output, const std::shared_ptr<Tensor> &input,
    int root_rank_in_group, comm::ReduceOpType reduce_op, bool async_op) const {
  CHECK_NOTNULL(output);
  CHECK_NOTNULL(input);
  CHECK(output->GetDevice() == input->GetDevice());
  CHECK(output->Dtype() == input->Dtype());
  CHECK_EQ(output->NumElements(), input->NumElements());
  CHECK_GE(root_rank_in_group, 0);
  CHECK_LT(root_rank_in_group, world_size_);

  const auto device = CommDevice(input, backend_);
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  const auto &owned_stream = device_stream_map_.at(device.index());
  auto *comm_stream = owned_stream.get();
  auto comm = device_comm_map_.at(device.index());

  auto work = std::make_shared<Work>(device, comm, owned_stream);
  CHECK(output->IsContiguous()) << "Communication output must be contiguous";
  const void *send_buffer = CommSendBuffer(input, *work, async_op);
  if (output.get() != input.get()) {
    KeepAlive(*work, output, async_op);
  }
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  if (GetGroupRank(device.Rank().GlobalRank()) == root_rank_in_group)
    TensorAccess::BumpVersion(*output);
  if (input->NumElements()) {
    ccl_impl_->Reduce(send_buffer, output->DataPtr(), input->NumElements(),
                      input->Dtype(), reduce_op, root_rank_in_group, comm,
                      comm_stream);
  }
  runtime_impl_->EventRecord(work->done_event(), comm_stream);

  if (async_op) {
    return work;
  }
  work->WaitNonBlocking();
  return nullptr;
}

std::shared_ptr<Work> ProcessGroup::AllGather(
    const std::shared_ptr<Tensor> &output, const std::shared_ptr<Tensor> &input,
    bool async_op) const {
  ValidateShard(*this, output, input);
  if (!output->IsContiguous()) {
    throw std::invalid_argument("Communication output must be contiguous");
  }
  auto device = input->GetDevice();
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  const auto &owned_stream = device_stream_map_.at(device.index());
  auto *comm_stream = owned_stream.get();
  auto comm = device_comm_map_.at(device.index());

  auto work = std::make_shared<Work>(device, comm, owned_stream);
  const void *send_buffer = CommSendBuffer(input, *work, async_op);
  if (output.get() != input.get()) {
    KeepAlive(*work, output, async_op);
  }
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  TensorAccess::BumpVersion(*output);
  if (input->NumElements()) {
    ccl_impl_->AllGather(send_buffer, output->DataPtr(), input->NumElements(),
                         input->Dtype(), comm, comm_stream);
  }
  runtime_impl_->EventRecord(work->done_event(), comm_stream);

  if (async_op) {
    return work;
  } else {
    work->WaitNonBlocking();
    return nullptr;
  }
}

std::shared_ptr<Work> ProcessGroup::ReduceScatter(
    const std::shared_ptr<Tensor> &output, const std::shared_ptr<Tensor> &input,
    comm::ReduceOpType reduce_op, bool async_op) const {
  ValidateShard(*this, input, output);
  if (!output->IsContiguous()) {
    throw std::invalid_argument("Communication output must be contiguous");
  }
  auto device = input->GetDevice();
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  const auto &owned_stream = device_stream_map_.at(device.index());
  auto *comm_stream = owned_stream.get();
  auto comm = device_comm_map_.at(device.index());

  auto work = std::make_shared<Work>(device, comm, owned_stream);
  const void *send_buffer = CommSendBuffer(input, *work, async_op);
  if (output.get() != input.get()) {
    KeepAlive(*work, output, async_op);
  }
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  TensorAccess::BumpVersion(*output);
  if (input->NumElements()) {
    ccl_impl_->ReduceScatter(send_buffer, output->DataPtr(),
                             output->NumElements(), input->Dtype(), reduce_op,
                             comm, comm_stream);
  }
  runtime_impl_->EventRecord(work->done_event(), comm_stream);

  if (async_op) {
    return work;
  } else {
    work->WaitNonBlocking();
    return nullptr;
  }
}

std::shared_ptr<Work> ProcessGroup::Broadcast(
    const std::vector<std::shared_ptr<Tensor>> &tensors, int root_rank_in_group,
    bool async_op) const {
  CHECK_GE(root_rank_in_group, 0);
  CHECK_LT(root_rank_in_group, world_size_);
  CHECK_GT(tensors.size(), 0);

  const auto device = CommDevice(tensors[0], backend_);
  auto group_rank = GetGroupRank(device.Rank().GlobalRank());
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  const auto &owned_stream = device_stream_map_.at(device.index());
  auto *comm_stream = owned_stream.get();
  auto comm = device_comm_map_.at(device.index());

  auto work = std::make_shared<Work>(device, comm, owned_stream);
  const bool is_root = group_rank == root_rank_in_group;
  std::vector<void *> buffers;
  buffers.reserve(tensors.size());
  for (const auto &tensor : tensors) {
    if (!tensor || tensor->GetDevice() != device) {
      throw std::invalid_argument("Broadcast tensors must share a device");
    }
    if (is_root) {
      buffers.push_back(CommSendBuffer(tensor, *work, async_op));
    } else {
      if (!tensor->IsContiguous()) {
        throw std::invalid_argument("Broadcast destination must be contiguous");
      }
      KeepAlive(*work, tensor, async_op);
      buffers.push_back(tensor->DataPtr());
    }
  }
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto &tensor = tensors[i];
    if (!is_root) {
      TensorAccess::BumpVersion(*tensor);
    }
    if (!tensor->NumElements()) {
      continue;
    }
    // On the root both pointers must address the pack, never a strided view.
    ccl_impl_->Broadcast(is_root ? buffers[i] : nullptr, buffers[i],
                         tensor->NumElements(), tensor->Dtype(),
                         root_rank_in_group, comm, comm_stream);
  }
  runtime_impl_->EventRecord(work->done_event(), comm_stream);

  if (async_op) {
    return work;
  } else {
    work->WaitNonBlocking();
    return nullptr;
  }
}

std::shared_ptr<Work> ProcessGroup::Scatter(
    const std::vector<std::shared_ptr<Tensor>> &output_tensors,
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    int root_rank_in_group, bool async_op) const {
  CHECK_GE(root_rank_in_group, 0);
  CHECK_LT(root_rank_in_group, world_size_);
  CHECK_GT(output_tensors.size(), 0);

  const auto device = CommDevice(output_tensors[0], backend_);
  auto group_rank = GetGroupRank(device.Rank().GlobalRank());
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  const auto &owned_stream = device_stream_map_.at(device.index());
  auto *comm_stream = owned_stream.get();
  auto comm = device_comm_map_.at(device.index());

  for (const auto &output_tensor : output_tensors) {
    CHECK_NOTNULL(output_tensor);
    CHECK(output_tensor->IsContiguous());
    CHECK_EQ(device, output_tensor->GetDevice());
  }

  const bool is_root = group_rank == root_rank_in_group;
  const size_t num_outputs = output_tensors.size();
  const size_t local_begin = static_cast<size_t>(group_rank) * num_outputs;
  if (is_root) {
    CHECK_EQ(input_tensors.size(),
             static_cast<size_t>(world_size_) * num_outputs)
        << "Root rank must provide rank-major input tensors for every rank.";
    for (const auto &input_tensor : input_tensors) {
      CHECK_NOTNULL(input_tensor);
      CHECK_EQ(device, input_tensor->GetDevice());
    }
    for (size_t tensor_idx = 0; tensor_idx < num_outputs; ++tensor_idx) {
      const auto &local_input = input_tensors[local_begin + tensor_idx];
      CHECK(local_input->Dtype() == output_tensors[tensor_idx]->Dtype());
      CHECK(local_input->Dims() == output_tensors[tensor_idx]->Dims());
    }
  } else {
    CHECK(input_tensors.empty())
        << "Only root rank should provide scatter input tensors.";
  }

  auto work = std::make_shared<Work>(device, comm, owned_stream);
  std::vector<const void *> send_buffers(input_tensors.size());
  // Snapshot overlapping sources before any local copy can overwrite them.
  for (size_t idx = 0; idx < input_tensors.size(); ++idx) {
    const auto &input = input_tensors[idx];
    if (!input->NumElements()) continue;
    bool force_pack = false;
    for (size_t out_idx = 0; out_idx < num_outputs; ++out_idx) {
      const auto &output = output_tensors[out_idx];
      if (idx == local_begin + out_idx && input->IsContiguous() &&
          output->IsContiguous() && input->DataPtr() == output->DataPtr()) {
        continue;
      }
      if (TensorAccess::StorageRangesOverlap(*input, *output)) {
        force_pack = true;
        break;
      }
    }
    send_buffers[idx] = CommSendBuffer(input, *work, async_op, force_pack);
  }
  for (const auto &output : output_tensors) {
    KeepAlive(*work, output, async_op);
    TensorAccess::BumpVersion(*output);
  }
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  if (is_root) {
    for (size_t tensor_idx = 0; tensor_idx < num_outputs; ++tensor_idx) {
      const auto idx = local_begin + tensor_idx;
      if (!input_tensors[idx]->NumElements() ||
          output_tensors[tensor_idx]->DataPtr() == send_buffers[idx]) {
        continue;
      }
      runtime_impl_->MemcpyAsync(output_tensors[tensor_idx]->DataPtr(),
                                 send_buffers[idx],
                                 input_tensors[idx]->SizeInBytes(),
                                 core::MemcpyKind::kD2D, comm_stream);
    }

    core::CclGroupGuard ccl_group_guard(device.type());
    for (int rank = 0; rank < world_size_; ++rank) {
      if (rank == group_rank) {
        continue;
      }
      for (size_t tensor_idx = 0; tensor_idx < num_outputs; ++tensor_idx) {
        const auto idx = static_cast<size_t>(rank) * num_outputs + tensor_idx;
        if (!input_tensors[idx]->NumElements()) {
          continue;
        }
        ccl_impl_->Send(send_buffers[idx], input_tensors[idx]->NumElements(),
                        input_tensors[idx]->Dtype(), rank, comm, comm_stream);
      }
    }
  } else {
    core::CclGroupGuard ccl_group_guard(device.type());
    for (const auto &output_tensor : output_tensors) {
      if (!output_tensor->NumElements()) {
        continue;
      }
      ccl_impl_->Recv(output_tensor->DataPtr(), output_tensor->NumElements(),
                      output_tensor->Dtype(), root_rank_in_group, comm,
                      comm_stream);
    }
  }
  runtime_impl_->EventRecord(work->done_event(), comm_stream);

  if (async_op) {
    return work;
  } else {
    work->WaitNonBlocking();
    return nullptr;
  }
}

std::shared_ptr<Work> ProcessGroup::AlltoAll(
    const std::shared_ptr<Tensor> &output, const std::shared_ptr<Tensor> &input,
    bool async_op) const {
  CHECK_NOTNULL(output);
  const auto device = CommDevice(input, backend_);
  CHECK_EQ(device, output->GetDevice());
  CHECK(input->Dtype() == output->Dtype());
  CHECK_EQ(input->NumElements(), output->NumElements());
  CHECK_EQ(input->NumElements() % world_size_, 0)
      << "AlltoAll input must be evenly divisible by world size";
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  const auto &owned_stream = device_stream_map_.at(device.index());
  auto *comm_stream = owned_stream.get();
  auto comm = device_comm_map_.at(device.index());

  auto work = std::make_shared<Work>(device, comm, owned_stream);
  CHECK(output->IsContiguous()) << "Communication output must be contiguous";
  const bool force_pack = input->NumElements() &&
                          TensorAccess::StorageRangesOverlap(*input, *output);
  const void *send_buffer = CommSendBuffer(input, *work, async_op, force_pack);
  if (output.get() != input.get()) {
    KeepAlive(*work, output, async_op);
  }
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  TensorAccess::BumpVersion(*output);
  if (input->NumElements()) {
    ccl_impl_->AlltoAll(send_buffer, output->DataPtr(),
                        input->NumElements() / world_size_, input->Dtype(),
                        comm, comm_stream);
  }
  runtime_impl_->EventRecord(work->done_event(), comm_stream);

  if (async_op) {
    return work;
  } else {
    work->WaitNonBlocking();
    return nullptr;
  }
}

std::shared_ptr<Work> ProcessGroup::Send(
    std::vector<std::shared_ptr<Tensor>> tensors, int dest_rank,
    bool async_op) const {
  CHECK_GT(tensors.size(), 0);
  CHECK_GE(dest_rank, 0);
  CHECK_LT(dest_rank, world_size_);
  const auto device = CommDevice(tensors[0], backend_);
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  const auto &owned_stream = device_stream_map_.at(device.index());
  auto *comm_stream = owned_stream.get();
  auto comm = device_comm_map_.at(device.index());

  auto work = std::make_shared<Work>(device, comm, owned_stream);
  std::vector<const void *> send_buffers;
  for (const auto &tensor : tensors) {
    CHECK_NOTNULL(tensor);
    CHECK_EQ(device, tensor->GetDevice());
    send_buffers.push_back(CommSendBuffer(tensor, *work, async_op));
  }
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto &tensor = tensors[i];
    if (!tensor->NumElements()) {
      continue;
    }
    ccl_impl_->Send(send_buffers[i], tensor->NumElements(), tensor->Dtype(),
                    dest_rank, comm, comm_stream);
  }
  runtime_impl_->EventRecord(work->done_event(), comm_stream);

  if (async_op) {
    return work;
  } else {
    work->WaitNonBlocking();
    return nullptr;
  }
}

std::shared_ptr<Work> ProcessGroup::Recv(
    std::vector<std::shared_ptr<Tensor>> tensors, int src_rank,
    bool async_op) const {
  CHECK_GT(tensors.size(), 0);
  CHECK_GE(src_rank, 0);
  CHECK_LT(src_rank, world_size_);
  const auto device = CommDevice(tensors[0], backend_);
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  const auto &owned_stream = device_stream_map_.at(device.index());
  auto *comm_stream = owned_stream.get();
  auto comm = device_comm_map_.at(device.index());

  auto work = std::make_shared<Work>(device, comm, owned_stream);
  for (const auto &tensor : tensors) {
    CHECK_NOTNULL(tensor);
    CHECK(tensor->IsContiguous()) << "Communication output must be contiguous";
    CHECK_EQ(device, tensor->GetDevice());
    KeepAlive(*work, tensor, async_op);
  }
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  for (const auto &tensor : tensors) {
    TensorAccess::BumpVersion(*tensor);
    if (!tensor->NumElements()) {
      continue;
    }
    ccl_impl_->Recv(tensor->DataPtr(), tensor->NumElements(), tensor->Dtype(),
                    src_rank, comm, comm_stream);
  }
  runtime_impl_->EventRecord(work->done_event(), comm_stream);

  if (async_op) {
    return work;
  } else {
    work->WaitNonBlocking();
    return nullptr;
  }
}

std::shared_ptr<Work> ProcessGroup::BatchSendRecv(const std::vector<P2POp> &ops,
                                                  bool async_op) const {
  CHECK_GT(ops.size(), 0);
  const auto device = CommDevice(ops[0].tensor, backend_);
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  const auto &owned_stream = device_stream_map_.at(device.index());
  auto *comm_stream = owned_stream.get();
  auto comm = device_comm_map_.at(device.index());

  auto work = std::make_shared<Work>(device, comm, owned_stream);
  std::vector<const void *> send_buffers(ops.size());
  for (size_t i = 0; i < ops.size(); ++i) {
    const auto &op = ops[i];
    CHECK_NOTNULL(op.tensor);
    CHECK_EQ(device, op.tensor->GetDevice());
    CHECK_GE(op.peer_rank, 0);
    CHECK_LT(op.peer_rank, world_size_);
    if (op.type == P2POpType::kSend) {
      const auto overlaps_recv = [&](const P2POp &other) {
        return other.type == P2POpType::kRecv && other.tensor &&
               TensorAccess::StorageRangesOverlap(*op.tensor, *other.tensor);
      };
      const bool force_pack =
          op.tensor->NumElements() && std::ranges::any_of(ops, overlaps_recv);
      send_buffers[i] = CommSendBuffer(op.tensor, *work, async_op, force_pack);
    } else {
      CHECK(op.tensor->IsContiguous()) << "Receive buffer must be contiguous";
      KeepAlive(*work, op.tensor, async_op);
    }
  }
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);

  {
    core::CclGroupGuard ccl_group_guard(backend_);
    for (size_t i = 0; i < ops.size(); ++i) {
      const auto &op = ops[i];
      if (op.type == P2POpType::kRecv) {
        TensorAccess::BumpVersion(*op.tensor);
      }
      if (!op.tensor->NumElements()) {
        continue;
      }
      if (op.type == P2POpType::kSend) {
        ccl_impl_->Send(send_buffers[i], op.tensor->NumElements(),
                        op.tensor->Dtype(), op.peer_rank, comm, comm_stream);
      } else {
        ccl_impl_->Recv(op.tensor->DataPtr(), op.tensor->NumElements(),
                        op.tensor->Dtype(), op.peer_rank, comm, comm_stream);
      }
    }
  }

  runtime_impl_->EventRecord(work->done_event(), comm_stream);

  if (async_op) {
    return work;
  } else {
    work->WaitNonBlocking();
    return nullptr;
  }
}

std::vector<std::shared_ptr<Tensor>> ProcessGroup::BroadCast_(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) const {
  if (input_tensors.empty()) {
    return {};
  }
  CHECK_EQ(world_size_, comms_.size());
  const auto source = CommDevice(input_tensors.front(), backend_);
  if (!device_comm_map_.contains(source.index())) {
    throw std::invalid_argument("Broadcast source is outside the group");
  }
  const int root = GetGroupRank(source.Rank().GlobalRank());
  LocalCollectiveBuffers buffers(runtime_impl_);
  auto packed = input_tensors;
  for (auto &input : packed) {
    if (!input || input->GetDevice() != source) {
      throw std::invalid_argument("Broadcast requires one source device");
    }
    input = buffers.Pack(input);
  }

  std::vector<std::shared_ptr<Tensor>> outputs;
  for (const auto device : devices_) {
    for (const auto &input : packed) {
      outputs.push_back(
          std::make_shared<Tensor>(input->Dims(), input->Dtype(), device));
      buffers.Output(outputs.back());
    }
  }
  if (std::ranges::none_of(packed, &Tensor::NumElements)) {
    return outputs;
  }

  core::CclGroupGuard group(backend_);
  for (size_t i = 0; i < devices_.size(); ++i) {
    const auto device = devices_[i];
    core::DeviceGuard guard(device);
    for (size_t j = 0; j < packed.size(); ++j) {
      const auto &input = packed[j];
      if (!input->NumElements()) {
        continue;
      }
      ccl_impl_->Broadcast(device == source ? input->DataPtr() : nullptr,
                           outputs[i * packed.size() + j]->DataPtr(),
                           input->NumElements(), input->Dtype(), root,
                           device_comm_map_.at(device.index()),
                           runtime_impl_->GetStream(device));
    }
  }
  return outputs;
}

std::vector<std::shared_ptr<Tensor>> ProcessGroup::ReduceAddCoalesced(
    const std::vector<std::vector<std::shared_ptr<Tensor>>> &grads,
    Device destination) const {
  if (grads.empty()) {
    return {};
  }
  if (destination.type() != backend_ ||
      !device_comm_map_.contains(destination.index()) ||
      grads.size() != static_cast<size_t>(world_size_)) {
    throw std::invalid_argument(
        "ReduceAddCoalesced requires one list per rank");
  }
  const int root = GetGroupRank(destination.Rank().GlobalRank());
  LocalCollectiveBuffers buffers(runtime_impl_);
  auto packed = grads;
  std::vector<bool> seen(world_size_);
  for (size_t i = 0; i < packed.size(); ++i) {
    if (packed[i].size() != grads.front().size()) {
      throw std::invalid_argument("Gradient list sizes differ across ranks");
    }
    if (packed[i].empty()) {
      continue;
    }
    const auto device = CommDevice(packed[i].front(), backend_);
    if (!device_comm_map_.contains(device.index())) {
      throw std::invalid_argument("Gradient device is outside the group");
    }
    const int rank = GetGroupRank(device.Rank().GlobalRank());
    if (seen[rank]) {
      throw std::invalid_argument("Duplicate gradient rank");
    }
    seen[rank] = true;
    for (size_t j = 0; j < packed[i].size(); ++j) {
      auto &grad = packed[i][j];
      const auto &ref = grads.front()[j];
      if (!grad || grad->GetDevice() != device || grad->Dims() != ref->Dims() ||
          grad->Dtype() != ref->Dtype()) {
        throw std::invalid_argument("Incompatible coalesced gradients");
      }
      grad = buffers.Pack(grad);
    }
  }

  std::vector<std::shared_ptr<Tensor>> outputs;
  for (const auto &grad : grads.front()) {
    outputs.push_back(
        std::make_shared<Tensor>(grad->Dims(), grad->Dtype(), destination));
    buffers.Output(outputs.back());
  }
  if (std::ranges::none_of(outputs, &Tensor::NumElements)) {
    return outputs;
  }

  core::CclGroupGuard group(backend_);
  for (size_t i = 0; i < packed.size(); ++i) {
    const auto device = packed[i].front()->GetDevice();
    core::DeviceGuard guard(device);
    for (size_t j = 0; j < packed[i].size(); ++j) {
      const auto &grad = packed[i][j];
      if (!grad->NumElements()) {
        continue;
      }
      ccl_impl_->Reduce(grad->DataPtr(), outputs[j]->DataPtr(),
                        grad->NumElements(), grad->Dtype(),
                        comm::ReduceOpType::kSum, root,
                        device_comm_map_.at(device.index()),
                        runtime_impl_->GetStream(device));
    }
  }
  return outputs;
}

std::vector<std::shared_ptr<Tensor>> ProcessGroup::Scatter_(
    const std::shared_ptr<Tensor> &tensor, std::vector<Device> devices,
    int64_t dim) const {
  CHECK(!devices.empty());
  dim = layout::NormalizeDim(dim, tensor->Dims().size());
  const int64_t n = devices.size();
  std::vector<int64_t> sizes(n, tensor->Dims()[dim] / n);
  for (int64_t i = 0; i < tensor->Dims()[dim] % n; ++i) ++sizes[i];
  return ScatterWithSizes(tensor, devices, dim, sizes);
}

std::vector<std::shared_ptr<Tensor>> ProcessGroup::ScatterWithSizes(
    const std::shared_ptr<Tensor> &tensor, const std::vector<Device> &devices,
    int64_t dim, const std::vector<int64_t> &sizes) const {
  CHECK(!devices.empty());
  CHECK_EQ(devices.size(), sizes.size());
  const auto source = CommDevice(tensor, backend_);
  // Gather's destination may be outside the list of original input devices.
  if (!device_comm_map_.contains(source.index())) {
    throw std::invalid_argument("Scatter source is outside the group");
  }
  core::DeviceGuard source_guard(source);
  auto *src_comm = device_comm_map_.at(source.index());
  auto *src_stream = runtime_impl_->GetStream(source);
  const int src_rank = GetGroupRank(source.Rank().GlobalRank());
  dim = layout::NormalizeDim(dim, tensor->Dims().size());
  const auto extent = tensor->Dims()[dim];
  int64_t remaining = extent;
  for (size_t i = 0; i < devices.size(); ++i) {
    if (devices[i].type() != backend_ ||
        !device_comm_map_.contains(devices[i].index())) {
      throw std::invalid_argument("Scatter destination is outside the group");
    }
    if (sizes[i] < 0 || sizes[i] > remaining) {
      throw std::invalid_argument("Invalid scatter sizes");
    }
    remaining -= sizes[i];
  }
  if (remaining) {
    throw std::invalid_argument("Incomplete scatter sizes");
  }

  LocalCollectiveBuffers buffers(runtime_impl_);
  if (devices.size() > 1) {
    buffers.Retain(tensor);
  }
  std::vector<std::shared_ptr<Tensor>> outputs;
  std::vector<std::shared_ptr<Tensor>> packed(devices.size());
  auto shape = tensor->Dims();
  int64_t start = 0;
  for (size_t i = 0; i < devices.size(); ++i) {
    shape[dim] = sizes[i];
    outputs.push_back(
        std::make_shared<Tensor>(shape, tensor->Dtype(), devices[i]));
    buffers.Output(outputs.back());
    // Empty shards need neither a slice kernel nor a matching send/recv.
    if (outputs.back()->NumElements()) {
      auto shard =
          sizes[i] == extent ? tensor : tensor->Narrow(dim, start, sizes[i]);
      packed[i] = buffers.Pack(shard);
    }
    start += sizes[i];
  }
  if (!tensor->NumElements()) {
    return outputs;
  }

  core::CclGroupGuard group(backend_);
  for (size_t i = 0; i < devices.size(); ++i) {
    if (!packed[i]) {
      continue;
    }
    ccl_impl_->Send(
        packed[i]->DataPtr(), packed[i]->NumElements(), tensor->Dtype(),
        GetGroupRank(devices[i].Rank().GlobalRank()), src_comm, src_stream);
    core::DeviceGuard guard(devices[i]);
    ccl_impl_->Recv(outputs[i]->DataPtr(), outputs[i]->NumElements(),
                    tensor->Dtype(), src_rank,
                    device_comm_map_.at(devices[i].index()),
                    runtime_impl_->GetStream(devices[i]));
  }
  return outputs;
}

std::shared_ptr<Tensor> ProcessGroup::Gather(
    const std::vector<std::shared_ptr<Tensor>> &tensors, Device destination,
    int64_t dim) const {
  CHECK(!tensors.empty());
  CHECK_NOTNULL(tensors.front());
  if (destination.type() != backend_ ||
      !device_comm_map_.contains(destination.index())) {
    throw std::invalid_argument("Gather destination is outside the group");
  }
  LocalCollectiveBuffers buffers(runtime_impl_);
  const auto &shape = tensors.front()->Dims();
  dim = layout::NormalizeDim(dim, shape.size());
  const auto dtype = tensors.front()->Dtype();
  auto out_dims = shape;
  out_dims[dim] = 0;
  std::vector<std::shared_ptr<Tensor>> packed;
  for (const auto &input : tensors) {
    if (!input || input->GetDevice().type() != backend_ ||
        !device_comm_map_.contains(input->GetDevice().index()) ||
        input->Dtype() != dtype || input->Dims().size() != shape.size()) {
      throw std::invalid_argument("Incompatible Gather inputs");
    }
    for (size_t i = 0; i < shape.size(); ++i) {
      if (i != static_cast<size_t>(dim) && input->Dims()[i] != shape[i]) {
        throw std::invalid_argument("Incompatible Gather shapes");
      }
    }
    if (input->Dims()[dim] >
        std::numeric_limits<int64_t>::max() - out_dims[dim]) {
      throw std::overflow_error("Gather dimension exceeds int64");
    }
    out_dims[dim] += input->Dims()[dim];
    if (input->NumElements()) {
      packed.push_back(buffers.Pack(input));
    }
  }

  core::DeviceGuard destination_guard(destination);
  auto *recv_comm = device_comm_map_.at(destination.index());
  auto *recv_stream = runtime_impl_->GetStream(destination);
  const int dst = GetGroupRank(destination.Rank().GlobalRank());
  std::shared_ptr<Tensor> output;
  std::vector<std::shared_ptr<Tensor>> received;
  if (dim == 0 || packed.empty()) {
    output = std::make_shared<Tensor>(out_dims, dtype, destination);
    buffers.Output(output);
    if (packed.empty()) {
      return output;
    }
  } else {
    for (const auto &input : packed) {
      received.push_back(
          std::make_shared<Tensor>(input->Dims(), dtype, destination));
      buffers.Output(received.back());
    }
  }
  {
    core::CclGroupGuard group(destination.type());
    size_t offset = 0;
    for (size_t i = 0; i < packed.size(); ++i) {
      const auto &input = packed[i];
      const auto device = input->GetDevice();
      const int src = GetGroupRank(device.Rank().GlobalRank());
      {
        core::DeviceGuard guard(device);
        ccl_impl_->Send(input->DataPtr(), input->NumElements(), dtype, dst,
                        device_comm_map_.at(device.index()),
                        runtime_impl_->GetStream(device));
      }
      auto *ptr = dim == 0 ? static_cast<char *>(output->DataPtr()) + offset
                           : received[i]->DataPtr();
      ccl_impl_->Recv(ptr, input->NumElements(), dtype, src, recv_comm,
                      recv_stream);
      offset += input->SizeInBytes();
    }
  }
  if (output) return output;
  if (received.size() == 1) return received.front();
  output = nn::function::Concat(received, dim);
  buffers.Output(output);
  return output;
}

ProcessGroupFactory *ProcessGroupFactory::Instance() {
  // NOTE(zbl): Instance() with no arguments only gets initialized instance with
  // a certain backend
  auto &instance = g_process_group_factory_instance;
  if (instance == nullptr) {
    std::lock_guard<std::mutex> lock(g_process_group_factory_mutex);
    if (instance == nullptr) {
      LOG(FATAL) << "ProcessGroupFactory is not initialized with backend. "
                 << "Call ProcessGroupFactory::Instance(backend) first.";
    }
  }
  return instance.get();
}

ProcessGroupFactory *ProcessGroupFactory::Instance(Device::DeviceType backend) {
  auto &instance = g_process_group_factory_instance;
  if (instance == nullptr) {
    std::lock_guard<std::mutex> lock(g_process_group_factory_mutex);
    if (instance == nullptr) {
      instance.reset(new ProcessGroupFactory(backend));
    } else if (instance->backend_ != backend) {
      LOG(FATAL) << "ProcessGroupFactory backend mismatch. initialized="
                 << static_cast<int>(instance->backend_)
                 << ", requested=" << static_cast<int>(backend);
    }
  } else if (instance->backend_ != backend) {
    LOG(FATAL) << "ProcessGroupFactory backend mismatch. initialized="
               << static_cast<int>(instance->backend_)
               << ", requested=" << static_cast<int>(backend);
  }
  return instance.get();
}

const ProcessGroup *ProcessGroupFactory::GetOrCreate(const std::string &name,
                                                     int comm_size) {
  std::vector<int> device_indices(comm_size);
  std::iota(device_indices.begin(), device_indices.end(), 0);
  return GetOrCreate(name, [&]() {
    return std::make_unique<ProcessGroup>(backend_, name, device_indices);
  });
}

const ProcessGroup *ProcessGroupFactory::GetOrCreate(
    const std::string &name, const std::vector<int> &device_indices) {
  return GetOrCreate(name, [&]() {
    return std::make_unique<ProcessGroup>(backend_, name, device_indices);
  });
}

const ProcessGroup *ProcessGroupFactory::Get(const std::string &name) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto it = name_to_group_.find(name);
  CHECK(it != name_to_group_.end())
      << "Process group '" << name
      << "' is not initialized; call GetOrCreate() first";
  return it->second.get();
}

const ProcessGroup *ProcessGroupFactory::GetDefaultProcessGroup() const {
  return name_to_group_.at(kDefaltProcessGroupName).get();
}

ProcessGroupFactory::ProcessGroupFactory(Device::DeviceType backend)
    : backend_(backend) {
  GetOrCreate(kDefaltProcessGroupName, global::GetWorldSize());
}
}  // namespace infini_train::nn::parallel
