#include "infini_train/include/nn/parallel/process_group.h"

#include <stddef.h>

#include <algorithm>
#include <functional>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <ostream>
#include <ranges>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/ccl/ccl.h"
#include "infini_train/include/core/ccl/ccl_utils.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/device.h"
#include "infini_train/include/layout_feedback.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/rank.h"
#include "infini_train/include/nn/parallel/work.h"
#include "infini_train/include/strided_copy.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train::nn::parallel {
namespace {
int GlobalRankForDevice(Device device) {
  // A single process can own more devices than it has worker threads.
  if (global::GetNnodes() == 1 && global::GetNprocPerNode() == 1) {
    return device.index();
  }
  return device.Rank().GlobalRank();
}

// Stage on the compute stream before recording the collective's ready event.
std::shared_ptr<Tensor> EnsureContiguousInput(const std::shared_ptr<Tensor> &t,
                                              const char *op, int arg_idx,
                                              Work *work = nullptr) {
  CHECK_NOTNULL(t);
  if (t->IsContiguous()) {
    return t;
  }
  auto dense = layout::MaterializeContiguous(t, LayoutEvent::kGateMaterialize,
                                             op, arg_idx);
  if (work) {
    work->RetainTensor(dense);
  }
  return dense;
}

void CheckContiguousOutput(const std::shared_ptr<Tensor> &t, const char *op) {
  CHECK_NOTNULL(t);
  CHECK(t->IsContiguous()) << op << ": output tensor must be contiguous";
  t->CheckWritable(op);
}

void CheckInPlaceBuffer(const std::shared_ptr<Tensor> &t, const char *op,
                        bool async_op) {
  CHECK_NOTNULL(t);
  if (async_op || t->IsContiguous()) {
    CheckContiguousOutput(t, op);
    return;
  }
  t->CheckWritable(op);
  CHECK(!layout::HasInternalOverlap(t->Dims(), t->Strides()))
      << op << ": output tensor has internal overlap";
}

void CheckCollectiveBuffers(const std::shared_ptr<Tensor> &output,
                            const std::shared_ptr<Tensor> &input,
                            const char *op) {
  CheckContiguousOutput(output, op);
  CHECK_NOTNULL(input);
  CHECK_EQ(output->GetDevice(), input->GetDevice()) << op;
  CHECK(output->Dtype() == input->Dtype()) << op << ": dtype mismatch";
}

// Direct contiguous collective writes bypass StridedCopyWithEvent, so notify
// autograd's version counter (and any overlapping storage-bound aliases) once
// per writable destination after enqueue.
void NotifyCollectiveWrite(const std::shared_ptr<Tensor> &tensor) {
  CHECK_NOTNULL(tensor);
  tensor->BumpVersion();
}

bool SameExactLayout(const Tensor &a, const Tensor &b) {
  return a.SharesStorage(b) && a.StorageOffset() == b.StorageOffset() &&
         a.Strides() == b.Strides() && a.Dims() == b.Dims();
}

core::Stream *CreateOwnedStream(
    core::DeviceGuardImpl *runtime_impl, Device device, int priority,
    std::vector<std::unique_ptr<core::Stream>> &owned_streams) {
  core::Stream *stream_raw =
      runtime_impl->CreateStreamWithPriority(device, priority);
  owned_streams.emplace_back(stream_raw);
  return stream_raw;
}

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
    global_group_rank_map_[ranks[i]] = i;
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
    auto *stream =
        CreateOwnedStream(runtime_impl_, device, high, comm_streams_);
    device_stream_map_[device.index()] = stream;
  }
}

std::shared_ptr<Work> ProcessGroup::AllReduce(
    const std::shared_ptr<Tensor> &tensor, comm::ReduceOpType reduce_op,
    bool async_op) const {
  CheckInPlaceBuffer(tensor, "AllReduce", async_op);
  auto device = tensor->GetDevice();
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  auto *comm_stream = device_stream_map_.at(device.index());
  auto comm = device_comm_map_.at(device.index());

  auto work = std::make_shared<Work>(device, comm);
  auto buffer = EnsureContiguousInput(tensor, "AllReduce", 0);
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  ccl_impl_->AllReduce(buffer->DataPtr(), buffer->DataPtr(),
                       buffer->NumElements(), buffer->Dtype(), reduce_op, comm,
                       comm_stream);
  runtime_impl_->EventRecord(work->done_event(), comm_stream);
  if (tensor->IsContiguous()) {
    NotifyCollectiveWrite(tensor);
  }

  if (async_op) {
    return work;
  }
  work->WaitNonBlocking();
  if (!tensor->IsContiguous()) {
    layout::StridedCopyWithEvent(*tensor, *buffer, LayoutEvent::kGateWriteBack,
                                 "AllReduce", 0);
  }
  return nullptr;
}

std::shared_ptr<Work> ProcessGroup::Reduce(
    const std::shared_ptr<Tensor> &output, const std::shared_ptr<Tensor> &input,
    int root_rank_in_group, comm::ReduceOpType reduce_op, bool async_op) const {
  CheckCollectiveBuffers(output, input, "Reduce");
  CHECK_EQ(output->NumElements(), input->NumElements());
  CHECK_GE(root_rank_in_group, 0);
  CHECK_LT(root_rank_in_group, world_size_);

  auto device = input->GetDevice();
  const bool is_root =
      GetGroupRank(GlobalRankForDevice(device)) == root_rank_in_group;
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  auto *comm_stream = device_stream_map_.at(device.index());
  auto comm = device_comm_map_.at(device.index());

  auto work = std::make_shared<Work>(device, comm);
  auto dense = EnsureContiguousInput(input, "Reduce", 1, work.get());
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  ccl_impl_->Reduce(dense->DataPtr(), output->DataPtr(), input->NumElements(),
                    input->Dtype(), reduce_op, root_rank_in_group, comm,
                    comm_stream);
  runtime_impl_->EventRecord(work->done_event(), comm_stream);
  if (is_root) {
    NotifyCollectiveWrite(output);
  }

  if (async_op) {
    return work;
  }
  work->WaitNonBlocking();
  return nullptr;
}

std::shared_ptr<Work> ProcessGroup::AllGather(
    const std::shared_ptr<Tensor> &output, const std::shared_ptr<Tensor> &input,
    bool async_op) const {
  CheckCollectiveBuffers(output, input, "AllGather");
  CHECK_EQ(output->NumElements() % world_size_, 0);
  CHECK_EQ(output->NumElements() / world_size_, input->NumElements());
  auto device = input->GetDevice();
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  auto *comm_stream = device_stream_map_.at(device.index());
  auto comm = device_comm_map_.at(device.index());

  auto work = std::make_shared<Work>(device, comm);
  auto dense = EnsureContiguousInput(input, "AllGather", 1, work.get());
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  ccl_impl_->AllGather(dense->DataPtr(), output->DataPtr(),
                       input->NumElements(), input->Dtype(), comm, comm_stream);
  runtime_impl_->EventRecord(work->done_event(), comm_stream);
  NotifyCollectiveWrite(output);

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
  CheckCollectiveBuffers(output, input, "ReduceScatter");
  CHECK_EQ(input->NumElements() % world_size_, 0);
  CHECK_EQ(input->NumElements() / world_size_, output->NumElements());
  auto device = input->GetDevice();
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  auto *comm_stream = device_stream_map_.at(device.index());
  auto comm = device_comm_map_.at(device.index());

  auto work = std::make_shared<Work>(device, comm);
  auto dense = EnsureContiguousInput(input, "ReduceScatter", 1, work.get());
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  ccl_impl_->ReduceScatter(dense->DataPtr(), output->DataPtr(),
                           output->NumElements(), input->Dtype(), reduce_op,
                           comm, comm_stream);
  runtime_impl_->EventRecord(work->done_event(), comm_stream);
  NotifyCollectiveWrite(output);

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
  CHECK_NOTNULL(tensors[0]);

  auto device = tensors[0]->GetDevice();
  const bool is_root =
      GetGroupRank(GlobalRankForDevice(device)) == root_rank_in_group;
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  auto *comm_stream = device_stream_map_.at(device.index());
  auto comm = device_comm_map_.at(device.index());

  auto buffers = tensors;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto &tensor = tensors[i];
    CHECK_NOTNULL(tensor);
    CHECK_EQ(device, tensor->GetDevice());
    if (is_root) {
      CHECK(!async_op || tensor->IsContiguous())
          << "Broadcast: async input tensor must be contiguous";
      buffers[i] = EnsureContiguousInput(tensor, "Broadcast", i);
    } else {
      CheckInPlaceBuffer(tensor, "Broadcast", async_op);
      if (!tensor->IsContiguous()) {
        buffers[i] =
            std::make_shared<Tensor>(tensor->Dims(), tensor->Dtype(), device);
      }
    }
  }

  auto work = std::make_shared<Work>(device, comm);
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  for (const auto &tensor : buffers) {
    ccl_impl_->Broadcast(is_root ? tensor->DataPtr() : nullptr,
                         tensor->DataPtr(), tensor->NumElements(),
                         tensor->Dtype(), root_rank_in_group, comm,
                         comm_stream);
  }
  runtime_impl_->EventRecord(work->done_event(), comm_stream);
  if (!is_root) {
    for (const auto &tensor : tensors) {
      if (tensor->IsContiguous()) {
        NotifyCollectiveWrite(tensor);
      }
    }
  }

  if (async_op) {
    return work;
  }
  work->WaitNonBlocking();
  if (!is_root) {
    for (size_t i = 0; i < tensors.size(); ++i) {
      if (!tensors[i]->IsContiguous()) {
        layout::StridedCopyWithEvent(*tensors[i], *buffers[i],
                                     LayoutEvent::kGateWriteBack, "Broadcast",
                                     i);
      }
    }
  }
  return nullptr;
}

std::shared_ptr<Work> ProcessGroup::Scatter(
    const std::vector<std::shared_ptr<Tensor>> &output_tensors,
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    int root_rank_in_group, bool async_op) const {
  CHECK_GE(root_rank_in_group, 0);
  CHECK_LT(root_rank_in_group, world_size_);
  CHECK_GT(output_tensors.size(), 0);
  CHECK_NOTNULL(output_tensors[0]);

  auto device = output_tensors[0]->GetDevice();
  auto group_rank = GetGroupRank(GlobalRankForDevice(device));
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  auto *comm_stream = device_stream_map_.at(device.index());
  auto comm = device_comm_map_.at(device.index());

  for (size_t i = 0; i < output_tensors.size(); ++i) {
    CheckContiguousOutput(output_tensors[i], "Scatter");
    CHECK_EQ(device, output_tensors[i]->GetDevice());
    for (size_t j = 0; j < i; ++j) {
      CHECK(!output_tensors[i]->MayOverlap(*output_tensors[j]))
          << "Scatter: output tensors must not overlap";
    }
  }

  const bool is_root = group_rank == root_rank_in_group;
  const size_t num_outputs = output_tensors.size();
  auto work = std::make_shared<Work>(device, comm);
  std::vector<std::shared_ptr<Tensor>> inputs;
  if (is_root) {
    CHECK_EQ(input_tensors.size(),
             static_cast<size_t>(world_size_) * num_outputs)
        << "Root rank must provide rank-major input tensors for every rank.";
    inputs.reserve(input_tensors.size());
    for (size_t i = 0; i < input_tensors.size(); ++i) {
      const auto &input_tensor = input_tensors[i];
      const auto &output = output_tensors[i % num_outputs];
      CHECK_NOTNULL(input_tensor);
      CHECK_EQ(device, input_tensor->GetDevice());
      CHECK(input_tensor->Dtype() == output->Dtype());
      CHECK(input_tensor->Dims() == output->Dims());
      auto dense =
          EnsureContiguousInput(input_tensor, "Scatter", i, work.get());
      const int target_rank = static_cast<int>(i / num_outputs);
      const size_t tensor_idx = i % num_outputs;
      bool needs_overlap_stage = false;
      for (size_t out_idx = 0; out_idx < num_outputs; ++out_idx) {
        if (!dense->MayOverlap(*output_tensors[out_idx])) {
          continue;
        }
        if (target_rank == group_rank && out_idx == tensor_idx &&
            SameExactLayout(*dense, *output_tensors[out_idx])) {
          continue;
        }
        needs_overlap_stage = true;
        break;
      }
      if (needs_overlap_stage) {
        dense = layout::CloneContiguous(dense, /*record_feedback=*/true);
        work->RetainTensor(dense);
      }
      inputs.push_back(std::move(dense));
    }
  } else {
    CHECK(input_tensors.empty())
        << "Only root rank should provide scatter input tensors.";
  }

  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  if (is_root) {
    for (size_t tensor_idx = 0; tensor_idx < num_outputs; ++tensor_idx) {
      const auto &input_tensor =
          inputs[static_cast<size_t>(group_rank) * num_outputs + tensor_idx];
      if (!SameExactLayout(*output_tensors[tensor_idx], *input_tensor)) {
        runtime_impl_->MemcpyAsync(
            output_tensors[tensor_idx]->DataPtr(), input_tensor->DataPtr(),
            input_tensor->SizeInBytes(), core::MemcpyKind::kD2D, comm_stream);
      }
    }

    core::CclGroupGuard ccl_group_guard(device.type());
    for (int rank = 0; rank < world_size_; ++rank) {
      if (rank == group_rank) {
        continue;
      }
      for (size_t tensor_idx = 0; tensor_idx < num_outputs; ++tensor_idx) {
        const auto &input_tensor =
            inputs[static_cast<size_t>(rank) * num_outputs + tensor_idx];
        ccl_impl_->Send(input_tensor->DataPtr(), input_tensor->NumElements(),
                        input_tensor->Dtype(), rank, comm, comm_stream);
      }
    }
  } else {
    core::CclGroupGuard ccl_group_guard(device.type());
    for (const auto &output_tensor : output_tensors) {
      ccl_impl_->Recv(output_tensor->DataPtr(), output_tensor->NumElements(),
                      output_tensor->Dtype(), root_rank_in_group, comm,
                      comm_stream);
    }
  }
  runtime_impl_->EventRecord(work->done_event(), comm_stream);
  for (const auto &output_tensor : output_tensors) {
    NotifyCollectiveWrite(output_tensor);
  }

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
  CheckCollectiveBuffers(output, input, "AlltoAll");
  auto device = input->GetDevice();
  CHECK_EQ(input->NumElements(), output->NumElements());
  CHECK_EQ(input->NumElements() % world_size_, 0)
      << "AlltoAll input must be evenly divisible by world size";
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  auto *comm_stream = device_stream_map_.at(device.index());
  auto comm = device_comm_map_.at(device.index());

  auto work = std::make_shared<Work>(device, comm);
  auto dense = EnsureContiguousInput(input, "AlltoAll", 1, work.get());
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  ccl_impl_->AlltoAll(dense->DataPtr(), output->DataPtr(),
                      input->NumElements() / world_size_, input->Dtype(), comm,
                      comm_stream);
  runtime_impl_->EventRecord(work->done_event(), comm_stream);
  NotifyCollectiveWrite(output);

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
  CHECK_NOTNULL(tensors[0]);
  CHECK_GE(dest_rank, 0);
  CHECK_LT(dest_rank, world_size_);
  auto device = tensors[0]->GetDevice();
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  auto *comm_stream = device_stream_map_.at(device.index());
  auto comm = device_comm_map_.at(device.index());

  auto work = std::make_shared<Work>(device, comm);
  for (size_t i = 0; i < tensors.size(); ++i) {
    CHECK_NOTNULL(tensors[i]);
    CHECK_EQ(device, tensors[i]->GetDevice());
    tensors[i] = EnsureContiguousInput(tensors[i], "Send", i, work.get());
  }
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  for (const auto &tensor : tensors) {
    ccl_impl_->Send(tensor->DataPtr(), tensor->NumElements(), tensor->Dtype(),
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
  CHECK_NOTNULL(tensors[0]);
  CHECK_GE(src_rank, 0);
  CHECK_LT(src_rank, world_size_);
  auto device = tensors[0]->GetDevice();
  for (const auto &tensor : tensors) {
    CheckContiguousOutput(tensor, "Recv");
    CHECK_EQ(device, tensor->GetDevice());
  }
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  auto *comm_stream = device_stream_map_.at(device.index());
  auto comm = device_comm_map_.at(device.index());

  auto work = std::make_shared<Work>(device, comm);
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  for (const auto &tensor : tensors) {
    ccl_impl_->Recv(tensor->DataPtr(), tensor->NumElements(), tensor->Dtype(),
                    src_rank, comm, comm_stream);
  }
  runtime_impl_->EventRecord(work->done_event(), comm_stream);
  for (const auto &tensor : tensors) {
    NotifyCollectiveWrite(tensor);
  }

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
  CHECK_NOTNULL(ops[0].tensor);
  auto device = ops[0].tensor->GetDevice();
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  auto *comm_stream = device_stream_map_.at(device.index());
  auto comm = device_comm_map_.at(device.index());

  auto work = std::make_shared<Work>(device, comm);
  auto buffers = ops;
  for (size_t i = 0; i < buffers.size(); ++i) {
    auto &op = buffers[i];
    CHECK_NOTNULL(op.tensor);
    CHECK_EQ(device, op.tensor->GetDevice());
    CHECK_GE(op.peer_rank, 0);
    CHECK_LT(op.peer_rank, world_size_);
    if (op.type == P2POpType::kSend) {
      op.tensor =
          EnsureContiguousInput(op.tensor, "BatchSendRecv", i, work.get());
    } else {
      CheckContiguousOutput(op.tensor, "BatchSendRecv");
    }
  }
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);

  {
    core::CclGroupGuard ccl_group_guard(backend_);
    for (const auto &op : buffers) {
      if (op.type == P2POpType::kSend) {
        ccl_impl_->Send(op.tensor->DataPtr(), op.tensor->NumElements(),
                        op.tensor->Dtype(), op.peer_rank, comm, comm_stream);
      } else {
        ccl_impl_->Recv(op.tensor->DataPtr(), op.tensor->NumElements(),
                        op.tensor->Dtype(), op.peer_rank, comm, comm_stream);
      }
    }
  }

  runtime_impl_->EventRecord(work->done_event(), comm_stream);
  for (const auto &op : buffers) {
    if (op.type == P2POpType::kRecv) {
      NotifyCollectiveWrite(op.tensor);
    }
  }

  if (async_op) {
    return work;
  } else {
    work->WaitNonBlocking();
    return nullptr;
  }
}

std::vector<std::shared_ptr<Tensor>> ProcessGroup::BroadCast_(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) const {
  CHECK(!input_tensors.empty());
  CHECK_NOTNULL(input_tensors[0]);
  CHECK_EQ(world_size_, comms_.size());
  const auto source = input_tensors[0]->GetDevice();
  CHECK(source.type() == backend_);
  CHECK(device_comm_map_.contains(source.index()));
  const int root = GetGroupRank(GlobalRankForDevice(source));

  // The legacy collectives stage, communicate and free on each device's
  // current stream. Keep the buffers alive until GroupEnd enqueues the work.
  auto inputs = input_tensors;
  for (size_t j = 0; j < inputs.size(); ++j) {
    CHECK_NOTNULL(inputs[j]);
    CHECK_EQ(inputs[j]->GetDevice(), source);
    inputs[j] = EnsureContiguousInput(inputs[j], "Broadcast", j);
  }

  std::vector<std::shared_ptr<Tensor>> outputs;
  for (const auto &device : devices_) {
    for (const auto &input : inputs) {
      outputs.push_back(
          std::make_shared<Tensor>(input->Dims(), input->Dtype(), device));
    }
  }

  core::CclGroupGuard ccl_group_guard(backend_);
  for (int i = 0; i < world_size_; ++i) {
    core::DeviceGuard guard(devices_[i]);
    auto *stream = runtime_impl_->GetStream(devices_[i]);
    for (size_t j = 0; j < inputs.size(); ++j) {
      const auto &input = inputs[j];
      ccl_impl_->Broadcast(i == root ? input->DataPtr() : nullptr,
                           outputs[i * inputs.size() + j]->DataPtr(),
                           input->NumElements(), input->Dtype(), root,
                           comms_[i].get(), stream);
    }
  }
  return outputs;
}

std::vector<std::shared_ptr<Tensor>> ProcessGroup::ReduceAddCoalesced(
    const std::vector<std::vector<std::shared_ptr<Tensor>>> &grads,
    Device destination) const {
  CHECK(!grads.empty());
  CHECK(!grads[0].empty());
  CHECK_EQ(grads.size(), world_size_);
  CHECK_EQ(grads.size(), devices_.size());
  CHECK(destination.type() == backend_);
  CHECK(device_comm_map_.contains(destination.index()));
  const int root = GetGroupRank(GlobalRankForDevice(destination));
  auto inputs = grads;
  for (size_t i = 0; i < inputs.size(); ++i) {
    CHECK_EQ(inputs[i].size(), inputs[0].size());
    for (size_t j = 0; j < inputs[i].size(); ++j) {
      auto &grad = inputs[i][j];
      CHECK_NOTNULL(grad);
      CHECK_EQ(grad->GetDevice(), devices_[i]);
      CHECK(grad->Dims() == inputs[0][j]->Dims());
      CHECK(grad->Dtype() == inputs[0][j]->Dtype());
      grad = EnsureContiguousInput(grad, "ReduceAddCoalesced", j);
    }
  }

  std::vector<std::shared_ptr<Tensor>> outputs;
  for (const auto &grad : inputs[0]) {
    outputs.push_back(
        std::make_shared<Tensor>(grad->Dims(), grad->Dtype(), destination));
  }

  core::CclGroupGuard ccl_group_guard(backend_);
  for (size_t i = 0; i < inputs.size(); ++i) {
    core::DeviceGuard guard(devices_[i]);
    auto *stream = runtime_impl_->GetStream(devices_[i]);
    for (size_t j = 0; j < inputs[i].size(); ++j) {
      const auto &grad = inputs[i][j];
      ccl_impl_->Reduce(grad->DataPtr(), outputs[j]->DataPtr(),
                        grad->NumElements(), grad->Dtype(),
                        comm::ReduceOpType::kSum, root, comms_[i].get(),
                        stream);
    }
  }
  return outputs;
}

std::vector<std::shared_ptr<Tensor>> ProcessGroup::Scatter_(
    const std::shared_ptr<Tensor> &tensor, std::vector<Device> devices,
    int64_t dim) const {
  CHECK_NOTNULL(tensor);
  CHECK(!devices.empty());
  CHECK(!tensor->Dims().empty()) << "Scatter requires a non-scalar input";
  dim = layout::WrapDim(dim, tensor->Dims().size());
  const auto source = tensor->GetDevice();
  CHECK(source.type() == backend_);
  CHECK(device_comm_map_.contains(source.index()));
  const int src_rank = GetGroupRank(GlobalRankForDevice(source));
  const int64_t count = static_cast<int64_t>(devices.size());
  const int64_t base = tensor->Dims()[dim] / count;
  const int64_t remainder = tensor->Dims()[dim] % count;

  std::vector<std::shared_ptr<Tensor>> shards;
  std::vector<std::shared_ptr<Tensor>> outputs;
  int64_t offset = 0;
  for (int64_t i = 0; i < count; ++i) {
    CHECK(devices[i].type() == backend_);
    CHECK(device_comm_map_.contains(devices[i].index()));
    const int64_t length = base + (i < remainder);
    auto shard = tensor->Narrow(dim, offset, length);
    shards.push_back(EnsureContiguousInput(shard, "Scatter", i));
    outputs.push_back(
        std::make_shared<Tensor>(shard->Dims(), tensor->Dtype(), devices[i]));
    offset += length;
  }

  core::DeviceGuard source_guard(source);
  auto *src_stream = runtime_impl_->GetStream(source);
  auto *src_comm = device_comm_map_.at(source.index());
  bool has_remote = false;
  for (size_t i = 0; i < devices.size(); ++i) {
    if (shards[i]->NumElements() == 0) {
      continue;
    }
    if (devices[i] == source) {
      runtime_impl_->MemcpyAsync(outputs[i]->DataPtr(), shards[i]->DataPtr(),
                                 shards[i]->SizeInBytes(),
                                 core::MemcpyKind::kD2D, src_stream);
    } else {
      has_remote = true;
    }
  }
  if (has_remote) {
    core::CclGroupGuard ccl_group_guard(backend_);
    for (size_t i = 0; i < devices.size(); ++i) {
      if (shards[i]->NumElements() == 0 || devices[i] == source) {
        continue;
      }
      const auto device = devices[i];
      const int rank = GetGroupRank(GlobalRankForDevice(device));
      ccl_impl_->Send(shards[i]->DataPtr(), shards[i]->NumElements(),
                      tensor->Dtype(), rank, src_comm, src_stream);
      core::DeviceGuard guard(device);
      ccl_impl_->Recv(outputs[i]->DataPtr(), outputs[i]->NumElements(),
                      tensor->Dtype(), src_rank,
                      device_comm_map_.at(device.index()),
                      runtime_impl_->GetStream(device));
    }
  }
  return outputs;
}

std::shared_ptr<Tensor> ProcessGroup::Gather(
    const std::vector<std::shared_ptr<Tensor>> &tensors, Device destination,
    int64_t dim) const {
  CHECK(!tensors.empty());
  CHECK_NOTNULL(tensors[0]);
  CHECK(destination.type() == backend_);
  CHECK(device_comm_map_.contains(destination.index()))
      << "Gather destination device is not in the ProcessGroup";
  auto out_dims = tensors[0]->Dims();
  CHECK(!out_dims.empty()) << "Gather requires non-scalar inputs";
  dim = layout::WrapDim(dim, out_dims.size());
  if (tensors.size() > 1) {
    for (int64_t d = 0; d < dim; ++d) {
      CHECK_EQ(out_dims[d], 1) << "Gather requires singleton outer dimensions";
    }
  }

  const auto dtype = tensors[0]->Dtype();
  out_dims[dim] = 0;
  auto inputs = tensors;
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto &input = inputs[i];
    CHECK_NOTNULL(input);
    const auto device = input->GetDevice();
    CHECK(device.type() == backend_);
    CHECK(device_comm_map_.contains(device.index()));
    CHECK(input->Dtype() == dtype);
    CHECK_EQ(input->Dims().size(), out_dims.size());
    for (size_t d = 0; d < out_dims.size(); ++d) {
      if (d != dim) {
        CHECK_EQ(input->Dims()[d], out_dims[d]);
      }
    }
    const auto total = layout::CheckedAdd(out_dims[dim], input->Dims()[dim]);
    CHECK(total.has_value()) << "Gather dimension overflow";
    out_dims[dim] = *total;
    input = EnsureContiguousInput(input, "Gather", i);
  }

  core::DeviceGuard dest_guard(destination);
  const int dest_rank = GetGroupRank(GlobalRankForDevice(destination));
  auto *dest_stream = runtime_impl_->GetStream(destination);
  auto *dest_comm = device_comm_map_.at(destination.index());
  auto output = std::make_shared<Tensor>(out_dims, dtype, destination);
  std::vector<size_t> offsets(inputs.size(), 0);
  bool has_remote = false;
  size_t offset = 0;
  for (size_t i = 0; i < inputs.size(); ++i) {
    offsets[i] = offset;
    const auto &input = inputs[i];
    if (input->NumElements() == 0) {
      continue;
    }
    if (input->GetDevice() == destination) {
      auto *recv_ptr = static_cast<int8_t *>(output->DataPtr()) + offset;
      runtime_impl_->MemcpyAsync(recv_ptr, input->DataPtr(),
                                 input->SizeInBytes(), core::MemcpyKind::kD2D,
                                 dest_stream);
    } else {
      has_remote = true;
    }
    offset += input->SizeInBytes();
  }
  if (has_remote) {
    core::CclGroupGuard ccl_group_guard(backend_);
    for (size_t i = 0; i < inputs.size(); ++i) {
      const auto &input = inputs[i];
      if (input->NumElements() == 0 || input->GetDevice() == destination) {
        continue;
      }
      const auto device = input->GetDevice();
      const int rank = GetGroupRank(GlobalRankForDevice(device));
      {
        core::DeviceGuard guard(device);
        ccl_impl_->Send(input->DataPtr(), input->NumElements(), dtype,
                        dest_rank, device_comm_map_.at(device.index()),
                        runtime_impl_->GetStream(device));
      }
      auto *recv_ptr = static_cast<int8_t *>(output->DataPtr()) + offsets[i];
      ccl_impl_->Recv(recv_ptr, input->NumElements(), dtype, rank, dest_comm,
                      dest_stream);
    }
  }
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
