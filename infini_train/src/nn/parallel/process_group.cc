#include "infini_train/include/nn/parallel/process_group.h"

#include <stddef.h>

#include <algorithm>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <ostream>
#include <ranges>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/ccl/ccl.h"
#include "infini_train/include/core/ccl/ccl_utils.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/core/runtime/stream_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/rank.h"
#include "infini_train/include/nn/parallel/work.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn::parallel {
namespace {
core::Stream *CreateOwnedStream(
    core::DeviceGuardImpl *runtime_impl, Device device, int priority,
    std::vector<std::unique_ptr<core::Stream>> &owned_streams) {
  core::Stream *stream_raw =
      runtime_impl->CreateStreamWithPriority(device, priority);
  owned_streams.emplace_back(stream_raw);
  return stream_raw;
}

void CheckCollectiveSize(const std::shared_ptr<Tensor> &whole,
                         const std::shared_ptr<Tensor> &part, int world_size) {
  CHECK_NOTNULL(whole);
  CHECK_NOTNULL(part);
  CHECK(whole->GetDevice() == part->GetDevice());
  CHECK(whole->Dtype() == part->Dtype());
  CHECK_GT(world_size, 0);
  CHECK_EQ(whole->NumElements() % world_size, 0);
  CHECK_EQ(whole->NumElements() / world_size, part->NumElements());
}

class SendBuffers {
 public:
  const Tensor *Read(const std::shared_ptr<Tensor> &tensor, const char *op) {
    CHECK_NOTNULL(tensor);
    if (tensor->IsContiguous()) return tensor.get();
    stride::Report(op, *tensor, false);
    packed_.push_back(stride::Copy(*tensor));
    return packed_.back().get();
  }

  void ReleaseOn(Device device, core::Stream *stream) {
    if (packed_.empty()) return;
    core::StreamGuard guard(device, stream);
    packed_.clear();
  }

 private:
  std::vector<std::shared_ptr<Tensor>> packed_;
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
    auto *stream =
        CreateOwnedStream(runtime_impl_, device, high, comm_streams_);
    device_stream_map_[device.index()] = stream;
  }
}

std::shared_ptr<Work> ProcessGroup::AllReduce(
    const std::shared_ptr<Tensor> &tensor, comm::ReduceOpType reduce_op,
    bool async_op) const {
  auto device = tensor->GetDevice();
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  auto *comm_stream = device_stream_map_.at(device.index());
  auto comm = device_comm_map_.at(device.index());

  auto work = std::make_shared<Work>(device, comm);
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  CHECK(tensor->IsContiguous()) << __func__;
  ccl_impl_->AllReduce(tensor->DataPtr(), tensor->DataPtr(),
                       tensor->NumElements(), tensor->Dtype(), reduce_op, comm,
                       comm_stream);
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

  auto device = input->GetDevice();
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  auto *comm_stream = device_stream_map_.at(device.index());
  auto comm = device_comm_map_.at(device.index());

  SendBuffers buffers;
  const auto *send = buffers.Read(input, __func__);
  auto work = std::make_shared<Work>(device, comm);
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  CHECK(output->IsContiguous()) << __func__;
  ccl_impl_->Reduce(send->DataPtr(), output->DataPtr(), input->NumElements(),
                    input->Dtype(), reduce_op, root_rank_in_group, comm,
                    comm_stream);
  runtime_impl_->EventRecord(work->done_event(), comm_stream);
  buffers.ReleaseOn(device, comm_stream);

  if (async_op) {
    return work;
  }
  work->WaitNonBlocking();
  return nullptr;
}

std::shared_ptr<Work> ProcessGroup::AllGather(
    const std::shared_ptr<Tensor> &output, const std::shared_ptr<Tensor> &input,
    bool async_op) const {
  CheckCollectiveSize(output, input, world_size_);
  CHECK(output->IsContiguous()) << __func__;
  auto device = input->GetDevice();
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  auto *comm_stream = device_stream_map_.at(device.index());
  auto comm = device_comm_map_.at(device.index());

  SendBuffers buffers;
  const auto *send = buffers.Read(input, __func__);
  auto work = std::make_shared<Work>(device, comm);
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  ccl_impl_->AllGather(send->DataPtr(), output->DataPtr(), input->NumElements(),
                       input->Dtype(), comm, comm_stream);
  runtime_impl_->EventRecord(work->done_event(), comm_stream);
  buffers.ReleaseOn(device, comm_stream);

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
  CheckCollectiveSize(input, output, world_size_);
  CHECK(output->IsContiguous()) << __func__;
  auto device = input->GetDevice();
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  auto *comm_stream = device_stream_map_.at(device.index());
  auto comm = device_comm_map_.at(device.index());

  SendBuffers buffers;
  const auto *send = buffers.Read(input, __func__);
  auto work = std::make_shared<Work>(device, comm);
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  ccl_impl_->ReduceScatter(send->DataPtr(), output->DataPtr(),
                           output->NumElements(), input->Dtype(), reduce_op,
                           comm, comm_stream);
  runtime_impl_->EventRecord(work->done_event(), comm_stream);
  buffers.ReleaseOn(device, comm_stream);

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
  auto group_rank = GetGroupRank(device.Rank().GlobalRank());
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  auto *comm_stream = device_stream_map_.at(device.index());
  auto comm = device_comm_map_.at(device.index());

  auto work = std::make_shared<Work>(device, comm);
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  for (const auto &tensor : tensors) {
    CHECK_NOTNULL(tensor);
    CHECK_EQ(device, tensor->GetDevice());
    CHECK(tensor->IsContiguous()) << __func__;
    const void *send_buffer =
        (group_rank == root_rank_in_group) ? tensor->DataPtr() : nullptr;
    ccl_impl_->Broadcast(send_buffer, tensor->DataPtr(), tensor->NumElements(),
                         tensor->Dtype(), root_rank_in_group, comm,
                         comm_stream);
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
  CHECK_NOTNULL(output_tensors[0]);

  auto device = output_tensors[0]->GetDevice();
  auto group_rank = GetGroupRank(device.Rank().GlobalRank());
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  auto *comm_stream = device_stream_map_.at(device.index());
  auto comm = device_comm_map_.at(device.index());

  for (const auto &output_tensor : output_tensors) {
    CHECK_NOTNULL(output_tensor);
    CHECK_EQ(device, output_tensor->GetDevice());
  }

  const bool is_root = group_rank == root_rank_in_group;
  const size_t num_outputs = output_tensors.size();
  if (is_root) {
    CHECK_EQ(input_tensors.size(),
             static_cast<size_t>(world_size_) * num_outputs)
        << "Root rank must provide rank-major input tensors for every rank.";
    for (const auto &input_tensor : input_tensors) {
      CHECK_NOTNULL(input_tensor);
      CHECK_EQ(device, input_tensor->GetDevice());
    }
    for (size_t tensor_idx = 0; tensor_idx < num_outputs; ++tensor_idx) {
      const auto &local_input =
          input_tensors[static_cast<size_t>(group_rank) * num_outputs +
                        tensor_idx];
      CHECK(local_input->Dtype() == output_tensors[tensor_idx]->Dtype());
      CHECK(local_input->Dims() == output_tensors[tensor_idx]->Dims());
    }
  } else {
    CHECK(input_tensors.empty())
        << "Only root rank should provide scatter input tensors.";
  }

  SendBuffers buffers;
  std::vector<const Tensor *> sends;
  sends.reserve(input_tensors.size());
  for (const auto &tensor : input_tensors)
    sends.push_back(buffers.Read(tensor, __func__));
  auto work = std::make_shared<Work>(device, comm);
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  if (is_root) {
    for (size_t tensor_idx = 0; tensor_idx < num_outputs; ++tensor_idx) {
      const auto &input_tensor =
          sends[static_cast<size_t>(group_rank) * num_outputs + tensor_idx];
      CHECK(output_tensors[tensor_idx]->IsContiguous()) << __func__;
      runtime_impl_->MemcpyAsync(
          output_tensors[tensor_idx]->DataPtr(), input_tensor->DataPtr(),
          input_tensor->SizeInBytes(), core::MemcpyKind::kD2D, comm_stream);
    }

    core::CclGroupGuard ccl_group_guard(device.type());
    for (int rank = 0; rank < world_size_; ++rank) {
      if (rank == group_rank) {
        continue;
      }
      for (size_t tensor_idx = 0; tensor_idx < num_outputs; ++tensor_idx) {
        const auto &input_tensor =
            sends[static_cast<size_t>(rank) * num_outputs + tensor_idx];
        ccl_impl_->Send(input_tensor->DataPtr(), input_tensor->NumElements(),
                        input_tensor->Dtype(), rank, comm, comm_stream);
      }
    }
  } else {
    core::CclGroupGuard ccl_group_guard(device.type());
    for (const auto &output_tensor : output_tensors) {
      CHECK(output_tensor->IsContiguous()) << __func__;
      ccl_impl_->Recv(output_tensor->DataPtr(), output_tensor->NumElements(),
                      output_tensor->Dtype(), root_rank_in_group, comm,
                      comm_stream);
    }
  }
  runtime_impl_->EventRecord(work->done_event(), comm_stream);
  buffers.ReleaseOn(device, comm_stream);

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
  auto device = input->GetDevice();
  CHECK_EQ(device, output->GetDevice());
  CHECK(input->Dtype() == output->Dtype());
  CHECK_EQ(input->NumElements(), output->NumElements());
  CHECK_EQ(input->NumElements() % world_size_, 0)
      << "AlltoAll input must be evenly divisible by world size";
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  auto *comm_stream = device_stream_map_.at(device.index());
  auto comm = device_comm_map_.at(device.index());

  SendBuffers buffers;
  const auto *send = buffers.Read(input, __func__);
  auto work = std::make_shared<Work>(device, comm);
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  CHECK(output->IsContiguous()) << __func__;
  ccl_impl_->AlltoAll(send->DataPtr(), output->DataPtr(),
                      input->NumElements() / world_size_, input->Dtype(), comm,
                      comm_stream);
  runtime_impl_->EventRecord(work->done_event(), comm_stream);
  buffers.ReleaseOn(device, comm_stream);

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
  auto device = tensors[0]->GetDevice();
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  auto *comm_stream = device_stream_map_.at(device.index());
  auto comm = device_comm_map_.at(device.index());

  SendBuffers buffers;
  std::vector<const Tensor *> sends;
  sends.reserve(tensors.size());
  for (const auto &tensor : tensors)
    sends.push_back(buffers.Read(tensor, __func__));
  auto work = std::make_shared<Work>(device, comm);
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  for (const auto *tensor : sends) {
    CHECK_NOTNULL(tensor);
    CHECK_EQ(device, tensor->GetDevice());
    ccl_impl_->Send(tensor->DataPtr(), tensor->NumElements(), tensor->Dtype(),
                    dest_rank, comm, comm_stream);
  }
  runtime_impl_->EventRecord(work->done_event(), comm_stream);
  buffers.ReleaseOn(device, comm_stream);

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
  auto device = tensors[0]->GetDevice();
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  auto *comm_stream = device_stream_map_.at(device.index());
  auto comm = device_comm_map_.at(device.index());

  auto work = std::make_shared<Work>(device, comm);
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);
  for (const auto &tensor : tensors) {
    CHECK_NOTNULL(tensor);
    CHECK_EQ(device, tensor->GetDevice());
    CHECK(tensor->IsContiguous()) << __func__;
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
  CHECK_NOTNULL(ops[0].tensor);
  auto device = ops[0].tensor->GetDevice();
  core::DeviceGuard guard(device);
  auto *compute_stream = runtime_impl_->GetStream(device);
  auto *comm_stream = device_stream_map_.at(device.index());
  auto comm = device_comm_map_.at(device.index());

  SendBuffers buffers;
  std::vector<const Tensor *> sends;
  sends.reserve(ops.size());
  for (const auto &op : ops)
    sends.push_back(op.type == P2POpType::kSend
                        ? buffers.Read(op.tensor, __func__)
                        : nullptr);
  auto work = std::make_shared<Work>(device, comm);
  runtime_impl_->EventRecord(work->ready_event(), compute_stream);
  runtime_impl_->StreamWaitEvent(comm_stream, work->ready_event(), 0);

  {
    core::CclGroupGuard ccl_group_guard(backend_);
    for (size_t index = 0; index < ops.size(); ++index) {
      const auto &op = ops[index];
      CHECK_NOTNULL(op.tensor);
      CHECK_EQ(device, op.tensor->GetDevice());
      CHECK_GE(op.peer_rank, 0);
      CHECK_LT(op.peer_rank, world_size_);
      if (op.type == P2POpType::kSend) {
        ccl_impl_->Send(sends[index]->DataPtr(), op.tensor->NumElements(),
                        op.tensor->Dtype(), op.peer_rank, comm, comm_stream);
      } else {
        CHECK(op.tensor->IsContiguous()) << __func__;
        ccl_impl_->Recv(op.tensor->DataPtr(), op.tensor->NumElements(),
                        op.tensor->Dtype(), op.peer_rank, comm, comm_stream);
      }
    }
  }

  runtime_impl_->EventRecord(work->done_event(), comm_stream);
  buffers.ReleaseOn(device, comm_stream);

  if (async_op) {
    return work;
  } else {
    work->WaitNonBlocking();
    return nullptr;
  }
}

std::vector<std::shared_ptr<Tensor>> ProcessGroup::BroadCast_(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) const {
  std::vector<std::shared_ptr<Tensor>> outputs;
  std::vector<core::Stream *> streams;
  std::vector<core::CclComm *> comms;
  std::vector<Device> devices;

  CHECK_EQ(world_size_, comms_.size());
  for (size_t i = 0; i < world_size_; ++i) {
    auto device = devices_[i];
    for (const auto &input_tensor : input_tensors) {
      outputs.push_back(std::make_shared<Tensor>(
          input_tensor->Dims(), input_tensor->Dtype(), device));
    }
    devices.push_back(device);
    streams.push_back(runtime_impl_->GetStream(device));
    comms.push_back(device_comm_map_.at(device.index()));
  }

  int root = -1;
  for (size_t i = 0; i < devices.size(); ++i) {
    if (devices[i] == input_tensors[0]->GetDevice()) {
      root = static_cast<int>(i);
      break;
    }
  }
  CHECK_NE(root, -1) << "Root not found in input devices";

  SendBuffers buffers;
  std::vector<const Tensor *> sends;
  for (const auto &tensor : input_tensors)
    sends.push_back(buffers.Read(tensor, __func__));
  core::CclGroupGuard ccl_group_guard(devices[0].type());
  for (size_t i = 0; i < devices.size(); ++i) {
    core::DeviceGuard guard(devices[i]);
    for (size_t j = 0; j < input_tensors.size(); ++j) {
      const auto &input_tensor = sends[j];
      CHECK(outputs[i * input_tensors.size() + j]->IsContiguous()) << __func__;
      const void *send_buffer =
          (static_cast<int>(i) == root ? input_tensor->DataPtr() : nullptr);
      ccl_impl_->Broadcast(send_buffer,
                           outputs[i * input_tensors.size() + j]->DataPtr(),
                           input_tensor->NumElements(), input_tensor->Dtype(),
                           root, comms[i], streams[i]);
    }
  }

  return outputs;
}

std::vector<std::shared_ptr<Tensor>> ProcessGroup::ReduceAddCoalesced(
    const std::vector<std::vector<std::shared_ptr<Tensor>>> &grads,
    Device destination) const {
  std::vector<std::shared_ptr<Tensor>> outputs;
  std::vector<core::Stream *> streams;
  std::vector<core::CclComm *> comms;
  std::vector<Device> devices;

  for (size_t i = 0; i < grads[0].size(); ++i) {
    outputs.push_back(std::make_shared<Tensor>(
        grads[0][i]->Dims(), grads[0][i]->Dtype(), destination));
    outputs[i]->Fill(0.0);
  }
  for (size_t i = 0; i < grads.size(); ++i) {
    devices.push_back(grads[i][0]->GetDevice());
    streams.push_back(runtime_impl_->GetStream(devices[i]));
    comms.push_back(device_comm_map_.at(devices[i].index()));
  }

  int root = -1;
  for (size_t i = 0; i < grads.size(); ++i) {
    if (grads[i][0]->GetDevice() == destination) {
      root = static_cast<int>(i);
      break;
    }
  }
  CHECK_NE(root, -1) << "Destination device not found in grads group";

  SendBuffers buffers;
  std::vector<std::vector<const Tensor *>> sends(grads.size());
  for (size_t index = 0; index < grads.size(); ++index)
    for (const auto &grad : grads[index])
      sends[index].push_back(buffers.Read(grad, __func__));
  core::CclGroupGuard ccl_group_guard(devices[0].type());
  for (size_t i = 0; i < grads.size(); ++i) {
    core::DeviceGuard guard(devices[i]);
    for (size_t j = 0; j < grads[i].size(); ++j) {
      const auto *grad = sends[i][j];
      CHECK(outputs[j]->IsContiguous()) << __func__;
      ccl_impl_->Reduce(grad->DataPtr(), outputs[j]->DataPtr(),
                        grad->NumElements(), grad->Dtype(),
                        comm::ReduceOpType::kSum, root, comms[i], streams[i]);
    }
  }

  return outputs;
}

std::vector<std::shared_ptr<Tensor>> ProcessGroup::Scatter_(
    const std::shared_ptr<Tensor> &tensor, std::vector<Device> devices,
    int64_t dim) const {
  CHECK_NOTNULL(tensor);
  CHECK(!devices.empty());
  CHECK_GE(dim, 0);
  CHECK_LT(static_cast<size_t>(dim), tensor->Dims().size());
  CHECK_GT(tensor->Dims()[dim], 0);
  CHECK_EQ(tensor->Dims()[dim] % devices.size(), 0);
  std::vector<std::shared_ptr<Tensor>> outputs;
  auto split_tensors = tensor->Split(tensor->Dims()[dim] / devices.size(), dim);
  CHECK_EQ(split_tensors.size(), devices.size());
  std::vector<core::Stream *> streams;
  std::vector<core::CclComm *> comms;
  int src_rank = -1;

  for (size_t i = 0; i < devices.size(); ++i) {
    if (tensor->GetDevice() == devices[i]) {
      src_rank = static_cast<int>(i);
    }
    outputs.push_back(std::make_shared<Tensor>(
        split_tensors[i]->Dims(), split_tensors[i]->Dtype(), devices[i]));
    streams.push_back(runtime_impl_->GetStream(devices[i]));
    comms.push_back(device_comm_map_.at(devices[i].index()));
  }
  CHECK_NE(src_rank, -1) << "Source device not found in input devices";

  SendBuffers buffers;
  std::vector<const Tensor *> sends;
  for (const auto &tensor : split_tensors)
    sends.push_back(buffers.Read(tensor, __func__));
  core::CclGroupGuard ccl_group_guard(devices[0].type());
  for (size_t i = 0; i < devices.size(); ++i) {
    core::DeviceGuard guard(devices[i]);
    CHECK(outputs[i]->IsContiguous()) << __func__;
    ccl_impl_->Send(sends[i]->DataPtr(), sends[i]->NumElements(),
                    tensor->Dtype(), i, comms[src_rank], streams[src_rank]);
    ccl_impl_->Recv(outputs[i]->DataPtr(), outputs[i]->NumElements(),
                    tensor->Dtype(), src_rank, comms[i], streams[i]);
  }
  return outputs;
}

std::shared_ptr<Tensor> ProcessGroup::Gather(
    const std::vector<std::shared_ptr<Tensor>> &tensors, Device destination,
    int64_t dim) const {
  CHECK(!tensors.empty());
  CHECK_NOTNULL(tensors.front());
  CHECK_EQ(dim, 0) << "Gather requires dim=0 for contiguous rank blocks";
  const auto &first_dims = tensors.front()->Dims();
  CHECK(!first_dims.empty()) << "Unsqueeze scalars before Gather";
  int64_t num_devices = static_cast<int64_t>(tensors.size());
  auto dtype = tensors[0]->Dtype();
  int64_t total_dim = 0;
  for (const auto &part : tensors) {
    CHECK_NOTNULL(part);
    CHECK(part->Dtype() == dtype);
    CHECK_EQ(part->Dims().size(), first_dims.size());
    for (size_t axis = 1; axis < first_dims.size(); ++axis) {
      CHECK_EQ(part->Dims()[axis], first_dims[axis]);
    }
    CHECK_LE(part->Dims()[0], std::numeric_limits<int64_t>::max() - total_dim)
        << "Gather row overflow";
    total_dim += part->Dims()[0];
  }

  std::vector<core::Stream *> streams;
  std::vector<core::CclComm *> comms;
  std::vector<Device> devices;

  int dest_rank = -1;
  for (size_t i = 0; i < tensors.size(); ++i) {
    auto device = tensors[i]->GetDevice();
    if (device == destination) {
      dest_rank = static_cast<int>(i);
    }
    streams.push_back(runtime_impl_->GetStream(device));
    comms.push_back(device_comm_map_.at(device.index()));
    devices.push_back(device);
  }

  std::vector<int64_t> out_dims = tensors[0]->Dims();
  out_dims[dim] = total_dim;
  auto output = std::make_shared<Tensor>(out_dims, dtype, destination);
  CHECK_NE(dest_rank, -1)
      << "Destination device not found in input tensors's devices";

  SendBuffers buffers;
  std::vector<const Tensor *> sends;
  for (const auto &tensor : tensors)
    sends.push_back(buffers.Read(tensor, __func__));
  core::CclGroupGuard ccl_group_guard(devices[0].type());
  int64_t offset = 0;
  for (size_t i = 0; i < num_devices; ++i) {
    core::DeviceGuard guard(devices[i]);
    auto &tensor = sends[i];
    size_t num_elements = tensor->NumElements();
    CHECK(output->IsContiguous()) << __func__;
    const void *send_ptr = tensor->DataPtr();
    auto *recv_ptr = static_cast<int8_t *>(output->DataPtr()) + offset;
    ccl_impl_->Send(send_ptr, num_elements, dtype, dest_rank, comms[i],
                    streams[i]);
    ccl_impl_->Recv(recv_ptr, num_elements, dtype, i, comms[dest_rank],
                    streams[dest_rank]);
    offset += tensor->SizeInBytes();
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
