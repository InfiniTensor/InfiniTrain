#include "example/cifar10/execution.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel_config.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/rank.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/nn/parallel/utils.h"
#include "infini_train/include/tensor.h"

namespace infini_train::cifar10 {
namespace {
using nn::parallel::comm::ReduceOpType;

// ProcessGroup 已将通信完成事件接回调用者的计算流。
template <typename T, size_t N>
std::array<T, N> Reduce(const nn::parallel::ProcessGroup *group, Device device,
                        DataType dtype, std::array<T, N> values,
                        ReduceOpType op) {
  if (group == nullptr) {
    return values;
  }
  Tensor cpu({static_cast<int64_t>(N)}, dtype);
  std::copy(values.begin(), values.end(), static_cast<T *>(cpu.DataPtr()));
  auto gpu = std::make_shared<Tensor>(cpu.To(device));
  group->AllReduce(gpu, op);
  auto *runtime = core::GetDeviceGuardImpl(device.type());
  runtime->SynchronizeDevice(device);
  cpu.CopyFrom(*gpu);
  runtime->SynchronizeDevice(device);
  std::copy_n(static_cast<const T *>(cpu.DataPtr()), N, values.begin());
  return values;
}
}  // namespace

Execution::Execution(std::string_view backend, int device_index) {
  namespace pg = nn::parallel;
  namespace global = pg::global;
  global::InitAllEnv(1);
  world_size_ = global::GetWorldSize();
  rank_ = global::GetGlobalProcRank();
  global::thread_global_rank = rank_;

  if (backend == "cpu" && world_size_ == 1) {
    return;
  }
  if (backend != "cuda") {
    throw std::invalid_argument(
        "Use --device=cpu for one rank or --device=cuda for DDP");
  }
#if !defined(USE_NCCL)
  if (world_size_ > 1) {
    throw std::runtime_error("CUDA DDP requires a build with USE_NCCL=ON");
  }
#endif
  const auto type = Device::DeviceType::kCUDA;
  if (!core::DeviceGuardImplRegistry::Instance().Has(type)) {
    throw std::runtime_error("CUDA backend is unavailable in this build");
  }
  const int index = world_size_ > 1 ? global::GetDeviceIndex(0) : device_index;
  const auto *runtime = core::GetDeviceGuardImpl(type);
  if (index < 0 || index > std::numeric_limits<int8_t>::max() ||
      index >= runtime->DeviceCount()) {
    throw std::runtime_error("Requested CUDA device is unavailable");
  }
  device_ = Device(type, static_cast<int8_t>(index));
  if (world_size_ > 1) {
    const core::DeviceGuard guard(device_);
    group_ = pg::ProcessGroupFactory::Instance(type)->GetOrCreate(
        pg::GetDataParallelWithContextProcessGroupName(rank_),
        pg::GetDataParallelWithContextGroupRanks(rank_));
  }
}

Device Execution::device() const { return device_; }
int Execution::rank() const { return rank_; }
int Execution::world_size() const { return world_size_; }

std::shared_ptr<nn::Module> Execution::Wrap(
    const std::shared_ptr<nn::Module> &model) const {
  if (group_ == nullptr) {
    return model;
  }
  namespace pg = nn::parallel;
  const pg::Rank rank(rank_, 0, pg::global::GetNprocPerNode(), 1);
  return std::make_shared<pg::DistributedDataParallel>(
      model, rank, pg::DistributedDataParallelConfig{});
}

void Execution::FinishGradSync(nn::Module &model) const {
  if (auto *ddp =
          dynamic_cast<nn::parallel::DistributedDataParallel *>(&model)) {
    ddp->FinishGradSync();
  }
}

void Execution::Synchronize() const {
  if (device_.IsCUDA()) {
    core::GetDeviceGuardImpl(device_.type())->SynchronizeDevice(device_);
  }
}

void Execution::ResetPeakMemory() const {
  if (device_.IsCUDA()) {
    core::GetDeviceGuardImpl(device_.type())
        ->ResetMemPoolHighWatermarks(device_);
  }
}

std::pair<size_t, size_t> Execution::PeakMemoryMB() const {
  if (device_.IsCUDA()) {
    return core::GetDeviceGuardImpl(device_.type())->GetMemPoolPeakMB(device_);
  }
  return {0, 0};
}

std::array<double, 3> Execution::Sum(std::array<double, 3> values) const {
  return Reduce(group_, device_, DataType::kFLOAT64, values,
                ReduceOpType::kSum);
}

double Execution::Max(double value) const {
  return Reduce(group_, device_, DataType::kFLOAT64,
                std::array<double, 1>{value}, ReduceOpType::kMax)[0];
}

void Execution::CheckProgress(int64_t epoch, int64_t step,
                              int64_t step_in_epoch) const {
  const std::array values{epoch, step, step_in_epoch};
  const auto minimum =
      Reduce(group_, device_, DataType::kINT64, values, ReduceOpType::kMin);
  const auto maximum =
      Reduce(group_, device_, DataType::kINT64, values, ReduceOpType::kMax);
  if (minimum != maximum) {
    throw std::runtime_error("Checkpoint ranks disagree on training progress");
  }
}

void Execution::Barrier() const { Max(0.0); }

}  // namespace infini_train::cifar10
