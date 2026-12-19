#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "infini_train/include/device.h"

namespace infini_train {
class Tensor;

namespace core {
class Stream;
}

namespace nn::parallel {
class Work;
namespace comm {
enum class ReduceOpType : int8_t;
}  // namespace comm
}  // namespace nn::parallel

namespace core::cuda {

// Host-staged two-rank all-reduce for CUDA devices on the same node.
//
// Commodity multi-GPU hosts can lack peer-to-peer support, forcing NCCL to
// bounce every byte through host shared memory with SM copies that serialize
// against backward compute. This engine instead uses copy engines for pinned
// D2H/H2D traffic and CPU threads for the reduction, allowing communication to
// overlap with subsequent compute kernels on a separate stream. It is only
// selected for world_size == 2 with one CUDA device per process on one node;
// all other cases continue to use the generic CCL implementation.
class HostAllReduce {
 public:
  static constexpr size_t kMaxTensorBytes = 64ULL * 1024ULL * 1024ULL;

  static std::unique_ptr<HostAllReduce> Create(
      Device device, int group_rank, int world_size,
      const std::string &process_group_name);

  ~HostAllReduce();

  HostAllReduce(const HostAllReduce &) = delete;
  HostAllReduce &operator=(const HostAllReduce &) = delete;

  std::shared_ptr<nn::parallel::Work> AllReduce(
      const std::shared_ptr<Tensor> &tensor,
      nn::parallel::comm::ReduceOpType reduce_op, core::Stream *compute_stream,
      bool async_op);

 private:
  HostAllReduce(Device device, int group_rank, int world_size,
                std::string process_group_name);

  bool Initialize();

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace core::cuda
}  // namespace infini_train
