#pragma once
#include <cstddef>
#include <memory>
#include <vector>

#ifdef USE_CUDA
#include <cstdint>

#include <cuda_runtime_api.h>
#endif

#include "infini_train/include/device.h"
#ifdef USE_NCCL
#include <map>
#include <utility>

struct ncclComm;
#endif
namespace infini_train {
class Tensor;
namespace nn {
class Module;
}
}  // namespace infini_train
namespace cifar10 {
class LocalGroup {
 public:
  LocalGroup(int world, infini_train::Device::DeviceType backend);
  ~LocalGroup();
  LocalGroup(const LocalGroup &) = delete;
  LocalGroup &operator=(const LocalGroup &) = delete;
  int Rank() const;
  int World() const;
  const infini_train::Device &GetDevice() const;
  void Synchronize() const;
  size_t PeakDeviceMiB() const;
  void BroadcastBuffers(infini_train::nn::Module &model) const;
  void BroadcastTensors(
      const std::vector<std::shared_ptr<infini_train::Tensor>> &buffers) const;
  void PrepareReduceOp(int local_count, int total_count);
#ifdef USE_CUDA
  // Rank 1 sends its own backend choices to the checkpoint writer.
  std::vector<int64_t> GatherPeerTuning(std::vector<int64_t> data) const;
  void ReduceFlatBuffer(void *ptr, size_t numel, int local_count,
                        int total_count, cudaStream_t stream) const;
#endif
  void ReduceGradients(
      const std::vector<std::shared_ptr<infini_train::Tensor>> &parameters,
      int local_count, int total_count) const;
  double Sum(double local) const;
  int Finish(int result);

 private:
  void ConfigureDevice();
  void ReleaseWorkspace() noexcept;
  infini_train::Device device_;
#ifdef USE_CUDA
  std::shared_ptr<infini_train::Tensor> blas_workspace_;
#endif
#ifdef USE_NCCL
  ncclComm *comm_ = nullptr;
  mutable std::map<std::pair<int, int>, int> red_ops_;
#endif
  int world_, rank_ = 0, fd_ = -1, child_ = -1;
};
}  // namespace cifar10
