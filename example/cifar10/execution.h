#pragma once

#include <stddef.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string_view>
#include <utility>

#include "infini_train/include/device.h"

namespace infini_train::nn {
class Module;
namespace parallel {
class ProcessGroup;
}  // namespace parallel
}  // namespace infini_train::nn

namespace infini_train::cifar10 {

// 两个示例入口共用 launcher rank、设备和已有 DDP 通信组。
class Execution {
 public:
  explicit Execution(std::string_view backend, int device_index);
  Device device() const;
  int rank() const;
  int world_size() const;
  std::shared_ptr<nn::Module> Wrap(
      const std::shared_ptr<nn::Module> &model) const;
  void FinishGradSync(nn::Module &model) const;
  void Synchronize() const;
  void ResetPeakMemory() const;
  std::pair<size_t, size_t> PeakMemoryMB() const;
  std::array<double, 3> Sum(std::array<double, 3> values) const;
  double Max(double value) const;
  void CheckProgress(int64_t epoch, int64_t step, int64_t step_in_epoch) const;
  void Barrier() const;

 private:
  Device device_;
  int rank_ = 0;
  int world_size_ = 1;
  const nn::parallel::ProcessGroup *group_ = nullptr;
};

}  // namespace infini_train::cifar10
