#pragma once

#include <atomic>
#include <chrono>
#include <exception>
#include <memory>
#include <mutex>
#include <vector>

#include "infini_train/include/device.h"

namespace infini_train {
class Tensor;
class TensorBuffer;
}  // namespace infini_train

namespace infini_train::core {
class CclComm;
class Event;
class Stream;
}  // namespace infini_train::core

namespace infini_train::nn::parallel {

class Work {
 public:
  explicit Work(Device device, core::CclComm *comm = nullptr,
                std::shared_ptr<core::Stream> comm_stream = nullptr);
  ~Work();

  bool WaitBlocking(
      std::chrono::milliseconds timeout = std::chrono::milliseconds::zero());
  bool WaitNonBlocking();

  bool IsCompleted() const;
  bool IsSuccess() const;

  void Synchronize() const;
  // Retain the submitted allocation even if SetData rebinds the tensor.
  // Capture the allocating stream's progress while it is still alive.
  void KeepAlive(std::shared_ptr<Tensor> tensor,
                 core::Stream *alloc_stream = nullptr);

  std::exception_ptr exception() const;

  core::Event *ready_event() const;
  core::Event *done_event() const;

 private:
  void ReleaseBuffers(core::Stream *release_stream = nullptr);
  bool CheckCclStatus();
  void SetException(std::exception_ptr e);

 private:
  struct Buffer {
    std::shared_ptr<Tensor> tensor;
    std::shared_ptr<const TensorBuffer> storage;
    core::Event *allocation_ready;
  };
  std::vector<Buffer> buffers_;
  std::shared_ptr<core::Stream> comm_stream_;
  Device device_;
  core::Event *ready_event_ = nullptr;
  core::Event *done_event_ = nullptr;
  core::CclComm *comm_ = nullptr;

  mutable std::mutex mutex_;
  std::exception_ptr exception_;
  mutable std::atomic<bool> host_synchronized_{false};
  std::atomic<bool> completed_{false};
  std::atomic<bool> success_{false};
};

}  // namespace infini_train::nn::parallel
