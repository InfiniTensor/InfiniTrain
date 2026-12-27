#pragma once

#include <atomic>
#include <chrono>
#include <exception>
#include <functional>
#include <mutex>

#include "infini_train/include/device.h"

namespace infini_train::core {
class CclComm;
class Event;
}  // namespace infini_train::core

namespace infini_train::nn::parallel {

class Work {
 public:
  explicit Work(Device device, core::CclComm *comm = nullptr);
  ~Work();

  bool WaitBlocking(
      std::chrono::milliseconds timeout = std::chrono::milliseconds::zero());
  bool WaitNonBlocking();

  bool IsCompleted() const;
  bool IsSuccess() const;

  void Synchronize() const;

  std::exception_ptr exception() const;

  core::Event *ready_event() const;
  core::Event *done_event() const;

  // Optional hooks invoked before wait APIs touch done_event(). Host-staged
  // collectives use prepare_wait to block until the background worker has
  // enqueued the final copy and recorded done_event(), and is_prepared so
  // IsCompleted() stays non-blocking.
  void SetPrepareWaitCallback(std::function<void()> callback,
                              std::function<bool()> is_prepared = nullptr);

 private:
  void PrepareWait() const;
  bool IsPrepared() const;

  bool CheckCclStatus();
  void SetException(std::exception_ptr e);

 private:
  Device device_;
  core::Event *ready_event_ = nullptr;
  core::Event *done_event_ = nullptr;
  core::CclComm *comm_ = nullptr;

  mutable std::mutex mutex_;
  std::exception_ptr exception_;
  std::atomic<bool> completed_{false};
  std::atomic<bool> success_{false};
  mutable std::function<void()> prepare_wait_callback_;
  mutable std::function<bool()> is_prepared_callback_;
};

}  // namespace infini_train::nn::parallel
