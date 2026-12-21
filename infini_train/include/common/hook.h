#pragma once

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace infini_train {

class HookHandle {
 public:
  virtual ~HookHandle() = default;
  virtual void Remove() = 0;
};

template <typename HookType>
class HookHandleImpl : public HookHandle {
 public:
  HookHandleImpl(std::vector<HookType> *hooks, size_t id)
      : hooks_(hooks), id_(id) {}

  HookHandleImpl(std::weak_ptr<const void> owner, std::vector<HookType> *hooks,
                 size_t id)
      : owner_(std::move(owner)), hooks_(hooks), id_(id), track_owner_(true) {}

  void Remove() override {
    if (removed_) return;
    auto alive = owner_.lock();
    if (track_owner_ && !alive) {
      removed_ = true;
      return;
    }
    if (hooks_ && id_ < hooks_->size()) {
      (*hooks_)[id_] = nullptr;
      removed_ = true;
    }
  }

 private:
  std::weak_ptr<const void> owner_;
  std::vector<HookType> *hooks_;
  size_t id_;
  bool track_owner_ = false;
  bool removed_ = false;
};

}  // namespace infini_train
