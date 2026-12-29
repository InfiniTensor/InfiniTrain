#pragma once

#include <stddef.h>
#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/layout_dispatch.h"

namespace infini_train {
namespace core {
class Stream;
}
class KernelFunction;
class Tensor;
class TensorBuffer;

inline constexpr size_t kMaxCudaLayoutRank = 8;

// Backend capability is separate from the graph's shared-view policy.
// Each alias operation still validates its own rank and dtype limits.
inline bool SupportsSharedViews(const Device &device) {
  return device.IsCPU() || device.IsCUDA();
}

// A kernel may read several mappings of the same buffer in one scope.
class LayoutRead {
 public:
  explicit LayoutRead(const Tensor &tensor);
  ~LayoutRead();
  LayoutRead(const LayoutRead &) = delete;
  LayoutRead &operator=(const LayoutRead &) = delete;
  const void *Data() const;
  static bool Contains(const Tensor *tensor);
  static const LayoutRead *Find(const Tensor *tensor);

 private:
  const Tensor *tensor_;
  const void *data_;
  const LayoutRead *previous_;
  std::shared_ptr<TensorBuffer> lease_;
};

size_t LayoutOffset(size_t linear, const std::vector<int64_t> &dims,
                    const std::vector<int64_t> &strides);

// Declare before a CclGroupGuard so GroupEnd submits all writes before
// their stream dependencies are published. A null stream selects each
// output device's current compute stream.
class CollectiveWrites {
 public:
  explicit CollectiveWrites(core::Stream *stream = nullptr);
  ~CollectiveWrites();
  CollectiveWrites(const CollectiveWrites &) = delete;
  CollectiveWrites &operator=(const CollectiveWrites &) = delete;
  void *CollectiveWritePtr(Tensor &tensor);

 private:
  core::Stream *stream_;
  std::vector<std::shared_ptr<TensorBuffer>> buffers_;
};

struct LayoutOperand {
  const Tensor &tensor;
  LayoutRole role;
};

// One decision per invocation. Only named, audited compact kernels can
// accept a packed argument. Unknown consumers retain the DataPtr guard.
class LayoutPlan {
 public:
  explicit LayoutPlan(const char *op, bool backward = false);
  ~LayoutPlan();
  LayoutPlan(const LayoutPlan &) = delete;
  LayoutPlan &operator=(const LayoutPlan &) = delete;

  static void CheckReadable(const Tensor &tensor);
  static void CheckGradientBindings(
      const std::vector<std::shared_ptr<Tensor>> &leaves,
      const std::vector<const Tensor *> &saved = {});
  const KernelFunction *PlanLayout(
      std::initializer_list<LayoutOperand> operands, const char *compact,
      const char *strided = nullptr, bool allow_legacy = false,
      const char *direct_reason = nullptr,
      const char *packing_reason = "layout_unsupported");
  bool PlanCopy(const Tensor &src, const Tensor &dst, bool initializing);
  void Output(const Tensor &output);
  void Empty();
  [[noreturn]] void Reject(const char *reason);
  const char *Kernel() const;
  bool Direct() const;
  std::shared_ptr<Tensor> PrepareRead(const std::shared_ptr<Tensor> &src,
                                      size_t argument);
  void WriteBack(Tensor &dst, const Tensor &temporary, size_t argument);
  void Copied(CopyKind kind, size_t argument, const Tensor &src,
              const Tensor &dst);

 private:
  void Check(const Tensor &tensor, LayoutRole role, bool noop = false);
  void Select(LayoutPath path, const char *kernel, const char *reason);
  const char *op_;
  const char *kernel_ = nullptr;
  LayoutPath path_ = LayoutPath::kReject;
  std::unique_ptr<LayoutRecord> record_;
  int exceptions_;
};

void PlanFill(LayoutPlan &plan, const Tensor &target);
void PlanAdamTarget(LayoutPlan &plan, const Tensor &param, const Tensor &m,
                    const Tensor &v);
void PlanAdamUpdate(LayoutPlan &plan, const Tensor &grad, const Tensor &param,
                    const Tensor &m, const Tensor &v);
void PlanGradientUpdate(LayoutPlan &plan,
                        const std::shared_ptr<Tensor> &gradient,
                        const std::shared_ptr<Tensor> &target);
bool IsLegacyArgument(const Tensor *tensor);
void AccumulateGradient(const std::shared_ptr<Tensor> &gradient, float rate,
                        const std::shared_ptr<Tensor> &target);
void ScaleGradient(const std::shared_ptr<Tensor> &target, float scale);
}  // namespace infini_train
