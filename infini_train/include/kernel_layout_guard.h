#pragma once

#include <stddef.h>
#include <stdint.h>

#include <array>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::kernel_guard {

// Registers the bitmask of writable tensor argument indices for a void kernel
// (bit `i` set => tensor argument `i` is mutated by the kernel and must pass
// CheckWritable / overlap validation and write-back when materialized).
// BuiltinVoidKernelWritableMask defines the framework contracts. Other
// void kernels taking tensor arguments must register their writable mask
// before dispatch so unknown mutations fail closed.
void RegisterVoidKernelWritableArgs(std::string_view kernel_name,
                                    uint64_t writable_arg_mask);

// Native readers implement their own layout checks. Descriptor readers
// also require strided view mode and a supported rank at the call site.
enum class StridedReadPolicy : uint8_t {
  kMaterialize,
  kCudaDescriptor,
  kNative,
};

// Precomputed per-kernel guard flags built once at Dispatcher::Register() time
// so hot-path dispatches avoid repeated string comparisons and registry locks.
struct KernelProfile {
  bool check_uniform_dtype = false;
  bool cpu_fp32_only = false;
  bool reject_empty_operands = false;
  bool sync_after_call = false;
  bool check_uniform_numel = false;
  bool is_add_sub_backward = false;
  StridedReadPolicy strided_read = StridedReadPolicy::kMaterialize;
  bool has_builtin_writable_mask = false;
  uint64_t builtin_writable_mask = 0;
};

KernelProfile BuildKernelProfile(std::string_view kernel_name,
                                 Device::DeviceType device_type);

// Fast-path validation for non-void kernels with no special guard constraints
// (no post-call sync, no Add/Sub broadcast dims, no CPU-FP32-only check, no
// uniform-numel check). Returns true when every non-null tensor argument is
// contiguous and satisfies all Stage-A device/dtype/non-empty checks so the
// caller can dispatch without constructing a full Scope. Any failure or
// non-contiguous argument returns false so Scope handles diagnostics and
// materialization identically.
bool CheckFastContiguousTensors(bool has_kernel_name,
                                Device::DeviceType expected_device_type,
                                bool check_uniform_dtype,
                                bool reject_empty_operands,
                                const std::shared_ptr<Tensor> *const *tensors,
                                size_t count);

// Stage-A layout & safety guard executed by KernelFunction::Call before every
// kernel.
//
// Registered kernels (including all unmodified backend kernels) assume dense
// row-major inputs, and several read-only and in-place kernels assume uniform
// dtype across all tensor arguments. The guard therefore:
//   1. BEFORE the contiguous fast path, checks the registered device type and
//      verifies uniform device (type + index) across tensor arguments, uniform
//      dtype for single-dtype kernels, and CPU FP32 support for float*-assuming
//      CPU kernels;
//   2. enforces explicit per-kernel writable argument roles (Fill: {0},
//      AccumulateGrad: {2}, AdamAccumulateGrad: {1, 2, 3}): writable arguments
//      are validated with CheckWritable() and !HasInternalOverlap() BEFORE
//      dispatch, must be pairwise disjoint, and read-only arguments are never
//      written back;
//   3. except for layout-aware reads and single-destination CUDA Fill,
//      materializes every non-contiguous std::shared_ptr<Tensor> argument
//      (also inside std::vector<std::shared_ptr<Tensor>>) before the call, and
//      stages read-only contiguous aliases that overlap a writable destination
//      at a different layout/offset;
//   4. after the kernel returns, scatters back only writable materialized
//      arguments and bumps each writable destination's version once;
//   5. reports every materialization/write-back through LayoutFeedback.
class Scope {
 public:
  Scope(const std::string *kernel_name, Device::DeviceType device_type,
        bool returns_void);
  Scope(const std::string *kernel_name, Device::DeviceType device_type,
        bool returns_void, const KernelProfile &profile);
  ~Scope();

  Scope(const Scope &) = delete;
  Scope &operator=(const Scope &) = delete;

  void Prepare(int arg_index, std::shared_ptr<Tensor> &tensor);
  void Prepare(int arg_index, std::vector<std::shared_ptr<Tensor>> &tensors);
  void Prepare(int arg_index, const std::vector<int64_t> &dims);
  void Prepare(int arg_index, std::vector<int64_t> &dims);
  template <typename T>
  void Prepare(int, T &) {}

  // Runs cross-argument overlap staging after all arguments are prepared.
  void FinalizeBeforeCall();

  // Performs pending write-backs (writable args only) and version bumps.
  void Finish();

  // True when at least one argument was replaced (used to restore the
  // profiler context clobbered by nested materialization kernels).
  bool materialized() const;

 private:
  struct Replacement {
    std::shared_ptr<Tensor> original;
    std::shared_ptr<Tensor> materialized;
    int arg_index = -1;
    bool writable = false;
  };

  struct ReadOnlySlot {
    std::shared_ptr<Tensor> *slot = nullptr;
    int arg_index = -1;
  };

  // Fixed-capacity inline list that avoids heap allocation for the common case
  // of <= 4 tensor arguments per kernel while spilling cleanly for larger
  // lists.
  template <typename T, size_t InlineCapacity = 4>
  class SmallList {
   public:
    void PushBack(T value) {
      if (inline_size_ < InlineCapacity) {
        inline_data_[inline_size_++] = std::move(value);
      } else {
        overflow_.push_back(std::move(value));
      }
    }

    bool Empty() const { return inline_size_ == 0 && overflow_.empty(); }

    template <typename Fn>
    void ForEach(Fn &&fn) {
      for (size_t i = 0; i < inline_size_; ++i) {
        fn(inline_data_[i]);
      }
      for (auto &elem : overflow_) {
        fn(elem);
      }
    }

    template <typename Fn>
    void ForEach(Fn &&fn) const {
      for (size_t i = 0; i < inline_size_; ++i) {
        fn(inline_data_[i]);
      }
      for (const auto &elem : overflow_) {
        fn(elem);
      }
    }

   private:
    std::array<T, InlineCapacity> inline_data_{};
    size_t inline_size_ = 0;
    std::vector<T> overflow_;
  };

  const char *name() const;
  bool IsWritableArg(int arg_index) const;
  void CheckDeviceAndDtype(const std::shared_ptr<Tensor> &tensor);

  const std::string *kernel_name_ = nullptr;
  Device::DeviceType device_type_ = Device::DeviceType::kCPU;
  bool returns_void_ = false;
  KernelProfile profile_{};
  const std::vector<int64_t> *binary_grad_dims_ = nullptr;
  bool has_first_device_ = false;
  Device first_device_;
  bool has_first_dtype_ = false;
  DataType first_dtype_ = DataType::kFLOAT32;
  bool has_first_numel_ = false;
  size_t first_numel_ = 0;
  std::vector<Replacement> replaced_;
  SmallList<Tensor *> written_direct_;
  SmallList<Tensor *> writable_originals_;
  SmallList<ReadOnlySlot> readonly_contiguous_;
};

}  // namespace infini_train::kernel_guard
