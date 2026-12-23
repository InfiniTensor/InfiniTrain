#pragma once

#include <stddef.h>

#include <atomic>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "Eigen/Dense"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/scalar.h"

namespace infini_train {
namespace core {
class Event;
class Stream;
class DeviceGuardImpl;
}  // namespace core
namespace autograd {
class Function;
class FunctionCtx;
class NoOp;
class Permute;
class Slice;
class Split;
class Transpose;
class AccumulateGrad;
class PreAccumulateGradHook;
class PostAccumulateGradHook;
}  // namespace autograd

namespace {
struct PrintOptions {
  // ref:
  // https://pytorch.org/docs/stable/generated/torch.set_printoptions.html#torch.set_printoptions
  int64_t precision = 4;
  int64_t threshold = 1000;
  int64_t edge_items = 3;
  int64_t linewidth = 80;
  std::optional<bool> sci_mode;

  static PrintOptions &Get();
};
}  // namespace

class LayoutPlan;
enum class CopyKind;

class TensorBuffer {
 public:
  TensorBuffer(Device device, size_t size);
  ~TensorBuffer();
  TensorBuffer(const TensorBuffer &) = delete;
  TensorBuffer &operator=(const TensorBuffer &) = delete;

  void *DataPtr();
  const void *DataPtr() const;

  Device GetDevice() const;
  size_t Size() const;

 private:
  friend class Tensor;
  friend class TensorAccess;
  friend class LayoutRead;
  friend class CollectiveWrites;
  friend class LayoutPlan;
  void Acquire(core::Stream *stream = nullptr);
  void Release(core::Stream *stream = nullptr);
  void WaitForUse(core::Stream *stream);
  void RecordUse(core::Stream *stream);

  // Only the process-lifetime CUDA default stream can be remembered.
  // Once materialized, the event orders every subsequent use. Access to
  // both fields is exclusive under in_use_ or during construction/teardown.
  core::DeviceGuardImpl *impl_ = nullptr;
  core::Stream *last_stream_ = nullptr;
  core::Event *tail_ = nullptr;
  std::atomic<bool> in_use_{false};
  std::atomic<bool> externally_mutable_{false};
  std::atomic<uint64_t> version_{0};
  std::atomic<uint64_t> feedback_id_{0};
  Device device_;
  size_t size_ = 0;
  void *data_ = nullptr;
};

class Tensor;

// A scoped borrow. data already includes StorageOffset(). Finish submitting
// work on the current stream before leaving the scope or changing streams.
class TensorAccess {
 public:
  TensorAccess(const TensorAccess &) = delete;
  TensorAccess &operator=(const TensorAccess &) = delete;
  ~TensorAccess();
  void *MutableDataPtr();

  const Device device;
  const DataType dtype;
  const std::vector<int64_t> dims;
  const std::vector<int64_t> strides;
  const void *const data;

 private:
  friend class Tensor;
  // Internal flat transfers need only the leased pointer.
  TensorAccess(const Tensor &tensor, bool write, bool include_layout);
  std::shared_ptr<TensorBuffer> buffer_;
  bool write_;
  bool committed_ = false;
};

class Tensor : public std::enable_shared_from_this<Tensor> {
 public:
  Tensor() = default;
  Tensor(const Tensor &other);
  Tensor(Tensor &&other);
  Tensor &operator=(const Tensor &other);
  Tensor &operator=(Tensor &&other);

  Tensor(const std::vector<int64_t> &dims, DataType dtype, Device device,
         bool requires_grad = false);
  Tensor(const std::vector<int64_t> &dims, DataType dtype)
      : Tensor(dims, dtype, Device()) {}

  Tensor(const Tensor &tensor, size_t offset, const std::vector<int64_t> &dims);

  void SetData(const Tensor &tensor, size_t offset, bool preserve_data = false);

  Tensor(const float *data, const std::vector<int64_t> &dims, DataType dtype,
         Device device);
  Tensor(const float *data, const std::vector<int64_t> &dims, DataType dtype)
      : Tensor(data, dims, dtype, Device()) {}

  Device GetDevice() const;

  void *DataPtr();
  const void *DataPtr() const;

  // Byte windows are relative to the parent. Layout offsets and strides
  // are in elements, relative to the allocation and logical start respectively.
  const std::vector<int64_t> &Strides() const;
  int64_t StorageOffset() const;
  size_t RelativeByteOffset(size_t elements) const;
  bool SharesStorageWith(const Tensor &other) const;
  uint64_t StorageVersion() const;
  bool HasExternalWriter() const;
  TensorAccess ReadLayout() const;
  TensorAccess BeginWrite();
  TensorAccess BeginDenseWrite();

  size_t SizeInBytes() const;

  const std::vector<int64_t> &Dims() const;
  size_t NumElements() const;
  DataType Dtype() const;

  void set_sequence_parallel(bool enabled);
  bool sequence_parallel() const;

  std::shared_ptr<Tensor> Detach() const;

  void Fill(Scalar value);

  Eigen::Map<
      Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
  EigenMatrix();
  Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic, Eigen::RowMajor>>
  EigenVector();

  // TODO(dcj): return shared_ptr<Tensor> instead of Tensor later
  Tensor To(Device device);
  Tensor To(DataType dtype);

  // Cast records a gradient edge only between floating types. CastFrom
  // overwrites an existing same-device output without recording an edge.
  std::shared_ptr<Tensor> Cast(DataType dtype);
  void CastFrom(const Tensor &src);

  void CopyFromHost(const void *data, size_t bytes);
  void CopyFrom(const Tensor &src);
  void CopyFrom(const std::shared_ptr<Tensor> &src);

  // operator overloading
  std::shared_ptr<Tensor> Equals(const std::shared_ptr<Tensor> &other);
  std::shared_ptr<Tensor> Equals(float scalar);
  std::shared_ptr<Tensor> Lt(const std::shared_ptr<Tensor> &other);
  std::shared_ptr<Tensor> Lt(float scalar);
  std::shared_ptr<Tensor> Le(const std::shared_ptr<Tensor> &other);
  std::shared_ptr<Tensor> Le(float scalar);
  std::shared_ptr<Tensor> Gt(const std::shared_ptr<Tensor> &other);
  std::shared_ptr<Tensor> Gt(float scalar);
  std::shared_ptr<Tensor> Ge(const std::shared_ptr<Tensor> &other);
  std::shared_ptr<Tensor> Ge(float scalar);
  std::shared_ptr<Tensor> And(const std::shared_ptr<Tensor> &other);
  std::shared_ptr<Tensor> Or(const std::shared_ptr<Tensor> &other);

  std::shared_ptr<Tensor> Add(const std::shared_ptr<Tensor> &other);
  std::shared_ptr<Tensor> Add(float scalar);
  std::shared_ptr<Tensor> Sub(const std::shared_ptr<Tensor> &other);
  std::shared_ptr<Tensor> Mul(const std::shared_ptr<Tensor> &other);
  std::shared_ptr<Tensor> Mul(float scalar);
  std::shared_ptr<Tensor> Div(const std::shared_ptr<Tensor> &other);
  std::shared_ptr<Tensor> Neg();
  std::shared_ptr<Tensor> Reciprocal();
  std::shared_ptr<Tensor> Sin();
  std::shared_ptr<Tensor> Cos();
  std::shared_ptr<Tensor> Tanh();
  std::shared_ptr<Tensor> Pow(float exponent);
  std::shared_ptr<Tensor> Rsqrt();
  std::shared_ptr<Tensor> Exp();
  std::shared_ptr<Tensor> Log();

  std::shared_ptr<Tensor> Mean(int64_t dim, bool keep_dim = false);
  std::shared_ptr<Tensor> Sum(int64_t dim, bool keep_dim = false);
  std::shared_ptr<Tensor> Min(int64_t dim, bool keep_dim = false);
  std::shared_ptr<Tensor> Max(int64_t dim, bool keep_dim = false);

  // Shared views use logical segments, including zero lengths. Only the
  // fixed-width overload is available in legacy graphs, where it copies.
  std::vector<std::shared_ptr<Tensor>> Split(int64_t split_size,
                                             int64_t dim = 0);
  std::vector<std::shared_ptr<Tensor>> Split(
      const std::vector<int64_t> &lengths, int64_t dim = 0);
  std::vector<std::shared_ptr<Tensor>> Split(
      std::initializer_list<int64_t> lengths, int64_t dim = 0);
  std::vector<std::shared_ptr<Tensor>> Chunk(int64_t chunks, int64_t dim = 0);
  // Right-aligned, -1 keeps an existing axis. Repeated addresses are read-only.
  std::shared_ptr<Tensor> Expand(const std::vector<int64_t> &sizes);
  // Expand a singleton as a replacement for RepeatInterleave, preserving
  // its FP32 gradient accumulation order for repeated attention heads.
  std::shared_ptr<Tensor> ExpandAsRepeat(int64_t dim, int64_t repeats);
  std::shared_ptr<Tensor> Gather(int dim, const std::shared_ptr<Tensor> &index);

  // Transforms share storage by default. Set LayoutOptions::shared_views
  // to false before building a graph to use legacy transforms.
  // Legacy graphs retain copying Slice/Transpose. Narrow and Permute
  // require shared views. Slice uses strict half-open bounds and step > 0.
  std::shared_ptr<Tensor> Transpose(int64_t dim0, int64_t dim1);
  std::shared_ptr<Tensor> Permute(const std::vector<int64_t> &dims);
  std::shared_ptr<Tensor> Narrow(int64_t dim, int64_t start, int64_t length);
  std::shared_ptr<Tensor> Slice(const std::vector<int64_t> &starts,
                                const std::vector<int64_t> &ends,
                                const std::vector<int64_t> &steps);
  std::shared_ptr<Tensor> Slice(int64_t dim, int64_t start, int64_t end,
                                int64_t step = 1);

  std::shared_ptr<Tensor> RepeatInterleave(int64_t repeat, int64_t dim);

  std::shared_ptr<Tensor> View(const std::vector<int64_t> &dims);
  std::shared_ptr<Tensor> Reshape(const std::vector<int64_t> &dims);
  std::shared_ptr<Tensor> Contiguous();
  std::shared_ptr<Tensor> contiguous();
  bool is_contiguous() const;
  bool IsContiguous() const;
  std::shared_ptr<Tensor> Flatten(int64_t start = 0, int64_t end = -1);
  std::shared_ptr<Tensor> Squeeze(int64_t dim);
  std::shared_ptr<Tensor> Unsqueeze(int64_t dim);

  // distribution
  std::shared_ptr<Tensor> Uniform(
      float from = 0.0f, float to = 1.0f,
      std::optional<std::mt19937> generator = std::nullopt);

  std::shared_ptr<Tensor> Matmul(const std::shared_ptr<Tensor> &other);
  std::shared_ptr<Tensor> Outer(const std::shared_ptr<Tensor> &other);
  std::shared_ptr<Tensor> MaskedFill(const std::shared_ptr<Tensor> &mask,
                                     float value);

  friend std::shared_ptr<Tensor> operator==(const std::shared_ptr<Tensor> &t1,
                                            const std::shared_ptr<Tensor> &t2);
  friend std::shared_ptr<Tensor> operator==(const std::shared_ptr<Tensor> &t,
                                            float scalar);
  friend std::shared_ptr<Tensor> operator<(const std::shared_ptr<Tensor> &t1,
                                           const std::shared_ptr<Tensor> &t2);
  friend std::shared_ptr<Tensor> operator<(const std::shared_ptr<Tensor> &t,
                                           float scalar);
  friend std::shared_ptr<Tensor> operator<(float scalar,
                                           const std::shared_ptr<Tensor> &t);
  friend std::shared_ptr<Tensor> operator>(const std::shared_ptr<Tensor> &t1,
                                           const std::shared_ptr<Tensor> &t2);
  friend std::shared_ptr<Tensor> operator>(const std::shared_ptr<Tensor> &t,
                                           float scalar);
  friend std::shared_ptr<Tensor> operator>(float scalar,
                                           const std::shared_ptr<Tensor> &t);
  friend std::shared_ptr<Tensor> operator<=(const std::shared_ptr<Tensor> &t1,
                                            const std::shared_ptr<Tensor> &t2);
  friend std::shared_ptr<Tensor> operator<=(const std::shared_ptr<Tensor> &t,
                                            float scalar);
  friend std::shared_ptr<Tensor> operator<=(float scalar,
                                            const std::shared_ptr<Tensor> &t);
  friend std::shared_ptr<Tensor> operator>=(const std::shared_ptr<Tensor> &t1,
                                            const std::shared_ptr<Tensor> &t2);
  friend std::shared_ptr<Tensor> operator>=(const std::shared_ptr<Tensor> &t,
                                            float scalar);
  friend std::shared_ptr<Tensor> operator>=(float scalar,
                                            const std::shared_ptr<Tensor> &t);
  friend std::shared_ptr<Tensor> operator&(const std::shared_ptr<Tensor> &t1,
                                           const std::shared_ptr<Tensor> &t2);
  friend std::shared_ptr<Tensor> operator|(const std::shared_ptr<Tensor> &t1,
                                           const std::shared_ptr<Tensor> &t2);

  friend std::shared_ptr<Tensor> operator+(const std::shared_ptr<Tensor> &t1,
                                           const std::shared_ptr<Tensor> &t2);
  friend std::shared_ptr<Tensor> operator+(float scalar,
                                           const std::shared_ptr<Tensor> &t);
  friend std::shared_ptr<Tensor> operator+(const std::shared_ptr<Tensor> &t,
                                           float scalar);
  friend std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor> &t1,
                                           const std::shared_ptr<Tensor> &t2);
  friend std::shared_ptr<Tensor> operator-(float scalar,
                                           const std::shared_ptr<Tensor> &t);
  friend std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor> &t,
                                           float scalar);
  friend std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor> &t);
  friend std::shared_ptr<Tensor> operator*(const std::shared_ptr<Tensor> &t1,
                                           const std::shared_ptr<Tensor> &t2);
  friend std::shared_ptr<Tensor> operator*(float scalar,
                                           const std::shared_ptr<Tensor> &t);
  friend std::shared_ptr<Tensor> operator*(const std::shared_ptr<Tensor> &t,
                                           float scalar);
  friend std::shared_ptr<Tensor> operator/(const std::shared_ptr<Tensor> &t1,
                                           const std::shared_ptr<Tensor> &t2);
  friend std::shared_ptr<Tensor> operator/(float scalar,
                                           const std::shared_ptr<Tensor> &t);
  friend std::shared_ptr<Tensor> operator/(const std::shared_ptr<Tensor> &t,
                                           float scalar);

  friend std::ostream &operator<<(std::ostream &os, const Tensor &tensor);

  void SaveAsNpy(const std::string &path) const;
  void Print(std::ostream &os = std::cout) const;
  static void SetPrintOptions(std::optional<int64_t> precision = std::nullopt,
                              std::optional<int64_t> threshold = std::nullopt,
                              std::optional<int64_t> edge_items = std::nullopt,
                              std::optional<int64_t> linewidth = std::nullopt,
                              std::optional<std::string> profile = std::nullopt,
                              std::optional<bool> sci_mode = std::nullopt);

 private:
  friend class TensorAccess;
  friend class LayoutRead;
  friend class CollectiveWrites;
  friend class LayoutPlan;
  friend class TensorLayoutTest;
  friend class LayoutDispatchTest;
  friend class autograd::FunctionCtx;
  friend class autograd::Function;
  friend class autograd::NoOp;
  friend class autograd::Permute;
  friend class autograd::Slice;
  friend class autograd::Split;
  friend class autograd::Transpose;
  void CheckViewLayout() const;
  void CheckViewInput() const;
  void CheckReshapeInput(size_t rank) const;
  int64_t NormalizeAxis(int64_t dim) const;
  std::shared_ptr<Tensor> PermuteAlias(const std::vector<int64_t> &order,
                                       bool inverse) const;
  std::shared_ptr<Tensor> SliceAlias(const std::vector<int64_t> &starts,
                                     const std::vector<int64_t> &sizes,
                                     const std::vector<int64_t> &steps) const;
  std::shared_ptr<Tensor> TransposeAlias(int64_t dim0, int64_t dim1) const;
  friend class autograd::AccumulateGrad;
  void CheckGradBinding(const Tensor &grad) const;
  struct Binding {};
  // Identity To conversions share write protection, but never a gradient
  // accumulator. The token expires when the last graph releases its pin.
  struct AliasGroup {
    std::weak_ptr<Binding> active;
  };
  std::shared_ptr<Binding> PinBinding();
  std::shared_ptr<Tensor> MakeAlias(const std::vector<int64_t> &dims,
                                    const std::vector<int64_t> &strides,
                                    int64_t offset) const;
  void Allocate(Device device);
  void InitLayout(const std::vector<int64_t> *strides = nullptr);
  void *LogicalStart() const;
  void CheckRebind() const;
  bool HasActiveGradBinding() const;
  void Swap(Tensor &other);
  class SingletonAxis;
  class ExpandView;
  static std::shared_ptr<Tensor> ReshapeLayout(
      const std::shared_ptr<Tensor> &input, std::vector<int64_t> dims,
      bool allow_copy, bool backward);
  class ContiguousCopy;
  std::shared_ptr<Tensor> CopyLogical(bool backward,
                                      const char *op = "Contiguous") const;
  void CopyData(const Tensor &src, bool initializing, LayoutPlan &plan);
  void Transfer(const Tensor &src, bool initializing, LayoutPlan &plan,
                size_t argument, CopyKind kind);
  void CopyHostData(const void *data, bool initializing);
  Tensor Convert(Device device, DataType dtype);

  std::shared_ptr<TensorBuffer> buffer_;
  std::weak_ptr<Binding> saved_binding_;
  std::shared_ptr<AliasGroup> identity_aliases_;
  int64_t storage_offset_ = 0;
  std::vector<int64_t> dims_;
  std::vector<int64_t> strides_;
  size_t num_elements_ = 0;
  DataType dtype_ = DataType::kFLOAT32;
  bool contiguous_ = true;
  bool overlapping_ = false;
  bool copied_leaf_ = false;

  // autograd related
 public:
  std::shared_ptr<Tensor> RequiresGrad();

  std::shared_ptr<Tensor> grad() const;
  void set_grad(const std::shared_ptr<Tensor> &grad);

  bool requires_grad() const;
  void set_requires_grad(bool requires_grad);

  // Expert parameters synchronize over EDP; other parameters synchronize over
  // dense DP.
  bool is_expert_parallel() const;
  void set_is_expert_parallel(bool is_expert_parallel);

  bool is_leaf() const;
  void set_is_leaf(bool is_leaf);

  std::shared_ptr<autograd::Function> grad_fn() const;
  void set_grad_fn(std::shared_ptr<autograd::Function> grad_fn);

  int output_idx() const;
  void set_output_idx(int output_idx);

  void ZeroGrad(bool set_to_none = true);
  void MarkGradOverwriteOnNextAccum();
  bool ConsumeGradOverwriteFlag();

  void Backward(std::shared_ptr<Tensor> gradient = nullptr,
                bool retain_graph = false, bool create_graph = false) const;

  std::shared_ptr<autograd::AccumulateGrad> grad_accumulator();
  void ResetAccumulator();

  void RegisterPreAccumulateGradHook(
      std::shared_ptr<autograd::PreAccumulateGradHook> hook);
  autograd::PreAccumulateGradHook *pre_accumulate_grad_hook() const;

  void RegisterPostAccumulateGradHook(
      std::shared_ptr<autograd::PostAccumulateGradHook> hook);
  autograd::PostAccumulateGradHook *post_accumulate_grad_hook() const;

 private:
  std::shared_ptr<Tensor> grad_ = nullptr;
  bool requires_grad_ = false;
  bool sequence_parallel_ = false;
  bool is_expert_parallel_ = false;
  bool is_leaf_ = true;
  std::shared_ptr<autograd::Function> grad_fn_ = nullptr;
  int output_idx_ = 0;
  std::weak_ptr<autograd::AccumulateGrad> grad_accumulator_;
  std::shared_ptr<autograd::PreAccumulateGradHook> pre_accumulate_grad_hook_ =
      nullptr;
  std::shared_ptr<autograd::PostAccumulateGradHook> post_accumulate_grad_hook_ =
      nullptr;

  bool grad_overwrite_once_ = false;
};

std::shared_ptr<Tensor> operator==(const std::shared_ptr<Tensor> &t,
                                   float scalar);
std::shared_ptr<Tensor> operator+(const std::shared_ptr<Tensor> &t1,
                                  const std::shared_ptr<Tensor> &t2);
std::shared_ptr<Tensor> operator+(float scalar,
                                  const std::shared_ptr<Tensor> &t);
std::shared_ptr<Tensor> operator*(const std::shared_ptr<Tensor> &t1,
                                  const std::shared_ptr<Tensor> &t2);
std::shared_ptr<Tensor> operator*(float scalar,
                                  const std::shared_ptr<Tensor> &t);
std::shared_ptr<Tensor> operator*(const std::shared_ptr<Tensor> &t,
                                  float scalar);
}  // namespace infini_train
