#pragma once

#include <stddef.h>

#include <atomic>
#include <cstdint>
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
class Stream;
class TensorAccessGuard;
}  // namespace core

namespace autograd {
class Function;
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

class TensorBuffer {
 public:
  TensorBuffer(Device device, size_t size);
  ~TensorBuffer();

  void *DataPtr();
  const void *DataPtr() const;

  Device GetDevice() const;
  size_t Size() const;
  const std::shared_ptr<std::atomic<uint64_t>> &Version() const;
  void MarkModified(size_t offset, size_t bytes);
  void RecordStream(core::Stream *stream);

 private:
  friend class Tensor;
  friend class core::TensorAccessGuard;
  struct ParameterVersion {
    size_t begin;
    size_t end;
    std::atomic<uint64_t> counter{0};
  };
  std::shared_ptr<ParameterVersion> RegisterParameterVersion(size_t offset,
                                                             size_t bytes);

  Device device_;
  size_t size_ = 0;
  void *data_ = nullptr;
  std::shared_ptr<std::atomic<uint64_t>> version_;
  struct ParameterVersions;
  std::atomic<ParameterVersions *> parameter_versions_ptr_{nullptr};
  std::unique_ptr<ParameterVersions> parameter_versions_;
  struct StreamUses;
  std::unique_ptr<StreamUses> stream_uses_;
};

class Tensor : public std::enable_shared_from_this<Tensor> {
 public:
  Tensor() = default;

  Tensor(const std::vector<int64_t> &dims, DataType dtype, Device device,
         bool requires_grad = false);
  Tensor(const std::vector<int64_t> &dims, DataType dtype)
      : Tensor(dims, dtype, Device()) {}

  Tensor(const Tensor &tensor, size_t offset, const std::vector<int64_t> &dims);
  Tensor(const Tensor &tensor, size_t offset_bytes,
         const std::vector<int64_t> &dims, const std::vector<int64_t> &strides);

  void SetData(const Tensor &tensor, size_t offset, bool preserve_data = false,
               bool track_parameter_version = false);

  Tensor(const float *data, const std::vector<int64_t> &dims, DataType dtype,
         Device device);
  Tensor(const float *data, const std::vector<int64_t> &dims, DataType dtype)
      : Tensor(data, dims, dtype, Device()) {}

  Device GetDevice() const;

  void *DataPtr();
  const void *DataPtr() const;

  size_t SizeInBytes() const;

  const std::vector<int64_t> &Dims() const;
  const std::vector<int64_t> &Strides() const;
  size_t StorageOffset() const;
  size_t StorageSpanBytes() const;
  size_t LogicalOffset(size_t index) const;
  const TensorBuffer *StorageIdentity() const;
  bool SharesStorage(const Tensor &other) const;
  bool MayOverlap(const Tensor &other) const;
  bool IsNonOverlapping() const;
  std::shared_ptr<std::atomic<uint64_t>> Version() const;
  void MarkModified();
  void RecordStream(core::Stream *stream) const;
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

  // A CPU-to-CUDA transfer may leave work queued on the selected CUDA stream.
  // The host source can be released on return. Transfers to CPU return readable
  // data.
  // TODO(dcj): return shared_ptr<Tensor> instead of Tensor later
  Tensor To(Device device);
  Tensor To(DataType dtype);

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

  std::vector<std::shared_ptr<Tensor>> Split(int64_t split_size,
                                             int64_t dim = 0);
  std::vector<std::shared_ptr<Tensor>> Split(const std::vector<int64_t> &sizes,
                                             int64_t dim = 0,
                                             bool fuse_backward = false);
  std::vector<std::shared_ptr<Tensor>> Chunk(int64_t chunks, int64_t dim = 0);
  std::shared_ptr<Tensor> Gather(int dim, const std::shared_ptr<Tensor> &index);

  std::shared_ptr<Tensor> Transpose(int dim0, int dim1);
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
  std::shared_ptr<Tensor> Expand(const std::vector<int64_t> &dims);
  std::shared_ptr<Tensor> Contiguous();
  std::shared_ptr<Tensor> ContiguousCopy() const;
  bool IsContiguous() const;
  std::shared_ptr<Tensor> Flatten(int64_t start = 0, int64_t end = -1);
  std::shared_ptr<Tensor> Squeeze(int64_t dim);
  std::shared_ptr<Tensor> Unsqueeze(int64_t dim);

  // distribution
  std::shared_ptr<Tensor> Uniform(
      float from = 0.0f, float to = 1.0f,
      std::optional<std::mt19937> generator = std::nullopt);

  std::shared_ptr<Tensor> Matmul(const std::shared_ptr<Tensor> &other);
  std::shared_ptr<Tensor> Bmm(const std::shared_ptr<Tensor> &other);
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
  friend class autograd::AccumulateGrad;
  friend class autograd::Function;
  friend class core::TensorAccessGuard;

  bool CanReuseAsCudaGradient() const;

  std::shared_ptr<TensorBuffer> buffer_;
  size_t offset_ = 0;
  std::vector<int64_t> dims_;
  std::vector<int64_t> strides_;
  std::shared_ptr<TensorBuffer::ParameterVersion> parameter_version_;
  size_t num_elements_ = 0;
  DataType dtype_;
  bool is_view_ = false;

  // autograd related
 public:
  std::shared_ptr<Tensor> RequiresGrad();

  std::shared_ptr<Tensor> grad() const;
  // An installed gradient buffer must be contiguous for in-place accumulation.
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
  // FIXME(dcj): This should be a weak_ptr. The autograd graph should hold
  // a strong reference to the accumulator to manage its lifetime.
  std::shared_ptr<autograd::AccumulateGrad> grad_accumulator_ = nullptr;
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
