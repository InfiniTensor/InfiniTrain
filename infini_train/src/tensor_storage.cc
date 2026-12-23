#include <stdint.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/string_utils.h"

#include "infini_train/src/layout_dispatch.h"

#ifdef USE_CUDA
#include "infini_train/src/core/runtime/cuda/cuda_guard_impl.h"
#endif

namespace infini_train {
namespace {
// Host sources can be temporary and host destinations must be immediately
// readable. Keep the wait on the stream that actually submitted the copy.
void WaitForHostCopy(Device device, core::DeviceGuardImpl *impl,
                     core::Stream *stream) {
#ifdef USE_CUDA
  if (device.IsCUDA()) return core::cuda::SynchronizeHostCopy(device, stream);
#endif
  impl->SynchronizeStream(stream);
}

constexpr auto kMaxElements = std::numeric_limits<int64_t>::max();

// All operands have already been checked for negativity.
int64_t CheckedProduct(int64_t a, int64_t b) {
  if (b != 0 && a > kMaxElements / b) {
    throw std::overflow_error("tensor layout product overflow");
  }
  return a * b;
}

int64_t CheckedSum(int64_t a, int64_t b) {
  if (a > kMaxElements - b) {
    throw std::overflow_error("tensor layout sum overflow");
  }
  return a + b;
}

// Only the declared argument of a synchronous kernel submission may use the
// old mutable DataPtr signature without making the storage externally mutable.
thread_local const Tensor *legacy_argument = nullptr;
struct LegacyArgument {
  explicit LegacyArgument(const Tensor *tensor)
      : previous(std::exchange(legacy_argument, tensor)) {}
  ~LegacyArgument() { legacy_argument = previous; }
  const Tensor *previous;
};

}  // namespace

TensorBuffer::TensorBuffer(Device device, size_t size)
    : device_(device), size_(size) {
  if (!size) return;
  core::DeviceGuard guard(device);
  impl_ = core::GetDeviceGuardImpl(device.type());
  auto *stream = impl_->GetStream(device);
  impl_->MallocAsync(&data_, size, stream);
  if (!data_) throw std::bad_alloc();
  if (device.IsCPU()) return;
#ifdef USE_CUDA
  if (device.IsCUDA() && core::cuda::IsDefaultStream(device, stream)) {
    last_stream_ = stream;
    return;
  }
#endif
  try {
    impl_->EventCreateWithFlags(&tail_, core::EventFlag::kDisableTiming);
    impl_->EventRecord(tail_, stream);
  } catch (...) {
    if (tail_) impl_->EventDestroy(tail_);
    impl_->FreeAsync(data_, stream);
    throw;
  }
}

TensorBuffer::~TensorBuffer() {
  if (!data_) return;
  core::DeviceGuard guard(device_);
  auto *stream = impl_->GetStream(device_);
  WaitForUse(stream);
  if (tail_) impl_->EventDestroy(tail_);
  impl_->FreeAsync(data_, stream);
}

void TensorBuffer::WaitForUse(core::Stream *stream) {
  if (!data_ || device_.IsCPU()) return;
  if (!stream) stream = impl_->GetStream(device_);
  if (!tail_ && stream == last_stream_) return;
  core::DeviceGuard guard(device_);
  if (!tail_) {
    // First handoff. Never record on a borrowed stream after its scope.
    impl_->EventCreateWithFlags(&tail_, core::EventFlag::kDisableTiming);
    impl_->EventRecord(tail_, last_stream_);
    last_stream_ = nullptr;
  }
  impl_->StreamWaitEvent(stream, tail_, 0);
}

void TensorBuffer::RecordUse(core::Stream *stream) {
  if (!data_ || device_.IsCPU()) return;
  if (!stream) stream = impl_->GetStream(device_);
  if (!tail_ && stream == last_stream_) return;
  core::DeviceGuard guard(device_);
  if (!tail_) WaitForUse(stream);
  impl_->EventRecord(tail_, stream);
}

void *TensorBuffer::DataPtr() { return data_; }
const void *TensorBuffer::DataPtr() const { return data_; }
Device TensorBuffer::GetDevice() const { return device_; }
size_t TensorBuffer::Size() const { return size_; }

void Tensor::InitLayout(const std::vector<int64_t> *strides) {
  const auto width = kDataTypeToSize.at(dtype_);
  if (storage_offset_ < 0 || (strides && strides->size() != dims_.size())) {
    throw std::invalid_argument("negative offset or stride rank mismatch");
  }
  bool empty = false;
  for (size_t i = 0; i < dims_.size(); ++i) {
    if (dims_[i] < 0 || (strides && (*strides)[i] < 0)) {
      throw std::invalid_argument("negative tensor dimension or stride");
    }
    empty |= dims_[i] == 0;
  }

  int64_t expected = 1;
  strides_.resize(dims_.size());
  for (size_t i = dims_.size(); i-- > 0;) {
    strides_[i] = strides ? (*strides)[i] : expected;
    if (!empty && dims_[i] > 1 && strides_[i] != expected) {
      contiguous_ = false;
    }
    expected = CheckedProduct(expected, std::max<int64_t>(dims_[i], 1));
  }
  if (!empty && static_cast<uint64_t>(expected) > PTRDIFF_MAX / width) {
    throw std::overflow_error("tensor byte count overflow");
  }
  num_elements_ = empty ? 0 : expected;
  if (!buffer_) return;  // A fresh allocation will be exactly SizeInBytes().

  const auto capacity = buffer_->Size() / width;
  if (static_cast<uint64_t>(storage_offset_) > capacity) {
    throw std::out_of_range("tensor offset exceeds storage");
  }
  if (empty) return;

  // Prove that positive-stride axes have disjoint intervals. Broadcast
  // axes repeat an address and are read-only. Strides are in elements.
  int64_t span = num_elements_ - 1;
  if (!contiguous_) {
    std::vector<std::pair<int64_t, int64_t>> axes;
    for (size_t i = 0; i < dims_.size(); ++i) {
      if (dims_[i] == 1) continue;
      if (strides_[i] == 0) {
        overlapping_ = true;
      } else {
        axes.emplace_back(strides_[i], dims_[i]);
      }
    }
    std::sort(axes.begin(), axes.end());
    span = 0;
    for (const auto &[stride, size] : axes) {
      if (stride <= span) {
        throw std::invalid_argument("overlapping tensor strides");
      }
      span = CheckedSum(span, CheckedProduct(size - 1, stride));
    }
  }
  if (static_cast<uint64_t>(span) >= capacity - storage_offset_) {
    throw std::out_of_range("tensor span exceeds storage");
  }
}

Tensor::Tensor(const std::vector<int64_t> &dims, DataType dtype, Device device,
               bool requires_grad)
    : dims_(dims), dtype_(dtype), requires_grad_(requires_grad) {
  InitLayout();
  Allocate(device);
}

void Tensor::Allocate(Device device) {
  const auto width = kDataTypeToSize.at(dtype_);
  buffer_ = std::make_shared<TensorBuffer>(device, num_elements_ * width);
  if (reinterpret_cast<uintptr_t>(buffer_->DataPtr()) % width) {
    throw std::invalid_argument("unaligned tensor allocation");
  }
}

Tensor::Tensor(const Tensor &parent, size_t offset,
               const std::vector<int64_t> &dims)
    : buffer_(parent.buffer_),
      dims_(dims),
      dtype_(parent.dtype_),
      sequence_parallel_(parent.sequence_parallel_),
      is_expert_parallel_(parent.is_expert_parallel_) {
  const auto width = kDataTypeToSize.at(dtype_);
  if (!buffer_ || !parent.IsContiguous() || offset % width != 0) {
    throw std::invalid_argument(
        "byte window requires aligned offset and contiguous parent");
  }
  if (offset > parent.SizeInBytes()) {
    throw std::out_of_range("byte offset exceeds parent");
  }
  storage_offset_ = CheckedSum(parent.storage_offset_, offset / width);
  InitLayout();
  if (SizeInBytes() > parent.SizeInBytes() - offset) {
    throw std::out_of_range("byte window exceeds parent");
  }
}

Tensor::Tensor(const float *data, const std::vector<int64_t> &dims,
               DataType dtype, Device device)
    : dims_(dims), dtype_(dtype) {
  InitLayout();
  if (dtype != DataType::kFLOAT32 || (!data && num_elements_)) {
    throw std::invalid_argument("expected FP32 host data");
  }
  Allocate(device);
  CopyHostData(data, true);
}

Tensor::Tensor(const Tensor &other)
    : buffer_(other.buffer_),
      storage_offset_(other.storage_offset_),
      dims_(other.dims_),
      strides_(other.strides_),
      num_elements_(other.num_elements_),
      dtype_(other.dtype_),
      contiguous_(other.contiguous_),
      overlapping_(other.overlapping_),
      copied_leaf_(other.copied_leaf_ ||
                   (other.is_leaf_ && other.requires_grad_)),
      grad_(other.grad_),
      requires_grad_(other.requires_grad_),
      sequence_parallel_(other.sequence_parallel_),
      is_expert_parallel_(other.is_expert_parallel_),
      is_leaf_(other.is_leaf_),
      grad_fn_(other.grad_fn_),
      output_idx_(other.output_idx_) {}

std::shared_ptr<Tensor::Binding> Tensor::PinBinding() {
  if (!buffer_ || buffer_->in_use_) {
    throw std::logic_error("cannot save an unbound or borrowed tensor");
  }
  auto pin = identity_aliases_ ? identity_aliases_->active.lock()
                               : saved_binding_.lock();
  if (!pin) pin = std::make_shared<Binding>();
  saved_binding_ = pin;
  if (identity_aliases_) identity_aliases_->active = pin;
  return pin;
}

bool Tensor::HasActiveGradBinding() const {
  return requires_grad_ &&
         (!is_leaf_ || !IsContiguous() || !grad_accumulator_.expired() ||
          !saved_binding_.expired() || copied_leaf_ ||
          (identity_aliases_ && !identity_aliases_->active.expired()));
}

void Tensor::CheckRebind() const {
  if ((buffer_ && buffer_->in_use_) || !saved_binding_.expired() || grad_fn_ ||
      !grad_accumulator_.expired()) {
    throw std::logic_error("cannot rebind a borrowed tensor or active graph");
  }
}

// Keep enable_shared_from_this bound to its original object.
void Tensor::Swap(Tensor &other) {
  using std::swap;
  swap(buffer_, other.buffer_);
  swap(identity_aliases_, other.identity_aliases_);
  swap(storage_offset_, other.storage_offset_);
  swap(dims_, other.dims_);
  swap(strides_, other.strides_);
  swap(num_elements_, other.num_elements_);
  swap(dtype_, other.dtype_);
  swap(contiguous_, other.contiguous_);
  swap(overlapping_, other.overlapping_);
  swap(copied_leaf_, other.copied_leaf_);
  swap(grad_, other.grad_);
  swap(requires_grad_, other.requires_grad_);
  swap(sequence_parallel_, other.sequence_parallel_);
  swap(is_expert_parallel_, other.is_expert_parallel_);
  swap(is_leaf_, other.is_leaf_);
  swap(grad_fn_, other.grad_fn_);
  swap(output_idx_, other.output_idx_);
  swap(grad_accumulator_, other.grad_accumulator_);
  swap(pre_accumulate_grad_hook_, other.pre_accumulate_grad_hook_);
  swap(post_accumulate_grad_hook_, other.post_accumulate_grad_hook_);
  swap(grad_overwrite_once_, other.grad_overwrite_once_);
}

Tensor::Tensor(Tensor &&other) {
  other.CheckRebind();
  Swap(other);
}

Tensor &Tensor::operator=(const Tensor &other) {
  if (this != &other) {
    CheckRebind();
    Tensor copy(other);
    Swap(copy);
  }
  return *this;
}

Tensor &Tensor::operator=(Tensor &&other) {
  if (this != &other) {
    CheckRebind();
    Tensor moved(std::move(other));
    Swap(moved);
  }
  return *this;
}

std::shared_ptr<Tensor> Tensor::MakeAlias(const std::vector<int64_t> &dims,
                                          const std::vector<int64_t> &strides,
                                          int64_t offset) const {
  if (!buffer_) throw std::logic_error("unbound tensor");
  auto alias = std::make_shared<Tensor>();
  alias->buffer_ = buffer_;
  alias->storage_offset_ = offset;
  alias->dims_ = dims;
  alias->dtype_ = dtype_;
  alias->sequence_parallel_ = sequence_parallel_;
  alias->is_expert_parallel_ = is_expert_parallel_;
  alias->InitLayout(&strides);
  return alias;
}

// Slice and axis permutations preserve the scalar representation. Other
// view families still require their own forward and backward dtype checks.
void Tensor::CheckViewLayout() const {
  const auto device = GetDevice();
  if (!(device.IsCPU() ||
        (device.IsCUDA() && Dims().size() <= kMaxCudaLayoutRank)))
    throw std::invalid_argument("unsupported shared view layout");
  if (requires_grad_ && !IsFloatingPointDType(dtype_))
    throw std::invalid_argument(
        "shared view gradients require floating inputs");
}

void Tensor::CheckViewInput() const {
  CheckViewLayout();
  if (!IsFloatingPointDType(Dtype()))
    throw std::invalid_argument("shared view requires floating inputs");
}

void Tensor::CheckReshapeInput(size_t rank) const {
  if (IsContiguous()) return;
  CheckViewInput();
  if (GetDevice().IsCUDA() && rank > kMaxCudaLayoutRank)
    throw std::invalid_argument("unsupported CUDA reshape rank");
}

namespace {
void InferShape(std::vector<int64_t> &dims, int64_t elements, const char *op) {
  const auto invalid = [&](const char *reason) {
    return std::invalid_argument(
        std::string(op) + " " + utils::DimsToString(dims) + " for " +
        std::to_string(elements) + " elements: " + reason);
  };
  auto inferred = dims.end();
  int64_t known = 1;
  for (auto it = dims.begin(); it != dims.end(); ++it) {
    if (*it == -1) {
      if (inferred != dims.end())
        throw invalid("only one dimension can be inferred");
      inferred = it;
    } else {
      if (*it < 0) throw invalid("invalid negative dimension");
      known = CheckedProduct(known, *it);
    }
  }
  if (inferred == dims.end() || (!known && elements)) {
    if (known != elements) throw invalid("element count mismatch");
    return;
  }
  if (!known) throw invalid("ambiguous inferred dimension with zero product");
  if (elements % known) throw invalid("element count is not divisible");
  *inferred = elements / known;
}

// Match each maximal constant-step run of source coordinates to whole
// target axes. A target axis spanning two runs would need two strides.
std::optional<std::vector<int64_t>> ViewStrides(
    const Tensor &input, const std::vector<int64_t> &dims) {
  const auto &sizes = input.Dims();
  const auto &strides = input.Strides();
  std::vector<int64_t> result(dims.size());
  size_t dst = dims.size();
  for (size_t src = sizes.size(); src > 0;) {
    --src;
    if (sizes[src] == 1) continue;
    const auto step = strides[src];
    auto count = sizes[src];
    while (src > 0) {
      if (sizes[src - 1] != 1 &&
          strides[src - 1] != CheckedProduct(count, step))
        break;
      --src;
      count = CheckedProduct(count, sizes[src]);
    }

    int64_t matched = 1;
    while (matched < count) {
      if (!dst) return std::nullopt;
      --dst;
      if (dims[dst] == 1) continue;
      result[dst] = CheckedProduct(matched, step);
      matched = CheckedProduct(matched, dims[dst]);
    }
    if (matched != count) return std::nullopt;
  }

  // A singleton has no observable step. Use the stride of inserting
  // that axis with Unsqueeze, including between distinct source runs.
  for (size_t i = dims.size(); i-- > 0;) {
    if (dims[i] == 1) {
      result[i] =
          i + 1 == dims.size() ? 1 : CheckedProduct(result[i + 1], dims[i + 1]);
    }
  }
  return result;
}
}  // namespace

std::shared_ptr<Tensor> Tensor::ReshapeLayout(
    const std::shared_ptr<Tensor> &input, std::vector<int64_t> dims,
    bool allow_copy, bool backward) {
  InferShape(dims, input->NumElements(), allow_copy ? "Reshape" : "View");
  // Inverse permutations can return a strided gradient in any floating
  // dtype. Restoring its shape only moves elements, without arithmetic.
  if (backward && !input->IsContiguous())
    input->CheckViewLayout();
  else
    input->CheckReshapeInput(dims.size());
  if (dims == input->Dims()) return input->Detach();

  const auto device = input->GetDevice();
  if (!input->IsContiguous()) {
    // A dense high-rank leaf can have a lower-rank view. Pack its gradient
    // at the supported source rank before restoring the dense shape.
    if (!device.IsCUDA() || dims.size() <= kMaxCudaLayoutRank) {
      if (auto strides = ViewStrides(*input, dims))
        return input->MakeAlias(dims, *strides, input->StorageOffset());
    }
    if (!allow_copy)
      throw std::invalid_argument(
          "View " + utils::DimsToString(dims) + " is incompatible with shape " +
          utils::DimsToString(input->Dims()) + " and strides " +
          utils::DimsToString(input->Strides()) +
          ". Use Reshape to allow copying.");
    auto packed = input->CopyLogical(backward, "Reshape");
    return std::make_shared<Tensor>(*packed, 0, dims);
  }

  // Dense windows already start at the correct offset. The byte-window
  // kernels also supply canonical strides for a changed empty shape.
  auto &dispatcher = Dispatcher::Instance();
  if (backward)
    return dispatcher.Call<std::shared_ptr<Tensor>>(
        {device.type(), "NoOpBackward"}, dims, input);
  return dispatcher.Call<std::shared_ptr<Tensor>>(
      {device.type(), "NoOpForward"}, input, dims);
}

class Tensor::ExpandView final : public autograd::Function {
 public:
  explicit ExpandView(const std::vector<int64_t> &sizes, bool repeat = false)
      : Function("Expand", StrideSupport::kSharedViews, AutocastGrad::kFloat32),
        sizes_(sizes),
        repeat_(repeat) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    const auto &input = inputs.front();
    input->CheckViewInput();
    input_dims_ = input->Dims();
    const auto rank = sizes_.size();
    if (rank < input_dims_.size() ||
        (input->GetDevice().IsCUDA() && rank > kMaxCudaLayoutRank))
      throw std::invalid_argument("unsupported Expand rank");
    const auto leading = rank - input_dims_.size();
    auto dims = sizes_;
    std::vector<int64_t> strides(rank, 0);
    for (size_t i = rank; i-- > 0;) {
      const bool added = i < leading;
      const auto size = added ? 1 : input_dims_[i - leading];
      if (!added && dims[i] == -1) dims[i] = size;
      if (dims[i] < 0 || (size != 1 && dims[i] != size))
        throw std::invalid_argument("invalid Expand size at axis " +
                                    std::to_string(i));
      if (dims[i] != size) continue;
      if (!added)
        strides[i] = input->Strides()[i - leading];
      else if (i + 1 < rank)
        strides[i] = CheckedProduct(dims[i + 1], strides[i + 1]);
    }
    return {input->MakeAlias(dims, strides, input->StorageOffset())};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &outputs) override {
    const auto &dy = outputs.front();
    if (!dy->NumElements()) {
      auto grad =
          std::make_shared<Tensor>(input_dims_, dy->Dtype(), dy->GetDevice());
      grad->Fill(0.f);
      return {grad};
    }

    // Group this node's repetitions last, preserving the logical order
    // of both groups. An inherited zero stride is not a new expansion.
    const auto &dims = dy->Dims();
    const auto leading = dims.size() - input_dims_.size();
    std::vector<int64_t> order, reduced;
    int64_t repeats = 1;
    for (size_t i = 0; i < dims.size(); ++i) {
      if (i < leading || dims[i] != input_dims_[i - leading]) {
        reduced.push_back(i);
        repeats *= dims[i];
      } else {
        order.push_back(i);
      }
    }
    if (repeats == 1) return {ReshapeLayout(dy, input_dims_, true, true)};
    // Repeating a singleton axis is equivalent to RepeatInterleave.
    // Preserve its FP32 addition order, including for transposed K/V seeds.
    if (repeat_ && dy->GetDevice().IsCUDA() &&
        dy->Dtype() == DataType::kFLOAT32) {
      LayoutPlan plan("Expand", true);
      plan.PlanLayout({{*dy, LayoutRole::kRead}}, "RepeatInterleaveBackward");
      if (dy->NumElements() > INT32_MAX) plan.Reject("kernel_size_limit");
      auto dense = plan.PrepareRead(dy, 0);
      LayoutRead read(*dense);
      auto grad = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {dy->GetDevice().type(), plan.Kernel()}, dense, input_dims_,
          reduced.front());
      plan.Output(*grad);
      return {grad};
    }
    order.insert(order.end(), reduced.begin(), reduced.end());
    auto grouped = dy->PermuteAlias(order, false);
    LayoutPlan plan("Expand", true);
    // A long FP32 fold can discard every small contribution after a large
    // term. Widen only the expansion reduction, not unrelated Sum calls.
    const bool widen = !repeat_ && dy->Dtype() == DataType::kFLOAT32;
    plan.PlanLayout({{*grouped, LayoutRole::kRead}},
                    widen ? "ExpandSumForward" : "SumForward");
    if (dy->NumElements() > INT32_MAX) plan.Reject("kernel_size_limit");
    // CPU Sum is only valid on a dense last axis. Pack at most once
    // even when several nonadjacent axes were expanded.
    auto dense = plan.PrepareRead(grouped, 0);
    const auto rows = static_cast<int64_t>(dy->NumElements()) / repeats;
    auto matrix = ReshapeLayout(dense, {rows, repeats}, false, true);
    LayoutRead read(*matrix);
    auto sums =
        Dispatcher::Instance()
            .GetKernel({dy->GetDevice().type(), plan.Kernel()})
            .Call<std::shared_ptr<Tensor>, const std::shared_ptr<Tensor> &,
                  int64_t, bool>(matrix, 1, false);
    plan.Output(*sums);
    return {ReshapeLayout(sums, input_dims_, false, true)};
  }

 private:
  const std::vector<int64_t> sizes_;
  const bool repeat_;
  std::vector<int64_t> input_dims_;
};

std::shared_ptr<Tensor> Tensor::ExpandAsRepeat(int64_t dim, int64_t repeats) {
  if (!CurrentLayoutOptions().shared_views)
    throw std::logic_error("ExpandAsRepeat requires shared views");
  auto sizes = Dims();
  if (dim < 0 || static_cast<size_t>(dim) >= sizes.size() || sizes[dim] != 1 ||
      repeats < 0)
    throw std::invalid_argument(
        "expected a singleton axis and nonnegative repeat count");
  sizes[dim] = repeats;
  return std::make_shared<ExpandView>(sizes, true)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Expand(const std::vector<int64_t> &sizes) {
  if (!CurrentLayoutOptions().shared_views)
    throw std::logic_error("Expand requires shared views");
  return std::make_shared<ExpandView>(sizes)->Apply({shared_from_this()})[0];
}

class Tensor::SingletonAxis final : public autograd::Function {
 public:
  SingletonAxis(int64_t dim, bool insert)
      : Function(insert ? "Unsqueeze" : "Squeeze", StrideSupport::kSharedViews,
                 AutocastGrad::kFloat32),
        dim_(dim),
        insert_(insert) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    const auto &input = inputs.front();
    input_dims_ = input->Dims();
    auto dims = input_dims_;
    auto strides = input->Strides();
    if (insert_) {
      const auto rank = static_cast<int64_t>(dims.size()) + 1;
      if (dim_ < -rank || dim_ >= rank)
        throw std::out_of_range("Unsqueeze axis out of range");
      const auto axis = dim_ < 0 ? dim_ + rank : dim_;
      const auto stride =
          axis == rank - 1 ? 1 : CheckedProduct(strides[axis], dims[axis]);
      dims.insert(dims.begin() + axis, 1);
      strides.insert(strides.begin() + axis, stride);
    } else {
      const auto axis = input->NormalizeAxis(dim_);
      if (dims[axis] != 1)
        throw std::invalid_argument("Squeeze requires a singleton dimension");
      dims.erase(dims.begin() + axis);
      strides.erase(strides.begin() + axis);
    }
    input->CheckReshapeInput(dims.size());
    return {input->MakeAlias(dims, strides, input->StorageOffset())};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &outputs) override {
    return {ReshapeLayout(outputs.front(), input_dims_, /*allow_copy=*/true,
                          /*backward=*/true)};
  }

 private:
  const int64_t dim_;
  const bool insert_;
  std::vector<int64_t> input_dims_;
};

std::shared_ptr<Tensor> Tensor::Squeeze(int64_t dim) {
  return std::make_shared<SingletonAxis>(dim, /*insert=*/false)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Unsqueeze(int64_t dim) {
  return std::make_shared<SingletonAxis>(dim, /*insert=*/true)
      ->Apply({shared_from_this()})[0];
}

// Slice has checked the logical intervals and normalized their endpoints.
std::shared_ptr<Tensor> Tensor::SliceAlias(
    const std::vector<int64_t> &starts, const std::vector<int64_t> &sizes,
    const std::vector<int64_t> &steps) const {
  CheckViewLayout();
  auto strides = strides_;
  auto offset = storage_offset_;
  for (size_t d = 0; d < sizes.size(); ++d) {
    offset = CheckedSum(offset, CheckedProduct(starts[d], strides_[d]));
    strides[d] = CheckedProduct(strides_[d], steps[d]);
  }
  // Multiple valid starts can combine past the end of an empty view.
  // Keep representable offsets, including one-past, without forming a pointer.
  if (std::find(sizes.begin(), sizes.end(), 0) != sizes.end()) {
    const auto capacity = buffer_->Size() / kDataTypeToSize.at(dtype_);
    offset = std::min(offset, static_cast<int64_t>(capacity));
  }
  return MakeAlias(sizes, strides, offset);
}

std::shared_ptr<Tensor> Tensor::PermuteAlias(const std::vector<int64_t> &order,
                                             bool inverse) const {
  CheckViewLayout();
  if (order.size() != dims_.size())
    throw std::invalid_argument("Permute rank mismatch");
  std::vector<int64_t> sizes(order.size()), strides(order.size());
  std::vector<bool> seen(order.size());
  for (size_t i = 0; i < order.size(); ++i) {
    const auto axis = static_cast<size_t>(NormalizeAxis(order[i]));
    if (seen[axis]) throw std::invalid_argument("duplicate Permute axis");
    seen[axis] = true;
    // Forward axis i comes from axis order[i]. Backward sends it back.
    const auto from = inverse ? i : axis;
    const auto to = inverse ? axis : i;
    sizes[to] = dims_[from];
    strides[to] = strides_[from];
  }
  return MakeAlias(sizes, strides, storage_offset_);
}

std::shared_ptr<Tensor> Tensor::TransposeAlias(int64_t dim0,
                                               int64_t dim1) const {
  CheckViewLayout();
  dim0 = NormalizeAxis(dim0);
  dim1 = NormalizeAxis(dim1);
  auto sizes = dims_;
  auto strides = strides_;
  std::swap(sizes[dim0], sizes[dim1]);
  std::swap(strides[dim0], strides[dim1]);
  return MakeAlias(sizes, strides, storage_offset_);
}

std::shared_ptr<Tensor> Tensor::Detach() const {
  return MakeAlias(dims_, strides_, storage_offset_);
}

void Tensor::SetData(const Tensor &parent, size_t offset, bool preserve_data) {
  CheckRebind();
  if (parent.GetDevice() != GetDevice() || parent.Dtype() != Dtype()) {
    throw std::invalid_argument("SetData device or dtype mismatch");
  }
  Tensor window(parent, offset, dims_);
  if (window.buffer_->in_use_) throw std::logic_error("borrowed target buffer");
  if (preserve_data) window.CopyFrom(*this);
  if (buffer_ != window.buffer_) identity_aliases_.reset();
  buffer_ = std::move(window.buffer_);
  strides_ = std::move(window.strides_);
  storage_offset_ = window.storage_offset_;
  contiguous_ = true;
  overlapping_ = false;
}

Device Tensor::GetDevice() const {
  if (!buffer_) throw std::logic_error("unbound tensor");
  return buffer_->GetDevice();
}

void *Tensor::LogicalStart() const {
  if (!buffer_) throw std::logic_error("unbound tensor");
  if (!num_elements_) return nullptr;
  if (!storage_offset_) return buffer_->DataPtr();
  return static_cast<uint8_t *>(buffer_->DataPtr()) +
         storage_offset_ * kDataTypeToSize.at(dtype_);
}

const void *Tensor::DataPtr() const {
  if (!IsContiguous()) {
    LayoutPlan plan("DataPtr");
    plan.PlanLayout({{*this, LayoutRole::kUnknown}}, nullptr);
  }
  if (buffer_ && buffer_->in_use_ && legacy_argument != this &&
      !LayoutRead::Contains(this)) {
    throw std::logic_error("storage already borrowed");
  }
  return LogicalStart();
}

void *Tensor::DataPtr() {
  auto *data = const_cast<void *>(std::as_const(*this).DataPtr());
  if (data && legacy_argument != this && !LayoutRead::Contains(this))
    buffer_->externally_mutable_ = true;
  return data;
}

bool IsLegacyArgument(const Tensor *tensor) {
  return tensor && legacy_argument == tensor;
}

CollectiveWrites::CollectiveWrites(core::Stream *stream) : stream_(stream) {}

CollectiveWrites::~CollectiveWrites() {
  for (auto &buffer : buffers_) buffer->Release(stream_);
}

void *CollectiveWrites::CollectiveWritePtr(Tensor &tensor) {
  if (!tensor.IsContiguous())
    throw std::logic_error("noncontiguous collective output");
  auto *data = tensor.LogicalStart();
  if (!data) return nullptr;

  // Several receive windows may belong to one gradient bucket.
  auto &buffer = tensor.buffer_;
  if (std::find(buffers_.begin(), buffers_.end(), buffer) == buffers_.end()) {
    buffers_.push_back(buffer);
    try {
      buffer->Acquire(stream_);
    } catch (...) {
      buffers_.pop_back();
      throw;
    }
  }
  if (buffer->version_ == UINT64_MAX)
    throw std::overflow_error("tensor version overflow");
  ++buffer->version_;
  return data;
}

size_t Tensor::SizeInBytes() const {
  return kDataTypeToSize.at(dtype_) * num_elements_;
}

const std::vector<int64_t> &Tensor::Dims() const { return dims_; }
const std::vector<int64_t> &Tensor::Strides() const { return strides_; }
int64_t Tensor::StorageOffset() const { return storage_offset_; }
size_t Tensor::RelativeByteOffset(size_t elements) const {
  if (!buffer_ || !contiguous_)
    throw std::logic_error("byte offset requires a contiguous parent");
  if (elements > num_elements_)
    throw std::out_of_range("element offset exceeds parent");
  // The full logical byte count was checked in InitLayout.
  return elements * kDataTypeToSize.at(dtype_);
}

size_t Tensor::NumElements() const { return num_elements_; }
DataType Tensor::Dtype() const { return dtype_; }
bool Tensor::IsContiguous() const { return contiguous_; }
bool Tensor::is_contiguous() const { return IsContiguous(); }

bool Tensor::SharesStorageWith(const Tensor &other) const {
  return buffer_ && buffer_ == other.buffer_;
}

uint64_t Tensor::StorageVersion() const {
  if (!buffer_) throw std::logic_error("unbound tensor");
  return buffer_->version_;
}

bool Tensor::HasExternalWriter() const {
  return buffer_ && buffer_->externally_mutable_;
}

TensorAccess::TensorAccess(const Tensor &tensor, bool write,
                           bool include_layout)
    : device(tensor.GetDevice()),
      dtype(tensor.dtype_),
      dims(include_layout ? tensor.dims_ : std::vector<int64_t>{}),
      strides(include_layout ? tensor.strides_ : std::vector<int64_t>{}),
      data(tensor.LogicalStart()),
      buffer_(tensor.buffer_),
      write_(write) {
  if (write && tensor.NumElements() && autograd::GradMode::IsEnabled() &&
      tensor.HasActiveGradBinding())
    throw std::logic_error("cannot write an active autograd tensor");
  if (write && tensor.overlapping_) throw std::logic_error("overlapping write");
  buffer_->Acquire();
}

void TensorBuffer::Acquire(core::Stream *stream) {
  if (in_use_.exchange(true))
    throw std::logic_error("storage already borrowed");
  try {
    WaitForUse(stream);
  } catch (...) {
    in_use_ = false;
    throw;
  }
}

void TensorBuffer::Release(core::Stream *stream) {
  RecordUse(stream);
  in_use_ = false;
}

TensorAccess::~TensorAccess() { buffer_->Release(); }

void *TensorAccess::MutableDataPtr() {
  if (!write_) throw std::logic_error("read-only tensor access");
  if (data && !committed_) {
    if (buffer_->version_ == UINT64_MAX)
      throw std::overflow_error("tensor version overflow");
    ++buffer_->version_;
    committed_ = true;
  }
  return const_cast<void *>(data);
}

TensorAccess Tensor::ReadLayout() const {
  return TensorAccess(*this, false, true);
}
TensorAccess Tensor::BeginWrite() { return TensorAccess(*this, true, true); }

TensorAccess Tensor::BeginDenseWrite() {
  if (!IsContiguous()) throw std::logic_error("expected a dense output");
  return TensorAccess(*this, true, false);
}

void PlanFill(LayoutPlan &plan, const Tensor &target) {
  plan.PlanLayout({{target, LayoutRole::kWrite}}, "Fill", "FillStrided",
                  /*allow_legacy=*/true);
  const auto device = target.GetDevice();
  if (target.Dtype() == DataType::kBOOL ||
      (device.IsPrivateUse1() && target.Dtype() != DataType::kFLOAT32))
    plan.Reject("unsupported_dtype");
  if (!target.NumElements()) plan.Empty();
  if (device.IsCUDA() && !target.IsContiguous() &&
      target.Dims().size() > kMaxCudaLayoutRank)
    plan.Reject("unsupported_layout");
  if (device.IsCUDA() && target.NumElements() > INT32_MAX - 255)
    plan.Reject("kernel_size_limit");
}

void Tensor::Fill(Scalar value) {
  LayoutPlan plan("Fill");
  PlanFill(plan, *this);
  if (!num_elements_) return;
  const auto device = GetDevice();
  core::DeviceGuard guard(device);
  auto kernel =
      Dispatcher::Instance().GetKernel({device.type(), plan.Kernel()});
  if (plan.Direct() && !IsContiguous()) {
    kernel.Call<void, Tensor &, Scalar>(*this, value);
    return;
  }
  // A full overwrite never gathers the old contents. The compact ABI
  // takes a shared handle, even for a Tensor returned by value.
  auto target = IsContiguous()
                    ? weak_from_this().lock()
                    : std::make_shared<Tensor>(dims_, dtype_, device);
  if (!target) target = Detach();
  {
    TensorAccess write(*target, true, false);
    LegacyArgument legacy(target.get());
    write.MutableDataPtr();
    kernel.Call<void>(target, value);
  }
  if (IsContiguous()) return;
  plan.WriteBack(*this, *target, 0);
}

void PlanGradientUpdate(LayoutPlan &plan,
                        const std::shared_ptr<Tensor> &gradient,
                        const std::shared_ptr<Tensor> &target) {
  if (gradient) {
    plan.PlanLayout(
        {{*gradient, LayoutRole::kRead}, {*target, LayoutRole::kReadWrite}},
        "AccumulateGrad");
    if (gradient->Dims() != target->Dims() ||
        gradient->Dtype() != target->Dtype())
      plan.Reject("shape_or_dtype_mismatch");
  } else {
    // SGD still validates skipped parameters during batch preflight.
    plan.PlanLayout({{*target, LayoutRole::kReadWrite}}, "AccumulateGrad");
  }
  const auto device = target->GetDevice();
  if (device.IsPrivateUse1() || !IsFloatingPointDType(target->Dtype()))
    plan.Reject("unsupported_dtype");
  if (device.IsCUDA() && target->NumElements() > INT32_MAX)
    plan.Reject("kernel_size_limit");
}

void AccumulateGradient(const std::shared_ptr<Tensor> &gradient, float rate,
                        const std::shared_ptr<Tensor> &target) {
  LayoutPlan plan("AccumulateGrad", true);
  PlanGradientUpdate(plan, gradient, target);
  if (!gradient || !target->NumElements()) return;
  const auto device = target->GetDevice();
  core::DeviceGuard guard(device);
  auto input = plan.PrepareRead(gradient, 0);
  auto result = plan.PrepareRead(target, 1);
  {
    LayoutRead read(*input);
    auto write = result->BeginWrite();
    LegacyArgument legacy(result.get());
    auto kernel =
        Dispatcher::Instance().GetKernel({device.type(), plan.Kernel()});
    write.MutableDataPtr();
    kernel.Call<void, const std::shared_ptr<Tensor> &, float,
                const std::shared_ptr<Tensor> &>(input, rate, result);
  }
  plan.WriteBack(*target, *result, 1);
}

void ScaleGradient(const std::shared_ptr<Tensor> &target, float scale) {
  if (!target || !target->NumElements() || scale == 1.f) return;
  const auto device = target->GetDevice();
  core::DeviceGuard guard(device);
  auto kernel =
      Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
  auto write = target->BeginWrite();
  LegacyArgument legacy(target.get());
  write.MutableDataPtr();
  kernel.Call<void, const std::shared_ptr<Tensor> &, float,
              const std::shared_ptr<Tensor> &>(target, scale - 1.f, target);
}

void Tensor::CopyHostData(const void *data, bool initializing) {
  const auto device = GetDevice();
  if (!num_elements_) return;
  if (!data || !IsContiguous()) {
    throw std::invalid_argument(
        "host copy requires data and contiguous target");
  }
  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto *stream = impl->GetStream(device);
  TensorAccess write(*this, /*write=*/true, /*include_layout=*/false);
  if (device.IsCPU() && !initializing) {
    if (data != write.data)
      std::memmove(write.MutableDataPtr(), data, SizeInBytes());
    return;
  }
  auto *dst = initializing ? LogicalStart() : write.MutableDataPtr();
  impl->MemcpyAsync(
      dst, data, SizeInBytes(),
      device.IsCPU() ? core::MemcpyKind::kD2D : core::MemcpyKind::kH2D, stream);
  // The host source may be a temporary vector owned by the caller.
  if (!device.IsCPU()) WaitForHostCopy(device, impl, stream);
}

void Tensor::CopyFromHost(const void *data, size_t bytes) {
  if (bytes != SizeInBytes())
    throw std::invalid_argument("host byte count mismatch");
  CopyHostData(data, false);
}

namespace {
// Both pointers already include the offset. Exactly one side is dense.
void CopyLayout(const TensorAccess &layout, void *dst, const void *src,
                size_t count, bool scatter) {
  if (!layout.device.IsCPU()) {
    Dispatcher::Instance()
        .GetKernel(
            {layout.device.type(), scatter ? "LayoutScatter" : "LayoutGather"})
        .Call<void, const TensorAccess &, void *, const void *>(layout, dst,
                                                                src);
    return;
  }
  const auto width = kDataTypeToSize.at(layout.dtype);
  for (size_t i = 0; i < count; ++i) {
    const auto offset = LayoutOffset(i, layout.dims, layout.strides);
    std::memcpy(
        static_cast<uint8_t *>(dst) + (scatter ? offset : i) * width,
        static_cast<const uint8_t *>(src) + (scatter ? i : offset) * width,
        width);
  }
}
}  // namespace

// Single prevalidated transfer. This never invokes a public operation or
// replans. Aliasing is only allowed for disjoint dense windows.
void Tensor::Transfer(const Tensor &src, bool initializing, LayoutPlan &plan,
                      size_t argument, CopyKind kind) {
  const auto src_device = src.GetDevice();
  const auto dst_device = GetDevice();
  const auto device = dst_device.IsCPU() ? src_device : dst_device;
  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto *stream = impl->GetStream(device);
  TensorAccess write(*this, true, !IsContiguous());
  const auto destination = [&]() {
    return initializing ? LogicalStart() : write.MutableDataPtr();
  };
  if (SharesStorageWith(src)) {
    impl->MemcpyAsync(destination(), src.LogicalStart(), SizeInBytes(),
                      core::MemcpyKind::kD2D, stream);
  } else {
    TensorAccess read(src, false, !src.IsContiguous());
    if (!src.IsContiguous()) {
      CopyLayout(read, destination(), read.data, num_elements_, false);
    } else if (!IsContiguous()) {
      CopyLayout(write, destination(), read.data, num_elements_, true);
    } else {
      const auto direction = src_device == dst_device ? core::MemcpyKind::kD2D
                             : dst_device.IsCPU()     ? core::MemcpyKind::kD2H
                                                      : core::MemcpyKind::kH2D;
      impl->MemcpyAsync(destination(), read.data, SizeInBytes(), direction,
                        stream);
      if (direction != core::MemcpyKind::kD2D)
        WaitForHostCopy(device, impl, stream);
    }
  }
  plan.Copied(kind, argument, src, *this);
}

void Tensor::CopyData(const Tensor &src, bool initializing, LayoutPlan &plan) {
  if (!plan.PlanCopy(src, *this, initializing)) return;

  const auto dst_device = GetDevice();
  const auto src_device = src.GetDevice();
  const bool snapshot = SharesStorageWith(src) && !plan.Direct();
  const Tensor *input = &src;
  std::optional<Tensor> packed, host, local;
  if (snapshot ||
      (!src.IsContiguous() && (!IsContiguous() || src_device != dst_device))) {
    packed.emplace(dims_, dtype_, src_device);
    packed->Transfer(src, true, plan, 0,
                     snapshot ? CopyKind::kSnapshot : CopyKind::kGather);
    input = &*packed;
  }
  if (!src_device.IsCPU() && !dst_device.IsCPU() && src_device != dst_device) {
    host.emplace(dims_, dtype_, Device());
    host->Transfer(*input, true, plan, 0, CopyKind::kTransfer);
    input = &*host;
  }
  if (!IsContiguous() && input->GetDevice() != dst_device) {
    local.emplace(dims_, dtype_, dst_device);
    local->Transfer(*input, true, plan, 0, CopyKind::kTransfer);
    input = &*local;
  }
  if (!IsContiguous()) {
    Transfer(*input, initializing, plan, 1, CopyKind::kScatter);
  } else {
    Transfer(*input, initializing, plan, 0,
             input->IsContiguous() ? CopyKind::kTransfer : CopyKind::kGather);
  }
}

void Tensor::CopyFrom(const Tensor &src) {
  LayoutPlan plan("CopyFrom");
  CopyData(src, false, plan);
}
void Tensor::CopyFrom(const std::shared_ptr<Tensor> &src) { CopyFrom(*src); }

class Tensor::ContiguousCopy final : public autograd::Function {
 public:
  ContiguousCopy()
      : Function("ContiguousCopy", StrideSupport::kAlways,
                 AutocastGrad::kFloat32) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    return {inputs.front()->CopyLogical(false)};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override {
    // Identity in logical coordinates. Do not hand a borrowed seed to an
    // accumulator that may update its first incoming contribution in place.
    return {grad_outputs.front()->CopyLogical(true)};
  }
};

std::shared_ptr<Tensor> Tensor::CopyLogical(bool backward,
                                            const char *op) const {
  auto result = std::make_shared<Tensor>(dims_, dtype_, GetDevice());
  LayoutPlan plan(op, backward);
  result->CopyData(*this, true, plan);
  result->sequence_parallel_ = sequence_parallel_;
  result->is_expert_parallel_ = is_expert_parallel_;
  return result;
}

std::shared_ptr<Tensor> Tensor::Contiguous() {
  auto self = weak_from_this().lock();
  if (!self || !buffer_)
    throw std::logic_error("Contiguous requires a shared tensor");
  if (IsContiguous()) return self;
  return std::make_shared<ContiguousCopy>()->Apply({self})[0];
}

std::shared_ptr<Tensor> Tensor::contiguous() { return Contiguous(); }

}  // namespace infini_train
