#include "infini_train/include/dispatcher.h"

#include <algorithm>
#include <iterator>
#include <mutex>
#include <sstream>
#include <string_view>
#include <unordered_map>

#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/tensor_view_options.h"

#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif

namespace infini_train {
namespace {

struct FeedbackLog {
  std::mutex mutex;
  std::vector<StrideFeedback> entries;
};

FeedbackLog &Feedback() {
  static FeedbackLog log;
  return log;
}

std::string LayoutString(const std::vector<int64_t> &values) {
  std::ostringstream text;
  text << '[';
  for (size_t index = 0; index < values.size(); ++index) {
    if (index != 0) {
      text << ',';
    }
    text << values[index];
  }
  text << ']';
  return text.str();
}

core::TensorAccessMode DefaultOperandAccess(std::string_view name,
                                            size_t index) {
  using core::TensorAccessMode;
  if (name == "Fill" && index == 0) {
    return TensorAccessMode::kWrite;
  }
  if ((name == "AccumulateGrad" && index == 2) ||
      (name == "AdamAccumulateGrad" && index >= 1 && index <= 3)) {
    return TensorAccessMode::kReadWrite;
  }
  return TensorAccessMode::kRead;
}

}  // namespace

std::vector<StrideFeedback> GetStrideFeedback() {
  auto &log = Feedback();
  std::lock_guard lock(log.mutex);
  return log.entries;
}

bool ForceContiguousInputs() { return view_options::ForceContiguous(); }

void RecordStrideFeedback(const std::string &kernel, size_t operand,
                          const Tensor &tensor, StridePath path,
                          const char *reason) {
  if (!view_options::StrideFeedback()) {
    return;
  }
  auto &log = Feedback();
  std::lock_guard lock(log.mutex);
  const auto device = tensor.GetDevice().type();
  auto entry = std::find_if(
      log.entries.begin(), log.entries.end(), [&](const StrideFeedback &item) {
        return item.kernel == kernel && item.operand == operand &&
               item.device == device && item.path == path &&
               item.reason == reason;
      });
  if (entry == log.entries.end()) {
    StrideFeedback item{kernel, reason, device, operand, path};
    item.dtype = kDataTypeToDesc.at(tensor.Dtype());
    item.sizes = tensor.Dims();
    item.strides = tensor.Strides();
    item.storage_offset = tensor.StorageOffset();
    log.entries.push_back(std::move(item));
    entry = std::prev(log.entries.end());
  }
  ++entry->count;
  if (path == StridePath::kMaterialized) {
    entry->materialized_bytes += tensor.SizeInBytes();
  }
  if ((entry->count & (entry->count - 1)) == 0) {
    LOG(INFO) << "Stride " << kernel << " operand=" << operand
              << " device=" << static_cast<int>(device)
              << " sample_dtype=" << entry->dtype
              << " sample_sizes=" << LayoutString(entry->sizes)
              << " sample_strides=" << LayoutString(entry->strides)
              << " sample_storage_offset=" << entry->storage_offset
              << " path=" << static_cast<int>(path) << " reason=" << reason
              << " count=" << entry->count
              << " materialized_bytes=" << entry->materialized_bytes;
  }
}

core::TensorAccessMode KernelFunction::OperandAccess(size_t index) const {
  return index < accesses_.size() ? accesses_[index]
                                  : DefaultOperandAccess(name_, index);
}

KernelFunction::TensorPtr KernelFunction::PrepareTensor(
    const TensorPtr &tensor, size_t index, bool returns_value) const {
  if (!tensor || name_ == "Broadcast") {
    return tensor;
  }
  if (tensor->IsContiguous()) {
    if (view_options::StrideFeedback()) {
      RecordStrideFeedback(name_, index, *tensor, StridePath::kContiguous,
                           "contiguous operand");
    }
    return tensor;
  }
  const bool force = ForceContiguousInputs();
  const auto layout =
      index < layouts_.size() ? layouts_[index] : OperandLayout::kContiguous;
  // The CUDA pointwise kernels use fixed-size indexing metadata.
  const bool rank_supported =
      device_ != Device::DeviceType::kCUDA || tensor->Dims().size() <= 8;
  if (OperandAccess(index) != core::TensorAccessMode::kRead) {
    if (layout == OperandLayout::kStrided && rank_supported) {
      return tensor;
    }
    RecordStrideFeedback(name_, index, *tensor, StridePath::kRejected,
                         "destination cannot be replaced by a temporary");
    LOG(FATAL) << name_ << " requires a supported destination layout";
  }
  const bool reads_tensor =
      returns_value || (index == 0 && (name_ == "AccumulateGrad" ||
                                       name_ == "AdamAccumulateGrad"));
  if (!reads_tensor) {
    return tensor;
  }
  if (layout == OperandLayout::kStridedFloat32) {
    CHECK(tensor->Dtype() == DataType::kFLOAT32)
        << name_ << " requires FP32 for strided CPU input";
  }
  if (!force && (layout == OperandLayout::kGemm ||
                 (layout == OperandLayout::kTypePromotion && rank_supported))) {
    return tensor;
  }
  if (!force && rank_supported &&
      (layout == OperandLayout::kStrided ||
       layout == OperandLayout::kStridedFloat32)) {
    RecordStrideFeedback(name_, index, *tensor, StridePath::kDirect,
                         "kernel accepts strides");
    return tensor;
  }
  RecordStrideFeedback(
      name_, index, *tensor, StridePath::kMaterialized,
      force ? "forced contiguous" : "kernel requires contiguous input");
  return tensor->ContiguousCopy();
}

KernelFunction::TensorList KernelFunction::PrepareTensors(
    const TensorList &tensors, size_t index, bool returns_value) const {
  TensorList result;
  result.reserve(tensors.size());
  for (const auto &tensor : tensors) {
    result.push_back(PrepareTensor(tensor, index, returns_value));
  }
  return result;
}

void KernelFunction::FinishTensor(const TensorPtr &tensor, size_t index) const {
  if (!tensor || tensor->NumElements() == 0) {
    return;
  }
  if (OperandAccess(index) != core::TensorAccessMode::kRead) {
    tensor->MarkModified();
  }
}

void KernelFunction::FinishTensors(const TensorList &tensors,
                                   size_t index) const {
  for (const auto &tensor : tensors) {
    FinishTensor(tensor, index);
  }
}

void KernelFunction::TrackTensor(core::TensorAccessGuard &access,
                                 const TensorPtr &tensor, size_t index) const {
  // These wrappers submit work through the copy or kernel entry points below
  // them. NoOp kernels only create aliases or pass gradients through.
  if (!tensor || name_.starts_with("NoOp") || name_ == "Broadcast" ||
      name_ == "Gather" || name_ == "Scatter" ||
      name_ == "ReduceAddCoalesced") {
    return;
  }
  access.Add(*tensor, OperandAccess(index));
}

void KernelFunction::TrackTensors(core::TensorAccessGuard &access,
                                  const TensorList &tensors,
                                  size_t index) const {
  for (const auto &tensor : tensors) {
    TrackTensor(access, tensor, index);
  }
}

Dispatcher &Dispatcher::Instance() {
  static Dispatcher instance;
  return instance;
}

bool Dispatcher::HasKernel(const KeyT &key) const {
  return key_to_kernel_map_.contains(key);
}

const KernelFunction &Dispatcher::GetKernel(KeyT key) const {
  CHECK(key_to_kernel_map_.contains(key))
      << "Kernel not found: " << key.second
      << " on device: " << static_cast<int>(key.first);
#ifdef PROFILE_MODE
  SetProfileContext(key.second, key.first);
#endif
  return key_to_kernel_map_.at(key);
}

}  // namespace infini_train
