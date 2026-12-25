#include "infini_train/include/autocast.h"

#include <cstdlib>
#include <vector>

#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
namespace {
struct CachedCast {
  std::weak_ptr<Tensor> source;
  std::shared_ptr<Tensor> storage_view;
  uint64_t version;
  std::shared_ptr<Tensor> cast;
  std::shared_ptr<Tensor> cast_view;
};
thread_local std::unordered_map<const Tensor *, CachedCast> cache;

bool SameView(const Tensor &value, const Tensor &snapshot) {
  return value.SharesStorage(snapshot) && value.Dims() == snapshot.Dims() &&
         value.StorageOffset() == snapshot.StorageOffset() &&
         value.Strides() == snapshot.Strides();
}
}  // namespace

std::shared_ptr<Tensor> AutocastTensor(const std::shared_ptr<Tensor> &tensor,
                                       DataType dtype) {
  const char *setting = std::getenv("INFINI_TRAIN_AUTOCAST_CACHE");
  if (dtype != DataType::kBFLOAT16 || tensor->Dtype() != DataType::kFLOAT32 ||
      !tensor->is_leaf() || !tensor->requires_grad() || tensor->grad() ||
      !Dispatcher::Instance().HasStridedCopy(tensor->GetDevice().type()) ||
      !tensor->CanCacheCast() || (setting && std::string_view(setting) == "0"))
    return std::make_shared<Tensor>(tensor->To(dtype));
  auto &entry = cache[tensor.get()];
  if (entry.source.lock().get() != tensor.get() ||
      !SameView(*tensor, *entry.storage_view) ||
      entry.version != tensor->Version() || !entry.cast || !entry.cast_view ||
      !SameView(*entry.cast, *entry.cast_view) || entry.cast->Version() != 0 ||
      !entry.cast->CanCacheCast() || entry.cast->grad() ||
      !entry.cast->requires_grad() || !entry.cast->is_leaf() ||
      entry.cast->grad_fn() ||
      entry.cast->sequence_parallel() != tensor->sequence_parallel() ||
      entry.cast->is_expert_parallel() != tensor->is_expert_parallel()) {
    auto cast = std::make_shared<Tensor>(tensor->To(dtype));
    entry = {tensor, tensor->Detach(), tensor->Version(), cast, cast->Detach()};
  }
  return entry.cast;
}

AutocastGuard::AutocastGuard(const AutocastContext &context) {
  saved_context_ = tls_autocast_context;
  tls_autocast_context = context;
}

AutocastGuard::AutocastGuard(Device::DeviceType device_type,
                             DataType autocast_dtype) {
  saved_context_ = tls_autocast_context;
  tls_autocast_context.enabled = true;
  tls_autocast_context.device_type = device_type;
  tls_autocast_context.autocast_dtype = autocast_dtype;
}

AutocastGuard::~AutocastGuard() {
  if (!saved_context_.enabled) cache.clear();
  tls_autocast_context = saved_context_;
}

void AutocastGuard::Enable() const { tls_autocast_context.enabled = true; }

void AutocastGuard::Disable() const {
  tls_autocast_context.enabled = false;
  if (!saved_context_.enabled) cache.clear();
}

bool AutocastGuard::IsEnabled() const { return tls_autocast_context.enabled; }

}  // namespace infini_train
