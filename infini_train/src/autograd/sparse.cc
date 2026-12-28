#include "infini_train/include/autograd/sparse.h"

#include <algorithm>
#include <cstdlib>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/core/privateuse1_backend.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/view_mode.h"

namespace infini_train::autograd {
namespace {
// Opt in when dense embedding gradients dwarf the activations. The large
// destination can reuse a block from the previous step before temporaries
// split it. Reserving it in forward also extends its lifetime, so this is
// disabled by default, particularly for models with multiple live graphs.
bool ReserveEmbeddingGrad(const FunctionCtx &ctx, const Tensor &ids,
                          const Tensor &weight) {
  static const bool enabled = [] {
    const char *value = std::getenv("INFINITRAIN_CUDA_EMBED_EARLY");
    return value && std::string_view(value) == "1";
  }();
  constexpr size_t kMinBytes = size_t{128} << 20;
  constexpr size_t kMinExpansion = 64;
  const auto &needs = ctx.needs_input_grad();
  return enabled && IsStridedViewMode() && needs.size() == 2 && needs[1] &&
         weight.GetDevice().IsCUDA() && ids.GetDevice() == weight.GetDevice() &&
         weight.is_leaf() && !weight.grad() && !weight.IsView() &&
         weight.Dtype() == DataType::kFLOAT32 && weight.Dims().size() == 2 &&
         weight.SizeInBytes() >= kMinBytes && ids.NumElements() > 0 &&
         ids.NumElements() <=
             static_cast<size_t>(weight.Dims()[0]) / kMinExpansion &&
         Dispatcher::Instance().HasKernel(
             {weight.GetDevice().type(), "EmbeddingBackwardOut"});
}

// Assign disjoint destinations to occurrences, reduce each token-column in a
// single native block, then scatter a unique list. No gradient touches the CPU.
std::shared_ptr<Tensor> StableMacaEmbedding(const std::shared_ptr<Tensor> &ids,
                                            const std::vector<int64_t> &shape,
                                            const std::shared_ptr<Tensor> &g) {
  static const bool enabled = [] {
    const auto *flag = std::getenv("INFINITRAIN_MACA_STABLE_EMBED");
    return flag && std::string_view(flag) == "1";
  }();
  if (!enabled || !g || !ids->GetDevice().IsPrivateUse1() ||
      ids->GetDevice() != g->GetDevice() || ids->Dtype() != DataType::kINT64 ||
      !IsStridedViewMode() || !ids->IsContiguous() || !g->IsContiguous() ||
      g->Dtype() != DataType::kFLOAT32 || shape.size() != 2 || shape[0] <= 0 ||
      shape[1] <= 0 || ids->NumElements() < 2 || ids->NumElements() > 4096 ||
      g->Dims().size() != ids->Dims().size() + 1 ||
      g->Dims().back() != shape[1] ||
      !std::equal(ids->Dims().begin(), ids->Dims().end(), g->Dims().begin()) ||
      g->NumElements() != ids->NumElements() * shape[1] ||
      core::GetPrivateUse1BackendName() != "maca")
    return nullptr;
  const auto device = ids->GetDevice();
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto host = ids->To(Device());
  impl->SynchronizeStream(impl->GetStream(device));
  const auto *values = static_cast<const int64_t *>(host.DataPtr());
  const int64_t n = static_cast<int64_t>(ids->NumElements());
  std::unordered_map<int64_t, int64_t> lookup;
  std::vector<int64_t> labels, indices(n), counts;
  for (int64_t i = 0; i < n; ++i) {
    if (values[i] < 0 || values[i] >= shape[0]) return nullptr;
    auto [it, inserted] = lookup.try_emplace(values[i], labels.size());
    if (inserted) {
      labels.push_back(values[i]);
      counts.push_back(0);
    }
    indices[i] = it->second;
  }
  const int64_t distinct = static_cast<int64_t>(labels.size());
  if (distinct == n) return nullptr;
  for (auto &slot : indices) {
    const int64_t occurrence = counts[slot]++;
    slot += distinct * occurrence;
  }
  const int64_t depth = *std::max_element(counts.begin(), counts.end());
  const int64_t width = distinct * shape[1];
  if (depth * distinct > 32 * n || depth * width > (int64_t{1} << 24))
    return nullptr;
  indices.insert(indices.end(), labels.begin(), labels.end());
  Tensor host_meta({n + distinct}, DataType::kINT64, Device());
  std::copy(indices.begin(), indices.end(),
            static_cast<int64_t *>(host_meta.DataPtr()));
  auto meta = std::make_shared<Tensor>(host_meta.To(device));
  impl->SynchronizeStream(impl->GetStream(device));
  const auto layout = meta->AsStridedInternal(ids->Dims(), ids->Strides(), 0);
  const auto tokens = meta->AsStridedInternal({distinct}, {1}, n);
  const auto &dispatch = Dispatcher::Instance();
  const std::vector<int64_t> packed_shape{depth * distinct, shape[1]};
  const auto packed = dispatch.Call<std::shared_ptr<Tensor>>(
      {device.type(), "EmbeddingBackward"}, layout, packed_shape, g);
  auto matrix = packed->AsStridedInternal({depth, width}, {width, 1}, 0);
  auto reduced = linear::BackwardBias(matrix, width);
  auto unique =
      reduced->AsStridedInternal({distinct, shape[1]}, {shape[1], 1}, 0);
  return dispatch.Call<std::shared_ptr<Tensor>>(
      {device.type(), "EmbeddingBackward"}, tokens, shape, unique);
}
}  // namespace

std::vector<std::shared_ptr<Tensor>> Embedding::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];

  grad_workspace_.reset();
  if (ReserveEmbeddingGrad(ctx_, *input, *weight)) {
    grad_workspace_ = std::make_shared<Tensor>(weight->Dims(), weight->Dtype(),
                                               weight->GetDevice());
  }
  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "EmbeddingForward"}, input, weight)};
}

void Embedding::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  weight_dims_ = weight->Dims();
  ctx_.SaveForBackward({input});
}

std::vector<std::shared_ptr<Tensor>> Embedding::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  auto saved_tensors = ctx_.GetSavedTensors();
  const auto &input = saved_tensors[0];
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  if (grad_workspace_ && grad_output &&
      grad_output->Dtype() == grad_workspace_->Dtype() &&
      grad_output->GetDevice() == grad_workspace_->GetDevice()) {
    Dispatcher::Instance().Call<void>({device, "EmbeddingBackwardOut"}, input,
                                      grad_output, grad_workspace_);
    return {nullptr, std::move(grad_workspace_)};
  }
  grad_workspace_.reset();
  static const bool sorted = [] {
    const auto *flag = std::getenv("INFINITRAIN_MACA_SORTED_EMBED");
    return flag && std::string_view(flag) == "1";
  }();
  if (sorted && IsStridedViewMode() && input->GetDevice().IsPrivateUse1() &&
      grad_output && input->GetDevice() == grad_output->GetDevice() &&
      input->Dtype() == DataType::kINT64 &&
      grad_output->Dtype() == DataType::kFLOAT32 && weight_dims_.size() == 2 &&
      weight_dims_[0] > 0 && weight_dims_[1] > 0 && input->NumElements() > 1 &&
      input->NumElements() <= 65535 &&
      grad_output->Dims().size() == input->Dims().size() + 1 &&
      grad_output->Dims().back() == weight_dims_[1] &&
      std::equal(input->Dims().begin(), input->Dims().end(),
                 grad_output->Dims().begin()) &&
      core::GetPrivateUse1BackendName() == "maca" &&
      Dispatcher::Instance().HasKernel(
          {device, "MacaSortedEmbeddingBackward"})) {
    return {nullptr, Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                         {device, "MacaSortedEmbeddingBackward"}, input,
                         weight_dims_, grad_output)};
  }
  if (auto stable = StableMacaEmbedding(input, weight_dims_, grad_output))
    return {nullptr, stable};
  auto grad_weight = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "EmbeddingBackward"}, input, weight_dims_, grad_output);
  return {nullptr, grad_weight};
}
}  // namespace infini_train::autograd
