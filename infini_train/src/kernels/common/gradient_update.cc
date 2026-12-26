#include "infini_train/src/kernels/common/gradient_update.h"

#include <memory>
#include <stdexcept>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/tensor_access.h"

namespace infini_train::detail {
namespace {

void ValidateTarget(const std::shared_ptr<Tensor>& grad,
                    const std::shared_ptr<Tensor>& target) {
  if (!grad || !target || grad->Dims() != target->Dims() ||
      grad->Dtype() != target->Dtype() ||
      grad->GetDevice() != target->GetDevice())
    throw std::invalid_argument(
        "Gradient and destination must share shape, dtype and device");
  if (target->HasInternalOverlap())
    throw std::runtime_error("Overlapping gradient destination");
}

std::shared_ptr<Tensor> Snapshot(const Tensor& grad) {
  auto copy =
      std::make_shared<Tensor>(grad.Dims(), grad.Dtype(), grad.GetDevice());
  copy->CopyFrom(grad);
  return copy;
}

}  // namespace

std::shared_ptr<Tensor> PrepareGradientUpdate(
    const std::shared_ptr<Tensor>& grad,
    const std::shared_ptr<Tensor>& target) {
  ValidateTarget(grad, target);
  auto source = grad;
  if (TensorAccess::StorageRangesOverlap(*grad, *target)) {
    const bool identical_mapping =
        grad->DataPtr() == target->DataPtr() &&
        ((grad->IsContiguous() && target->IsContiguous()) ||
         grad->Strides() == target->Strides());
    if (!identical_mapping) source = Snapshot(*grad);
  }
  TensorAccess::BumpVersion(*target);
  return source;
}

std::shared_ptr<Tensor> PrepareAdamUpdate(const std::shared_ptr<Tensor>& grad,
                                          const std::shared_ptr<Tensor>& param,
                                          const std::shared_ptr<Tensor>& m,
                                          const std::shared_ptr<Tensor>& v) {
  ValidateTarget(grad, param);
  ValidateTarget(grad, m);
  ValidateTarget(grad, v);
  if (param->Storage() == m->Storage() || param->Storage() == v->Storage() ||
      m->Storage() == v->Storage())
    throw std::runtime_error(
        "Adam parameter and moment storage must be distinct");
  auto source = grad;
  if (TensorAccess::StorageRangesOverlap(*grad, *param) ||
      TensorAccess::StorageRangesOverlap(*grad, *m) ||
      TensorAccess::StorageRangesOverlap(*grad, *v))
    source = Snapshot(*grad);
  TensorAccess::BumpVersion(*param);
  TensorAccess::BumpVersion(*m);
  TensorAccess::BumpVersion(*v);
  return source;
}

}  // namespace infini_train::detail
