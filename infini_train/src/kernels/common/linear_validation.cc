#include "infini_train/src/kernels/common/linear_validation.h"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/tensor_access.h"

namespace infini_train::detail {

std::vector<int64_t> LinearOutputDims(const std::shared_ptr<Tensor>& input,
                                      const std::shared_ptr<Tensor>& weight,
                                      bool transpose,
                                      const std::shared_ptr<Tensor>& bias) {
  if (!input || !weight || input->Dims().size() < 2 ||
      weight->Dims().size() != 2 ||
      input->Dims().back() != weight->Dims()[transpose ? 1 : 0])
    throw std::invalid_argument("Linear input and weight shapes do not match");
  if (input->GetDevice() != weight->GetDevice() ||
      input->Dtype() != weight->Dtype() ||
      (bias && (bias->GetDevice() != input->GetDevice() ||
                bias->Dtype() != input->Dtype())))
    throw std::invalid_argument("Linear operands must share dtype and device");
  auto dims = input->Dims();
  dims.back() = weight->Dims()[transpose ? 0 : 1];
  if (bias && (bias->Dims().size() != 1 || bias->Dims()[0] != dims.back()))
    throw std::invalid_argument("Linear bias must have shape [out_features]");
  return dims;
}

DataType LinearInputGradDtype(const std::shared_ptr<Tensor>& weight) {
  const auto dtype = weight->Dtype();
  return !weight->GetDevice().IsCPU() && dtype == DataType::kBFLOAT16
             ? DataType::kFLOAT32
             : dtype;
}

void ValidateLinearInputGrad(const std::shared_ptr<Tensor>& weight,
                             const std::shared_ptr<Tensor>& grad_output,
                             bool transpose, int64_t in_features,
                             int64_t out_features,
                             const std::vector<int64_t>& input_dims) {
  if (!weight || !grad_output ||
      weight->GetDevice() != grad_output->GetDevice())
    throw std::invalid_argument("Linear gradient operands must share a device");
  const auto& weight_dims = weight->Dims();
  const auto& grad_dims = grad_output->Dims();
  if (weight_dims.size() != 2 ||
      in_features != weight_dims[transpose ? 1 : 0] ||
      out_features != weight_dims[transpose ? 0 : 1] || input_dims.size() < 2 ||
      input_dims.back() != in_features ||
      grad_dims.size() != input_dims.size() ||
      grad_dims.back() != out_features ||
      !std::equal(grad_dims.begin(), grad_dims.end() - 1, input_dims.begin()))
    throw std::invalid_argument("Linear input gradient shape mismatch");
}

void ValidateLinearDestination(const std::shared_ptr<Tensor>& output,
                               const std::vector<int64_t>& dims, DataType dtype,
                               const Tensor& reference,
                               std::initializer_list<const Tensor*> operands) {
  if (!output || output->Dims() != dims || output->Dtype() != dtype ||
      output->GetDevice() != reference.GetDevice() || !output->IsContiguous() ||
      output->HasInternalOverlap())
    throw std::invalid_argument("Invalid linear destination");
  for (const auto* operand : operands) {
    if (operand && TensorAccess::StorageRangesOverlap(*operand, *output))
      throw std::invalid_argument("Linear destination overlaps an operand");
  }
}

}  // namespace infini_train::detail
