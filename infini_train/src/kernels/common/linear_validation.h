#pragma once

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <vector>

namespace infini_train {

class Tensor;
enum class DataType : int8_t;

namespace detail {

std::vector<int64_t> LinearOutputDims(const std::shared_ptr<Tensor>& input,
                                      const std::shared_ptr<Tensor>& weight,
                                      bool transpose,
                                      const std::shared_ptr<Tensor>& bias);
DataType LinearInputGradDtype(const std::shared_ptr<Tensor>& weight);
void ValidateLinearInputGrad(const std::shared_ptr<Tensor>& weight,
                             const std::shared_ptr<Tensor>& grad_output,
                             bool transpose, int64_t in_features,
                             int64_t out_features,
                             const std::vector<int64_t>& input_dims);
void ValidateLinearDestination(const std::shared_ptr<Tensor>& output,
                               const std::vector<int64_t>& dims, DataType dtype,
                               const Tensor& reference,
                               std::initializer_list<const Tensor*> operands);

}  // namespace detail
}  // namespace infini_train
