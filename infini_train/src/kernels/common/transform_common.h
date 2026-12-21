#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace infini_train {
class Tensor;

namespace kernels {

std::shared_ptr<Tensor> ReshapeContiguous(const std::shared_ptr<Tensor>& input,
                                          const std::vector<int64_t>& dims);

std::shared_ptr<Tensor> JoinSplitGradients(
    const std::vector<int64_t>& input_dims, int64_t split_size, int dim,
    const std::vector<std::shared_ptr<Tensor>>& grad_outputs);

}  // namespace kernels
}  // namespace infini_train
