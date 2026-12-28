#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace infini_train {

class Tensor;

// Backend-agnostic strided GEMM engine built strictly on top of the unmodified
// {device, "Gemm"} dispatcher primitive (plus optional RepeatInterleaveForward
// for exact single-round bias addition). Applies only to external (non-CPU,
// non-CUDA) devices; returns nullptr whenever a layout or dtype is unsupported
// so callers can fall back cleanly.

std::shared_ptr<Tensor> TryGenericStridedLinearForward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    bool transpose, const std::shared_ptr<Tensor> &bias);

std::shared_ptr<Tensor> TryGenericStridedLinearBackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features,
    const std::vector<int64_t> &input_dims);

std::shared_ptr<Tensor> TryGenericStridedLinearBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features);

std::shared_ptr<Tensor> TryGenericStridedMatmulForward(
    const std::shared_ptr<Tensor> &input1,
    const std::shared_ptr<Tensor> &input2);

std::shared_ptr<Tensor> TryGenericStridedMatmulBackwardInput(
    const std::shared_ptr<Tensor> &other,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims);

std::shared_ptr<Tensor> TryGenericStridedMatmulBackwardOther(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &other_dims);

}  // namespace infini_train
