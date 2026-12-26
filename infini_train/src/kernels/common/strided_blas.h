#pragma once

#ifndef USE_CUDA

#include <cstdint>
#include <memory>
#include <vector>

namespace infini_train {
class Device;
class Tensor;
enum class DataType : int8_t;
}  // namespace infini_train

namespace infini_train::kernels::common {

bool CanUsePrivateUse1StridedGemm(Device device, DataType dtype);

bool ShouldUsePrivateUse1LinearGemm(Device device, DataType dtype,
                                    const char *kernel_name,
                                    unsigned check_arg = 0);

bool ShouldUsePrivateUse1MatmulGemm(Device device, DataType dtype,
                                    const char *kernel_name);

std::shared_ptr<Tensor> LinearForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      bool transpose,
                                      const std::shared_ptr<Tensor> &bias);

std::shared_ptr<Tensor> LinearBackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features,
    const std::vector<int64_t> &input_dims);

std::shared_ptr<Tensor> LinearBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features);

std::shared_ptr<Tensor> LinearBackwardBias(
    const std::shared_ptr<Tensor> &grad_output, int64_t out_features);

std::shared_ptr<Tensor> MatmulForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &other);

std::shared_ptr<Tensor> MatmulBackwardInput(
    const std::shared_ptr<Tensor> &other,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims);

std::shared_ptr<Tensor> MatmulBackwardOther(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &other_dims);

std::shared_ptr<Tensor> ReduceExpandedGradient(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims);

}  // namespace infini_train::kernels::common

#endif  // !USE_CUDA
