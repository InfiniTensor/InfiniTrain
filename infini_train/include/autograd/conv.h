#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;

enum class ConvBackend : int8_t {
  kAuto = 0,
  kCustom = 1,
  kCudnn = 2,
  kIm2ColGemm = 3,
};

ConvBackend GetConvBackend();
void SetConvBackend(ConvBackend backend);
void ClearConvBackendOverride();
bool HasConvBackendOverride();
bool IsCudnnAvailable();

struct Conv2dParams {
  int64_t stride_h = 1;
  int64_t stride_w = 1;
  int64_t pad_h = 0;
  int64_t pad_w = 0;
  int64_t dilation_h = 1;
  int64_t dilation_w = 1;
  int64_t groups = 1;
};
}  // namespace infini_train

namespace infini_train::autograd {

enum class Conv2dCudaBackend : int8_t {
  kAuto = 0,
  kCudnn = 1,
  kCustomGemm = 2,
  kIm2ColGemm = 3,
};

void SetConv2dCudaBackend(Conv2dCudaBackend backend);
Conv2dCudaBackend GetConv2dCudaBackend();

class Conv2d : public Function {
 public:
  static constexpr char kType[] = "Conv2dFunction";

  explicit Conv2d(Conv2dParams params);
  Conv2d(std::pair<int64_t, int64_t> stride,
         std::pair<int64_t, int64_t> padding,
         std::pair<int64_t, int64_t> dilation = {1, 1}, int64_t groups = 1);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  Conv2dParams params_;
  size_t input_arity_ = 2;
  bool has_bias_ = false;
  std::vector<int64_t> input_dims_;
  std::vector<int64_t> weight_dims_;
};

}  // namespace infini_train::autograd
