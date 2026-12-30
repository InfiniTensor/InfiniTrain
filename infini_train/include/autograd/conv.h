#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::autograd {

enum class Conv2dBackend : int8_t {
  kAuto = 0,
  kCudnn = 1,
  kIm2Col = 2,
  kNaive = 3,
};

Conv2dBackend GetDefaultConv2dBackend();
void SetDefaultConv2dBackend(Conv2dBackend backend);
Conv2dBackend ParseConv2dBackend(std::string_view name);

class Conv2d : public Function {
 public:
  static constexpr char kType[] = "Conv2dFunction";

  Conv2d(std::pair<int64_t, int64_t> stride,
         std::pair<int64_t, int64_t> padding,
         std::pair<int64_t, int64_t> dilation, int64_t groups);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  std::pair<int64_t, int64_t> stride_;
  std::pair<int64_t, int64_t> padding_;
  std::pair<int64_t, int64_t> dilation_;
  int64_t groups_ = 1;
  bool has_bias_ = false;
  std::vector<int64_t> input_dims_;
  std::vector<int64_t> weight_dims_;
  DataType weight_dtype_ = DataType::kFLOAT32;
  DataType bias_dtype_ = DataType::kFLOAT32;
  std::shared_ptr<Tensor> saved_weight_cast_;
};

}  // namespace infini_train::autograd
