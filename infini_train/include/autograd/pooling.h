#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::autograd {

class MaxPool2d : public Function {
 public:
  static constexpr char kType[] = "MaxPool2dFunction";

  MaxPool2d(int64_t kernel_h, int64_t kernel_w, int64_t stride_h,
            int64_t stride_w, int64_t padding_h, int64_t padding_w);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  int64_t kernel_h_ = 1;
  int64_t kernel_w_ = 1;
  int64_t stride_h_ = 1;
  int64_t stride_w_ = 1;
  int64_t padding_h_ = 0;
  int64_t padding_w_ = 0;
  std::vector<int64_t> input_dims_;
  DataType input_dtype_ = DataType::kFLOAT32;
};

class AdaptiveAvgPool2d : public Function {
 public:
  static constexpr char kType[] = "AdaptiveAvgPool2dFunction";

  AdaptiveAvgPool2d(int64_t output_h, int64_t output_w);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  int64_t output_h_ = 1;
  int64_t output_w_ = 1;
  std::vector<int64_t> input_dims_;
  DataType input_dtype_ = DataType::kFLOAT32;
};

}  // namespace infini_train::autograd
