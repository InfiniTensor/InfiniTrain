#pragma once

#include <cstdint>
#include <memory>
#include <tuple>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {

// Raw dispatcher operations for the vision MVP ops. These calls do not create
// autograd nodes.
namespace vision {
std::shared_ptr<Tensor> ReluForward(const std::shared_ptr<Tensor> &input);
std::shared_ptr<Tensor> ReluBackward(const std::shared_ptr<Tensor> &grad_output,
                                     const std::shared_ptr<Tensor> &input);
std::shared_ptr<Tensor> Relu6Forward(const std::shared_ptr<Tensor> &input);
std::shared_ptr<Tensor> Relu6Backward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input);
std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MaxPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t kernel, int64_t stride,
    int64_t padding);
std::shared_ptr<Tensor> MaxPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &indices,
    const std::vector<int64_t> &input_dims, int64_t kernel);
}  // namespace vision

class Relu : public Function {
 public:
  static constexpr char kType[] = "ReluFunction";

  Relu() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Relu6 : public Function {
 public:
  static constexpr char kType[] = "Relu6Function";

  Relu6() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class MaxPool2d : public Function {
 public:
  static constexpr char kType[] = "MaxPool2dFunction";

  MaxPool2d(int64_t kernel, int64_t stride, int64_t padding)
      : Function(kType), kernel_(kernel), stride_(stride), padding_(padding) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  int64_t kernel_ = 1;
  int64_t stride_ = 1;
  int64_t padding_ = 0;
  std::vector<int64_t> input_dims_;
};
}  // namespace infini_train::autograd
