#include "infini_train/include/nn/functional.h"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/conv.h"
#include "infini_train/include/autograd/dropout.h"
#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/autograd/pooling.h"
#include "infini_train/include/autograd/reduction.h"
#include "infini_train/include/autograd/softmax.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn::function {
std::shared_ptr<Tensor> Tril(const std::shared_ptr<Tensor> &input,
                             int64_t diagonal) {
  return std::make_shared<autograd::Tril>(diagonal)->Apply({input})[0];
}

std::shared_ptr<Tensor> Triu(const std::shared_ptr<Tensor> &input,
                             int64_t diagonal) {
  return std::make_shared<autograd::Triu>(diagonal)->Apply({input})[0];
}

std::shared_ptr<Tensor> Ones(const std::vector<int64_t> size) {
  auto ones = std::make_shared<Tensor>(size, DataType::kFLOAT32);
  return init::Ones(ones);
}

std::shared_ptr<Tensor> Reciprocal(const std::shared_ptr<Tensor> &input) {
  return input->Reciprocal();
}

std::shared_ptr<Tensor> Sin(const std::shared_ptr<Tensor> &input) {
  return input->Sin();
}

std::shared_ptr<Tensor> Cos(const std::shared_ptr<Tensor> &input) {
  return input->Cos();
}

std::shared_ptr<Tensor> Tanh(const std::shared_ptr<Tensor> &input) {
  return input->Tanh();
}

std::shared_ptr<Tensor> Pow(const std::shared_ptr<Tensor> &input,
                            float exponent) {
  return input->Pow(exponent);
}

std::shared_ptr<Tensor> Pow(float base, const std::shared_ptr<Tensor> &input) {
  return std::make_shared<autograd::Pow>(base, true)->Apply({input})[0];
}

std::shared_ptr<Tensor> Rsqrt(const std::shared_ptr<Tensor> &input) {
  return input->Rsqrt();
}

std::shared_ptr<Tensor> Mean(const std::shared_ptr<Tensor> &input, int64_t dim,
                             bool keep_dim) {
  return std::make_shared<autograd::Mean>(dim, keep_dim)->Apply({input})[0];
}

std::shared_ptr<Tensor> Sum(const std::shared_ptr<Tensor> &input, int64_t dim,
                            bool keep_dim) {
  return std::make_shared<autograd::Sum>(dim, keep_dim)->Apply({input})[0];
}

std::shared_ptr<Tensor> Min(const std::shared_ptr<Tensor> &input, int64_t dim,
                            bool keep_dim) {
  return std::make_shared<autograd::Min>(dim, keep_dim)->Apply({input})[0];
}

std::shared_ptr<Tensor> Max(const std::shared_ptr<Tensor> &input, int64_t dim,
                            bool keep_dim) {
  return std::make_shared<autograd::Max>(dim, keep_dim)->Apply({input})[0];
}

std::shared_ptr<Tensor> Slice(const std::shared_ptr<Tensor> &input,
                              const std::vector<int64_t> &starts,
                              const std::vector<int64_t> &ends,
                              const std::vector<int64_t> &steps) {
  return input->Slice(starts, ends, steps);
}

std::shared_ptr<Tensor> Stack(
    const std::vector<std::shared_ptr<Tensor>> &inputs, int64_t dim) {
  return std::make_shared<autograd::Stack>(dim)->Apply(inputs)[0];
}

std::shared_ptr<Tensor> Concat(
    const std::vector<std::shared_ptr<Tensor>> &inputs, int64_t dim) {
  return std::make_shared<autograd::Concat>(dim)->Apply(inputs)[0];
}

std::shared_ptr<Tensor> Softmax(const std::shared_ptr<Tensor> &input,
                                int64_t dim) {
  return std::make_shared<autograd::Softmax>(dim)->Apply({input})[0];
}

std::shared_ptr<Tensor> Sigmoid(const std::shared_ptr<Tensor> &input) {
  return std::make_shared<autograd::Sigmoid>()->Apply({input})[0];
}

std::shared_ptr<Tensor> ReLU(const std::shared_ptr<Tensor> &input) {
  return std::make_shared<autograd::ReLU>()->Apply({input})[0];
}

std::shared_ptr<Tensor> ReLU6(const std::shared_ptr<Tensor> &input) {
  return std::make_shared<autograd::ReLU6>()->Apply({input})[0];
}

std::shared_ptr<Tensor> Conv2d(const std::shared_ptr<Tensor> &input,
                               const std::shared_ptr<Tensor> &weight,
                               const std::shared_ptr<Tensor> &bias,
                               std::pair<int64_t, int64_t> stride,
                               std::pair<int64_t, int64_t> padding,
                               std::pair<int64_t, int64_t> dilation,
                               int64_t groups) {
  auto fn =
      std::make_shared<autograd::Conv2d>(stride, padding, dilation, groups);
  if (bias) {
    return fn->Apply({input, weight, bias})[0];
  }
  return fn->Apply({input, weight})[0];
}

std::shared_ptr<Tensor> BatchNorm2d(const std::shared_ptr<Tensor> &input,
                                    const std::shared_ptr<Tensor> &weight,
                                    const std::shared_ptr<Tensor> &bias,
                                    const std::shared_ptr<Tensor> &running_mean,
                                    const std::shared_ptr<Tensor> &running_var,
                                    bool training, float momentum, float eps) {
  auto fn = std::make_shared<autograd::BatchNorm2d>(training, momentum, eps,
                                                    running_mean, running_var);
  if (weight && bias) {
    return fn->Apply({input, weight, bias})[0];
  }
  return fn->Apply({input})[0];
}

std::shared_ptr<Tensor> MaxPool2d(const std::shared_ptr<Tensor> &input,
                                  std::pair<int64_t, int64_t> kernel_size,
                                  std::pair<int64_t, int64_t> stride,
                                  std::pair<int64_t, int64_t> padding,
                                  std::pair<int64_t, int64_t> dilation,
                                  bool ceil_mode) {
  const auto actual_stride =
      (stride.first < 0 || stride.second < 0) ? kernel_size : stride;
  return std::make_shared<autograd::MaxPool2d>(kernel_size, actual_stride,
                                               padding, dilation, ceil_mode)
      ->Apply({input})[0];
}

std::shared_ptr<Tensor> AvgPool2d(const std::shared_ptr<Tensor> &input,
                                  std::pair<int64_t, int64_t> kernel_size,
                                  std::pair<int64_t, int64_t> stride,
                                  std::pair<int64_t, int64_t> padding,
                                  bool ceil_mode, bool count_include_pad) {
  const auto actual_stride =
      (stride.first < 0 || stride.second < 0) ? kernel_size : stride;
  return std::make_shared<autograd::AvgPool2d>(
             kernel_size, actual_stride, padding, ceil_mode, count_include_pad)
      ->Apply({input})[0];
}

std::shared_ptr<Tensor> AdaptiveAvgPool2d(
    const std::shared_ptr<Tensor> &input,
    std::pair<int64_t, int64_t> output_size) {
  return std::make_shared<autograd::AdaptiveAvgPool2d>(output_size)
      ->Apply({input})[0];
}

std::shared_ptr<Tensor> Dropout(const std::shared_ptr<Tensor> &input, float p,
                                bool training) {
  if (!training || p == 0.0f) {
    return input;
  }
  return std::make_shared<autograd::Dropout>(p)->Apply({input})[0];
}
}  // namespace infini_train::nn::function
