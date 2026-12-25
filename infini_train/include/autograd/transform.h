#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {
class Tril : public Function {
 public:
  static constexpr char kType[] = "TrilFunction";

  Tril(int64_t diagonal) : Function(kType), diagonal_(diagonal) {}
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  int64_t diagonal_ = 0;
};

class Triu : public Function {
 public:
  static constexpr char kType[] = "TriuFunction";

  Triu(int64_t diagonal) : Function(kType), diagonal_(diagonal) {}
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  int64_t diagonal_ = 0;
};

class View : public Function {
 public:
  static constexpr char kType[] = "ViewFunction";

  explicit View(const std::vector<int64_t> &shape)
      : Function(kType), shape_(shape) {}
  // Squeeze and Unsqueeze preserve the strides of the untouched axes.
  View(const std::vector<int64_t> &shape, const std::vector<int64_t> &strides)
      : Function(kType), shape_(shape), strides_(strides) {}
  bool SupportsStridedInput(const Tensor &) const override;
  bool SupportsStridedGradOutput(const Tensor &) const override;
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &inputs,
      const std::vector<std::shared_ptr<Tensor>> &outputs) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grads) override;

 private:
  std::vector<int64_t> shape_;
  std::optional<std::vector<int64_t>> strides_;
  std::vector<int64_t> input_shape_;
};

class Reshape : public Function {
 public:
  static constexpr char kType[] = "ReshapeFunction";

  explicit Reshape(const std::vector<int64_t> &shape)
      : Function(kType), shape_(shape) {}
  bool SupportsStridedInput(const Tensor &) const override;
  bool SupportsStridedGradOutput(const Tensor &) const override;
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &inputs,
      const std::vector<std::shared_ptr<Tensor>> &outputs) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grads) override;

 private:
  std::vector<int64_t> shape_;
  std::vector<int64_t> input_shape_;
};

class Contiguous : public Function {
 public:
  static constexpr char kType[] = "ContiguousFunction";

  Contiguous() : Function(kType) {}
  bool SupportsStridedInput(const Tensor &) const override;
  bool SupportsStridedGradOutput(const Tensor &) const override;
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grads) override;
};

class Transpose : public Function {
 public:
  static constexpr char kType[] = "TransposeFunction";

  Transpose(int64_t dim0, int64_t dim1)
      : Function(kType), dim0_(dim0), dim1_(dim1) {}
  bool SupportsStridedInput(const Tensor &input) const override;
  bool SupportsStridedGradOutput(const Tensor &) const override;
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  int64_t dim0_ = 0;
  int64_t dim1_ = 0;
};

class Permute : public Function {
 public:
  static constexpr char kType[] = "PermuteFunction";

  explicit Permute(const std::vector<int64_t> &order)
      : Function(kType), order_(order) {}
  bool SupportsStridedInput(const Tensor &) const override;
  bool SupportsStridedGradOutput(const Tensor &) const override;
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  std::vector<int64_t> order_;
  std::vector<int64_t> inverse_;
};

class Expand : public Function {
 public:
  static constexpr char kType[] = "ExpandFunction";

  explicit Expand(const std::vector<int64_t> &shape)
      : Function(kType), shape_(shape) {}
  bool SupportsStridedInput(const Tensor &) const override;
  bool SupportsStridedGradOutput(const Tensor &input) const override;
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grads) override;

 private:
  std::vector<int64_t> shape_;
  std::vector<int64_t> input_shape_;
  std::vector<int64_t> reduced_axes_;
};

class Mask : public Function {
 public:
  static constexpr char kType[] = "MaskFunction";

  Mask(std::shared_ptr<Tensor> mask, float value)
      : Function(kType), mask_(mask), value_(value) {}
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  std::shared_ptr<Tensor> mask_;
  float value_ = 0.f;
};

class RepeatInterleave : public Function {
 public:
  static constexpr char kType[] = "RepeatInterleaveFunction";

  RepeatInterleave(int64_t repeat, int64_t dim)
      : Function(kType), repeat_(repeat), dim_(dim) {}

  bool SupportsStridedInput(const Tensor &input) const override;
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &inputs,
      const std::vector<std::shared_ptr<Tensor>> &outputs) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  int64_t repeat_ = 0;
  int64_t dim_ = 0;
  std::vector<int64_t> input_dims_;
};

class Split : public Function {
 public:
  static constexpr char kType[] = "SplitFunction";

  Split(int64_t split_size, int dim = 0)
      : Function(kType), split_size_(split_size), dim_(dim) {}
  Split(const std::vector<int64_t> &sizes, int dim)
      : Function(kType), sizes_(sizes), dim_(dim) {}
  bool SupportsStridedInput(const Tensor &) const override;
  bool AllowsUnusedOutputs() const override;

  bool SupportsStridedGradOutput(const Tensor &) const override;
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  int64_t split_size_ = -1;
  std::vector<int64_t> sizes_;
  int dim_ = 0;
  std::vector<int64_t> input_dims_;
};

class SplitPackedQKV : public Split {
 public:
  explicit SplitPackedQKV(const std::array<int64_t, 3> &widths)
      : Split(std::vector<int64_t>(widths.begin(), widths.end()), -1) {}
};

class Stack : public Function {
 public:
  static constexpr char kType[] = "StackFunction";

  Stack(int64_t dim) : Function(kType), dim_(dim) {}

  bool SupportsStridedGradOutput(const Tensor &input) const override;
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  int64_t dim_ = 0;
  std::vector<int64_t> input_dims_;
};

class Concat : public Function {
 public:
  static constexpr char kType[] = "ConcatFunction";

  Concat(int64_t dim) : Function(kType), dim_(dim) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const int64_t dim_ = 0;
  std::vector<std::vector<int64_t>> input_dims_list_;
};

class Slice : public Function {
 public:
  static constexpr char kType[] = "SliceFunction";

  Slice(const std::vector<int64_t> &starts, const std::vector<int64_t> &ends,
        const std::vector<int64_t> &steps)
      : Function(kType), starts_(starts), ends_(ends), steps_(steps) {}
  bool SupportsStridedInput(const Tensor &input) const override;
  bool SupportsStridedGradOutput(const Tensor &) const override;
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  std::vector<int64_t> starts_;
  std::vector<int64_t> ends_;
  const std::vector<int64_t> steps_;
  std::vector<int64_t> input_shape_;
};

}  // namespace infini_train::autograd
