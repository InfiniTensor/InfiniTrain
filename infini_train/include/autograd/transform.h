#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/device.h"

namespace infini_train {
enum class DataType : int8_t;
class Tensor;
}  // namespace infini_train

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

class Transpose : public Function {
 public:
  static constexpr char kType[] = "TransposeFunction";

  Transpose(int64_t dim0, int64_t dim1)
      : Function(kType, StrideSupport::kSharedViews, AutocastGrad::kFloat32),
        dim0_(dim0),
        dim1_(dim1) {}
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  int64_t dim0_ = 0;
  int64_t dim1_ = 0;
  bool use_alias_ = false;
};

class Permute : public Function {
 public:
  static constexpr char kType[] = "PermuteFunction";

  explicit Permute(const std::vector<int64_t> &dims)
      : Function(kType, StrideSupport::kSharedViews, AutocastGrad::kFloat32),
        dims_(dims) {}
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const std::vector<int64_t> dims_;
};

class Mask : public Function {
 public:
  static constexpr char kType[] = "MaskFunction";

  Mask(std::shared_ptr<Tensor> mask, float value)
      : Function(kType, StrideSupport::kDenseOnly, AutocastGrad::kFloat32),
        mask_(mask),
        value_(value) {}
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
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
      : Function(kType, StrideSupport::kSharedBackward, AutocastGrad::kFloat32),
        repeat_(repeat),
        dim_(dim) {}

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

  Split(int64_t split_size, int64_t dim = 0)
      : Function(kType, StrideSupport::kSharedViews),
        split_size_(split_size),
        dim_(dim) {}
  Split(const std::vector<int64_t> &lengths, int64_t dim = 0)
      : Function(kType, StrideSupport::kSharedViews),
        dim_(dim),
        lengths_(lengths) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const std::optional<int64_t> split_size_;
  const int64_t dim_;
  std::vector<int64_t> lengths_;
  int axis_ = 0;
  DataType dtype_{};
  Device device_;
  std::vector<int64_t> input_dims_;
};

class Stack : public Function {
 public:
  static constexpr char kType[] = "StackFunction";

  Stack(int64_t dim)
      : Function(kType, StrideSupport::kSharedBackward), dim_(dim) {}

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

  Concat(int64_t dim)
      : Function(kType, StrideSupport::kSharedBackward), dim_(dim) {}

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
      : Function(kType, StrideSupport::kSharedViews, AutocastGrad::kFloat32),
        starts_(starts),
        ends_(ends),
        steps_(steps) {}
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  friend class Function;
  bool use_alias_ = false;
  std::vector<int64_t> input_dims_;
  const std::vector<int64_t> starts_;
  const std::vector<int64_t> ends_;
  const std::vector<int64_t> steps_;
};

}  // namespace infini_train::autograd
