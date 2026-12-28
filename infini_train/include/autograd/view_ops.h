#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/layout_feedback.h"

namespace infini_train {
class Tensor;
class Device;
enum class DataType : int8_t;
}  // namespace infini_train

namespace infini_train::autograd {

// Zero-copy view Functions. Forward only rewrites metadata
// (dims, strides, storage offset) via Tensor::AsStridedInternal and never
// launches a kernel. SetupContext keeps metadata only (plus, for Slice on
// accelerators, a contiguous shape carrier aliasing the input storage, which
// costs no memory because the output view already pins that storage).

class TransposeView : public Function {
 public:
  static constexpr char kType[] = "TransposeViewFunction";

  TransposeView(int64_t dim0, int64_t dim1);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const int64_t dim0_;
  const int64_t dim1_;
};

class PermuteView : public Function {
 public:
  static constexpr char kType[] = "PermuteViewFunction";

  explicit PermuteView(std::vector<int64_t> perm);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const std::vector<int64_t> perm_;
};

// Multi-axis slice with already-normalized PyTorch ranges.
class SliceView : public Function {
 public:
  static constexpr char kType[] = "SliceViewFunction";

  SliceView(std::vector<int64_t> starts, std::vector<int64_t> lengths,
            std::vector<int64_t> steps);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const std::vector<int64_t> starts_;
  const std::vector<int64_t> lengths_;
  const std::vector<int64_t> steps_;
  std::vector<int64_t> input_dims_;
  std::shared_ptr<Tensor> shape_carrier_;
};

// View / Reshape / Squeeze / Unsqueeze / Flatten when the layout allows it.
class ReshapeView : public Function {
 public:
  static constexpr char kType[] = "ReshapeViewFunction";

  ReshapeView(std::vector<int64_t> dims, std::vector<int64_t> strides);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const std::vector<int64_t> dims_;
  const std::vector<int64_t> strides_;
  std::vector<int64_t> input_dims_;
};

class ExpandView : public Function {
 public:
  static constexpr char kType[] = "ExpandViewFunction";

  ExpandView(std::vector<int64_t> dims, std::vector<int64_t> strides);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const std::vector<int64_t> dims_;
  const std::vector<int64_t> strides_;
  std::vector<int64_t> input_dims_;
};

// Device and dtype for missing gradients of Split, SplitView and UnbindView.
std::pair<Device, DataType> FirstGradientOptions(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs);

// Split / SplitWithSizes / Chunk: one node with several narrow views.
class SplitView : public Function {
 public:
  static constexpr char kType[] = "SplitViewFunction";

  SplitView(std::vector<int64_t> split_sizes, int64_t dim);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const std::vector<int64_t> split_sizes_;
  const int64_t dim_;
  std::vector<int64_t> input_dims_;
};

// Unbind: rank-dropping views along `dim`; backward stacks (not concats).
class UnbindView : public Function {
 public:
  static constexpr char kType[] = "UnbindViewFunction";

  explicit UnbindView(int64_t dim);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const int64_t dim_;
  std::vector<int64_t> input_dims_;
};

// Materializing copy used by Tensor::Contiguous() / Reshape fallback.
class ContiguousCopy : public Function {
 public:
  static constexpr char kType[] = "ContiguousCopyFunction";

  explicit ContiguousCopy(LayoutEvent event = LayoutEvent::kContiguousCopy,
                          const char *label = "Contiguous");
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const LayoutEvent event_;
  const char *label_;
};

}  // namespace infini_train::autograd
