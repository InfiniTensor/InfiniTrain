#pragma once

#include <stddef.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace infini_train {
class Tensor;

// Per-thread instrumentation. No event allocation unless explicitly enabled.
struct StrideEvent {
  std::string op;
  std::string reason;
  bool copied;
  std::vector<int64_t> sizes;
  std::vector<int64_t> strides;
  int64_t offset;
};

class StrideFeedback {
 public:
  static void Enable(bool enabled);
  static void ForceDense(bool enabled);
  static bool DenseRequired();
  static void Record(const std::string &op, const Tensor &input, bool copied,
                     const char *reason);
  static std::vector<StrideEvent> Drain();
};

// Checked metadata transforms. These return detached aliases for use inside
// Function::Forward. Use Tensor's public operations to record gradients.
class TensorLayout {
 public:
  using Shape = std::vector<int64_t>;
  using Ptr = std::shared_ptr<Tensor>;
  static int64_t Count(const Shape &dims);
  static Shape Dense(const Shape &dims);
  static int64_t Axis(int64_t dim, int64_t rank);
  static Shape Infer(Shape dims, int64_t count);
  static std::optional<Shape> ViewStrides(const Tensor &t, const Shape &dims);
  static Ptr View(const Tensor &t, const Shape &dims);
  static Ptr Permute(const Tensor &t, Shape order);
  static Ptr Transpose(const Tensor &t, int64_t a, int64_t b);
  static Ptr Slice(const Tensor &t, Shape starts, Shape ends,
                   const Shape &steps);
  static Ptr Expand(const Tensor &t, Shape dims);
  static void MarkWrite(Tensor &t);
  static Ptr Materialize(const Tensor &t);
  static Ptr Prepare(const Ptr &t, const std::string &op, size_t index);

 private:
  static Ptr Alias(const Tensor &t, Shape dims, Shape strides,
                   int64_t offset = 0);
};
}  // namespace infini_train
