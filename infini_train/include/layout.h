#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace infini_train {
class Tensor;
namespace layout {

using Shape = std::vector<int64_t>;

int64_t CheckedProduct(int64_t a, int64_t b);
int64_t Numel(const Shape &sizes);
int64_t NormalizeDim(int64_t dim, size_t rank);
Shape DenseStrides(const Shape &sizes);
Shape BroadcastShape(const Shape &a, const Shape &b);
struct MatrixLayout {
  bool transposed;
  int leading_dim;
  // -1 means a single constant batch pitch cannot express the prefix.
  int64_t batch_stride;
};
std::optional<MatrixLayout> DescribeMatrix(const Tensor &tensor);
std::optional<MatrixLayout> LinearMatrix(const Tensor &tensor);
Shape InferSizes(Shape target, size_t count);
std::optional<Shape> ViewStrides(const Tensor &input, const Shape &target);

enum class Path { kView, kNative, kFallback, kExplicitCopy };

struct Event {
  std::string op;
  std::string device;
  Shape sizes;
  Shape strides;
  size_t storage_offset;
  size_t bytes_copied;
  Path path;
  std::string reason;
};

// Per-thread policy, nestable so a reference run cannot change other workers.
struct Options {
  std::function<void(const Event &)> feedback;
  bool force_dense = false;
  bool reject_fallback = false;
  // Keep the unfused composition available for numerical and performance
  // comparisons without disabling the generic view implementation.
  bool reference_attention = false;
};

class Scope {
 public:
  explicit Scope(Options options);
  ~Scope();
  Scope(const Scope &) = delete;
  Scope &operator=(const Scope &) = delete;

 private:
  Options previous_;
};

bool UseReferenceAttention();
void Report(const char *op, const Tensor &tensor, Path path,
            const char *reason);
std::shared_ptr<Tensor> Prepare(const char *op,
                                const std::shared_ptr<Tensor> &input,
                                bool supported, const char *reason);
std::shared_ptr<Tensor> Materialize(const Tensor &input);
void CopyStrided(const Tensor &src, Tensor &dst);

}  // namespace layout
}  // namespace infini_train
