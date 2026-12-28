#include "infini_train/include/layout.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::layout {
namespace {
thread_local Options options;
}

int64_t CheckedProduct(int64_t a, int64_t b) {
  if (a < 0 || b < 0) {
    throw std::invalid_argument("Negative size or stride");
  }
  if (a && b > std::numeric_limits<int64_t>::max() / a) {
    throw std::overflow_error("Tensor size or stride overflow");
  }
  return a * b;
}

int64_t Numel(const Shape &sizes) {
  int64_t count = 1;
  for (int64_t size : sizes) {
    count = CheckedProduct(count, size);
  }
  return count;
}

int64_t NormalizeDim(int64_t dim, size_t rank) {
  if (dim < 0) {
    dim += static_cast<int64_t>(rank);
  }
  if (dim < 0 || static_cast<size_t>(dim) >= rank) {
    throw std::out_of_range("Dimension out of range");
  }
  return dim;
}

Shape DenseStrides(const Shape &sizes) {
  Shape strides(sizes.size());
  int64_t pitch = 1;
  for (size_t i = sizes.size(); i-- > 0;) {
    strides[i] = pitch;
    pitch = CheckedProduct(pitch, std::max<int64_t>(sizes[i], 1));
  }
  return strides;
}

Shape BroadcastShape(const Shape &a, const Shape &b) {
  Shape shape(std::max(a.size(), b.size()));
  for (size_t i = 0; i < shape.size(); ++i) {
    const auto x = i < a.size() ? a[a.size() - 1 - i] : 1;
    const auto y = i < b.size() ? b[b.size() - 1 - i] : 1;
    if (x != y && x != 1 && y != 1) {
      throw std::invalid_argument("Incompatible broadcast dimensions");
    }
    shape[shape.size() - 1 - i] = x == 1 ? y : x;
  }
  return shape;
}

std::optional<MatrixLayout> DescribeMatrix(const Tensor &tensor) {
  const auto &shape = tensor.Dims();
  const auto &stride = tensor.Strides();
  if (shape.size() < 2) {
    return std::nullopt;
  }
  const size_t prefix = shape.size() - 2;
  const auto row = stride[prefix];
  const auto col = stride.back();
  const bool normal = col == 1 && row >= shape.back();
  const bool transposed = row == 1 && col >= shape[prefix];
  const auto pitch = normal ? row : col;
  if ((!normal && !transposed) || pitch > std::numeric_limits<int>::max()) {
    if (tensor.IsContiguous() &&
        shape.back() <= std::numeric_limits<int>::max()) {
      return MatrixLayout{false, static_cast<int>(shape.back()),
                          shape[prefix] * shape.back()};
    }
    return std::nullopt;
  }
  int64_t batch_stride = 0;
  int64_t count = 1;
  for (size_t i = prefix; i-- > 0;) {
    if (shape[i] <= 1) {
      continue;
    }
    if (count == 1) {
      batch_stride = stride[i];
    } else if (stride[i] != CheckedProduct(count, batch_stride)) {
      batch_stride = -1;
      break;
    }
    count = CheckedProduct(count, shape[i]);
  }
  return MatrixLayout{!normal, static_cast<int>(pitch), batch_stride};
}

std::optional<MatrixLayout> LinearMatrix(const Tensor &tensor) {
  const auto &dims = tensor.Dims();
  if (dims.size() < 2 || !dims.back()) {
    return std::nullopt;
  }
  if (dims.size() == 2 || tensor.IsContiguous()) {
    return DescribeMatrix(tensor);
  }
  Shape matrix{static_cast<int64_t>(tensor.NumElements() / dims.back()),
               dims.back()};
  auto strides = ViewStrides(tensor, matrix);
  if (!strides) {
    return std::nullopt;
  }
  return DescribeMatrix(Tensor(tensor, matrix, *strides, 0));
}

Shape InferSizes(Shape target, size_t count) {
  std::optional<size_t> infer;
  int64_t known = 1;
  for (size_t i = 0; i < target.size(); ++i) {
    if (target[i] == -1) {
      if (infer) {
        throw std::invalid_argument("Only one inferred dimension is allowed");
      }
      infer = i;
    } else {
      known = CheckedProduct(known, target[i]);
    }
  }
  if (infer) {
    if (known == 0 || count % known != 0) {
      throw std::invalid_argument("Cannot infer unambiguous view size");
    }
    target[*infer] = static_cast<int64_t>(count / known);
  } else if (static_cast<size_t>(known) != count) {
    throw std::invalid_argument("View changes element count");
  }
  return target;
}

std::optional<Shape> ViewStrides(const Tensor &input, const Shape &target) {
  const auto &sizes = input.Dims();
  const auto &strides = input.Strides();
  if (input.NumElements() == 0 || sizes.empty()) {
    return target == sizes ? strides : DenseStrides(target);
  }

  // Walk physical runs from the innermost axis. Target axes may factor
  // a run, but none may cross a gap or change the iteration order.
  Shape result(target.size());
  size_t next = target.size();
  int64_t count = 1;
  // A trailing singleton can have a distinct pitch. Preserve it for
  // trailing factors of size one, even when the run has no active axis.
  int64_t unit = strides.back();
  auto consume = [&]() {
    int64_t covered = 1;
    while (next > 0 && (covered < count || target[next - 1] == 1)) {
      --next;
      result[next] = CheckedProduct(unit, covered);
      covered = CheckedProduct(covered, target[next]);
    }
    return covered == count;
  };
  for (size_t i = sizes.size(); i-- > 0;) {
    if (sizes[i] == 1) {
      continue;
    }
    if (strides[i] != CheckedProduct(count, unit)) {
      if (!consume()) {
        return std::nullopt;
      }
      count = 1;
      unit = strides[i];
    }
    count = CheckedProduct(count, sizes[i]);
  }
  if (!consume() || next != 0) {
    return std::nullopt;
  }
  return result;
}

Scope::Scope(Options value) : previous_(std::move(options)) {
  options = std::move(value);
}
Scope::~Scope() { options = std::move(previous_); }

bool UseReferenceAttention() {
  return options.reference_attention || options.force_dense;
}

void Report(const char *op, const Tensor &tensor, Path path,
            const char *reason) {
  if (options.feedback) {
    bool copy = path == Path::kFallback || path == Path::kExplicitCopy;
    options.feedback({op, tensor.GetDevice().ToString(), tensor.Dims(),
                      tensor.Strides(), tensor.StorageOffset(),
                      copy ? tensor.SizeInBytes() : 0, path, reason});
  }
  if (path == Path::kFallback && options.reject_fallback) {
    throw std::runtime_error(std::string(op) + ": " + reason);
  }
}

std::shared_ptr<Tensor> Prepare(const char *op,
                                const std::shared_ptr<Tensor> &input,
                                bool supported, const char *reason) {
  if (!input || input->IsContiguous()) {
    return input;
  }
  if (supported && !options.force_dense) {
    Report(op, *input, Path::kNative, "native strided access");
    return input;
  }
  Report(op, *input, Path::kFallback,
         options.force_dense ? "forced dense reference" : reason);
  return Materialize(*input);
}

std::shared_ptr<Tensor> Materialize(const Tensor &input) {
  auto output =
      std::make_shared<Tensor>(input.Dims(), input.Dtype(), input.GetDevice());
  output->CopyFrom(input);
  output->set_sequence_parallel(input.sequence_parallel());
  output->set_is_expert_parallel(input.is_expert_parallel());
  return output;
}

void CopyStrided(const Tensor &src, Tensor &dst) {
  const auto device = dst.GetDevice();
  core::DeviceGuard guard(device);
  auto &dispatcher = Dispatcher::Instance();
  if (dispatcher.HasKernel({device.type(), "CopyStrided"})) {
    dispatcher.Call<void>({device.type(), "CopyStrided"}, &src, &dst);
    return;
  }

  // A backend without a strided kernel can still use its device copy API.
  // Never dereference a non-CPU pointer on the host.
  const size_t width = kDataTypeToSize.at(src.Dtype());
  const auto *from = static_cast<const unsigned char *>(src.DataPtr());
  auto *to = static_cast<unsigned char *>(dst.DataPtr());
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto *stream = impl->GetStream(device);
  size_t run = 1;
  for (size_t i = src.Dims().size(); i-- > 0;) {
    if (src.Dims()[i] == 1) {
      continue;
    }
    if (src.Strides()[i] != static_cast<int64_t>(run) ||
        dst.Strides()[i] != static_cast<int64_t>(run)) {
      break;
    }
    run *= src.Dims()[i];
  }
  for (size_t i = 0; i < src.NumElements(); i += run) {
    auto *out = to + dst.LogicalOffset(i) * width;
    const auto *in = from + src.LogicalOffset(i) * width;
    if (device.type() == Device::DeviceType::kCPU) {
      std::memcpy(out, in, width * run);
    } else {
      impl->MemcpyAsync(out, in, width * run, core::MemcpyKind::kD2D, stream);
    }
  }
}
}  // namespace infini_train::layout
