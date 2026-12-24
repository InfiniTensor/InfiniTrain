#include "infini_train/include/tensor.h"

#include <ctype.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <unordered_map>

#include "Eigen/Dense"
#include "glog/logging.h"

#include "infini_train/include/autograd/accumulate.h"
#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/gather.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/autograd/no_op.h"
#include "infini_train/include/autograd/outer.h"
#include "infini_train/include/autograd/reduction.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/stride_feedback.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/init.h"

namespace infini_train {
PrintOptions &PrintOptions::Get() {
  static PrintOptions instance;
  return instance;
}

namespace {

size_t CheckedNumElements(const std::vector<int64_t> &dims, DataType dtype) {
  const size_t elem_size = kDataTypeToSize.at(dtype);
  bool has_zero = false;
  for (int64_t d : dims) {
    CHECK_GE(d, 0) << "Tensor dimension must be non-negative, got " << d;
    if (d == 0) {
      has_zero = true;
    }
  }
  if (has_zero) {
    return 0;
  }
  unsigned __int128 prod = 1;
  const unsigned __int128 max_i64 =
      static_cast<unsigned __int128>(std::numeric_limits<int64_t>::max());
  const unsigned __int128 max_size =
      static_cast<unsigned __int128>(std::numeric_limits<size_t>::max());
  for (int64_t d : dims) {
    const unsigned __int128 ud = static_cast<unsigned __int128>(d);
    CHECK(prod <= max_i64 / ud) << "Tensor num_elements overflow";
    prod *= ud;
  }
  CHECK(prod <= max_size / static_cast<unsigned __int128>(elem_size))
      << "Tensor byte size overflow";
  return static_cast<size_t>(prod);
}

std::vector<int64_t> ComputeContiguousStrides(
    const std::vector<int64_t> &dims) {
  if (dims.empty()) {
    return {};
  }
  std::vector<int64_t> strides(dims.size(), 1);
  unsigned __int128 stride = 1;
  const unsigned __int128 max_i64 =
      static_cast<unsigned __int128>(std::numeric_limits<int64_t>::max());
  for (int64_t i = static_cast<int64_t>(dims.size()) - 2; i >= 0; --i) {
    const int64_t extent = std::max<int64_t>(dims[i + 1], 1);
    CHECK(stride <= max_i64 / static_cast<unsigned __int128>(extent))
        << "Contiguous stride overflow";
    stride *= static_cast<unsigned __int128>(extent);
    strides[i] = static_cast<int64_t>(stride);
  }
  return strides;
}

bool ComputeIsContiguous(const std::vector<int64_t> &dims,
                         const std::vector<int64_t> &strides,
                         size_t num_elements) {
  CHECK_EQ(dims.size(), strides.size());
  if (num_elements == 0 || dims.empty()) {
    return true;
  }
  int64_t expected_stride = 1;
  for (int64_t d = static_cast<int64_t>(dims.size()) - 1; d >= 0; --d) {
    if (dims[d] == 1) {
      continue;
    }
    if (strides[d] != expected_stride) {
      return false;
    }
    expected_stride *= dims[d];
  }
  return true;
}

void ValidateStridedStorageBounds(const std::shared_ptr<TensorBuffer> &buffer,
                                  size_t byte_offset,
                                  const std::vector<int64_t> &dims,
                                  const std::vector<int64_t> &strides,
                                  DataType dtype, size_t num_elements) {
  CHECK_NOTNULL(buffer);
  CHECK_EQ(dims.size(), strides.size())
      << "Tensor dims and strides rank mismatch";
  const size_t elem_size = kDataTypeToSize.at(dtype);
  CHECK_EQ(byte_offset % elem_size, 0U)
      << "Tensor byte offset (" << byte_offset
      << ") must be aligned to element size (" << elem_size << ")";
  for (size_t i = 0; i < strides.size(); ++i) {
    CHECK_GE(strides[i], 0)
        << "Negative strides are not supported (dim=" << i
        << ", stride=" << strides[i] << ")";
  }
  if (num_elements == 0) {
    CHECK_LE(byte_offset, buffer->Size())
        << "Empty tensor offset exceeds TensorBuffer size";
    return;
  }
  unsigned __int128 max_elem_offset = 0;
  const unsigned __int128 max_size =
      static_cast<unsigned __int128>(std::numeric_limits<size_t>::max());
  for (size_t i = 0; i < dims.size(); ++i) {
    if (dims[i] > 1 && strides[i] > 0) {
      const unsigned __int128 span =
          static_cast<unsigned __int128>(dims[i] - 1) *
          static_cast<unsigned __int128>(strides[i]);
      CHECK(span <= max_size - max_elem_offset)
          << "Strided address span overflow";
      max_elem_offset += span;
    }
  }
  CHECK(max_elem_offset <=
        (max_size / static_cast<unsigned __int128>(elem_size)) - 1)
      << "Strided byte span overflow";
  const unsigned __int128 span_bytes =
      (max_elem_offset + 1) * static_cast<unsigned __int128>(elem_size);
  CHECK(span_bytes <= max_size - static_cast<unsigned __int128>(byte_offset))
      << "Strided offset + span overflow";
  CHECK(static_cast<unsigned __int128>(byte_offset) + span_bytes <=
        static_cast<unsigned __int128>(buffer->Size()))
      << "Strided view exceeds TensorBuffer bounds: offset=" << byte_offset
      << ", required_span=" << static_cast<size_t>(span_bytes)
      << ", buffer_size=" << buffer->Size();
}

}  // namespace

TensorBuffer::TensorBuffer(Device device, size_t size)
    : device_(device), size_(size) {
  if (size_ == 0) {
    data_ = nullptr;
    return;
  }
  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  impl->MallocAsync(&data_, size_, impl->GetStream(device));
}

TensorBuffer::~TensorBuffer() {
  if (data_ == nullptr) {
    return;
  }
  core::DeviceGuard guard(device_);
  auto *impl = core::GetDeviceGuardImpl(device_.type());
  impl->FreeAsync(data_, impl->GetStream(device_));
}

void *TensorBuffer::DataPtr() { return data_; }

const void *TensorBuffer::DataPtr() const { return data_; }

Device TensorBuffer::GetDevice() const { return device_; }

size_t TensorBuffer::Size() const { return size_; }

void Tensor::RefreshContiguity() {
  is_contiguous_ = ComputeIsContiguous(dims_, strides_, num_elements_);
}

// Tensor implementation
Tensor::Tensor(const std::vector<int64_t> &dims, DataType dtype, Device device,
               bool requires_grad)
    : dims_(dims), dtype_(dtype), requires_grad_(requires_grad) {
  num_elements_ = CheckedNumElements(dims_, dtype_);
  strides_ = ComputeContiguousStrides(dims_);
  buffer_ = std::make_shared<TensorBuffer>(
      device, kDataTypeToSize.at(dtype_) * num_elements_);
  RefreshContiguity();
}

Tensor::Tensor(const Tensor &tensor, size_t offset,
               const std::vector<int64_t> &dims)
    : buffer_(tensor.buffer_),
      dims_(dims),
      dtype_(tensor.dtype_),
      is_expert_parallel_(tensor.is_expert_parallel_) {
  CHECK(tensor.IsContiguous())
      << "Contiguous slice constructor requires a contiguous source tensor; "
         "use explicit strided view constructor instead.";
  CHECK_LE(offset, std::numeric_limits<size_t>::max() - tensor.offset_)
      << "Tensor byte offset addition overflow";
  offset_ = tensor.offset_ + offset;
  num_elements_ = CheckedNumElements(dims_, dtype_);
  strides_ = ComputeContiguousStrides(dims_);
  ValidateStridedStorageBounds(buffer_, offset_, dims_, strides_, dtype_,
                               num_elements_);
  sequence_parallel_ = tensor.sequence_parallel_;
  RefreshContiguity();
}

Tensor::Tensor(const Tensor &tensor, size_t byte_offset,
               const std::vector<int64_t> &dims,
               const std::vector<int64_t> &strides)
    : buffer_(tensor.buffer_),
      dims_(dims),
      strides_(strides),
      dtype_(tensor.dtype_),
      is_expert_parallel_(tensor.is_expert_parallel_) {
  CHECK_LE(byte_offset, std::numeric_limits<size_t>::max() - tensor.offset_)
      << "Tensor byte offset addition overflow";
  offset_ = tensor.offset_ + byte_offset;
  num_elements_ = CheckedNumElements(dims_, dtype_);
  ValidateStridedStorageBounds(buffer_, offset_, dims_, strides_, dtype_,
                               num_elements_);
  sequence_parallel_ = tensor.sequence_parallel_;
  RefreshContiguity();
}

std::shared_ptr<Tensor> Tensor::MakeStridedView(
    const std::shared_ptr<Tensor> &base, const std::vector<int64_t> &dims,
    const std::vector<int64_t> &strides, int64_t storage_offset_elems) {
  CHECK_NOTNULL(base);
  CHECK_NOTNULL(base->buffer_);
  CHECK_GE(storage_offset_elems, 0)
      << "storage_offset_elems must be non-negative, got "
      << storage_offset_elems;
  const size_t elem_size = kDataTypeToSize.at(base->dtype_);
  const unsigned __int128 max_size =
      static_cast<unsigned __int128>(std::numeric_limits<size_t>::max());
  CHECK(static_cast<unsigned __int128>(storage_offset_elems) <=
        max_size / static_cast<unsigned __int128>(elem_size))
      << "storage_offset_elems byte overflow";
  const size_t abs_byte_offset =
      static_cast<size_t>(storage_offset_elems) * elem_size;
  const size_t num_elements = CheckedNumElements(dims, base->dtype_);
  ValidateStridedStorageBounds(base->buffer_, abs_byte_offset, dims, strides,
                               base->dtype_, num_elements);

  auto view = std::make_shared<Tensor>();
  view->buffer_ = base->buffer_;
  view->offset_ = abs_byte_offset;
  view->dims_ = dims;
  view->strides_ = strides;
  view->num_elements_ = num_elements;
  view->dtype_ = base->dtype_;
  view->sequence_parallel_ = base->sequence_parallel_;
  view->is_expert_parallel_ = base->is_expert_parallel_;
  view->RefreshContiguity();
  return view;
}

std::vector<int64_t> Tensor::InferViewShape(
    size_t num_elements, const std::vector<int64_t> &dims) {
  std::vector<int64_t> resolved = dims;
  int64_t infer_idx = -1;
  unsigned __int128 known_product = 1;
  const unsigned __int128 max_i64 =
      static_cast<unsigned __int128>(std::numeric_limits<int64_t>::max());

  for (size_t i = 0; i < dims.size(); ++i) {
    if (dims[i] == -1) {
      CHECK_EQ(infer_idx, -1)
          << "Tensor::View/Reshape: only one dimension can be inferred (-1).";
      infer_idx = static_cast<int64_t>(i);
    } else {
      CHECK_GE(dims[i], 0)
          << "Tensor::View/Reshape: invalid negative dimension " << dims[i]
          << " at index " << i;
      if (dims[i] == 0) {
        known_product = 0;
      } else if (known_product > 0) {
        CHECK(known_product <= max_i64 / static_cast<unsigned __int128>(dims[i]))
            << "Tensor::View/Reshape: shape product overflows int64_t";
        known_product *= static_cast<unsigned __int128>(dims[i]);
      }
    }
  }

  const unsigned __int128 total = static_cast<unsigned __int128>(num_elements);
  if (infer_idx >= 0) {
    CHECK(known_product > 0)
        << "Tensor::View/Reshape: cannot infer -1 dimension when another "
           "dimension is 0.";
    CHECK(total % known_product == 0)
        << "Tensor::View/Reshape: shape is invalid for input of size "
        << num_elements;
    const unsigned __int128 inferred = total / known_product;
    CHECK(inferred <= max_i64)
        << "Tensor::View/Reshape: inferred dimension overflows int64_t";
    resolved[static_cast<size_t>(infer_idx)] = static_cast<int64_t>(inferred);
  } else {
    CHECK(known_product == total)
        << "Tensor::View/Reshape: element count mismatch (input=" << num_elements
        << ")";
  }
  return resolved;
}

std::optional<std::vector<int64_t>> Tensor::ComputeViewStrides(
    const std::vector<int64_t> &dims, const std::vector<int64_t> &strides,
    const std::vector<int64_t> &new_dims) {
  CHECK_EQ(dims.size(), strides.size());

  // Empty tensors touch no memory: any shape with 0 elements is view-compatible
  // and receives standard contiguous strides for `new_dims`.
  for (int64_t d : dims) {
    if (d == 0) {
      return ComputeContiguousStrides(new_dims);
    }
  }

  // Filter out size-1 dimensions so spurious strides on singleton axes never
  // break chunk merging (PyTorch c10::computeStride semantics).
  std::vector<int64_t> eff_dims;
  std::vector<int64_t> eff_strides;
  eff_dims.reserve(dims.size());
  eff_strides.reserve(dims.size());
  for (size_t i = 0; i < dims.size(); ++i) {
    if (dims[i] > 1) {
      eff_dims.push_back(dims[i]);
      eff_strides.push_back(strides[i]);
    }
  }

  // Scalar or all-size-1 tensor (num_elements == 1): any all-1s / scalar target
  // shape is trivially view-compatible.
  if (eff_dims.empty()) {
    return ComputeContiguousStrides(new_dims);
  }

  if (new_dims.empty()) {
    // Non-singleton tensor cannot be viewed as a 0-D scalar.
    return std::nullopt;
  }

  std::vector<int64_t> new_strides(new_dims.size(), 0);
  int64_t view_d = static_cast<int64_t>(new_dims.size()) - 1;
  int64_t chunk_base_stride = eff_strides.back();
  int64_t tensor_numel = 1;
  int64_t view_numel = 1;

  for (int64_t tensor_d = static_cast<int64_t>(eff_dims.size()) - 1;
       tensor_d >= 0; --tensor_d) {
    tensor_numel *= eff_dims[tensor_d];
    const bool end_of_chunk =
        (tensor_d == 0) ||
        (eff_strides[tensor_d - 1] != tensor_numel * chunk_base_stride);
    if (end_of_chunk) {
      while (view_d >= 0 &&
             (view_numel < tensor_numel || new_dims[view_d] == 1)) {
        new_strides[view_d] = view_numel * chunk_base_stride;
        view_numel *= new_dims[view_d];
        --view_d;
      }
      if (view_numel != tensor_numel) {
        return std::nullopt;
      }
      if (tensor_d > 0) {
        chunk_base_stride = eff_strides[tensor_d - 1];
        tensor_numel = 1;
        view_numel = 1;
      }
    }
  }
  if (view_d != -1) {
    return std::nullopt;
  }
  return new_strides;
}

std::shared_ptr<Tensor> Tensor::MakeViewNoGrad(
    const std::shared_ptr<Tensor> &input, const std::vector<int64_t> &dims) {
  CHECK_NOTNULL(input);
  const auto target_dims = InferViewShape(input->NumElements(), dims);
  const auto maybe_strides =
      ComputeViewStrides(input->Dims(), input->Strides(), target_dims);
  CHECK(maybe_strides.has_value())
      << "Tensor::View: requested view shape is not compatible with input "
         "tensor's size and stride (at least one dimension spans across two "
         "contiguous subspaces). Use Reshape() or Contiguous()->View() instead.";
  return MakeStridedView(input, target_dims, *maybe_strides,
                         input->StorageOffset());
}

std::shared_ptr<Tensor> Tensor::MakeTransposeViewNoGrad(
    const std::shared_ptr<Tensor> &input, int64_t dim0, int64_t dim1) {
  CHECK_NOTNULL(input);
  const int64_t ndim = static_cast<int64_t>(input->Dims().size());
  if (ndim == 0) {
    CHECK((dim0 == 0 || dim0 == -1) && (dim1 == 0 || dim1 == -1))
        << "Tensor::Transpose: invalid dim for 0-D scalar tensor (dim0=" << dim0
        << ", dim1=" << dim1 << ").";
    return MakeStridedView(input, {}, {}, input->StorageOffset());
  }
  const int64_t d0 = dim0 < 0 ? dim0 + ndim : dim0;
  const int64_t d1 = dim1 < 0 ? dim1 + ndim : dim1;
  CHECK_GE(d0, 0) << "Tensor::Transpose: dim0 out of range (" << dim0
                  << " for ndim=" << ndim << ").";
  CHECK_LT(d0, ndim) << "Tensor::Transpose: dim0 out of range (" << dim0
                     << " for ndim=" << ndim << ").";
  CHECK_GE(d1, 0) << "Tensor::Transpose: dim1 out of range (" << dim1
                  << " for ndim=" << ndim << ").";
  CHECK_LT(d1, ndim) << "Tensor::Transpose: dim1 out of range (" << dim1
                     << " for ndim=" << ndim << ").";

  auto new_dims = input->Dims();
  auto new_strides = input->Strides();
  std::swap(new_dims[static_cast<size_t>(d0)],
            new_dims[static_cast<size_t>(d1)]);
  std::swap(new_strides[static_cast<size_t>(d0)],
            new_strides[static_cast<size_t>(d1)]);
  return MakeStridedView(input, new_dims, new_strides, input->StorageOffset());
}

std::shared_ptr<Tensor> Tensor::MakePermuteViewNoGrad(
    const std::shared_ptr<Tensor> &input, const std::vector<int64_t> &dims) {
  CHECK_NOTNULL(input);
  const int64_t ndim = static_cast<int64_t>(input->Dims().size());
  CHECK_EQ(static_cast<int64_t>(dims.size()), ndim)
      << "Tensor::Permute: number of dims in permutation (" << dims.size()
      << ") does not match tensor rank (" << ndim << ").";

  std::vector<bool> seen(static_cast<size_t>(ndim), false);
  std::vector<int64_t> new_dims(static_cast<size_t>(ndim));
  std::vector<int64_t> new_strides(static_cast<size_t>(ndim));
  const auto &in_dims = input->Dims();
  const auto &in_strides = input->Strides();
  for (int64_t i = 0; i < ndim; ++i) {
    const int64_t raw_d = dims[static_cast<size_t>(i)];
    const int64_t d = raw_d < 0 ? raw_d + ndim : raw_d;
    CHECK_GE(d, 0) << "Tensor::Permute: dim out of range (" << raw_d
                   << " for ndim=" << ndim << ").";
    CHECK_LT(d, ndim) << "Tensor::Permute: dim out of range (" << raw_d
                      << " for ndim=" << ndim << ").";
    CHECK(!seen[static_cast<size_t>(d)])
        << "Tensor::Permute: duplicate dimension " << d << " in permutation.";
    seen[static_cast<size_t>(d)] = true;
    new_dims[static_cast<size_t>(i)] = in_dims[static_cast<size_t>(d)];
    new_strides[static_cast<size_t>(i)] = in_strides[static_cast<size_t>(d)];
  }
  return MakeStridedView(input, new_dims, new_strides, input->StorageOffset());
}

void Tensor::NormalizeSliceParams(const std::vector<int64_t> &dims,
                                  const std::vector<int64_t> &starts,
                                  const std::vector<int64_t> &ends,
                                  const std::vector<int64_t> &steps,
                                  std::vector<int64_t> *norm_starts,
                                  std::vector<int64_t> *norm_ends,
                                  std::vector<int64_t> *norm_steps,
                                  std::vector<int64_t> *out_dims) {
  const size_t ndim = dims.size();
  CHECK_EQ(starts.size(), ndim) << "Tensor::Slice: starts rank mismatch.";
  CHECK_EQ(ends.size(), ndim) << "Tensor::Slice: ends rank mismatch.";
  CHECK_EQ(steps.size(), ndim) << "Tensor::Slice: steps rank mismatch.";

  norm_starts->resize(ndim);
  norm_ends->resize(ndim);
  norm_steps->resize(ndim);
  out_dims->resize(ndim);

  for (size_t i = 0; i < ndim; ++i) {
    const int64_t dim_size = dims[i];
    const int64_t step = steps[i];
    CHECK_GT(step, 0)
        << "Tensor::Slice: step must be strictly positive (dim=" << i
        << ", step=" << step << "; step=0 and negative steps are unsupported).";

    int64_t s = starts[i];
    if (s < 0) {
      s += dim_size;
    }
    s = std::clamp<int64_t>(s, 0, dim_size);

    int64_t e = ends[i];
    if (e < 0) {
      e += dim_size;
    }
    e = std::clamp<int64_t>(e, 0, dim_size);
    if (e < s) {
      e = s;
    }

    const int64_t out_d = (e > s) ? ((e - s - 1) / step + 1) : 0;
    (*norm_starts)[i] = s;
    (*norm_ends)[i] = e;
    (*norm_steps)[i] = step;
    (*out_dims)[i] = out_d;
  }
}

std::shared_ptr<Tensor> Tensor::MakeSliceViewNoGrad(
    const std::shared_ptr<Tensor> &input, const std::vector<int64_t> &starts,
    const std::vector<int64_t> &ends, const std::vector<int64_t> &steps) {
  CHECK_NOTNULL(input);
  const auto &in_dims = input->Dims();
  const auto &in_strides = input->Strides();
  const size_t ndim = in_dims.size();

  std::vector<int64_t> norm_starts, norm_ends, norm_steps, new_dims;
  NormalizeSliceParams(in_dims, starts, ends, steps, &norm_starts, &norm_ends,
                       &norm_steps, &new_dims);

  bool is_empty = false;
  for (int64_t d : new_dims) {
    if (d == 0) {
      is_empty = true;
      break;
    }
  }

  const unsigned __int128 max_i64 =
      static_cast<unsigned __int128>(std::numeric_limits<int64_t>::max());
  std::vector<int64_t> new_strides(ndim, 0);
  unsigned __int128 offset_elems =
      static_cast<unsigned __int128>(input->StorageOffset());

  for (size_t i = 0; i < ndim; ++i) {
    const unsigned __int128 s_in = static_cast<unsigned __int128>(in_strides[i]);
    const unsigned __int128 step_u =
        static_cast<unsigned __int128>(norm_steps[i]);
    CHECK(step_u == 0 || s_in <= max_i64 / step_u)
        << "Tensor::Slice: strided step multiplication overflows int64_t.";
    new_strides[i] = static_cast<int64_t>(s_in * step_u);

    if (!is_empty && norm_starts[i] > 0 && in_strides[i] > 0) {
      const unsigned __int128 start_u =
          static_cast<unsigned __int128>(norm_starts[i]);
      CHECK(start_u <= max_i64 / s_in)
          << "Tensor::Slice: start * stride overflows int64_t.";
      const unsigned __int128 delta = start_u * s_in;
      CHECK(delta <= max_i64 - offset_elems)
          << "Tensor::Slice: storage offset overflows int64_t.";
      offset_elems += delta;
    }
  }

  return MakeStridedView(input, new_dims, new_strides,
                         static_cast<int64_t>(offset_elems));
}

std::shared_ptr<Tensor> Tensor::MakeExpandViewNoGrad(
    const std::shared_ptr<Tensor> &input,
    const std::vector<int64_t> &target_dims) {
  CHECK_NOTNULL(input);
  const auto &in_dims = input->Dims();
  const auto &in_strides = input->Strides();
  const size_t in_rank = in_dims.size();
  const size_t out_rank = target_dims.size();
  CHECK_GE(out_rank, in_rank)
      << "Tensor::Expand: target rank (" << out_rank
      << ") must be >= input rank (" << in_rank << ").";

  const size_t lead = out_rank - in_rank;
  std::vector<int64_t> new_dims(out_rank, 0);
  std::vector<int64_t> new_strides(out_rank, 0);

  for (size_t i = 0; i < lead; ++i) {
    const int64_t req = target_dims[i];
    CHECK_GE(req, 0)
        << "Tensor::Expand: newly prepended dimension at index " << i
        << " cannot be negative (got " << req << "; -1 is only allowed on "
        << "existing dimensions).";
    new_dims[i] = req;
    new_strides[i] = 0;
  }

  for (size_t j = 0; j < in_rank; ++j) {
    const size_t i = lead + j;
    const int64_t req = target_dims[i];
    if (req == -1) {
      new_dims[i] = in_dims[j];
      new_strides[i] = in_strides[j];
    } else {
      CHECK_GE(req, 0)
          << "Tensor::Expand: invalid negative dimension " << req
          << " at index " << i << ".";
      if (req == in_dims[j]) {
        new_dims[i] = in_dims[j];
        new_strides[i] = in_strides[j];
      } else if (in_dims[j] == 1) {
        new_dims[i] = req;
        new_strides[i] = 0;
      } else {
        LOG(FATAL) << "Tensor::Expand: expanded size (" << req
                   << ") must match existing size (" << in_dims[j]
                   << ") at non-singleton dimension " << i << ".";
      }
    }
  }

  return MakeStridedView(input, new_dims, new_strides, input->StorageOffset());
}

Tensor::Tensor(const float *data, const std::vector<int64_t> &dims,
               DataType dtype, Device device)
    : dims_(dims), dtype_(dtype) {
  // TODO(dcj): support more datatype
  CHECK(dtype == DataType::kFLOAT32);
  num_elements_ = CheckedNumElements(dims_, dtype_);
  strides_ = ComputeContiguousStrides(dims_);

  buffer_ = std::make_shared<TensorBuffer>(
      device, kDataTypeToSize.at(dtype_) * num_elements_);
  RefreshContiguity();

  if (num_elements_ > 0) {
    CHECK_NOTNULL(data);
    core::DeviceGuard guard(device);
    auto *impl = core::GetDeviceGuardImpl(device.type());
    impl->MemcpyAsync(buffer_->DataPtr(), data, buffer_->Size(),
                      device.type() == Device::DeviceType::kCPU
                          ? core::MemcpyKind::kD2D
                          : core::MemcpyKind::kH2D,
                      impl->GetStream(device));
  }
}

void Tensor::SetData(const Tensor &tensor, size_t offset, bool preserve_data) {
  CHECK(tensor.GetDevice() == GetDevice());
  CHECK(tensor.Dtype() == Dtype());
  CHECK(IsContiguous()) << "Tensor::SetData requires contiguous destination";
  CHECK(tensor.IsContiguous()) << "Tensor::SetData requires contiguous source";
  CHECK_LE(offset, std::numeric_limits<size_t>::max() - tensor.offset_)
      << "Tensor::SetData byte offset overflow";
  const size_t new_offset = tensor.offset_ + offset;
  const auto new_strides = ComputeContiguousStrides(dims_);
  ValidateStridedStorageBounds(tensor.buffer_, new_offset, dims_, new_strides,
                               dtype_, num_elements_);

  if (preserve_data) {
    // Create a view of original tensor buffer
    auto new_tensor = Tensor(tensor, offset, Dims());
    // Copy in original data
    new_tensor.CopyFrom(*this);
  }

  buffer_ = tensor.buffer_;
  offset_ = new_offset;
  strides_ = new_strides;
  RefreshContiguity();
}

Device Tensor::GetDevice() const { return buffer_->GetDevice(); }

void *Tensor::DataPtr() {
  if (!buffer_ || buffer_->DataPtr() == nullptr) {
    CHECK_EQ(offset_, 0U);
    return nullptr;
  }
  return reinterpret_cast<uint8_t *>(buffer_->DataPtr()) + offset_;
}

const void *Tensor::DataPtr() const {
  if (!buffer_ || buffer_->DataPtr() == nullptr) {
    CHECK_EQ(offset_, 0U);
    return nullptr;
  }
  return reinterpret_cast<const uint8_t *>(buffer_->DataPtr()) + offset_;
}

size_t Tensor::SizeInBytes() const {
  return kDataTypeToSize.at(dtype_) * num_elements_;
}

std::shared_ptr<TensorBuffer> Tensor::storage() const { return buffer_; }

const std::vector<int64_t> &Tensor::Dims() const { return dims_; }

const std::vector<int64_t> &Tensor::Strides() const { return strides_; }

int64_t Tensor::Stride(int64_t dim) const {
  const int64_t ndim = static_cast<int64_t>(dims_.size());
  if (dim < 0) {
    dim += ndim;
  }
  CHECK_GE(dim, 0);
  CHECK_LT(dim, ndim);
  return strides_[dim];
}

int64_t Tensor::StorageOffset() const {
  const size_t elem_size = kDataTypeToSize.at(dtype_);
  CHECK_EQ(offset_ % elem_size, 0U)
      << "Tensor byte offset is not aligned to element size";
  return static_cast<int64_t>(offset_ / elem_size);
}

size_t Tensor::ByteOffset() const { return offset_; }

size_t Tensor::NumElements() const { return num_elements_; }

DataType Tensor::Dtype() const { return dtype_; }

bool Tensor::SharesStorage(const Tensor &other) const {
  return buffer_ != nullptr && buffer_.get() == other.buffer_.get();
}

bool Tensor::HasInternalOverlap() const {
  if (num_elements_ <= 1) {
    return false;
  }
  std::vector<std::pair<int64_t, int64_t>> stride_size;
  stride_size.reserve(dims_.size());
  for (size_t i = 0; i < dims_.size(); ++i) {
    if (dims_[i] > 1) {
      if (strides_[i] == 0) {
        return true;
      }
      stride_size.emplace_back(strides_[i], dims_[i]);
    }
  }
  if (stride_size.size() <= 1) {
    return false;
  }
  std::sort(stride_size.begin(), stride_size.end());
  unsigned __int128 max_reach = 0;
  for (const auto &[stride, size] : stride_size) {
    if (static_cast<unsigned __int128>(stride) <= max_reach) {
      return true;
    }
    max_reach += static_cast<unsigned __int128>(size - 1) *
                 static_cast<unsigned __int128>(stride);
  }
  return false;
}

void Tensor::set_sequence_parallel(bool enabled) {
  sequence_parallel_ = enabled;
}

bool Tensor::sequence_parallel() const { return sequence_parallel_; }

std::shared_ptr<Tensor> Tensor::Detach() const {
  return std::make_shared<Tensor>(*this, 0, dims_, strides_);
}

void Tensor::Fill(Scalar value) {
  CHECK(!HasInternalOverlap())
      << "Tensor::Fill does not allow writing to a tensor with internal memory "
         "overlap (e.g., expanded zero-stride view).";
  CHECK(!(requires_grad_ && !is_leaf_))
      << "Tensor::Fill does not allow in-place modification of a non-leaf "
         "tensor that requires grad (e.g., differentiable View sharing "
         "Storage).";
  auto device = GetDevice();
  if (!IsContiguous()) {
    CHECK(core::BackendSupportsStridedOp(device.type(), core::StridedOp::kFill))
        << "Tensor::Fill on backend " << device.ToString()
        << " does not support non-contiguous in-place writes (refusing to "
           "silently write into a temporary copy).";
    core::RecordNativeStridedHit(*this, "Tensor::Fill", "strided_fill");
  }
  if (num_elements_ == 0) {
    BumpStorageVersion();
    return;
  }
  core::DeviceGuard guard(device);
  auto kernel = Dispatcher::Instance().GetKernel({device.type(), "Fill"});
  kernel.Call<void>(shared_from_this(), value);
  BumpStorageVersion();
}

Eigen::Map<
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
Tensor::EigenMatrix() {
  CHECK(IsContiguous()) << "Tensor::EigenMatrix requires a contiguous tensor";
  const int64_t bs = std::accumulate(dims_.rbegin() + 1, dims_.rend(), 1,
                                     std::multiplies<int64_t>());
  return Eigen::Map<
      Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
      reinterpret_cast<float *>(DataPtr()), bs, *dims_.rbegin());
}

Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic, Eigen::RowMajor>>
Tensor::EigenVector() {
  CHECK(IsContiguous()) << "Tensor::EigenVector requires a contiguous tensor";
  CHECK_EQ(dims_.size(), 1);
  return Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic, Eigen::RowMajor>>(
      reinterpret_cast<float *>(DataPtr()), 1, dims_[0]);
}

Tensor Tensor::ContiguousCopy() const {
  if (IsContiguous()) {
    return Tensor(*this, 0, dims_, strides_);
  }
  const auto device = GetDevice();
  const auto device_type = device.type();
  CHECK(Dispatcher::Instance().HasKernel({device_type, "Contiguous"}))
      << "Backend " << device.ToString()
      << " does not register a 'Contiguous' kernel; refusing silent "
         "non-contiguous materialization (see ISS-001).";
  core::DeviceGuard guard(device);
  auto view = std::make_shared<Tensor>(*this, 0, dims_, strides_);
  auto materialized = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device_type, "Contiguous"}, view);
  return *materialized;
}

Tensor Tensor::To(Device device) {
  const auto buffer_device = buffer_->GetDevice();
  if (device == buffer_device) {
    auto new_tensor = Tensor(*this, 0, dims_, strides_);
    new_tensor.requires_grad_ = requires_grad_;
    new_tensor.sequence_parallel_ = sequence_parallel_;
    new_tensor.is_expert_parallel_ = is_expert_parallel_;
    if (grad_) {
      new_tensor.grad_ = std::make_unique<Tensor>(*grad_.get(), 0, grad_->dims_,
                                                  grad_->strides_);
    }
    return new_tensor;
  }

  // Materialize non-contiguous source on its home device before D2H/H2D so
  // logical element order is preserved without requiring shared_from_this().
  if (!IsContiguous()) {
    core::RecordMaterialization(*this, "Tensor::To(Device)",
                                "cross_device_copy_non_contiguous");
  }
  Tensor contig_src = ContiguousCopy();

  Tensor new_tensor(dims_, dtype_, device);
  if (num_elements_ > 0) {
    if (device.type() == Device::DeviceType::kCPU) {
      // D2H
      core::DeviceGuard guard(buffer_device);
      auto impl = core::GetDeviceGuardImpl(buffer_device.type());
      impl->MemcpyAsync(new_tensor.DataPtr(), contig_src.DataPtr(),
                        SizeInBytes(), core::MemcpyKind::kD2H,
                        impl->GetStream(buffer_device));

    } else if (buffer_device.type() == Device::DeviceType::kCPU) {
      // H2D
      core::DeviceGuard guard(device);
      auto *impl = core::GetDeviceGuardImpl(device.type());
      impl->MemcpyAsync(new_tensor.DataPtr(), contig_src.DataPtr(),
                        SizeInBytes(), core::MemcpyKind::kH2D,
                        impl->GetStream(device));
    } else {
      // P2P
      //  1. D2H
      Tensor cpu_tensor = contig_src.To(Device());
      //  2. H2D
      // FIXME: Use the destination device for the guard, runtime
      // implementation, and stream when cross-backend copies are supported.
      core::DeviceGuard guard(buffer_device);
      auto *impl = core::GetDeviceGuardImpl(buffer_device.type());
      impl->MemcpyAsync(new_tensor.DataPtr(), cpu_tensor.DataPtr(),
                        SizeInBytes(), core::MemcpyKind::kH2D,
                        impl->GetStream(buffer_device));
    }
  }

  if (grad_) {
    new_tensor.grad_ = std::make_unique<Tensor>(grad_->To(device));
  }

  new_tensor.requires_grad_ = requires_grad_;
  new_tensor.sequence_parallel_ = sequence_parallel_;
  new_tensor.is_expert_parallel_ = is_expert_parallel_;

  return new_tensor;
}

Tensor Tensor::To(DataType dtype) {
  if (dtype == dtype_) {
    auto new_tensor = Tensor(*this, 0, dims_, strides_);
    new_tensor.requires_grad_ = requires_grad_;
    new_tensor.sequence_parallel_ = sequence_parallel_;
    new_tensor.is_expert_parallel_ = is_expert_parallel_;
    if (grad_) {
      new_tensor.grad_ = std::make_unique<Tensor>(*grad_.get(), 0, grad_->dims_,
                                                  grad_->strides_);
    }
    return new_tensor;
  }

  auto device = GetDevice();
  core::DeviceGuard guard(device);

  std::shared_ptr<Tensor> src_for_cast;
  if (IsContiguous()) {
    src_for_cast = std::make_shared<Tensor>(*this, 0, dims_, strides_);
  } else if (core::BackendSupportsStridedOp(device.type(),
                                            core::StridedOp::kCast)) {
    core::RecordNativeStridedHit(*this, "Tensor::To(DataType)", "strided_cast");
    src_for_cast = std::make_shared<Tensor>(*this, 0, dims_, strides_);
  } else {
    core::RecordMaterialization(*this, "Tensor::To(DataType)",
                                "cast_input_non_contiguous");
    src_for_cast = std::make_shared<Tensor>(ContiguousCopy());
  }
  auto kernel = Dispatcher::Instance().GetKernel({device.type(), "Cast"});
  auto new_tensor =
      *kernel.Call<std::shared_ptr<Tensor>>(src_for_cast, dtype);

  if (grad_) {
    new_tensor.grad_ = std::make_unique<Tensor>(grad_->To(dtype));
  }

  new_tensor.requires_grad_ = requires_grad_;
  new_tensor.sequence_parallel_ = sequence_parallel_;
  new_tensor.is_expert_parallel_ = is_expert_parallel_;
  return new_tensor;
}

void Tensor::CopyFrom(const Tensor &src) {
  CHECK(Dtype() == src.Dtype())
      << "Tensor::CopyFrom dtype mismatch: dst=" << static_cast<int>(Dtype())
      << " src=" << static_cast<int>(src.Dtype());
  CHECK_EQ(NumElements(), src.NumElements())
      << "Tensor::CopyFrom element count mismatch";
  CHECK(Dims() == src.Dims()) << "Tensor::CopyFrom shape mismatch";
  CHECK(!HasInternalOverlap())
      << "Tensor::CopyFrom cannot write into a tensor with internal memory "
         "overlap.";
  CHECK(IsContiguous())
      << "Tensor::CopyFrom currently requires a contiguous destination tensor.";
  CHECK(!(requires_grad_ && !is_leaf_))
      << "Tensor::CopyFrom does not allow in-place modification of a non-leaf "
         "tensor that requires grad (e.g., differentiable View sharing "
         "Storage).";

  if (num_elements_ == 0) {
    return;
  }

  const size_t nbytes = SizeInBytes();
  const Device dst_dev = GetDevice();
  const Device src_dev = src.GetDevice();

  // Materialize non-contiguous source, or stage through a temporary contiguous
  // copy if src and dst alias overlapping byte ranges of the same Storage.
  Tensor staged_src;
  const Tensor *copy_src = &src;
  if (!src.IsContiguous()) {
    core::RecordMaterialization(src, "Tensor::CopyFrom",
                                "copy_from_src_non_contiguous");
    staged_src = src.ContiguousCopy();
    copy_src = &staged_src;
  } else if (SharesStorage(src)) {
    const size_t dst_begin = offset_;
    const size_t dst_end = offset_ + nbytes;
    const size_t src_begin = src.offset_;
    const size_t src_end = src.offset_ + nbytes;
    if (dst_begin == src_begin) {
      return;  // Exact self-copy is a no-op.
    }
    const bool ranges_overlap = (dst_begin < src_end) && (src_begin < dst_end);
    if (ranges_overlap) {
      staged_src = Tensor(dims_, dtype_, src_dev);
      core::DeviceGuard guard(src_dev);
      auto *impl = core::GetDeviceGuardImpl(src_dev.type());
      impl->MemcpyAsync(staged_src.DataPtr(), src.DataPtr(), nbytes,
                        core::MemcpyKind::kD2D, impl->GetStream(src_dev));
      copy_src = &staged_src;
    }
  }

  if (dst_dev == src_dev) {
    core::DeviceGuard guard(dst_dev);
    auto *impl = core::GetDeviceGuardImpl(dst_dev.type());
    impl->MemcpyAsync(DataPtr(), copy_src->DataPtr(), nbytes,
                      core::MemcpyKind::kD2D, impl->GetStream(dst_dev));
  } else if (dst_dev.type() == Device::DeviceType::kCPU) {
    // D2H
    core::DeviceGuard guard(src_dev);
    auto *impl = core::GetDeviceGuardImpl(src_dev.type());
    impl->MemcpyAsync(DataPtr(), copy_src->DataPtr(), nbytes,
                      core::MemcpyKind::kD2H, impl->GetStream(src_dev));
  } else if (src_dev.type() == Device::DeviceType::kCPU) {
    // H2D
    core::DeviceGuard guard(dst_dev);
    auto *impl = core::GetDeviceGuardImpl(dst_dev.type());
    impl->MemcpyAsync(DataPtr(), copy_src->DataPtr(), nbytes,
                      core::MemcpyKind::kH2D, impl->GetStream(dst_dev));
  } else {
    // TODO(dcj): maybe support p2p api later
    // P2P
    //  1. D2H
    Tensor cpu_tensor(dims_, dtype_, Device());
    cpu_tensor.CopyFrom(*copy_src);
    //  2. H2D
    core::DeviceGuard guard(dst_dev);
    auto *impl = core::GetDeviceGuardImpl(dst_dev.type());
    impl->MemcpyAsync(DataPtr(), cpu_tensor.DataPtr(), nbytes,
                      core::MemcpyKind::kH2D, impl->GetStream(dst_dev));
  }
  BumpStorageVersion();
}

void Tensor::CopyFrom(const std::shared_ptr<Tensor> &src) { CopyFrom(*src); }

// operator overloading
std::shared_ptr<Tensor> Tensor::Equals(const std::shared_ptr<Tensor> &other) {
  return std::make_shared<autograd::Equals>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Equals(float scalar) {
  return std::make_shared<autograd::EqualsScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Lt(const std::shared_ptr<Tensor> &other) {
  return std::make_shared<autograd::Lt>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Lt(float scalar) {
  return std::make_shared<autograd::LtScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Gt(const std::shared_ptr<Tensor> &other) {
  return std::make_shared<autograd::Gt>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Gt(float scalar) {
  return std::make_shared<autograd::GtScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Le(const std::shared_ptr<Tensor> &other) {
  return std::make_shared<autograd::Le>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Le(float scalar) {
  return std::make_shared<autograd::LeScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Ge(const std::shared_ptr<Tensor> &other) {
  return std::make_shared<autograd::Ge>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Ge(float scalar) {
  return std::make_shared<autograd::GeScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::And(const std::shared_ptr<Tensor> &other) {
  return std::make_shared<autograd::And>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Or(const std::shared_ptr<Tensor> &other) {
  return std::make_shared<autograd::Or>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Add(const std::shared_ptr<Tensor> &other) {
  CHECK_EQ(static_cast<int>(GetDevice().type()),
           static_cast<int>(other->GetDevice().type()));
  return std::make_shared<autograd::Add>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Add(float scalar) {
  return std::make_shared<autograd::AddScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Sub(const std::shared_ptr<Tensor> &other) {
  CHECK_EQ(static_cast<int>(GetDevice().type()),
           static_cast<int>(other->GetDevice().type()));
  return std::make_shared<autograd::Sub>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Mul(const std::shared_ptr<Tensor> &other) {
  CHECK_EQ(static_cast<int>(GetDevice().type()),
           static_cast<int>(other->GetDevice().type()));
  return std::make_shared<autograd::Mul>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Mul(float scalar) {
  return std::make_shared<autograd::MulScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Div(const std::shared_ptr<Tensor> &other) {
  CHECK_EQ(static_cast<int>(GetDevice().type()),
           static_cast<int>(other->GetDevice().type()));
  return std::make_shared<autograd::Div>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Neg() {
  return std::make_shared<autograd::Neg>()->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Reciprocal() {
  return std::make_shared<autograd::Reciprocal>()->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Sin() {
  return std::make_shared<autograd::Sin>()->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Cos() {
  return std::make_shared<autograd::Cos>()->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Tanh() {
  return std::make_shared<autograd::Tanh>()->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Pow(float exponent) {
  return std::make_shared<autograd::Pow>(exponent)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Rsqrt() {
  return std::make_shared<autograd::Rsqrt>()->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Exp() {
  return std::make_shared<autograd::Exp>()->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Log() {
  return std::make_shared<autograd::Log>()->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Mean(int64_t dim, bool keep_dim) {
  return std::make_shared<autograd::Mean>(dim, keep_dim)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Sum(int64_t dim, bool keep_dim) {
  return std::make_shared<autograd::Sum>(dim, keep_dim)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Min(int64_t dim, bool keep_dim) {
  return std::make_shared<autograd::Min>(dim, keep_dim)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Max(int64_t dim, bool keep_dim) {
  return std::make_shared<autograd::Max>(dim, keep_dim)
      ->Apply({shared_from_this()})[0];
}

std::vector<std::shared_ptr<Tensor>> Tensor::Split(int split_size, int dim) {
  const int64_t ndim = static_cast<int64_t>(dims_.size());
  CHECK_GT(ndim, 0) << "Tensor::Split: cannot split a 0-D scalar tensor.";
  CHECK_GT(split_size, 0)
      << "Tensor::Split: split_size must be positive (got " << split_size
      << ").";
  if (dim < 0) {
    dim += static_cast<int>(ndim);
  }
  CHECK_GE(dim, 0) << "Tensor::Split: dim out of range.";
  CHECK_LT(dim, ndim) << "Tensor::Split: dim out of range.";
  return std::make_shared<autograd::Split>(static_cast<int64_t>(split_size),
                                           dim)
      ->Apply({shared_from_this()});
}

std::vector<std::shared_ptr<Tensor>> Tensor::Split(
    const std::vector<int64_t> &split_sections, int dim) {
  const int64_t ndim = static_cast<int64_t>(dims_.size());
  CHECK_GT(ndim, 0) << "Tensor::Split: cannot split a 0-D scalar tensor.";
  if (dim < 0) {
    dim += static_cast<int>(ndim);
  }
  CHECK_GE(dim, 0) << "Tensor::Split: dim out of range.";
  CHECK_LT(dim, ndim) << "Tensor::Split: dim out of range.";
  return std::make_shared<autograd::Split>(split_sections, dim)
      ->Apply({shared_from_this()});
}

std::vector<std::shared_ptr<Tensor>> Tensor::Chunk(int64_t chunks, int dim) {
  const int64_t ndim = static_cast<int64_t>(dims_.size());
  CHECK_GT(ndim, 0) << "Tensor::Chunk: cannot chunk a 0-D scalar tensor.";
  CHECK_GT(chunks, 0) << "Tensor::Chunk: chunks must be positive (got "
                      << chunks << ").";
  if (dim < 0) {
    dim += static_cast<int>(ndim);
  }
  CHECK_GE(dim, 0) << "Tensor::Chunk: dim out of range.";
  CHECK_LT(dim, ndim) << "Tensor::Chunk: dim out of range.";
  const int64_t dim_size = dims_[static_cast<size_t>(dim)];
  if (dim_size == 0) {
    return Split(std::vector<int64_t>(static_cast<size_t>(chunks), 0), dim);
  }
  // Overflow-safe ceil(dim_size / chunks); matches PyTorch torch.chunk which
  // returns fewer than `chunks` tensors when dim_size is not divisible and
  // the last chunk is absorbed.
  const int64_t split_size = 1 + (dim_size - 1) / chunks;
  return std::make_shared<autograd::Split>(split_size, dim)
      ->Apply({shared_from_this()});
}

std::shared_ptr<Tensor> Tensor::Gather(int dim,
                                       const std::shared_ptr<Tensor> &index) {
  CHECK(GetDevice() == index->GetDevice())
      << "index must be on the same device as input.";
  return std::make_shared<autograd::Gather>(dim)->Apply(
      {shared_from_this(), index})[0];
}

std::shared_ptr<Tensor> Tensor::RepeatInterleave(int64_t repeat, int64_t dim) {
  if (dim < 0) {
    dim += dims_.size();
  }
  return std::make_shared<autograd::RepeatInterleave>(repeat, dim)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::View(const std::vector<int64_t> &dims) {
  const auto target_dims = InferViewShape(num_elements_, dims);
  CHECK(ComputeViewStrides(dims_, strides_, target_dims).has_value())
      << "Tensor::View: view size is not compatible with input tensor's size "
         "and stride (at least one dimension spans across two contiguous "
         "subspaces). Use Reshape() or Contiguous()->View() instead.";
  return std::make_shared<autograd::NoOp>(target_dims)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Reshape(const std::vector<int64_t> &dims) {
  const auto target_dims = InferViewShape(num_elements_, dims);
  if (ComputeViewStrides(dims_, strides_, target_dims).has_value()) {
    return std::make_shared<autograd::NoOp>(target_dims)
        ->Apply({shared_from_this()})[0];
  }
  core::RecordMaterialization(*this, "Reshape", "reshape_incompatible_stride");
  return Contiguous()->View(target_dims);
}

std::shared_ptr<Tensor> Tensor::Contiguous() {
  if (IsContiguous()) {
    return shared_from_this();
  }
  return std::make_shared<autograd::Contiguous>()->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Flatten(int64_t start, int64_t end) {
  auto ndim = dims_.size();
  auto start_dim = start >= 0 ? start : start + ndim;
  auto end_dim = end >= 0 ? end : end + ndim;
  CHECK(start_dim >= 0 && end_dim >= start_dim && end_dim <= ndim);

  std::vector<int64_t> new_shape;
  int64_t flatten_size = 1;
  for (int64_t i = 0; i < ndim; ++i) {
    if (i < start_dim || i > end_dim) {
      new_shape.push_back(dims_[i]);
    } else {
      flatten_size *= dims_[i];
      if (i == end_dim) {
        new_shape.push_back(flatten_size);
      }
    }
  }

  return Reshape(new_shape);
}

std::shared_ptr<Tensor> Tensor::Squeeze(int64_t dim) {
  std::vector<int64_t> new_shape = dims_;
  if (dim < 0) {
    dim += new_shape.size();
  }
  CHECK_GE(dim, 0);
  CHECK_LT(dim, new_shape.size());
  CHECK_EQ(new_shape[dim], 1)
      << "Cannot squeeze dim " << dim << " because size (" << new_shape[dim]
      << ") != 1.";

  new_shape.erase(new_shape.begin() + dim);

  return View(new_shape);
}

std::shared_ptr<Tensor> Tensor::Unsqueeze(int64_t dim) {
  if (dim < 0) {
    dim += dims_.size() + 1;
  }
  CHECK_GE(dim, 0);
  CHECK_LE(dim, dims_.size());

  std::vector<int64_t> new_shape = dims_;
  new_shape.insert(new_shape.begin() + dim, 1);

  return View(new_shape);
}

std::shared_ptr<Tensor> Tensor::Slice(const std::vector<int64_t> &starts,
                                      const std::vector<int64_t> &ends,
                                      const std::vector<int64_t> &steps) {
  return std::make_shared<autograd::Slice>(starts, ends, steps)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Slice(int64_t dim, int64_t start, int64_t end,
                                      int64_t step) {
  // Slice only on one dimension
  if (dim < 0) {
    dim += dims_.size();
  }
  CHECK_GE(dim, 0);
  CHECK_LT(dim, dims_.size());
  std::vector<int64_t> starts(dims_.size(), 0);
  std::vector<int64_t> ends = dims_;
  std::vector<int64_t> steps(dims_.size(), 1);

  starts[dim] = start;
  ends[dim] = end;
  steps[dim] = step;
  return Slice(starts, ends, steps);
}

std::shared_ptr<Tensor> Tensor::Narrow(int64_t dim, int64_t start,
                                       int64_t length) {
  const int64_t ndim = static_cast<int64_t>(dims_.size());
  CHECK_GT(ndim, 0) << "Tensor::Narrow: cannot narrow a 0-D scalar tensor.";
  if (dim < 0) {
    dim += ndim;
  }
  CHECK_GE(dim, 0) << "Tensor::Narrow: dim out of range.";
  CHECK_LT(dim, ndim) << "Tensor::Narrow: dim out of range.";

  const int64_t dim_size = dims_[static_cast<size_t>(dim)];
  int64_t norm_start = start;
  if (norm_start < 0) {
    norm_start += dim_size;
  }
  CHECK_GE(norm_start, 0) << "Tensor::Narrow: start out of range (" << start
                          << " for dim size " << dim_size << ").";
  CHECK_LE(norm_start, dim_size)
      << "Tensor::Narrow: start out of range (" << start << " for dim size "
      << dim_size << ").";
  CHECK_GE(length, 0) << "Tensor::Narrow: length must be non-negative (got "
                      << length << ").";
  CHECK_LE(length, dim_size - norm_start)
      << "Tensor::Narrow: start (" << norm_start << ") + length (" << length
      << ") exceeds dim size (" << dim_size << ").";

  return Slice(dim, norm_start, norm_start + length, 1);
}

std::shared_ptr<Tensor> Tensor::Expand(const std::vector<int64_t> &dims) {
  return std::make_shared<autograd::Expand>(dims)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Transpose(int dim0, int dim1) {
  return std::make_shared<autograd::Transpose>(dim0, dim1)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Permute(const std::vector<int64_t> &dims) {
  return std::make_shared<autograd::Permute>(dims)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::MaskedFill(const std::shared_ptr<Tensor> &mask,
                                           float value) {
  return std::make_shared<autograd::Mask>(mask, value)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Matmul(const std::shared_ptr<Tensor> &other) {
  return std::make_shared<autograd::Matmul>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Outer(const std::shared_ptr<Tensor> &other) {
  // TODO(zbl): Use Reshape + MatMul
  return std::make_shared<autograd::Outer>()->Apply(
      {shared_from_this(), other})[0];
}

// distribution
std::shared_ptr<Tensor> Tensor::Uniform(float from, float to,
                                        std::optional<std::mt19937> generator) {
  return nn::init::Uniform(shared_from_this(), from, to, generator);
}

// autograd related
std::shared_ptr<Tensor> Tensor::RequiresGrad() {
  requires_grad_ = true;
  return shared_from_this();
}

std::shared_ptr<Tensor> Tensor::grad() const { return grad_; };
void Tensor::set_grad(const std::shared_ptr<Tensor> &grad) {
  if (grad) {
    CHECK(grad->GetDevice() == GetDevice());
    CHECK(grad->Dtype() == Dtype());
    CHECK(grad->Dims() == Dims());
    grad_ = grad;
  } else {
    grad_.reset();
  }
}

bool Tensor::requires_grad() const { return requires_grad_; }
void Tensor::set_requires_grad(bool requires_grad) {
  requires_grad_ = requires_grad;
}

bool Tensor::is_expert_parallel() const { return is_expert_parallel_; }
void Tensor::set_is_expert_parallel(bool is_expert_parallel) {
  is_expert_parallel_ = is_expert_parallel;
}

bool Tensor::is_leaf() const { return is_leaf_; }
void Tensor::set_is_leaf(bool is_leaf) { is_leaf_ = is_leaf; }

std::shared_ptr<autograd::Function> Tensor::grad_fn() const { return grad_fn_; }
void Tensor::set_grad_fn(std::shared_ptr<autograd::Function> grad_fn) {
  grad_fn_ = grad_fn;
}

int Tensor::output_idx() const { return output_idx_; }
void Tensor::set_output_idx(int output_idx) { output_idx_ = output_idx; }

void Tensor::ZeroGrad(bool set_to_none) {
  if (grad_) {
    if (set_to_none) {
      grad_.reset();
    } else {
      grad_->Fill(0.0);
    }
  }
}

void Tensor::MarkGradOverwriteOnNextAccum() { grad_overwrite_once_ = true; }

bool Tensor::ConsumeGradOverwriteFlag() {
  bool flag = grad_overwrite_once_;
  grad_overwrite_once_ = false;
  return flag;
}

void Tensor::Backward(std::shared_ptr<Tensor> gradient, bool retain_graph,
                      bool create_graph) const {
  CHECK(!retain_graph && !create_graph) << "Not implemented yet!";
  if (grad_fn_) {
    if (!gradient) {
      CHECK_EQ(dims_.size(), 0);
      gradient =
          std::make_shared<Tensor>(std::vector<int64_t>{}, dtype_, GetDevice());
      gradient->Fill(1.0);
    } else {
      CHECK_EQ(static_cast<int>(GetDevice().type()),
               static_cast<int>(gradient->GetDevice().type()));
      CHECK_EQ(static_cast<int>(dtype_), static_cast<int>(gradient->Dtype()));
      CHECK_EQ(dims_.size(), gradient->Dims().size());
      for (int idx = 0; idx < dims_.size(); ++idx) {
        CHECK_EQ(dims_[idx], gradient->Dims()[idx]);
      }
    }
    grad_fn_->BackwardPartial(gradient, output_idx_);
  }
}

std::shared_ptr<autograd::AccumulateGrad> Tensor::grad_accumulator() {
  CHECK_EQ(grad_fn_, nullptr)
      << "grad_accumulator() should only be called on leaf tensors";

  if (!requires_grad_) {
    return nullptr;
  }

  // TODO(dcj): should lock in multi-thread environment

  if (grad_accumulator_ == nullptr) {
    grad_accumulator_ =
        std::make_shared<autograd::AccumulateGrad>(shared_from_this());
  }

  return grad_accumulator_;
}

void Tensor::ResetAccumulator() {
  if (grad_accumulator_) {
    grad_accumulator_.reset();
  }
}

void Tensor::RegisterPreAccumulateGradHook(
    std::shared_ptr<autograd::PreAccumulateGradHook> hook) {
  CHECK(requires_grad_)
      << "cannot register a hook on a tensor that doesn't require gradient";

  CHECK_EQ(grad_fn_, nullptr)
      << "pre accumulate grad hooks cannot be registered on non-leaf tensors";

  pre_accumulate_grad_hook_ = hook;
}

autograd::PreAccumulateGradHook *Tensor::pre_accumulate_grad_hook() const {
  return pre_accumulate_grad_hook_.get();
}

void Tensor::RegisterPostAccumulateGradHook(
    std::shared_ptr<autograd::PostAccumulateGradHook> hook) {
  CHECK(requires_grad_)
      << "cannot register a hook on a tensor that doesn't require gradient";

  CHECK_EQ(grad_fn_, nullptr)
      << "post accumulate grad hooks cannot be registered on non-leaf tensors";

  post_accumulate_grad_hook_ = hook;
}

autograd::PostAccumulateGradHook *Tensor::post_accumulate_grad_hook() const {
  return post_accumulate_grad_hook_.get();
}

std::ostream &operator<<(std::ostream &os, const Tensor &tensor) {
  os << "Tensor(data_ptr=" << static_cast<const void *>(tensor.DataPtr())
     << ", dims=[";
  for (const auto &dim : tensor.Dims()) {
    os << dim << ", ";
  }
  os << "], strides=[";
  for (const auto &stride : tensor.Strides()) {
    os << stride << ", ";
  }
  os << "], offset=" << tensor.StorageOffset()
     << ", contiguous=" << tensor.IsContiguous()
     << ", dtype=" << kDataTypeToDesc.at(tensor.Dtype())
     << ", requires_grad=" << tensor.requires_grad() << ")";
  return os;
}

std::shared_ptr<Tensor> operator==(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return a->Equals(b);
}

std::shared_ptr<Tensor> operator==(const std::shared_ptr<Tensor> &t,
                                   float scalar) {
  return t->Equals(scalar);
}

std::shared_ptr<Tensor> operator<(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return a->Lt(b);
}

std::shared_ptr<Tensor> operator<(const std::shared_ptr<Tensor> &a,
                                  float scalar) {
  return a->Lt(scalar);
}

std::shared_ptr<Tensor> operator<(float scalar,
                                  const std::shared_ptr<Tensor> &a) {
  return a->Gt(scalar);
}

std::shared_ptr<Tensor> operator>(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return a->Gt(b);
}

std::shared_ptr<Tensor> operator>(const std::shared_ptr<Tensor> &a,
                                  float scalar) {
  return a->Gt(scalar);
}

std::shared_ptr<Tensor> operator>(float scalar,
                                  const std::shared_ptr<Tensor> &a) {
  return a->Lt(scalar);
}

std::shared_ptr<Tensor> operator<=(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return a->Le(b);
}

std::shared_ptr<Tensor> operator<=(const std::shared_ptr<Tensor> &a,
                                   float scalar) {
  return a->Le(scalar);
}

std::shared_ptr<Tensor> operator<=(float scalar,
                                   const std::shared_ptr<Tensor> &a) {
  return a->Ge(scalar);
}

std::shared_ptr<Tensor> operator>=(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return a->Ge(b);
}

std::shared_ptr<Tensor> operator>=(const std::shared_ptr<Tensor> &a,
                                   float scalar) {
  return a->Ge(scalar);
}

std::shared_ptr<Tensor> operator>=(float scalar,
                                   const std::shared_ptr<Tensor> &a) {
  return a->Le(scalar);
}

std::shared_ptr<Tensor> operator&(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return a->And(b);
}

std::shared_ptr<Tensor> operator|(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return a->Or(b);
}

std::shared_ptr<Tensor> operator+(const std::shared_ptr<Tensor> &t1,
                                  const std::shared_ptr<Tensor> &t2) {
  return t1->Add(t2);
}

std::shared_ptr<Tensor> operator+(float scalar,
                                  const std::shared_ptr<Tensor> &t) {
  return t->Add(scalar);
}

std::shared_ptr<Tensor> operator+(const std::shared_ptr<Tensor> &t,
                                  float scalar) {
  return t->Add(scalar);
}

std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor> &t1,
                                  const std::shared_ptr<Tensor> &t2) {
  return t1->Sub(t2);
}

std::shared_ptr<Tensor> operator-(float scalar,
                                  const std::shared_ptr<Tensor> &t) {
  return t->Neg()->Add(scalar);
}

std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor> &t,
                                  float scalar) {
  return t->Add(-scalar);
}

std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor> &t) {
  return t->Neg();
}

std::shared_ptr<Tensor> operator*(const std::shared_ptr<Tensor> &t1,
                                  const std::shared_ptr<Tensor> &t2) {
  return t1->Mul(t2);
}

std::shared_ptr<Tensor> operator*(float scalar,
                                  const std::shared_ptr<Tensor> &t) {
  return t->Mul(scalar);
}

std::shared_ptr<Tensor> operator*(const std::shared_ptr<Tensor> &t,
                                  float scalar) {
  return t->Mul(scalar);
}

std::shared_ptr<Tensor> operator/(const std::shared_ptr<Tensor> &t1,
                                  const std::shared_ptr<Tensor> &t2) {
  return t1->Div(t2);
}

std::shared_ptr<Tensor> operator/(float scalar,
                                  const std::shared_ptr<Tensor> &t) {
  return t->Reciprocal()->Mul(scalar);
}

std::shared_ptr<Tensor> operator/(const std::shared_ptr<Tensor> &t,
                                  float scalar) {
  return t->Mul(1.0f / scalar);
}

void Tensor::SaveAsNpy(const std::string &path) const {
  // TODO(zbl): support other dtypes
  CHECK(dtype_ == DataType::kFLOAT32);

  const size_t num_elements = NumElements();
  const size_t num_bytes = num_elements * sizeof(float);

  // Prepare host buffer
  auto impl = core::GetDeviceGuardImpl(GetDevice().type());

  impl->SynchronizeDevice(GetDevice());

  Tensor cpu_tensor(dims_, dtype_, Device());
  cpu_tensor.CopyFrom(*this);

  impl->SynchronizeDevice(GetDevice());

  // Write .npy file
  std::ofstream file(path, std::ios::binary);
  CHECK(file.is_open()) << "Failed to open file for writing: " << path;

  // Write magic string
  file.write("\x93NUMPY", 6);

  // Write version
  uint8_t major = 1;
  uint8_t minor = 0;
  file.put(major);
  file.put(minor);

  // Construct header
  std::ostringstream header_ss;
  header_ss << "{'descr': '<f4', 'fortran_order': False, 'shape': (";
  for (size_t i = 0; i < dims_.size(); ++i) {
    header_ss << dims_[i];
    if (i != dims_.size() - 1) {
      header_ss << ", ";
    }
  }
  if (dims_.size() == 1) {
    header_ss << ",";
  }
  header_ss << ") }";

  std::string header = header_ss.str();

  // Pad header to 16-byte alignment
  size_t header_len = header.size() + 1;  // +1 for newline
  size_t padding = 16 - ((10 + header_len) % 16);
  header.append(padding, ' ');
  header += '\n';

  uint16_t header_size = static_cast<uint16_t>(header.size());
  file.write(reinterpret_cast<const char *>(&header_size), sizeof(header_size));
  file.write(header.c_str(), header.size());

  // Write data
  file.write(reinterpret_cast<const char *>(cpu_tensor.DataPtr()), num_bytes);

  file.close();
}

void Tensor::SetPrintOptions(std::optional<int64_t> precision,
                             std::optional<int64_t> threshold,
                             std::optional<int64_t> edge_items,
                             std::optional<int64_t> linewidth,
                             std::optional<std::string> profile,
                             std::optional<bool> sci_mode) {
  PrintOptions &opts = PrintOptions::Get();
  if (profile) {
    // ref: https://github.com/pytorch/pytorch/blob/main/torch/_tensor_str.py
    std::string &profile_name = *profile;
    std::transform(profile_name.begin(), profile_name.end(),
                   profile_name.begin(), ::tolower);
    if (profile_name == "default") {
      opts.precision = 4;
      opts.threshold = 1000;
      opts.edge_items = 3;
      opts.linewidth = 80;
      opts.sci_mode = std::nullopt;
    } else if (profile_name == "short") {
      opts.precision = 4;
      opts.threshold = 100;
      opts.edge_items = 2;
      opts.linewidth = 80;
      opts.sci_mode = std::nullopt;
    } else if (profile_name == "full") {
      opts.precision = 4;
      opts.threshold = std::numeric_limits<int64_t>::max();
      opts.edge_items = 3;
      opts.linewidth = 80;
      opts.sci_mode = std::nullopt;
    } else {
      LOG(WARNING) << "Undefined profile name: " << profile_name;
    }
  }

  if (precision) {
    opts.precision = *precision;
  }
  if (threshold) {
    opts.threshold = *threshold;
  }
  if (edge_items) {
    opts.edge_items = *edge_items;
  }
  if (linewidth) {
    opts.linewidth = *linewidth;
  }
  if (sci_mode) {
    opts.sci_mode = *sci_mode;
  }
}

void Tensor::Print(std::ostream &os) const {
  /*
      Print tensor in torch.tensor/np.array style.
  */
  // TODO(zbl): support other dtypes
  CHECK(dtype_ == DataType::kFLOAT32);

  const size_t num_elements = NumElements();

  auto impl = core::GetDeviceGuardImpl(GetDevice().type());

  impl->SynchronizeDevice(GetDevice());

  Tensor cpu_tensor(dims_, dtype_, Device());
  cpu_tensor.CopyFrom(*this);

  impl->SynchronizeDevice(GetDevice());

  const float *buffer = static_cast<float *>(cpu_tensor.DataPtr());

  const PrintOptions &opts = PrintOptions::Get();
  const int64_t precision = opts.precision;
  const int64_t threshold = opts.threshold;
  const int64_t edge_items = opts.edge_items;
  const int64_t linewidth = opts.linewidth;
  const int64_t base_indent = 8;  // length of "tensor(["

  bool use_sci = opts.sci_mode.value_or(false);
  if (!opts.sci_mode.has_value()) {
    for (int idx = 0; idx < NumElements(); ++idx) {
      const auto v = buffer[idx];
      float abs_v = std::fabs(v);
      if ((abs_v > 0.0f && abs_v < 1e-4f) || abs_v >= 1e+4f) {
        use_sci = true;
        break;
      }
    }
  }

  auto format_float = [&](float val) -> std::string {
    std::ostringstream ss;
    if (use_sci) {
      ss << std::scientific << std::setprecision(precision);
    } else {
      ss << std::fixed << std::setprecision(precision);
    }
    ss << val;
    return ss.str();
  };

  std::vector<std::string> str_vals(num_elements);
  size_t max_width = 0;
  for (size_t i = 0; i < num_elements; ++i) {
    str_vals[i] = format_float(buffer[i]);
    max_width = std::max(max_width, str_vals[i].length());
  }

  const int ndim = dims_.size();

  if (ndim == 0) {
    os << "Tensor(";
    if (num_elements == 0) {
      os << "[], ";
    } else {
      os << str_vals[0] << ", ";
    }
    os << "dtype=float32, shape=())\n";
    return;
  }

  std::function<void(int, size_t, int)> print_rec;
  print_rec = [&](int dim, size_t offset, int indent) {
    os << "[";
    size_t step = 1;
    for (int d = dim + 1; d < ndim; ++d) {
      step *= dims_[d];
    }
    int n = dims_[dim];

    if (dim == ndim - 1) {
      if (n <= 2 * edge_items || num_elements <= threshold) {
        int line_len = base_indent + indent + 1;
        for (int i = 0; i < n; ++i) {
          if (i > 0) {
            os << ", ";
            line_len += 2;
          }
          std::string item = str_vals[offset + i];
          if (linewidth > 0 && line_len + max_width > linewidth) {
            os << "\n" << std::string(base_indent + indent + 1, ' ');
            line_len = base_indent + indent + 1;
          }
          os << std::setw(max_width) << item;
          line_len += max_width;
        }
      } else {
        int line_len = base_indent + indent + 1;
        for (int i = 0; i < edge_items; ++i) {
          if (i > 0) {
            os << ", ";
            line_len += 2;
          }
          std::string item = str_vals[offset + i];
          if (linewidth > 0 && line_len + max_width > linewidth) {
            os << "\n" << std::string(base_indent + indent + 1, ' ');
            line_len = base_indent + indent + 1;
          }
          os << std::setw(max_width) << item;
          line_len += max_width;
        }
        os << ", ...";
        line_len += 5;  // length of ", ..."
        if (linewidth > 0 && line_len + max_width > linewidth) {
          os << "\n" << std::string(base_indent + indent + 1, ' ');
          line_len = base_indent + indent + 1;
        } else {
          os << ", ";
          line_len += 2;
        }
        for (int i = n - edge_items; i < n; ++i) {
          if (i > n - edge_items) {
            os << ", ";
            line_len += 2;
          }
          std::string item = str_vals[offset + i];
          if (linewidth > 0 && line_len + max_width > linewidth) {
            os << "\n" << std::string(base_indent + indent + 1, ' ');
            line_len = base_indent + indent + 1;
          }
          os << std::setw(max_width) << item;
          line_len += max_width;
        }
      }
    } else {
      if (n <= 2 * edge_items || num_elements <= threshold) {
        for (int i = 0; i < n; ++i) {
          if (i > 0) {
            if (dim < ndim - 2) {
              os << ",\n\n" << std::string(base_indent + indent, ' ');
            } else {
              os << ",\n" << std::string(base_indent + indent, ' ');
            }
          }
          print_rec(dim + 1, offset + i * step, indent + 1);
        }
      } else {
        for (int i = 0; i < edge_items; ++i) {
          if (i > 0) {
            if (dim < ndim - 2) {
              os << ",\n\n" << std::string(base_indent + indent, ' ');
            } else {
              os << ",\n" << std::string(base_indent + indent, ' ');
            }
          }
          print_rec(dim + 1, offset + i * step, indent + 1);
        }
        os << ",\n"
           << std::string(base_indent + indent, ' ') << "...\n"
           << std::string(base_indent + indent, ' ');
        for (int i = n - edge_items; i < n; ++i) {
          if (i > n - edge_items) {
            if (dim < ndim - 2) {
              os << ",\n\n" << std::string(base_indent + indent, ' ');
            } else {
              os << ",\n" << std::string(base_indent + indent, ' ');
            }
          }
          print_rec(dim + 1, offset + i * step, indent + 1);
        }
      }
    }
    os << "]";
  };

  os << "Tensor(";
  if (num_elements == 0) {
    os << "[], ";
  } else {
    print_rec(0, 0, 0);
    os << ", \n";
  }

  os << std::string(base_indent - 1, ' ') << "dtype=float32, shape=(";
  for (size_t i = 0; i < dims_.size(); ++i) {
    if (i > 0) {
      os << ", ";
    }
    os << dims_[i];
  }
  if (dims_.size() == 1) {
    os << ",";
  }
  os << "))\n";
}
}  // namespace infini_train
