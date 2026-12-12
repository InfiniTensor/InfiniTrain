#include <stdint.h>

#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

std::shared_ptr<Tensor> ContiguousForward(
    const std::shared_ptr<Tensor> &input) {
  if (input->IsContiguous()) {
    return std::make_shared<Tensor>(*input, 0, input->Dims(), input->Strides());
  }
  const auto &dims = input->Dims();
  const auto &in_strides = input->Strides();
  auto output =
      std::make_shared<Tensor>(dims, input->Dtype(), input->GetDevice());
  const size_t numel = input->NumElements();
  if (numel == 0) {
    return output;
  }

  const size_t elem_size = kDataTypeToSize.at(input->Dtype());
  const auto *in_bytes = static_cast<const uint8_t *>(input->DataPtr());
  auto *out_bytes = static_cast<uint8_t *>(output->DataPtr());
  const auto out_strides = Tensor::ComputeContiguousStrides(dims);
  const size_t ndim = dims.size();

  for (size_t linear = 0; linear < numel; ++linear) {
    int64_t rem = static_cast<int64_t>(linear);
    int64_t in_elem_offset = 0;
    for (size_t d = 0; d < ndim; ++d) {
      const int64_t coord = (out_strides[d] > 0) ? (rem / out_strides[d]) : 0;
      rem = (out_strides[d] > 0) ? (rem % out_strides[d]) : 0;
      in_elem_offset += coord * in_strides[d];
    }
    std::memcpy(out_bytes + linear * elem_size,
                in_bytes + in_elem_offset * static_cast<int64_t>(elem_size),
                elem_size);
  }
  return output;
}

// Build a zero-copy broadcast view: broadcast/leading dims get stride 0,
// other dims keep the input stride. The underlying TensorBuffer is shared.
std::shared_ptr<Tensor> ExpandForward(const std::shared_ptr<Tensor> &input,
                                      const std::vector<int64_t> &dims) {
  const auto &in_dims = input->Dims();
  const auto &in_strides = input->Strides();
  CHECK_GE(dims.size(), in_dims.size())
      << "Expand cannot reduce the number of dimensions";
  const size_t lead = dims.size() - in_dims.size();
  std::vector<int64_t> out_strides(dims.size(), 0);
  for (size_t i = 0; i < in_dims.size(); ++i) {
    CHECK(in_dims[i] == dims[lead + i] || in_dims[i] == 1)
        << "Expand dim mismatch at axis " << i;
    // in_dim == 1 expanded to N -> stride 0; otherwise keep input stride
    out_strides[lead + i] = (in_dims[i] == 1) ? 0 : in_strides[i];
  }
  return std::make_shared<Tensor>(*input, 0, dims, out_strides);
}

// Sum grad_output back over all broadcast dims into `input_dims`.
// Uses strided coordinate mapping so it is correct for non-contiguous
// grad_output and supports leading new dims + in_dim==1 broadcast dims.
std::shared_ptr<Tensor> ExpandBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  const auto &out_dims = grad_output->Dims();  // expanded dims
  CHECK_GE(out_dims.size(), input_dims.size());
  const size_t lead = out_dims.size() - input_dims.size();

  // Work on a contiguous copy so linear indexing is valid.
  auto contig = [&]() -> std::shared_ptr<Tensor> {
    if (grad_output->IsContiguous()) {
      return grad_output;
    }
    // ContiguousForward is registered as a CPU kernel; call it directly via
    // the local implementation to avoid device dispatcher recursion.
    const auto &dims = grad_output->Dims();
    const auto &in_strides = grad_output->Strides();
    auto output = std::make_shared<Tensor>(dims, grad_output->Dtype(),
                                           grad_output->GetDevice());
    const size_t numel = grad_output->NumElements();
    if (numel == 0) {
      return output;
    }
    const size_t elem_size = kDataTypeToSize.at(grad_output->Dtype());
    const auto *in_bytes = static_cast<const uint8_t *>(grad_output->DataPtr());
    auto *out_bytes = static_cast<uint8_t *>(output->DataPtr());
    const auto out_strides = Tensor::ComputeContiguousStrides(dims);
    const size_t ndim = dims.size();
    for (size_t linear = 0; linear < numel; ++linear) {
      int64_t rem = static_cast<int64_t>(linear);
      int64_t in_elem_offset = 0;
      for (size_t d = 0; d < ndim; ++d) {
        const int64_t coord = (out_strides[d] > 0) ? (rem / out_strides[d]) : 0;
        rem = (out_strides[d] > 0) ? (rem % out_strides[d]) : 0;
        in_elem_offset += coord * in_strides[d];
      }
      std::memcpy(out_bytes + linear * elem_size,
                  in_bytes + in_elem_offset * static_cast<int64_t>(elem_size),
                  elem_size);
    }
    return output;
  }();

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  grad_input->Fill(Scalar(0.0f));

  const size_t elem_size = kDataTypeToSize.at(grad_output->Dtype());
  const auto *src = static_cast<const uint8_t *>(contig->DataPtr());
  auto *dst = static_cast<uint8_t *>(grad_input->DataPtr());

  const size_t in_rank = input_dims.size();
  const auto out_contig_strides = Tensor::ComputeContiguousStrides(out_dims);
  const auto in_contig_strides = Tensor::ComputeContiguousStrides(input_dims);

  // Number of broadcast source positions that map to each input element.
  int64_t broadcast_factor = 1;
  for (size_t i = 0; i < in_rank; ++i) {
    if (input_dims[i] == 1 && out_dims[lead + i] != 1) {
      broadcast_factor *= out_dims[lead + i];
    }
  }
  for (size_t i = 0; i < lead; ++i) {
    broadcast_factor *= out_dims[i];
  }

  const int64_t in_numel = static_cast<int64_t>(grad_input->NumElements());
  for (int64_t in_linear = 0; in_linear < in_numel; ++in_linear) {
    // Decode input coordinate.
    int64_t rem = in_linear;
    std::vector<int64_t> in_coord(in_rank);
    for (size_t i = 0; i < in_rank; ++i) {
      in_coord[i] =
          (in_contig_strides[i] > 0) ? (rem / in_contig_strides[i]) : 0;
      rem = (in_contig_strides[i] > 0) ? (rem % in_contig_strides[i]) : 0;
    }

    // Enumerate all broadcast source coordinates mapping to this input coord.
    for (int64_t b = 0; b < broadcast_factor; ++b) {
      int64_t bcode = b;
      std::vector<int64_t> out_coord(out_dims.size(), 0);
      // Leading new dims.
      for (size_t i = 0; i < lead; ++i) {
        out_coord[i] = (out_dims[i] > 0) ? (bcode % out_dims[i]) : 0;
        bcode = (out_dims[i] > 0) ? (bcode / out_dims[i]) : 0;
      }
      // Aligned dims.
      for (size_t i = 0; i < in_rank; ++i) {
        if (input_dims[i] == 1 && out_dims[lead + i] != 1) {
          out_coord[lead + i] = bcode % out_dims[lead + i];
          bcode /= out_dims[lead + i];
        } else {
          out_coord[lead + i] = in_coord[i];
        }
      }
      int64_t out_linear = 0;
      for (size_t d = 0; d < out_dims.size(); ++d) {
        out_linear += out_coord[d] * out_contig_strides[d];
      }

      // dst[in_linear] += src[out_linear] (raw bytes, dtype-size generic add).
      if (elem_size == 4) {
        auto *dst_f = reinterpret_cast<float *>(dst) + in_linear;
        const auto *src_f = reinterpret_cast<const float *>(src) + out_linear;
        *dst_f += *src_f;
      } else if (elem_size == 2) {
        // kFLOAT16 / kBFLOAT16 not bit-addable as integers; route via float.
        LOG(FATAL) << "ExpandBackward: half dtype reduction not supported yet";
      } else if (elem_size == 8) {
        auto *dst_d = reinterpret_cast<double *>(dst) + in_linear;
        const auto *src_d = reinterpret_cast<const double *>(src) + out_linear;
        *dst_d += *src_d;
      } else {
        LOG(FATAL) << "ExpandBackward: unsupported element size " << elem_size;
      }
    }
  }
  return grad_input;
}

std::shared_ptr<Tensor> NoOpForward(const std::shared_ptr<Tensor> &input,
                                    const std::vector<int64_t> &dims) {
  const int64_t num_elements = std::accumulate(
      dims.begin(), dims.end(), int64_t{1}, std::multiplies<int64_t>());
  CHECK_EQ(static_cast<int64_t>(input->NumElements()), num_elements);

  auto new_strides =
      Tensor::ComputeViewStrides(input->Dims(), input->Strides(), dims);
  if (!new_strides.has_value()) {
    throw std::runtime_error(
        "view size is not compatible with input tensor's size and stride "
        "(at least one dimension spans across two contiguous subspaces). "
        "Use .Reshape(...) or .Contiguous()->View(...) instead.");
  }
  return std::make_shared<Tensor>(*input, 0, dims, *new_strides);
}

std::shared_ptr<Tensor> NoOpBackward(
    const std::vector<int64_t> &dims,
    const std::shared_ptr<Tensor> &grad_output) {
  const int64_t num_elements = std::accumulate(
      dims.begin(), dims.end(), int64_t{1}, std::multiplies<int64_t>());
  CHECK_EQ(num_elements, static_cast<int64_t>(grad_output->NumElements()));

  auto new_strides = Tensor::ComputeViewStrides(grad_output->Dims(),
                                                grad_output->Strides(), dims);
  if (new_strides.has_value()) {
    return std::make_shared<Tensor>(*grad_output, 0, dims, *new_strides);
  }
  auto contig = ContiguousForward(grad_output);
  return std::make_shared<Tensor>(*contig, 0, dims,
                                  Tensor::ComputeContiguousStrides(dims));
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_NO_OP_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_NO_OP_KERNEL(NoOpForward)
REGISTER_CPU_NO_OP_KERNEL(NoOpBackward)
REGISTER_CPU_NO_OP_KERNEL(ContiguousForward)
REGISTER_CPU_NO_OP_KERNEL(ExpandForward)
REGISTER_CPU_NO_OP_KERNEL(ExpandBackward)

#undef REGISTER_CPU_NO_OP_KERNEL
