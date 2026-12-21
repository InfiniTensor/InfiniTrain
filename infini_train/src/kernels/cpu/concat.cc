#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <ostream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

std::shared_ptr<Tensor> ConcatForward(
    const std::vector<std::shared_ptr<Tensor>> &inputs, int64_t dim) {
  CHECK(!inputs.empty());

  const auto &base_dims = inputs[0]->Dims();
  if (dim < 0) {
    dim += base_dims.size();
  }
  CHECK_GE(dim, 0);
  CHECK_LT(dim, static_cast<int64_t>(base_dims.size()));

  std::vector<int64_t> Ks;
  Ks.reserve(inputs.size());
  auto dtype = inputs[0]->Dtype();
  auto device = inputs[0]->GetDevice();

  int64_t total_dim = 0;
  for (const auto &t : inputs) {
    CHECK(t->Dtype() == dtype);
    CHECK_EQ(t->Dims().size(), base_dims.size());
    for (size_t ax = 0; ax < base_dims.size(); ++ax) {
      if (static_cast<int64_t>(ax) == dim) {
        continue;
      }
      CHECK_EQ(t->Dims()[ax], base_dims[ax])
          << "All non-concat dims must match";
    }
    if (t->Dims()[dim] > std::numeric_limits<int64_t>::max() - total_dim) {
      throw std::overflow_error("Concat dimension exceeds int64");
    }
    total_dim += t->Dims()[dim];
    Ks.push_back(t->Dims()[dim]);
  }

  std::vector<int64_t> output_dims = base_dims;
  output_dims[dim] = total_dim;

  auto output = std::make_shared<Tensor>(output_dims, dtype, device);

  if (!output->NumElements()) return output;

  const int64_t outer_size =
      std::accumulate(output_dims.begin(), output_dims.begin() + dim, 1LL,
                      std::multiplies<int64_t>());
  const int64_t inner_size =
      std::accumulate(output_dims.begin() + dim + 1, output_dims.end(), 1LL,
                      std::multiplies<int64_t>());
  const size_t elem_size = kDataTypeToSize.at(dtype);

  auto *dst_ptr_base = static_cast<std::byte *>(output->DataPtr());
  for (int64_t n = 0; n < outer_size; ++n) {
    int64_t offset_k = 0;
    auto *dst_block = dst_ptr_base + n * total_dim * inner_size * elem_size;

    for (size_t i = 0; i < inputs.size(); ++i) {
      const int64_t Ki = Ks[i];
      if (!Ki) continue;
      const auto &input = inputs[i];
      const auto *src = static_cast<const std::byte *>(input->DataPtr());
      auto *dst = dst_block + offset_k * inner_size * elem_size;
      const auto width = Ki * inner_size;
      if (input->IsContiguous()) {
        std::memcpy(dst, src + n * width * elem_size, width * elem_size);
      } else {
        for (int64_t j = 0; j < width; ++j) {
          const auto offset = input->ElementOffset(n * width + j);
          std::memcpy(dst + j * elem_size, src + offset * elem_size, elem_size);
        }
      }
      offset_k += Ki;
    }
  }

  return output;
}

std::vector<std::shared_ptr<Tensor>> ConcatBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<std::vector<int64_t>> &input_dims_list, int64_t dim) {
  CHECK(!input_dims_list.empty());

  const auto &go_dims = grad_output->Dims();
  if (dim < 0) {
    dim += go_dims.size();
  }
  CHECK_GE(dim, 0);
  CHECK_LT(dim, static_cast<int64_t>(go_dims.size()));

  const size_t rank = input_dims_list[0].size();
  for (const auto &d : input_dims_list) {
    CHECK_EQ(d.size(), rank);
  }
  for (size_t ax = 0; ax < rank; ++ax) {
    if (static_cast<int64_t>(ax) == dim) {
      continue;
    }
    for (size_t i = 1; i < input_dims_list.size(); ++i) {
      CHECK_EQ(input_dims_list[i][ax], input_dims_list[0][ax]);
    }
  }

  std::vector<int64_t> Ks;
  Ks.reserve(input_dims_list.size());
  for (const auto &d : input_dims_list) {
    Ks.push_back(d[dim]);
  }

  const int64_t outer_size = std::accumulate(input_dims_list[0].begin(),
                                             input_dims_list[0].begin() + dim,
                                             1LL, std::multiplies<int64_t>());
  const int64_t inner_size = std::accumulate(
      input_dims_list[0].begin() + dim + 1, input_dims_list[0].end(), 1LL,
      std::multiplies<int64_t>());
  const int64_t K_total = std::accumulate(Ks.begin(), Ks.end(), int64_t{0});
  const auto dtype = grad_output->Dtype();
  const size_t block_bytes = inner_size * kDataTypeToSize.at(dtype);
  std::vector<std::shared_ptr<Tensor>> grads;
  grads.reserve(input_dims_list.size());
  for (const auto &d : input_dims_list) {
    grads.emplace_back(std::make_shared<Tensor>(d, dtype));
  }
  if (!grad_output->NumElements()) return grads;

  const auto *src_base = static_cast<const std::byte *>(grad_output->DataPtr());

  for (int64_t n = 0; n < outer_size; ++n) {
    int64_t offset_k = 0;
    const auto *src_block = src_base + n * K_total * block_bytes;

    for (size_t i = 0; i < grads.size(); ++i) {
      const int64_t Ki = Ks[i];
      if (!Ki) continue;
      auto *dst = static_cast<std::byte *>(grads[i]->DataPtr());
      std::memcpy(dst + n * Ki * block_bytes,
                  src_block + offset_k * block_bytes, Ki * block_bytes);
      offset_k += Ki;
    }
  }

  return grads;
}

}  // namespace infini_train::kernels::cpu

REGISTER_KERNEL_WITH_CAPABILITIES(infini_train::Device::DeviceType::kCPU,
                                  ConcatForward,
                                  infini_train::kernels::cpu::ConcatForward,
                                  true, false)
REGISTER_KERNEL_WITH_CAPABILITIES(infini_train::Device::DeviceType::kCPU,
                                  ConcatBackward,
                                  infini_train::kernels::cpu::ConcatBackward,
                                  false, false)
