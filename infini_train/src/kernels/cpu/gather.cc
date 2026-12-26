#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"
#include "infini_train/src/kernels/cpu/layout_traversal.h"

namespace infini_train::kernels::cpu {
namespace {

template <bool backward>
std::shared_ptr<Tensor> Gather(const Tensor &src, const Tensor &index,
                               int64_t dim,
                               const std::vector<int64_t> &in_dims) {
  const auto &idx_dims = index.Dims();
  CHECK_EQ(in_dims.size(), idx_dims.size());
  CHECK(index.Dtype() == DataType::kINT64);
  dim = layout::NormalizeDim(dim, in_dims.size());
  for (size_t d = 0; d < in_dims.size(); ++d) {
    if (d != static_cast<size_t>(dim)) CHECK_LE(idx_dims[d], in_dims[d]);
  }
  if constexpr (backward) CHECK(src.Dims() == idx_dims);

  auto result = std::make_shared<Tensor>(backward ? in_dims : idx_dims,
                                         src.Dtype(), src.GetDevice());
  if (!result->NumElements()) return result;
  if constexpr (backward) result->Fill(0.f);
  if (!index.NumElements()) return result;
  const int64_t extent = in_dims[dim];
  CHECK_GT(extent, 0);

  // Traverse the common index shape in rows. The gather axis is supplied
  // exclusively by the index tensor, so it contributes no base offset.
  auto base_strides = backward ? result->Strides() : src.Strides();
  const auto gather_stride = base_strides[dim];
  base_strides[dim] = 0;
  const auto *indices = static_cast<const int64_t *>(index.DataPtr());
  const auto index_step = index.Strides().back();
  const auto grad_step = backward ? src.Strides().back() : 0;
  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      src.Dtype(),
      [&]<typename T>() {
        const auto *values = static_cast<const T *>(src.DataPtr());
        auto *out = static_cast<T *>(result->DataPtr());
        layout::ForEachRow(idx_dims, [&](size_t row, size_t width) {
          const auto base = layout::Offset(row, idx_dims, base_strides);
          const auto idx = index.ElementOffset(row);
          const auto go = backward ? src.ElementOffset(row) : 0;
          for (size_t col = 0; col < width; ++col) {
            auto j = indices[idx + col * index_step];
            j = std::clamp<int64_t>(j < 0 ? j + extent : j, 0, extent - 1);
            const auto off =
                base + col * base_strides.back() + j * gather_stride;
            if constexpr (backward) {
              const auto v = values[go + col * grad_step];
              out[off] =
                  T(static_cast<double>(out[off]) + static_cast<double>(v));
            } else {
              out[row + col] = values[off];
            }
          }
        });
      },
      "CPU Gather");
  return result;
}

}  // namespace

std::shared_ptr<Tensor> GatherForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &index,
                                      int64_t dim) {
  return Gather<false>(*input, *index, dim, input->Dims());
}

std::shared_ptr<Tensor> GatherBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &index, int64_t dim,
    const std::vector<int64_t> &input_dims) {
  return Gather<true>(*grad_output, *index, dim, input_dims);
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_GATHER_KERNEL(kernel_name)            \
  REGISTER_KERNEL_WITH_CAPABILITIES(                       \
      infini_train::Device::DeviceType::kCPU, kernel_name, \
      infini_train::kernels::cpu::kernel_name, true, false)

REGISTER_CPU_GATHER_KERNEL(GatherForward)
REGISTER_CPU_GATHER_KERNEL(GatherBackward)

#undef REGISTER_CPU_GATHER_KERNEL
