#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cpu/common_cpu.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"
#include "infini_train/src/kernels/cpu/layout_traversal.h"

namespace infini_train::kernels::cpu {

void StridedCopy(std::shared_ptr<Tensor> dst, std::shared_ptr<Tensor> src) {
  CHECK_NOTNULL(dst);
  CHECK_NOTNULL(src);
  CHECK(dst->GetDevice() == src->GetDevice());
  CHECK(dst->Dtype() == src->Dtype());
  CHECK(dst->Dims() == src->Dims());
  if (dst->HasInternalOverlap()) {
    throw std::runtime_error("StridedCopy: overlapping destination");
  }
  const size_t n = dst->NumElements();
  if (n == 0) {
    return;
  }
  const size_t bytes = kDataTypeToSize.at(dst->Dtype());
  auto *dst_ptr = static_cast<uint8_t *>(dst->DataPtr());
  const auto *src_ptr = static_cast<const uint8_t *>(src->DataPtr());
  if (dst->IsContiguous() && src->IsContiguous()) {
    std::memcpy(dst_ptr, src_ptr, n * bytes);
    return;
  }
  const int64_t dst_inner = dst->Dims().empty() ? 0 : dst->Strides().back();
  const int64_t src_inner = src->Dims().empty() ? 0 : src->Strides().back();
  layout::ForEachRow(dst->Dims(), [&](size_t row, size_t width) {
    const size_t dst_base = dst->ElementOffset(row);
    const size_t src_base = src->ElementOffset(row);
    if (dst_inner == 1 && src_inner == 1) {
      std::memcpy(dst_ptr + dst_base * bytes, src_ptr + src_base * bytes,
                  width * bytes);
    } else {
      for (size_t col = 0; col < width; ++col) {
        std::memcpy(dst_ptr + (dst_base + col * dst_inner) * bytes,
                    src_ptr + (src_base + col * src_inner) * bytes, bytes);
      }
    }
  });
}

std::shared_ptr<Tensor> ExpandBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  CHECK_NOTNULL(grad_output);
  const auto &exp_dims = grad_output->Dims();
  CHECK_GE(exp_dims.size(), input_dims.size());

  auto dtype = grad_output->Dtype();
  auto output =
      std::make_shared<Tensor>(input_dims, dtype, grad_output->GetDevice());
  const size_t out_numel = output->NumElements();
  if (out_numel == 0) {
    return output;
  }
  if (grad_output->NumElements() == 0) {
    output->Fill(0.0f);
    return output;
  }

  const size_t pad = exp_dims.size() - input_dims.size();
  auto orig_contig = layout::ContiguousStrides(input_dims);
  std::vector<int64_t> logical_out_strides(exp_dims.size(), 0);
  for (size_t d = 0; d < exp_dims.size(); ++d) {
    const int64_t orig_d = d < pad ? 1 : input_dims[d - pad];
    if (d >= pad && orig_d == exp_dims[d]) {
      logical_out_strides[d] = orig_contig[d - pad];
    }
  }

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [&]<typename T>() {
        using AccumT =
            std::conditional_t<std::is_same_v<T, double>, double, float>;
        std::vector<AccumT> accum(out_numel, AccumT(0));
        const auto *src = static_cast<const T *>(grad_output->DataPtr());
        const int64_t out_inner =
            exp_dims.empty() ? 0 : logical_out_strides.back();
        const int64_t grad_inner =
            exp_dims.empty() ? 0 : grad_output->Strides().back();

        layout::ForEachRow(exp_dims, [&](size_t row, size_t width) {
          const size_t out_base =
              layout::Offset(row, exp_dims, logical_out_strides);
          const size_t grad_base = grad_output->ElementOffset(row);
          for (size_t col = 0; col < width; ++col) {
            accum[out_base + col * out_inner] +=
                common::cpu::Cast<AccumT>(src[grad_base + col * grad_inner]);
          }
        });

        auto *dst = static_cast<T *>(output->DataPtr());
        for (size_t i = 0; i < out_numel; ++i) {
          dst[i] = common::cpu::Cast<T>(accum[i]);
        }
      },
      "CPU ExpandBackward");

  return output;
}

constexpr auto kExpandCapabilities =
    DtypeCapabilities(true, AllowedDtypes<INFINI_ALL_FLOATING_TYPES>());

}  // namespace infini_train::kernels::cpu

REGISTER_KERNEL_WITH_CAPABILITIES(infini_train::Device::DeviceType::kCPU,
                                  StridedCopy,
                                  infini_train::kernels::cpu::StridedCopy,
                                  infini_train::MaterializationCapabilities())
REGISTER_KERNEL_WITH_CAPABILITIES(
    infini_train::Device::DeviceType::kCPU, ExpandBackward,
    infini_train::kernels::cpu::ExpandBackward,
    infini_train::kernels::cpu::kExpandCapabilities)
