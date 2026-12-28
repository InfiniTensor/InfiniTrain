#include "infini_train/include/affine_layout_lowerer.h"

#include <stddef.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_utils.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
namespace {

constexpr int64_t kMaxAsyncD2DSlabs = 512;

bool IsExternalBackendDevice(Device::DeviceType dev_type) {
  return dev_type != Device::DeviceType::kCPU &&
         dev_type != Device::DeviceType::kCUDA;
}

void CopyAsyncD2D(Device device, void *dst, const void *src, size_t bytes) {
  if (bytes == 0) {
    return;
  }
  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  impl->MemcpyAsync(dst, src, bytes, core::MemcpyKind::kD2D,
                    impl->GetStream(device));
}

bool CanCopyWithSlabs(const std::vector<int64_t> &dims, int64_t &outer_slabs,
                      int64_t &inner_elems) {
  if (dims.empty()) {
    outer_slabs = 1;
    inner_elems = 1;
    return true;
  }
  inner_elems = dims.back();
  outer_slabs = 1;
  for (size_t i = 0; i + 1 < dims.size(); ++i) {
    if (dims[i] == 0) {
      outer_slabs = 0;
      return true;
    }
    if (outer_slabs > kMaxAsyncD2DSlabs / dims[i]) {
      return false;
    }
    outer_slabs *= dims[i];
  }
  return outer_slabs <= kMaxAsyncD2DSlabs;
}

void LaunchAsyncD2DSlabs(Device device, uint8_t *dst_base,
                         const uint8_t *src_base, size_t elem_size,
                         const std::vector<int64_t> &dims,
                         const std::vector<int64_t> &dst_strides,
                         const std::vector<int64_t> &src_strides) {
  const size_t outer_rank = dims.size() - 1;
  const size_t slab_bytes = static_cast<size_t>(dims.back()) * elem_size;
  if (slab_bytes == 0) {
    return;
  }

  std::vector<int64_t> coord(outer_rank, 0);
  int64_t total_slabs = 1;
  for (size_t d = 0; d < outer_rank; ++d) {
    total_slabs *= dims[d];
  }

  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto *stream = impl->GetStream(device);
  for (int64_t slab = 0; slab < total_slabs; ++slab) {
    int64_t dst_off = 0;
    int64_t src_off = 0;
    for (size_t d = 0; d < outer_rank; ++d) {
      dst_off += coord[d] * dst_strides[d];
      src_off += coord[d] * src_strides[d];
    }
    impl->MemcpyAsync(dst_base + static_cast<size_t>(dst_off) * elem_size,
                      src_base + static_cast<size_t>(src_off) * elem_size,
                      slab_bytes, core::MemcpyKind::kD2D, stream);

    for (size_t d = outer_rank; d > 0; --d) {
      const size_t idx = d - 1;
      coord[idx] += 1;
      if (coord[idx] < dims[idx]) {
        break;
      }
      coord[idx] = 0;
    }
  }
}

struct BroadcastAxis {
  int64_t axis = 0;
  int64_t repeat = 1;
};

// Lowers a broadcast-free non-contiguous tensor via mixed-radix affine bounding
// box extraction: sorts active axes by descending stride, checks hierarchical
// divisibility, decomposes storage_offset into a virtual contiguous box, runs
// one SliceForward, and applies minimal selection-sort TransposeForward swaps.
std::shared_ptr<Tensor> TryAffineBoxLower(const Tensor &src) {
  const auto &dims = src.Dims();
  const auto &strides = src.Strides();
  const Device dev = src.GetDevice();
  const auto dev_type = dev.type();
  const DataType dtype = src.Dtype();
  const size_t elem_size = kDataTypeToSize.at(dtype);
  auto &disp = Dispatcher::Instance();

  if (!disp.HasKernel({dev_type, "SliceForward"})) {
    return nullptr;
  }

  std::vector<size_t> active_axes;
  active_axes.reserve(dims.size());
  for (size_t d = 0; d < dims.size(); ++d) {
    if (dims[d] > 1) {
      if (strides[d] <= 0) {
        return nullptr;
      }
      active_axes.push_back(d);
    }
  }
  if (active_axes.empty()) {
    auto out = std::make_shared<Tensor>(dims, dtype, dev);
    CopyAsyncD2D(dev, out->DataPtr(), src.DataPtr(), elem_size);
    return out;
  }

  // Stable sort by descending stride to preserve original order on ties.
  std::stable_sort(active_axes.begin(), active_axes.end(),
                   [&](size_t a, size_t b) { return strides[a] > strides[b]; });

  const size_t m = active_axes.size();
  // Verify strict hierarchical divisibility s_{p_{k-1}} % s_{p_k} == 0.
  for (size_t k = 1; k < m; ++k) {
    const int64_t prev_s = strides[active_axes[k - 1]];
    const int64_t cur_s = strides[active_axes[k]];
    if (cur_s <= 0 || (prev_s % cur_s) != 0) {
      return nullptr;
    }
  }

  const int64_t innermost_stride = strides[active_axes.back()];
  const int64_t storage_offset = src.StorageOffset();
  const int64_t buffer_elems =
      static_cast<int64_t>(src.GetStorage()->Size() / elem_size);

  // Decompose storage_offset in mixed radix induced by sorted strides.
  int64_t rem = storage_offset;
  std::vector<int64_t> starts(m, 0);
  std::vector<int64_t> ends(m, 0);
  std::vector<int64_t> steps(m, 1);
  std::vector<int64_t> box_dims(m, 0);

  int64_t outer_start = 0;
  if (m == 1) {
    const int64_t d0 = dims[active_axes[0]];
    const int64_t s0 = innermost_stride;
    if (s0 == 1) {
      auto out = std::make_shared<Tensor>(dims, dtype, dev);
      CopyAsyncD2D(dev, out->DataPtr(), src.DataPtr(),
                   static_cast<size_t>(d0) * elem_size);
      return out;
    }
    const int64_t span = (d0 - 1) * s0 + 1;
    if (storage_offset + span > buffer_elems) {
      return nullptr;
    }
    box_dims[0] = span;
    starts[0] = 0;
    ends[0] = span;
    steps[0] = s0;
    outer_start = storage_offset;
  } else {
    // Use leading element stride = strides[active_axes[0]] for outer base.
    const int64_t s0 = strides[active_axes[0]];
    const int64_t lead_idx = rem / s0;
    rem = rem % s0;
    outer_start = lead_idx * s0;

    // Decompose remaining offset across axes [1, m-1].
    for (size_t k = 1; k < m; ++k) {
      const int64_t sk = strides[active_axes[k]];
      starts[k] = rem / sk;
      rem = rem % sk;
    }
    // Check if an extra innermost unit dimension is implied by innermost_stride
    // > 1.
    const bool has_inner_pad = (innermost_stride > 1);
    const size_t box_rank = has_inner_pad ? (m + 1) : m;
    box_dims.assign(box_rank, 1);
    std::vector<int64_t> slice_starts(box_rank, 0);
    std::vector<int64_t> slice_ends(box_rank, 0);
    std::vector<int64_t> slice_steps(box_rank, 1);

    for (size_t k = 0; k < m; ++k) {
      const int64_t dk = dims[active_axes[k]];
      const int64_t sk = strides[active_axes[k]];
      const int64_t next_s =
          (k + 1 < m) ? strides[active_axes[k + 1]] : innermost_stride;
      const int64_t cap = (k == 0) ? dk : (strides[active_axes[k - 1]] / sk);
      if (k == 0) {
        box_dims[0] = dk;
        slice_starts[0] = 0;
        slice_ends[0] = dk;
        slice_steps[0] = 1;
      } else {
        const int64_t start_k = starts[k];
        const int64_t step_k = 1;
        const int64_t end_k = start_k + dk;
        if (end_k > cap) {
          return nullptr;
        }
        box_dims[k] = cap;
        slice_starts[k] = start_k;
        slice_ends[k] = end_k;
        slice_steps[k] = step_k;
      }
      (void)next_s;
    }

    if (has_inner_pad) {
      const int64_t pad_start = rem;
      if (pad_start < 0 || pad_start >= innermost_stride) {
        return nullptr;
      }
      box_dims[m] = innermost_stride;
      slice_starts[m] = pad_start;
      slice_ends[m] = pad_start + 1;
      slice_steps[m] = 1;
      rem = 0;
    }

    if (rem != 0) {
      return nullptr;
    }

    // Overflow-safe check against underlying storage bounds.
    int64_t box_elems = 1;
    for (int64_t b : box_dims) {
      if (b <= 0 || box_elems > (buffer_elems - outer_start) / b) {
        return nullptr;
      }
      box_elems *= b;
    }

    // Adjust outer_start if box_dims[0] covers more than dims[active_axes[0]].
    if (outer_start < 0 || outer_start + box_elems > buffer_elems) {
      return nullptr;
    }

    auto virtual_box =
        std::make_shared<Tensor>(src.GetStorage(), outer_start, box_dims,
                                 ComputeContiguousStrides(box_dims), dtype);

    // Check if the slice is a no-op (covers entire box).
    bool is_full_slice = true;
    for (size_t k = 0; k < box_rank; ++k) {
      if (slice_starts[k] != 0 || slice_ends[k] != box_dims[k] ||
          slice_steps[k] != 1) {
        is_full_slice = false;
        break;
      }
    }

    std::vector<size_t> cur_order = active_axes;
    std::vector<size_t> target_order = active_axes;
    std::sort(target_order.begin(), target_order.end());
    const bool needs_transpose = (cur_order != target_order);
    if (needs_transpose && !disp.HasKernel({dev_type, "TransposeForward"})) {
      return nullptr;
    }

    std::shared_ptr<Tensor> compact;
    if (is_full_slice) {
      if (needs_transpose) {
        compact = virtual_box;
      } else {
        compact = std::make_shared<Tensor>(box_dims, dtype, dev);
        CopyAsyncD2D(dev, compact->DataPtr(), virtual_box->DataPtr(),
                     static_cast<size_t>(box_elems) * elem_size);
      }
    } else {
      core::DeviceGuard guard(dev);
      auto *impl = core::GetDeviceGuardImpl(dev_type);
      compact = disp.Call<std::shared_ptr<Tensor>>({dev_type, "SliceForward"},
                                                   virtual_box, slice_starts,
                                                   slice_ends, slice_steps);
      // Wait for async metadata H2D staged from host vectors inside unmodified
      // external backend SliceForward before local vectors go out of scope.
      impl->SynchronizeStream(impl->GetStream(dev));
    }

    if (has_inner_pad) {
      std::vector<int64_t> squeezed_dims(m);
      for (size_t k = 0; k < m; ++k) {
        squeezed_dims[k] = dims[active_axes[k]];
      }
      compact = std::make_shared<Tensor>(
          compact->GetStorage(), compact->StorageOffset(), squeezed_dims,
          ComputeContiguousStrides(squeezed_dims), dtype);
    }

    // Apply minimal 2-axis swaps via selection sort to restore original axis
    // order (only when active axes are permuted).
    if (needs_transpose) {
      core::DeviceGuard guard(dev);
      auto *impl = core::GetDeviceGuardImpl(dev_type);
      for (size_t i = 0; i < m; ++i) {
        if (cur_order[i] == target_order[i]) {
          continue;
        }
        size_t j = i + 1;
        while (j < m && cur_order[j] != target_order[i]) {
          ++j;
        }
        CHECK_LT(j, m);
        compact = disp.Call<std::shared_ptr<Tensor>>(
            {dev_type, "TransposeForward"}, compact, static_cast<int64_t>(i),
            static_cast<int64_t>(j));
        impl->SynchronizeStream(impl->GetStream(dev));
        std::swap(cur_order[i], cur_order[j]);
      }
    }

    return std::make_shared<Tensor>(compact->GetStorage(),
                                    compact->StorageOffset(), dims,
                                    ComputeContiguousStrides(dims), dtype);
  }

  // m == 1 with innermost_stride > 1 path.
  auto virtual_box =
      std::make_shared<Tensor>(src.GetStorage(), outer_start, box_dims,
                               ComputeContiguousStrides(box_dims), dtype);
  core::DeviceGuard guard(dev);
  auto *impl = core::GetDeviceGuardImpl(dev_type);
  auto compact = disp.Call<std::shared_ptr<Tensor>>(
      {dev_type, "SliceForward"}, virtual_box, starts, ends, steps);
  impl->SynchronizeStream(impl->GetStream(dev));
  return std::make_shared<Tensor>(compact->GetStorage(),
                                  compact->StorageOffset(), dims,
                                  ComputeContiguousStrides(dims), dtype);
}

std::shared_ptr<Tensor> LowerBroadcastFreeOnDevice(const Tensor &src) {
  const auto &dims = src.Dims();
  const auto &strides = src.Strides();
  const Device dev = src.GetDevice();
  const DataType dtype = src.Dtype();
  const size_t elem_size = kDataTypeToSize.at(dtype);

  // Stage 0: coalesce adjacent contiguous dimensions.
  const auto coalesced = CoalesceDimensions(dims, {strides});
  if (coalesced.dims.empty()) {
    auto out = std::make_shared<Tensor>(dims, dtype, dev);
    CopyAsyncD2D(dev, out->DataPtr(), src.DataPtr(), elem_size);
    return out;
  }
  if (coalesced.dims.size() == 1 && coalesced.strides_list[0][0] == 1) {
    auto out = std::make_shared<Tensor>(dims, dtype, dev);
    CopyAsyncD2D(dev, out->DataPtr(), src.DataPtr(), out->SizeInBytes());
    return out;
  }

  // Stage 2: mixed-radix affine bounding box extraction.
  auto coalesced_view = std::make_shared<Tensor>(
      src.GetStorage(), src.StorageOffset(), coalesced.dims,
      coalesced.strides_list[0], dtype);
  if (auto boxed = TryAffineBoxLower(*coalesced_view)) {
    return std::make_shared<Tensor>(boxed->GetStorage(), boxed->StorageOffset(),
                                    dims, ComputeContiguousStrides(dims),
                                    dtype);
  }

  // Stage 3: non-divisible stride fallback via async D2D slabs when innermost
  // stride is 1 and slab count is small.
  int64_t outer_slabs = 0;
  int64_t inner_elems = 0;
  if (coalesced.strides_list[0].back() == 1 &&
      CanCopyWithSlabs(coalesced.dims, outer_slabs, inner_elems)) {
    auto out = std::make_shared<Tensor>(dims, dtype, dev);
    const auto dst_strides = ComputeContiguousStrides(coalesced.dims);
    LaunchAsyncD2DSlabs(dev, static_cast<uint8_t *>(out->DataPtr()),
                        static_cast<const uint8_t *>(src.DataPtr()), elem_size,
                        coalesced.dims, dst_strides, coalesced.strides_list[0]);
    return out;
  }

  return nullptr;
}

}  // namespace

std::shared_ptr<Tensor> LowerToContiguousOnDevice(const Tensor &src) {
  const Device dev = src.GetDevice();
  const auto dev_type = dev.type();
  if (!IsExternalBackendDevice(dev_type)) {
    return nullptr;
  }
  auto &disp = Dispatcher::Instance();
  if (disp.HasKernel({dev_type, "Contiguous"})) {
    return nullptr;
  }

  const auto &dims = src.Dims();
  const auto &strides = src.Strides();
  const DataType dtype = src.Dtype();
  if (src.NumElements() == 0) {
    return std::make_shared<Tensor>(dims, dtype, dev);
  }
  if (src.IsContiguous()) {
    auto out = std::make_shared<Tensor>(dims, dtype, dev);
    CopyAsyncD2D(dev, out->DataPtr(), src.DataPtr(), out->SizeInBytes());
    return out;
  }

  // Stage 1: peel stride == 0 broadcast dimensions and re-materialize them via
  // device-side RepeatInterleaveForward after lowering the core tensor.
  std::vector<BroadcastAxis> bcast_axes;
  std::vector<int64_t> core_dims = dims;
  std::vector<int64_t> core_strides = strides;
  for (size_t d = 0; d < dims.size(); ++d) {
    if (dims[d] > 1 && strides[d] == 0) {
      bcast_axes.push_back(
          BroadcastAxis{.axis = static_cast<int64_t>(d), .repeat = dims[d]});
      core_dims[d] = 1;
      core_strides[d] = 1;
    }
  }
  if (!bcast_axes.empty() &&
      !disp.HasKernel({dev_type, "RepeatInterleaveForward"})) {
    return nullptr;
  }

  std::shared_ptr<Tensor> core_contig;
  if (bcast_axes.empty()) {
    core_contig = LowerBroadcastFreeOnDevice(src);
  } else {
    Tensor core_view(src.GetStorage(), src.StorageOffset(), core_dims,
                     core_strides, dtype);
    core_contig = LowerBroadcastFreeOnDevice(core_view);
  }
  if (!core_contig) {
    return nullptr;
  }

  if (bcast_axes.empty()) {
    return core_contig;
  }

  core::DeviceGuard guard(dev);
  std::shared_ptr<Tensor> expanded = std::move(core_contig);
  for (const auto &ba : bcast_axes) {
    expanded = disp.Call<std::shared_ptr<Tensor>>(
        {dev_type, "RepeatInterleaveForward"}, expanded, ba.repeat, ba.axis);
  }
  return expanded;
}

bool LowerCopyStridedOnDevice(Tensor &dst, const Tensor &src) {
  const Device dev = dst.GetDevice();
  const auto dev_type = dev.type();
  if (!IsExternalBackendDevice(dev_type) || dev != src.GetDevice()) {
    return false;
  }
  if (Dispatcher::Instance().HasKernel({dev_type, "CopyStrided"})) {
    return false;
  }
  if (dst.NumElements() == 0) {
    return true;
  }

  const size_t elem_size = kDataTypeToSize.at(dst.Dtype());
  const auto coalesced =
      CoalesceDimensions(dst.Dims(), {dst.Strides(), src.Strides()});
  if (coalesced.dims.empty()) {
    CopyAsyncD2D(dev, dst.DataPtr(), src.DataPtr(), elem_size);
    return true;
  }
  if (coalesced.dims.size() == 1 && coalesced.strides_list[0][0] == 1 &&
      coalesced.strides_list[1][0] == 1) {
    CopyAsyncD2D(dev, dst.DataPtr(), src.DataPtr(), dst.SizeInBytes());
    return true;
  }

  int64_t outer_slabs = 0;
  int64_t inner_elems = 0;
  if (coalesced.strides_list[0].back() == 1 &&
      coalesced.strides_list[1].back() == 1 &&
      CanCopyWithSlabs(coalesced.dims, outer_slabs, inner_elems)) {
    LaunchAsyncD2DSlabs(dev, static_cast<uint8_t *>(dst.DataPtr()),
                        static_cast<const uint8_t *>(src.DataPtr()), elem_size,
                        coalesced.dims, coalesced.strides_list[0],
                        coalesced.strides_list[1]);
    return true;
  }

  if (dst.IsContiguous()) {
    auto lowered = LowerToContiguousOnDevice(src);
    if (lowered) {
      CopyAsyncD2D(dev, dst.DataPtr(), lowered->DataPtr(), dst.SizeInBytes());
      return true;
    }
  }
  return false;
}

}  // namespace infini_train
