#include "infini_train/include/strided_copy.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/privateuse1_backend.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_feedback.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"
#include "infini_train/include/view_mode.h"

namespace infini_train::layout {
namespace {

constexpr size_t kMaxBackendTransposeRank = 8;

std::atomic<bool> g_force_kernel_decomposition{false};

void RecordEvent(LayoutEvent event, const char *kernel, int arg_index,
                 const Tensor &tensor, int64_t dispatches) {
  LayoutEventRecord record;
  record.event = event;
  record.kernel = kernel ? kernel : "";
  record.arg_index = arg_index;
  record.sizes = tensor.Dims();
  record.strides = tensor.Strides();
  record.storage_offset = tensor.StorageOffset();
  record.bytes = static_cast<int64_t>(tensor.SizeInBytes());
  record.dispatches = dispatches;
  LayoutFeedback::Instance().Record(record);
}

// Copies `nbytes` contiguous bytes between two (possibly different) devices.
// Cross-device transfers that stage through a temporary host buffer synchronize
// each stream before the host buffer is read or destroyed.
void CopyContiguousBytes(void *dst, Device dst_dev, const void *src,
                         Device src_dev, size_t nbytes,
                         bool sync_before_host_read = false) {
  if (nbytes == 0) {
    return;
  }
  if (dst_dev == src_dev) {
    core::DeviceGuard guard(dst_dev);
    auto *impl = core::GetDeviceGuardImpl(dst_dev.type());
    impl->MemcpyAsync(dst, src, nbytes, core::MemcpyKind::kD2D,
                      impl->GetStream(dst_dev));
  } else if (dst_dev.type() == Device::DeviceType::kCPU) {
    core::DeviceGuard guard(src_dev);
    auto *impl = core::GetDeviceGuardImpl(src_dev.type());
    auto *stream = impl->GetStream(src_dev);
    impl->MemcpyAsync(dst, src, nbytes, core::MemcpyKind::kD2H, stream);
    if (sync_before_host_read) {
      impl->SynchronizeStream(stream);
    }
  } else if (src_dev.type() == Device::DeviceType::kCPU) {
    core::DeviceGuard guard(dst_dev);
    auto *impl = core::GetDeviceGuardImpl(dst_dev.type());
    auto *stream = impl->GetStream(dst_dev);
    impl->MemcpyAsync(dst, src, nbytes, core::MemcpyKind::kH2D, stream);
    if (sync_before_host_read) {
      impl->SynchronizeStream(stream);
    }
  } else {
    // Device-to-device across distinct accelerators: stage via host memory
    // with explicit synchronization on both source and destination streams.
    std::vector<uint8_t> host(nbytes);
    CopyContiguousBytes(host.data(), Device(), src, src_dev, nbytes,
                        /*sync_before_host_read=*/true);
    CopyContiguousBytes(dst, dst_dev, host.data(), Device(), nbytes,
                        /*sync_before_host_read=*/true);
  }
}

// Visits every contiguous run of a (dst, src) strided copy. `fn` receives the
// element offsets of the run in dst and src and the run length in elements.
template <typename Fn>
int64_t ForEachRun(const std::vector<int64_t> &sizes,
                   const std::vector<int64_t> &dst_strides,
                   const std::vector<int64_t> &src_strides, Fn &&fn) {
  const CoalescedLayout c = CoalesceDims(sizes, {dst_strides, src_strides});
  if (NumElements(c.sizes) == 0) {
    return 0;
  }
  const auto &ds = c.strides[0];
  const auto &ss = c.strides[1];
  const int64_t n = static_cast<int64_t>(c.sizes.size());
  const bool inner_run = ds[n - 1] == 1 && ss[n - 1] == 1;
  const int64_t run = inner_run ? c.sizes[n - 1] : 1;
  const int64_t outer_dims = inner_run ? n - 1 : n;

  std::vector<int64_t> index(outer_dims, 0);
  int64_t runs = 0;
  while (true) {
    int64_t doff = 0;
    int64_t soff = 0;
    for (int64_t d = 0; d < outer_dims; ++d) {
      doff += index[d] * ds[d];
      soff += index[d] * ss[d];
    }
    fn(doff, soff, run);
    ++runs;
    int64_t d = outer_dims - 1;
    for (; d >= 0; --d) {
      if (++index[d] < c.sizes[d]) {
        break;
      }
      index[d] = 0;
    }
    if (d < 0) {
      break;
    }
  }
  return runs;
}

// A provider's own StridedCopy remains available without any extra flags.
// Only opt in to the supplemental MACA kernel in strided view mode.
const char *CopyKernel(Device device) {
  const auto &dispatcher = Dispatcher::Instance();
  if (device.IsPrivateUse1() && IsStridedViewMode()) {
    static const bool enabled = [] {
      const char *flag = std::getenv("INFINITRAIN_MACA_STRIDED_COPY");
      return flag && std::string_view(flag) == "1";
    }();
    if (enabled && core::GetPrivateUse1BackendName() == "maca" &&
        dispatcher.HasKernel({device.type(), "MacaStridedCopy"})) {
      return "MacaStridedCopy";
    }
  }
  return dispatcher.HasKernel({device.type(), "StridedCopy"}) ? "StridedCopy"
                                                              : nullptr;
}

// Unknown layouts and backends keep the original kernel decomposition.
bool TryDeviceStridedCopy(Tensor &dst, const Tensor &src) {
  const Device device = dst.GetDevice();
  const char *kernel = device.IsCPU() ? nullptr : CopyKernel(device);
  if (!kernel) {
    return false;
  }
  const CoalescedLayout c =
      CoalesceDims(dst.Dims(), {dst.Strides(), src.Strides()});
  const int64_t num_elements = NumElements(c.sizes);
  if (num_elements == 0) {
    return true;
  }
  if (static_cast<int>(c.sizes.size()) > kMaxFastStridedCopyRank) {
    return false;
  }
  StridedCopyParams params;
  params.dst = dst.DataPtr();
  params.src = src.DataPtr();
  params.dtype = dst.Dtype();
  params.ndim = static_cast<int>(c.sizes.size());
  params.num_elements = num_elements;
  for (int i = 0; i < params.ndim; ++i) {
    params.sizes[i] = c.sizes[i];
    params.dst_strides[i] = c.strides[0][i];
    params.src_strides[i] = c.strides[1][i];
  }
  core::DeviceGuard guard(device);
  Dispatcher::Instance().Call<void>({device.type(), kernel}, device, params);
  return true;
}

// dst and src must be on the same device. Returns the number of memcpy runs
// issued (0 for CPU loops, 1 for native StridedCopy kernels).
int64_t CopyRuns(Tensor &dst, const Tensor &src) {
  CHECK(dst.GetDevice() == src.GetDevice());
  const size_t esize = kDataTypeToSize.at(dst.Dtype());
  auto *dst_base = static_cast<uint8_t *>(dst.DataPtr());
  const auto *src_base = static_cast<const uint8_t *>(src.DataPtr());
  const Device device = dst.GetDevice();
  if (device.type() == Device::DeviceType::kCPU) {
    ForEachRun(dst.Dims(), dst.Strides(), src.Strides(),
               [&](int64_t doff, int64_t soff, int64_t run) {
                 std::memcpy(dst_base + doff * esize, src_base + soff * esize,
                             run * esize);
               });
    return 0;
  }
  if (TryDeviceStridedCopy(dst, src)) {
    return 1;
  }
  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto *stream = impl->GetStream(device);
  return ForEachRun(dst.Dims(), dst.Strides(), src.Strides(),
                    [&](int64_t doff, int64_t soff, int64_t run) {
                      impl->MemcpyAsync(dst_base + doff * esize,
                                        src_base + soff * esize, run * esize,
                                        core::MemcpyKind::kD2D, stream);
                    });
}

int64_t StorageNumel(const Tensor &t) {
  return static_cast<int64_t>(t.StorageNbytes() /
                              kDataTypeToSize.at(t.Dtype()));
}

// A broadcast of one dense block can be copied with one existing kernel.
// Adjacent expanded axes collapse to a single repeat count. Other views keep
// the span-copy fallback, including separated zero strides and gapped bases.
std::shared_ptr<Tensor> CopyDenseBroadcast(const Tensor &src) {
  const auto device = src.GetDevice();
  // MACA's repeat kernel dispatches numeric types and uses 32-bit block
  // indexing. CPU reaches this decomposition only through the test hook.
  if ((!device.IsPrivateUse1() && !device.IsCPU()) ||
      src.Dtype() == DataType::kBOOL || src.NumElements() > INT_MAX ||
      !Dispatcher::Instance().HasKernel(
          {device.type(), "RepeatInterleaveForward"})) {
    return nullptr;
  }
  auto c = CoalesceDims(src.Dims(), {src.Strides()});
  const auto &strides = c.strides.front();
  const auto zero = std::find(strides.begin(), strides.end(), 0);
  if (zero == strides.end()) {
    return nullptr;
  }
  const int64_t axis = zero - strides.begin();
  const auto repeat = c.sizes[axis];
  c.sizes[axis] = 1;
  if (!IsContiguous(c.sizes, strides)) {
    return nullptr;
  }
  core::DeviceGuard guard(device);
  auto base = src.AsStridedInternal(c.sizes, ContiguousStrides(c.sizes),
                                    src.StorageOffset());
  auto out = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device.type(), "RepeatInterleaveForward"}, base, repeat, axis);
  CHECK(out->IsContiguous() && out->NumElements() == src.NumElements());
  return out->AsStridedInternal(src.Dims(), ContiguousStrides(src.Dims()),
                                out->StorageOffset());
}

// Rebuilds a non-contiguous tensor with registered transform kernels.
// Returns nullptr when the layout cannot be decomposed or exceeds backend rank
// limits (MACA transform.maca enforces rank <= 8).
std::shared_ptr<Tensor> DecomposeWithKernels(const Tensor &src,
                                             int64_t *dispatches) {
  // The private provider's slice and transpose kernels only dispatch
  // numeric types. Let MaterializeFresh use byte-exact spans for bool views,
  // including a routing map narrowed to the local expert group.
  if (src.GetDevice().IsPrivateUse1() && src.Dtype() == DataType::kBOOL) {
    return nullptr;
  }
  const auto plan = PlanSlicePermute(src.Dims(), src.Strides(),
                                     src.StorageOffset(), StorageNumel(src));
  if (!plan) {
    auto out = CopyDenseBroadcast(src);
    if (out) {
      ++*dispatches;
    }
    return out;
  }
  const auto swaps = PermutationToTransposes(plan->perm);
  if (!swaps.empty() && plan->base_sizes.size() > kMaxBackendTransposeRank) {
    // Unmodified accelerator TransposeForward kernels reject rank > 8; fall
    // back cleanly to coalesced span copies.
    return nullptr;
  }
  const Device device = src.GetDevice();
  core::DeviceGuard guard(device);
  auto current = src.AsStridedInternal(plan->base_sizes,
                                       ContiguousStrides(plan->base_sizes), 0);
  if (!plan->identity_slice) {
    current = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device.type(), "SliceForward"}, current, plan->starts, plan->ends,
        plan->steps);
    ++*dispatches;
  }
  for (const auto &[dim0, dim1] : swaps) {
    current = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device.type(), "TransposeForward"}, current, dim0, dim1);
    ++*dispatches;
  }
  if (*dispatches == 0) {
    return nullptr;  // layout was contiguous after all; let caller copy
  }
  CHECK(current->IsContiguous());
  CHECK_EQ(current->NumElements(), src.NumElements());
  return current->AsStridedInternal(src.Dims(), ContiguousStrides(src.Dims()),
                                    current->StorageOffset());
}

// Always returns a tensor with fresh contiguous storage.
std::shared_ptr<Tensor> MaterializeFresh(const Tensor &src, LayoutEvent event,
                                         const char *kernel, int arg_index,
                                         bool record_feedback) {
  const Device device = src.GetDevice();
  int64_t dispatches = 0;
  const bool force_decomp = g_force_kernel_decomposition.load();
  if (!src.IsContiguous() && src.NumElements() > 0 && !force_decomp &&
      device.type() != Device::DeviceType::kCPU && CopyKernel(device)) {
    auto out = std::make_shared<Tensor>(src.Dims(), src.Dtype(), device);
    if (TryDeviceStridedCopy(*out, src)) {
      if (record_feedback) {
        RecordEvent(event, kernel, arg_index, src, /*dispatches=*/1);
      }
      return out;
    }
  }
  const bool use_kernels =
      device.type() != Device::DeviceType::kCPU || force_decomp;
  if (!src.IsContiguous() && src.NumElements() > 0 && use_kernels) {
    if (auto out = DecomposeWithKernels(src, &dispatches)) {
      if (record_feedback) {
        RecordEvent(event, kernel, arg_index, src, dispatches);
      }
      return out;
    }
  }
  auto out = std::make_shared<Tensor>(src.Dims(), src.Dtype(), device);
  if (src.NumElements() == 0) {
    return out;
  }
  if (src.IsContiguous()) {
    CopyContiguousBytes(out->DataPtr(), device, src.DataPtr(), device,
                        src.SizeInBytes());
    if (record_feedback) {
      RecordEvent(event, kernel, arg_index, src,
                  device.type() == Device::DeviceType::kCPU ? 0 : 1);
    }
    return out;
  }
  dispatches = CopyRuns(*out, src);
  if (record_feedback) {
    // Record accelerator span-copy fallback once under kSpanCopyFallback rather
    // than double-counting it under two separate events.
    const LayoutEvent actual_event = device.type() != Device::DeviceType::kCPU
                                         ? LayoutEvent::kSpanCopyFallback
                                         : event;
    RecordEvent(actual_event, kernel, arg_index, src, dispatches);
  }
  return out;
}

}  // namespace

void SetForceKernelDecomposition(bool enabled) {
  g_force_kernel_decomposition.store(enabled);
}

bool ForceKernelDecomposition() { return g_force_kernel_decomposition.load(); }

std::shared_ptr<Tensor> MaterializeContiguous(
    const std::shared_ptr<Tensor> &src, LayoutEvent event, const char *kernel,
    int arg_index) {
  CHECK(src != nullptr);
  if (src->IsContiguous()) {
    return src;
  }
  return MaterializeFresh(*src, event, kernel, arg_index,
                          /*record_feedback=*/true);
}

std::shared_ptr<Tensor> CloneContiguous(const std::shared_ptr<Tensor> &src,
                                        bool record_feedback) {
  CHECK(src != nullptr);
  return MaterializeFresh(*src, LayoutEvent::kContiguousCopy, "Clone", -1,
                          record_feedback);
}

Tensor ContiguousHostSnapshot(const Tensor &src) {
  Tensor host(src.Dims(), src.Dtype(), Device());
  if (src.NumElements() == 0) {
    return host;
  }
  const size_t bytes = src.SizeInBytes();
  CHECK_EQ(host.SizeInBytes(), bytes);
  if (src.IsContiguous()) {
    CopyContiguousBytes(host.DataPtr(), Device(), src.DataPtr(),
                        src.GetDevice(), bytes,
                        /*sync_before_host_read=*/true);
    return host;
  }
  auto dense = MaterializeFresh(src, LayoutEvent::kContiguousCopy,
                                "ContiguousHostSnapshot", -1,
                                /*record_feedback=*/false);
  CHECK_EQ(dense->SizeInBytes(), bytes);
  CopyContiguousBytes(host.DataPtr(), Device(), dense->DataPtr(),
                      dense->GetDevice(), bytes,
                      /*sync_before_host_read=*/true);
  return host;
}

int64_t StridedCopyWithEvent(Tensor &dst, const Tensor &src, LayoutEvent event,
                             const char *kernel, int arg_index) {
  CHECK(dst.Dtype() == src.Dtype()) << "StridedCopy dtype mismatch";
  CHECK(dst.Dims() == src.Dims()) << "StridedCopy shape mismatch";
  dst.CheckWritable("StridedCopy");
  CHECK(!HasInternalOverlap(dst.Dims(), dst.Strides()))
      << "unsupported operation: more than one element of the written-to "
         "tensor refers to a single memory location";
  if (dst.NumElements() == 0) {
    return 0;
  }

  if (dst.SharesStorage(src) && dst.StorageOffset() == src.StorageOffset() &&
      dst.Strides() == src.Strides()) {
    return 0;  // identical element mapping: nothing to do
  }
  if (dst.MayOverlap(src)) {
    auto staged = MaterializeFresh(src, LayoutEvent::kOverlapStaged, "CopyFrom",
                                   -1, /*record_feedback=*/true);
    return StridedCopyWithEvent(dst, *staged, event, kernel, arg_index);
  }

  // No overlap remains. A dense permutation with identical strides on
  // both sides is one physical copy. Otherwise use the existing CPU walker
  // or a single native device kernel. Never substitute a loop of device
  // memcpy calls for the backend's normal decomposition fallback.
  const auto device = dst.GetDevice();
  if (!src.IsContiguous() && device == src.GetDevice() && IsStridedViewMode() &&
      !ForceKernelDecomposition()) {
    int64_t direct = -1;
    if (dst.Strides() == src.Strides() &&
        IsNonOverlappingAndDense(dst.Dims(), dst.Strides())) {
      CopyContiguousBytes(dst.DataPtr(), device, src.DataPtr(), device,
                          dst.SizeInBytes());
      direct = device.IsCPU() ? 0 : 1;
    } else if (device.IsCPU()) {
      direct = CopyRuns(dst, src);
    } else if (TryDeviceStridedCopy(dst, src)) {
      direct = 1;
    }
    if (direct >= 0) {
      if (dst.IsContiguous()) {
        RecordEvent(LayoutEvent::kContiguousCopy, kernel, arg_index, src,
                    direct);
      } else {
        RecordEvent(event, kernel, arg_index, dst, direct);
      }
      dst.BumpVersion();
      return direct;
    }
  }

  // Bring the source into a contiguous buffer on its own device.
  std::shared_ptr<Tensor> src_contig;
  const Tensor *source = &src;
  if (!src.IsContiguous()) {
    src_contig = MaterializeFresh(src, LayoutEvent::kContiguousCopy, "CopyFrom",
                                  -1, /*record_feedback=*/true);
    source = src_contig.get();
  }

  if (dst.IsContiguous()) {
    const bool sync_host =
        (dst.GetDevice().type() == Device::DeviceType::kCPU) !=
        (source->GetDevice().type() == Device::DeviceType::kCPU);
    CopyContiguousBytes(dst.DataPtr(), dst.GetDevice(), source->DataPtr(),
                        source->GetDevice(), dst.SizeInBytes(),
                        /*sync_before_host_read=*/sync_host);
    dst.BumpVersion();
    return dst.GetDevice().type() == Device::DeviceType::kCPU ? 0 : 1;
  }

  // Strided destination: stage the source on the destination device,
  // synchronizing before CPU reads or host staging teardown, then scatter runs.
  std::shared_ptr<Tensor> staged;
  if (!(source->GetDevice() == dst.GetDevice())) {
    staged = std::make_shared<Tensor>(dst.Dims(), dst.Dtype(), dst.GetDevice());
    const bool sync_host =
        dst.GetDevice().type() == Device::DeviceType::kCPU ||
        source->GetDevice().type() == Device::DeviceType::kCPU;
    CopyContiguousBytes(staged->DataPtr(), staged->GetDevice(),
                        source->DataPtr(), source->GetDevice(),
                        source->SizeInBytes(),
                        /*sync_before_host_read=*/sync_host);
    source = staged.get();
  }
  const int64_t dispatches = CopyRuns(dst, *source);
  RecordEvent(event, kernel, arg_index, dst, dispatches);
  dst.BumpVersion();
  return dispatches;
}

int64_t StridedCopy(Tensor &dst, const Tensor &src) {
  return StridedCopyWithEvent(dst, src, LayoutEvent::kViewWrite, "CopyFrom",
                              -1);
}

}  // namespace infini_train::layout
