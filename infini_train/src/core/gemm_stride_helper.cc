#include "infini_train/include/core/gemm_stride_helper.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <compare>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <numeric>
#include <ostream>
#include <ratio>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/storage_impl.h"
#include "infini_train/include/tensor_impl.h"

namespace infini_train::core {

namespace {

constexpr int64_t kMaxMultiBatchGemmCalls = 64;

double ReadEnvDouble(const char *name, double default_val) {
  const char *val = std::getenv(name);
  if (!val || !*val) {
    return default_val;
  }
  char *end = nullptr;
  const double parsed = std::strtod(val, &end);
  if (end == val || parsed <= 0.0) {
    return default_val;
  }
  return parsed;
}

bool AnalyzeInner2D(int64_t rows, int64_t cols, int64_t s_row, int64_t s_col,
                    GemmMatrixLayout *layout) {
  layout->rows = rows;
  layout->cols = cols;
  if (rows == 0 || cols == 0) {
    layout->mem_transposed = false;
    layout->ld = 1;
    return true;
  }
  if (s_col == 1 && (rows == 1 || s_row >= cols)) {
    layout->mem_transposed = false;
    layout->ld = (rows == 1) ? std::max<int64_t>(1, cols) : s_row;
    return true;
  }
  if (s_row == 1 && (cols == 1 || s_col >= rows)) {
    layout->mem_transposed = true;
    layout->ld = (cols == 1) ? std::max<int64_t>(1, rows) : s_col;
    return true;
  }
  if ((s_col == 0 && cols > 1) || (s_row == 0 && rows > 1)) {
    layout->fallback_reason = FallbackReason::kBroadcastOrZeroStrideUnsupported;
    layout->fallback_detail =
        "GEMM matrix inner dimensions have broadcast (zero) stride";
  } else {
    layout->fallback_reason = FallbackReason::kBackendUnsupportedLayout;
    layout->fallback_detail =
        "GEMM matrix inner dimensions lack unit stride along rows or cols";
  }
  return false;
}

struct MultiBatchGemmPlan {
  bool supported = false;
  GemmMatrixLayout left_inner;
  GemmMatrixLayout right_inner;
  GemmMatrixLayout out_inner;
  int64_t gemm_batch_count = 1;
  int64_t left_batch_stride = 0;
  int64_t right_batch_stride = 0;
  int64_t out_batch_stride = 0;
  int64_t outer_loop_total = 1;
  int64_t reduce_loop_total = 1;
  int64_t loop_total = 1;
  std::vector<int64_t> outer_dims;
  std::vector<int64_t> left_outer_strides;
  std::vector<int64_t> right_outer_strides;
  std::vector<int64_t> out_outer_strides;
  std::vector<int64_t> reduce_dims;
  std::vector<int64_t> left_reduce_strides;
  std::vector<int64_t> right_reduce_strides;
};

struct MultiBatchPlanCacheKey {
  uint8_t ndim = 0;
  std::array<int64_t, 48> packed{};  // up to 8 dims * 6 arrays inline (0 heap!)

  static bool Build(const std::vector<int64_t> &l_dims,
                    const std::vector<int64_t> &l_strides,
                    const std::vector<int64_t> &r_dims,
                    const std::vector<int64_t> &r_strides,
                    const std::vector<int64_t> &o_dims,
                    const std::vector<int64_t> &o_strides,
                    MultiBatchPlanCacheKey *out) {
    const size_t n = l_dims.size();
    if (n > 8 || l_strides.size() != n || r_dims.size() != n ||
        r_strides.size() != n || o_dims.size() != n || o_strides.size() != n) {
      return false;
    }
    out->ndim = static_cast<uint8_t>(n);
    out->packed.fill(0);
    for (size_t i = 0; i < n; ++i) {
      out->packed[0 * 8 + i] = l_dims[i];
      out->packed[1 * 8 + i] = l_strides[i];
      out->packed[2 * 8 + i] = r_dims[i];
      out->packed[3 * 8 + i] = r_strides[i];
      out->packed[4 * 8 + i] = o_dims[i];
      out->packed[5 * 8 + i] = o_strides[i];
    }
    return true;
  }

  bool operator<(const MultiBatchPlanCacheKey &o) const {
    if (ndim != o.ndim) {
      return ndim < o.ndim;
    }
    return packed < o.packed;
  }
};

struct MultiBatchPlanCache {
  static constexpr size_t kMaxEntries = 256;
  std::mutex mu;
  std::map<MultiBatchPlanCacheKey, std::shared_ptr<const MultiBatchGemmPlan>>
      entries;
  uint64_t hits = 0;
  uint64_t misses = 0;
};

MultiBatchPlanCache &GetPlanCache() {
  static auto *cache = new MultiBatchPlanCache();
  return *cache;
}

bool CanMergeBatchAxis(int64_t inner_dim, int64_t inner_stride,
                       int64_t outer_stride) {
  if (inner_stride == 0 && outer_stride == 0) {
    return true;
  }
  return outer_stride == inner_dim * inner_stride;
}

MultiBatchGemmPlan TryPlanMultiBatchGemm(
    const Tensor &left, const Tensor &right,
    const std::vector<int64_t> &out_dims,
    const std::vector<int64_t> &out_strides) {
  MultiBatchGemmPlan plan;
  const auto &l_dims = left.Dims();
  const auto &r_dims = right.Dims();
  const auto &l_strides = left.Strides();
  const auto &r_strides = right.Strides();
  const size_t ndim = l_dims.size();
  if (ndim < 3 || r_dims.size() != ndim || out_dims.size() != ndim ||
      out_strides.size() != ndim) {
    return plan;
  }

  const size_t batch_ndim = ndim - 2;
  for (size_t d = 0; d < batch_ndim; ++d) {
    if (l_dims[d] != r_dims[d] || l_strides[d] < 0 || r_strides[d] < 0 ||
        out_strides[d] < 0) {
      return plan;
    }
    if (out_dims[d] != l_dims[d] && out_dims[d] != 1) {
      return plan;
    }
    // Non-reduced output batch axes must never broadcast (would race).
    if (out_dims[d] > 1 && out_strides[d] == 0) {
      return plan;
    }
  }

  if (!AnalyzeInner2D(l_dims[ndim - 2], l_dims[ndim - 1], l_strides[ndim - 2],
                      l_strides[ndim - 1], &plan.left_inner) ||
      !AnalyzeInner2D(r_dims[ndim - 2], r_dims[ndim - 1], r_strides[ndim - 2],
                      r_strides[ndim - 1], &plan.right_inner) ||
      !AnalyzeInner2D(out_dims[ndim - 2], out_dims[ndim - 1],
                      out_strides[ndim - 2], out_strides[ndim - 1],
                      &plan.out_inner)) {
    return plan;
  }

  // Separate non-reduced batch axes (eligible for native strided-batched GEMM)
  // from broadcast-reduced axes (out_dims[d] == 1 && l_dims[d] > 1, which must
  // accumulate sequentially with beta = 1.0f into the same output slice).
  std::vector<int64_t> c_dims;
  std::vector<int64_t> c_l_strides;
  std::vector<int64_t> c_r_strides;
  std::vector<int64_t> c_o_strides;
  int64_t total_non_reduce_batch = 1;
  int64_t reduce_total = 1;
  for (size_t d = 0; d < batch_ndim; ++d) {
    if (l_dims[d] == 0) {
      return plan;
    }
    if (l_dims[d] == 1) {
      continue;
    }
    if (out_dims[d] == 1) {
      // Broadcast-reduction axis: accumulate sequentially with beta=1.0f.
      plan.reduce_dims.push_back(l_dims[d]);
      plan.left_reduce_strides.push_back(l_strides[d]);
      plan.right_reduce_strides.push_back(r_strides[d]);
      reduce_total *= l_dims[d];
      continue;
    }
    total_non_reduce_batch *= l_dims[d];
    if (!c_dims.empty() &&
        CanMergeBatchAxis(l_dims[d], l_strides[d], c_l_strides.back()) &&
        CanMergeBatchAxis(r_dims[d], r_strides[d], c_r_strides.back()) &&
        CanMergeBatchAxis(out_dims[d], out_strides[d], c_o_strides.back())) {
      c_dims.back() *= l_dims[d];
      c_l_strides.back() = l_strides[d];
      c_r_strides.back() = r_strides[d];
      c_o_strides.back() = out_strides[d];
    } else {
      c_dims.push_back(l_dims[d]);
      c_l_strides.push_back(l_strides[d]);
      c_r_strides.push_back(r_strides[d]);
      c_o_strides.push_back(out_strides[d]);
    }
  }

  int64_t best_size = 1;
  int64_t best_axis = -1;
  for (size_t d = 0; d < c_dims.size(); ++d) {
    if (c_dims[d] > best_size) {
      best_size = c_dims[d];
      best_axis = static_cast<int64_t>(d);
    }
  }

  const int64_t outer_loop_total =
      best_axis >= 0 ? (total_non_reduce_batch / best_size) : 1;
  const int64_t total_calls = outer_loop_total * reduce_total;
  if (total_calls > kMaxMultiBatchGemmCalls) {
    return plan;
  }

  plan.gemm_batch_count = best_size;
  if (best_axis >= 0) {
    plan.left_batch_stride = c_l_strides[best_axis];
    plan.right_batch_stride = c_r_strides[best_axis];
    plan.out_batch_stride = c_o_strides[best_axis];
  }
  plan.outer_loop_total = outer_loop_total;
  plan.reduce_loop_total = reduce_total;
  plan.loop_total = total_calls;

  for (size_t d = 0; d < c_dims.size(); ++d) {
    if (static_cast<int64_t>(d) == best_axis || c_dims[d] <= 1) {
      continue;
    }
    plan.outer_dims.push_back(c_dims[d]);
    plan.left_outer_strides.push_back(c_l_strides[d]);
    plan.right_outer_strides.push_back(c_r_strides[d]);
    plan.out_outer_strides.push_back(c_o_strides[d]);
  }
  plan.supported = true;
  return plan;
}

std::shared_ptr<const MultiBatchGemmPlan> GetCachedMultiBatchGemmPlan(
    const Tensor &left, const Tensor &right,
    const std::vector<int64_t> &out_dims,
    const std::vector<int64_t> &out_strides) {
  MultiBatchPlanCacheKey key;
  if (!MultiBatchPlanCacheKey::Build(left.Dims(), left.Strides(), right.Dims(),
                                     right.Strides(), out_dims, out_strides,
                                     &key)) {
    return std::make_shared<MultiBatchGemmPlan>(
        TryPlanMultiBatchGemm(left, right, out_dims, out_strides));
  }
  auto &cache = GetPlanCache();
  {
    std::lock_guard<std::mutex> lock(cache.mu);
    auto it = cache.entries.find(key);
    if (it != cache.entries.end()) {
      ++cache.hits;
      return it->second;
    }
  }
  auto plan = std::make_shared<MultiBatchGemmPlan>(
      TryPlanMultiBatchGemm(left, right, out_dims, out_strides));
  {
    std::lock_guard<std::mutex> lock(cache.mu);
    ++cache.misses;
    if (cache.entries.size() >= MultiBatchPlanCache::kMaxEntries) {
      cache.entries.clear();
    }
    cache.entries.emplace(key, plan);
  }
  return plan;
}

}  // namespace

GemmPlanCacheStats GetGemmPlanCacheStats() {
  auto &cache = GetPlanCache();
  std::lock_guard<std::mutex> lock(cache.mu);
  return GemmPlanCacheStats{
      .hits = cache.hits,
      .misses = cache.misses,
      .cached_entries = cache.entries.size(),
  };
}

void ClearGemmPlanCache() {
  auto &cache = GetPlanCache();
  std::lock_guard<std::mutex> lock(cache.mu);
  cache.entries.clear();
  cache.hits = 0;
  cache.misses = 0;
}

GemmHardwareCostModel GemmHardwareCostModel::CalibrateOnDevice(Device device) {
  GemmHardwareCostModel model;
  if (device.type() == Device::DeviceType::kCPU ||
      !Dispatcher::Instance().HasKernel({device.type(), "Gemm"})) {
    return model;
  }
  DeviceGuard guard(device);
  auto *impl = GetDeviceGuardImpl(device.type());
  auto *stream = impl->GetStream(device);

  // Measure async small-GEMM launch overhead (64x64x64 FP32, 32 calls).
  const DataType dt = DataType::kFLOAT32;
  auto a =
      std::make_shared<Tensor>(std::vector<int64_t>{4, 64, 64}, dt, device);
  auto b =
      std::make_shared<Tensor>(std::vector<int64_t>{4, 64, 64}, dt, device);
  auto c =
      std::make_shared<Tensor>(std::vector<int64_t>{4, 64, 64}, dt, device);
  a->Fill(0.01f);
  b->Fill(0.01f);
  kernels::GemmParams p{
      .trans_a = kernels::GemmTranspose::kNoTranspose,
      .trans_b = kernels::GemmTranspose::kNoTranspose,
      .m = 64,
      .n = 64,
      .k = 64,
      .A = b->DataPtr(),
      .lda = 64,
      .B = a->DataPtr(),
      .ldb = 64,
      .C = c->DataPtr(),
      .ldc = 64,
      .alpha = 1.0f,
      .beta = 0.0f,
      .batch_count = 4,
      .stride_a = 4096,
      .stride_b = 4096,
      .stride_c = 4096,
      .input_dtype = dt,
      .output_dtype = dt,
  };
  for (int i = 0; i < 4; ++i) {
    Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device, p);
  }
  impl->SynchronizeStream(stream);
  constexpr int kLaunchIters = 32;
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < kLaunchIters; ++i) {
    Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device, p);
  }
  impl->SynchronizeStream(stream);
  const double launch_total_us = std::chrono::duration<double, std::micro>(
                                     std::chrono::steady_clock::now() - t0)
                                     .count();
  model.launch_overhead_us = std::clamp(
      launch_total_us / static_cast<double>(kLaunchIters), 2.0, 50.0);

  // Measure effective contiguous materialization bandwidth on a 4 MB transpose.
  auto src = std::make_shared<Tensor>(std::vector<int64_t>{16, 64, 16, 64}, dt,
                                      device);
  src->Fill(1.0f);
  auto tv = src->Transpose(1, 2);
  auto warm = tv->Contiguous();
  (void)warm;
  impl->SynchronizeStream(stream);
  constexpr int kCopyIters = 8;
  const auto tc0 = std::chrono::steady_clock::now();
  for (int i = 0; i < kCopyIters; ++i) {
    auto mat = tv->Contiguous();
    (void)mat;
  }
  impl->SynchronizeStream(stream);
  const double copy_us = std::chrono::duration<double, std::micro>(
                             std::chrono::steady_clock::now() - tc0)
                             .count() /
                         static_cast<double>(kCopyIters);
  const double bytes = static_cast<double>(src->SizeInBytes());
  if (copy_us > model.copy_base_us + 5.0) {
    model.copy_bw_gbps =
        std::clamp(bytes / ((copy_us - model.copy_base_us) * 1e3), 10.0, 800.0);
  }
  return model;
}

const GemmHardwareCostModel &GemmHardwareCostModel::Default() {
  static const GemmHardwareCostModel kModel = []() {
    GemmHardwareCostModel m;
    if (const char *auto_cal = std::getenv("INFINITRAIN_GEMM_AUTOCALIBRATE");
        auto_cal && auto_cal[0] == '1') {
      if (Dispatcher::Instance().HasKernel(
              {Device::DeviceType::kPrivateUse1, "Gemm"})) {
        m = CalibrateOnDevice(Device(Device::DeviceType::kPrivateUse1, 0));
      } else if (Dispatcher::Instance().HasKernel(
                     {Device::DeviceType::kCUDA, "Gemm"})) {
        m = CalibrateOnDevice(Device(Device::DeviceType::kCUDA, 0));
      }
    }
    m.launch_overhead_us =
        ReadEnvDouble("INFINITRAIN_GEMM_LAUNCH_US", m.launch_overhead_us);
    m.copy_base_us =
        ReadEnvDouble("INFINITRAIN_GEMM_COPY_BASE_US", m.copy_base_us);
    m.copy_bw_gbps =
        ReadEnvDouble("INFINITRAIN_GEMM_COPY_BW_GBPS", m.copy_bw_gbps);
    return m;
  }();
  return kModel;
}

double GemmHardwareCostModel::EstimateCopyUs(int64_t bytes) const {
  if (bytes <= 0) {
    return 0.0;
  }
  return copy_base_us + (static_cast<double>(bytes) / 1e9) / copy_bw_gbps * 1e6;
}

double GemmHardwareCostModel::EstimateMultiBatchOverheadUs(
    int64_t num_calls) const {
  return static_cast<double>(std::max<int64_t>(1, num_calls)) *
         launch_overhead_us;
}

bool IsCompactPermutedGemmOutputLayout(const std::vector<int64_t> &dims,
                                       const std::vector<int64_t> &strides) {
  const size_t ndim = dims.size();
  if (ndim < 2 || strides.size() != ndim) {
    return false;
  }
  GemmMatrixLayout inner;
  if (!AnalyzeInner2D(dims[ndim - 2], dims[ndim - 1], strides[ndim - 2],
                      strides[ndim - 1], &inner)) {
    return false;
  }

  std::vector<int64_t> eff_dims;
  std::vector<int64_t> eff_strides;
  eff_dims.reserve(ndim);
  eff_strides.reserve(ndim);
  for (size_t i = 0; i < ndim; ++i) {
    if (dims[i] <= 0) {
      return false;
    }
    if (dims[i] == 1) {
      continue;
    }
    if (strides[i] <= 0) {
      return false;
    }
    eff_dims.push_back(dims[i]);
    eff_strides.push_back(strides[i]);
  }
  if (eff_dims.empty()) {
    return true;
  }

  std::vector<size_t> order(eff_dims.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return eff_strides[a] > eff_strides[b];
  });
  if (eff_strides[order.back()] != 1) {
    return false;
  }
  for (size_t i = order.size() - 1; i > 0; --i) {
    if (eff_strides[order[i - 1]] !=
        eff_dims[order[i]] * eff_strides[order[i]]) {
      return false;
    }
  }
  return true;
}

std::shared_ptr<Tensor> AllocateStridedGemmOutput(
    const std::vector<int64_t> &dims, const std::vector<int64_t> &strides,
    DataType dtype, Device device) {
  CHECK(IsCompactPermutedGemmOutputLayout(dims, strides))
      << "AllocateStridedGemmOutput requires a compact permuted GEMM layout";
  int64_t numel = 1;
  for (int64_t d : dims) {
    numel *= d;
  }
  const size_t elem_bytes = kDataTypeToSize.at(dtype);
  auto storage = std::make_shared<StorageImpl>(
      device, static_cast<size_t>(numel) * elem_bytes);
  return std::make_shared<Tensor>(std::move(storage), /*storage_offset=*/0,
                                  dims, strides, dtype);
}

std::vector<int64_t> ComputePermutedLayoutStrides(
    const std::vector<int64_t> &logical_dims,
    const std::vector<int64_t> &physical_perm) {
  const size_t ndim = logical_dims.size();
  CHECK_EQ(physical_perm.size(), ndim);
  std::vector<int64_t> phys_dims(ndim);
  for (size_t i = 0; i < ndim; ++i) {
    CHECK_GE(physical_perm[i], 0);
    CHECK_LT(static_cast<size_t>(physical_perm[i]), ndim);
    phys_dims[i] = logical_dims[physical_perm[i]];
  }
  const auto phys_strides = TensorImpl::ComputeContiguousStrides(phys_dims);
  std::vector<int64_t> logical_strides(ndim, 0);
  for (size_t i = 0; i < ndim; ++i) {
    logical_strides[physical_perm[i]] = phys_strides[i];
  }
  return logical_strides;
}

std::vector<int64_t> ComputeCompactLayoutMatchingOrder(
    const std::vector<int64_t> &dims, const std::vector<int64_t> &src_strides) {
  const size_t ndim = dims.size();
  if (ndim < 2 || src_strides.size() != ndim ||
      TensorImpl::ComputeContiguous(dims, src_strides)) {
    return {};
  }
  std::vector<size_t> active;
  active.reserve(ndim);
  for (size_t i = 0; i < ndim; ++i) {
    if (dims[i] <= 0) {
      return {};
    }
    if (dims[i] > 1) {
      if (src_strides[i] <= 0) {
        return {};
      }
      active.push_back(i);
    }
  }
  if (active.size() < 2) {
    return {};
  }
  std::stable_sort(active.begin(), active.end(), [&](size_t a, size_t b) {
    return src_strides[a] > src_strides[b];
  });
  std::vector<int64_t> compact_strides(ndim, 1);
  int64_t running = 1;
  for (auto it = active.rbegin(); it != active.rend(); ++it) {
    compact_strides[*it] = running;
    running *= dims[*it];
  }
  // Assign valid strides to size-1 dimensions so View/Transpose preserve order.
  for (int64_t i = static_cast<int64_t>(ndim) - 1; i >= 0; --i) {
    if (dims[i] == 1) {
      compact_strides[i] =
          (i + 1 < static_cast<int64_t>(ndim))
              ? std::max<int64_t>(1, dims[i + 1] * compact_strides[i + 1])
              : 1;
    }
  }
  if (TensorImpl::ComputeContiguous(dims, compact_strides) ||
      !IsCompactPermutedGemmOutputLayout(dims, compact_strides)) {
    return {};
  }
  return compact_strides;
}

bool ShouldUseDirectStridedAttention(int64_t batch_size, int64_t num_kv_heads,
                                     int64_t n_rep, int64_t seq_q,
                                     int64_t seq_k, int64_t head_dim,
                                     DataType dtype) {
  if (batch_size <= 0 || num_kv_heads <= 0 || n_rep <= 0 || seq_q <= 0 ||
      seq_k <= 0 || head_dim <= 0) {
    return false;
  }
  const int64_t num_q_heads = num_kv_heads * n_rep;
  if (num_q_heads > kMaxMultiBatchGemmCalls) {
    return false;
  }
  const auto &cost = GemmHardwareCostModel::Default();
  const int64_t elem_bytes = static_cast<int64_t>(kDataTypeToSize.at(dtype));
  const int64_t q_or_y_bytes =
      batch_size * num_q_heads * seq_q * head_dim * elem_bytes;

  // Direct strided attention avoids both Q->Contiguous() and Y->Transpose()->
  // Contiguous() (plus their backward transposes), trading folded
  // `num_kv_heads` calls for `num_q_heads` strided-batched calls (batch = B).
  const double direct_extra_launch_us =
      cost.EstimateMultiBatchOverheadUs(num_q_heads) -
      cost.EstimateMultiBatchOverheadUs(num_kv_heads);
  const double saved_copy_us = cost.EstimateCopyUs(q_or_y_bytes);
  return saved_copy_us > direct_extra_launch_us;
}

GemmPlanDecision PlanMatmulExecution(const Tensor &left, const Tensor &right,
                                     const std::vector<int64_t> &out_dims,
                                     const std::vector<int64_t> &out_strides,
                                     DataType output_dtype) {
  GemmPlanDecision decision;
  const auto &cost = GemmHardwareCostModel::Default();
  const auto l_layout = AnalyzeBatchedMatrixLayout(left);
  const auto r_layout = AnalyzeBatchedMatrixLayout(right);
  bool has_batch_reduction = false;
  if (left.Dims().size() == out_dims.size() && left.Dims().size() >= 3) {
    for (size_t d = 0; d + 2 < left.Dims().size(); ++d) {
      if (left.Dims()[d] != out_dims[d]) {
        has_batch_reduction = true;
        break;
      }
    }
  }
  const bool out_contig = TensorImpl::ComputeContiguous(out_dims, out_strides);
  if (!has_batch_reduction && l_layout.supported && r_layout.supported &&
      out_contig) {
    decision.strategy = GemmExecutionStrategy::kSingleBatchedGemm;
    decision.num_calls = 1;
    decision.gemm_batch_count = l_layout.batch_count;
    decision.estimated_direct_us = cost.EstimateMultiBatchOverheadUs(1);
    decision.estimated_materialize_us = decision.estimated_direct_us;
    return decision;
  }

  const auto plan_ptr =
      GetCachedMultiBatchGemmPlan(left, right, out_dims, out_strides);
  const auto &plan = *plan_ptr;
  if (!plan.supported) {
    decision.strategy = GemmExecutionStrategy::kMaterializeAndBatchedGemm;
    decision.num_calls = 1;
    const int64_t out_bytes =
        TensorImpl::ComputeNumElements(out_dims) *
        static_cast<int64_t>(kDataTypeToSize.at(output_dtype));
    decision.estimated_materialize_us = cost.EstimateCopyUs(out_bytes);
    return decision;
  }

  decision.num_calls = plan.loop_total;
  decision.gemm_batch_count = plan.gemm_batch_count;
  decision.estimated_direct_us =
      cost.EstimateMultiBatchOverheadUs(plan.loop_total);
  if (!has_batch_reduction && out_contig && plan.loop_total > 1 &&
      !left.Impl()->HasBroadcastStride() &&
      !right.Impl()->HasBroadcastStride()) {
    int64_t copy_bytes = 0;
    if (!l_layout.supported) {
      copy_bytes += static_cast<int64_t>(left.SizeInBytes());
    }
    if (!r_layout.supported) {
      copy_bytes += static_cast<int64_t>(right.SizeInBytes());
    }
    decision.estimated_materialize_us =
        cost.EstimateCopyUs(copy_bytes) + cost.EstimateMultiBatchOverheadUs(1);
    if (copy_bytes > 0 &&
        decision.estimated_materialize_us < decision.estimated_direct_us) {
      decision.strategy = GemmExecutionStrategy::kMaterializeAndBatchedGemm;
      return decision;
    }
  }
  decision.strategy = (plan.loop_total == 1)
                          ? GemmExecutionStrategy::kSingleBatchedGemm
                          : GemmExecutionStrategy::kMultiBatchStridedGemm;
  return decision;
}

bool ShouldUseStridedGemmOutput(const Tensor &left, const Tensor &right,
                                const std::vector<int64_t> &out_dims,
                                const std::vector<int64_t> &out_strides,
                                DataType output_dtype) {
  if (!IsCompactPermutedGemmOutputLayout(out_dims, out_strides)) {
    return false;
  }
  const auto direct_plan_ptr =
      GetCachedMultiBatchGemmPlan(left, right, out_dims, out_strides);
  const auto &direct_plan = *direct_plan_ptr;
  if (!direct_plan.supported) {
    return false;
  }
  const auto contig_strides = TensorImpl::ComputeContiguousStrides(out_dims);
  const auto contig_plan_ptr =
      GetCachedMultiBatchGemmPlan(left, right, out_dims, contig_strides);
  const auto &contig_plan = *contig_plan_ptr;

  int64_t out_numel = 1;
  for (int64_t d : out_dims) {
    out_numel *= d;
  }
  const int64_t out_bytes =
      out_numel * static_cast<int64_t>(kDataTypeToSize.at(output_dtype));
  const auto &cost = GemmHardwareCostModel::Default();
  const int64_t contig_calls =
      contig_plan.supported ? contig_plan.loop_total : 1;
  const double direct_us =
      cost.EstimateMultiBatchOverheadUs(direct_plan.loop_total);
  const double contig_plus_copy_us =
      cost.EstimateMultiBatchOverheadUs(contig_calls) +
      cost.EstimateCopyUs(out_bytes);
  return direct_us < contig_plus_copy_us;
}

GemmMatrixLayout AnalyzeBatchedMatrixLayout(const Tensor &tensor) {
  GemmMatrixLayout layout;
  const auto &dims = tensor.Dims();
  const auto &strides = tensor.Strides();
  const size_t ndim = dims.size();
  if (ndim < 2) {
    layout.fallback_reason = FallbackReason::kRankOrDimExceedsKernelLimit;
    layout.fallback_detail = "GEMM requires rank >= 2 tensor";
    return layout;
  }

  const int64_t rows = dims[ndim - 2];
  const int64_t cols = dims[ndim - 1];
  if (!AnalyzeInner2D(rows, cols, strides[ndim - 2], strides[ndim - 1],
                      &layout)) {
    return layout;
  }

  int64_t batch_count = 1;
  for (size_t d = 0; d + 2 < ndim; ++d) {
    batch_count *= dims[d];
  }
  layout.batch_count = batch_count;
  if (batch_count <= 1) {
    layout.batch_stride = 0;
    layout.supported = true;
    return layout;
  }

  bool found_first = false;
  int64_t batch_stride = 0;
  int64_t expected_stride = 0;
  for (int64_t d = static_cast<int64_t>(ndim) - 3; d >= 0; --d) {
    if (dims[d] == 1) {
      continue;
    }
    const int64_t s = strides[d];
    if (s < 0) {
      layout.fallback_reason = FallbackReason::kBackendUnsupportedLayout;
      layout.fallback_detail = "Negative batch stride unsupported in GEMM";
      return layout;
    }
    if (!found_first) {
      found_first = true;
      batch_stride = s;
      expected_stride = dims[d] * s;
    } else if (batch_stride == 0) {
      if (s != 0) {
        layout.fallback_reason = FallbackReason::kNonUniformBatchStride;
        layout.fallback_detail =
            "Partially broadcast batch dimensions require contiguous copy";
        return layout;
      }
    } else if (s != expected_stride) {
      layout.fallback_reason = FallbackReason::kNonUniformBatchStride;
      layout.fallback_detail =
          "Non-uniform batch strides across batch dimensions";
      return layout;
    } else {
      expected_stride = dims[d] * s;
    }
  }

  layout.batch_stride = batch_stride;
  layout.supported = true;
  return layout;
}

GemmMatrixLayout AnalyzeFlattened2DLayout(const Tensor &tensor,
                                          int64_t expected_cols) {
  GemmMatrixLayout layout;
  const auto &dims = tensor.Dims();
  const auto &strides = tensor.Strides();
  const size_t ndim = dims.size();
  if (ndim < 2) {
    layout.fallback_reason = FallbackReason::kRankOrDimExceedsKernelLimit;
    layout.fallback_detail = "Flattened 2D GEMM requires rank >= 2 tensor";
    return layout;
  }
  CHECK_EQ(dims.back(), expected_cols);

  if (ndim == 2) {
    layout = AnalyzeBatchedMatrixLayout(tensor);
    layout.batch_count = 1;
    layout.batch_stride = 0;
    return layout;
  }

  // Collapse outer dims [0 .. ndim - 2] into row count bs if they form a
  // uniform 2D row stride.
  int64_t bs = 1;
  bool found_outer = false;
  int64_t row_stride = 0;
  int64_t expected_stride = 0;
  for (int64_t d = static_cast<int64_t>(ndim) - 2; d >= 0; --d) {
    bs *= dims[d];
    if (dims[d] == 1) {
      continue;
    }
    const int64_t s = strides[d];
    if (!found_outer) {
      found_outer = true;
      row_stride = s;
      expected_stride = dims[d] * s;
    } else if (s != expected_stride) {
      layout.fallback_reason = FallbackReason::kNonUniformBatchStride;
      layout.fallback_detail =
          "Outer dimensions cannot be collapsed with uniform row stride";
      return layout;
    } else {
      expected_stride = dims[d] * s;
    }
  }
  if (!found_outer) {
    row_stride = strides[ndim - 2];
  }

  if (!AnalyzeInner2D(bs, expected_cols, row_stride, strides.back(), &layout)) {
    return layout;
  }
  layout.batch_count = 1;
  layout.batch_stride = 0;
  layout.supported = true;
  return layout;
}

std::shared_ptr<Tensor> PrepareGemmOperand(
    const std::shared_ptr<Tensor> &tensor, bool allow_batched,
    int64_t expected_cols_if_flat, const char *op_name, const char *role,
    GemmMatrixLayout *layout_out) {
  CHECK(tensor != nullptr);
  GemmMatrixLayout layout =
      allow_batched ? AnalyzeBatchedMatrixLayout(*tensor)
                    : AnalyzeFlattened2DLayout(*tensor, expected_cols_if_flat);
  if (layout.supported) {
    if (!tensor->IsContiguous()) {
      FeedbackManager::Instance().RecordGemmFastPath(
          op_name, tensor->GetDevice().type(), *tensor, role,
          layout.mem_transposed ? "GEMM zero-copy transposed/strided view"
                                : "GEMM zero-copy strided view");
    }
    *layout_out = layout;
    return tensor;
  }

  auto contig = FeedbackManager::Instance().EnsureContiguous(
      tensor, op_name, role, layout.fallback_reason, layout.fallback_detail);
  *layout_out = allow_batched
                    ? AnalyzeBatchedMatrixLayout(*contig)
                    : AnalyzeFlattened2DLayout(*contig, expected_cols_if_flat);
  CHECK(layout_out->supported);
  return contig;
}

kernels::GemmParams BuildColMajorGemmParams(
    const void *left_ptr, const GemmMatrixLayout &left_layout,
    bool want_left_trans, const void *right_ptr,
    const GemmMatrixLayout &right_layout, bool want_right_trans, void *out_ptr,
    int64_t m_out, int64_t n_out, int64_t k_dim, DataType input_dtype,
    DataType output_dtype, float alpha, float beta) {
  GemmMatrixLayout contig_out;
  contig_out.supported = true;
  contig_out.mem_transposed = false;
  contig_out.rows = m_out;
  contig_out.cols = n_out;
  contig_out.ld = std::max<int64_t>(1, n_out);
  contig_out.batch_count = left_layout.batch_count;
  contig_out.batch_stride = left_layout.batch_count > 1 ? (m_out * n_out) : 0;
  return BuildColMajorGemmParams(left_ptr, left_layout, want_left_trans,
                                 right_ptr, right_layout, want_right_trans,
                                 out_ptr, contig_out, m_out, n_out, k_dim,
                                 input_dtype, output_dtype, alpha, beta);
}

kernels::GemmParams BuildColMajorGemmParams(
    const void *left_ptr, const GemmMatrixLayout &left_layout,
    bool want_left_trans, const void *right_ptr,
    const GemmMatrixLayout &right_layout, bool want_right_trans, void *out_ptr,
    const GemmMatrixLayout &out_layout, int64_t m_out, int64_t n_out,
    int64_t k_dim, DataType input_dtype, DataType output_dtype, float alpha,
    float beta) {
  const int64_t batch_count = left_layout.batch_count;
  if (!out_layout.mem_transposed) {
    // Row-major output C[m_out, n_out] with ldc = row_stride >= n_out:
    // Col-major C_col[n_out, m_out] = op_R(R)^T_col * op_L(L)^T_col.
    const auto trans_a = (right_layout.mem_transposed != want_right_trans)
                             ? kernels::GemmTranspose::kTranspose
                             : kernels::GemmTranspose::kNoTranspose;
    const auto trans_b = (left_layout.mem_transposed != want_left_trans)
                             ? kernels::GemmTranspose::kTranspose
                             : kernels::GemmTranspose::kNoTranspose;
    return kernels::GemmParams{
        .trans_a = trans_a,
        .trans_b = trans_b,
        .m = static_cast<int>(n_out),
        .n = static_cast<int>(m_out),
        .k = static_cast<int>(k_dim),
        .A = right_ptr,
        .lda = static_cast<int>(right_layout.ld),
        .B = left_ptr,
        .ldb = static_cast<int>(left_layout.ld),
        .C = out_ptr,
        .ldc = static_cast<int>(std::max<int64_t>(1, out_layout.ld)),
        .alpha = alpha,
        .beta = beta,
        .batch_count = static_cast<int>(batch_count),
        .stride_a = batch_count > 1 ? right_layout.batch_stride : 0,
        .stride_b = batch_count > 1 ? left_layout.batch_stride : 0,
        .stride_c = batch_count > 1 ? out_layout.batch_stride : 0,
        .input_dtype = input_dtype,
        .output_dtype = output_dtype,
    };
  }

  // Col-major (transposed) output C[m_out, n_out] with row_stride == 1 and
  // ldc = col_stride >= m_out:
  // Col-major C_col[m_out, n_out] = op_L(L) * op_R(R).
  const auto trans_a = (left_layout.mem_transposed == want_left_trans)
                           ? kernels::GemmTranspose::kTranspose
                           : kernels::GemmTranspose::kNoTranspose;
  const auto trans_b = (right_layout.mem_transposed == want_right_trans)
                           ? kernels::GemmTranspose::kTranspose
                           : kernels::GemmTranspose::kNoTranspose;
  return kernels::GemmParams{
      .trans_a = trans_a,
      .trans_b = trans_b,
      .m = static_cast<int>(m_out),
      .n = static_cast<int>(n_out),
      .k = static_cast<int>(k_dim),
      .A = left_ptr,
      .lda = static_cast<int>(left_layout.ld),
      .B = right_ptr,
      .ldb = static_cast<int>(right_layout.ld),
      .C = out_ptr,
      .ldc = static_cast<int>(std::max<int64_t>(1, out_layout.ld)),
      .alpha = alpha,
      .beta = beta,
      .batch_count = static_cast<int>(batch_count),
      .stride_a = batch_count > 1 ? left_layout.batch_stride : 0,
      .stride_b = batch_count > 1 ? right_layout.batch_stride : 0,
      .stride_c = batch_count > 1 ? out_layout.batch_stride : 0,
      .input_dtype = input_dtype,
      .output_dtype = output_dtype,
  };
}

void ExecuteStridedMatmulGemm(
    const std::shared_ptr<Tensor> &left, bool want_left_trans,
    const std::shared_ptr<Tensor> &right, bool want_right_trans,
    const std::shared_ptr<Tensor> &output, int64_t m_out, int64_t n_out,
    int64_t k_dim, DataType input_dtype, DataType output_dtype,
    const char *op_name, const char *left_role, const char *right_role) {
  if (output->NumElements() == 0) {
    return;
  }
  if (k_dim == 0) {
    output->Fill(0.0);
    return;
  }

  const Device device = output->GetDevice();
  bool has_batch_reduction = false;
  if (left->Dims().size() == output->Dims().size() &&
      left->Dims().size() >= 3) {
    for (size_t d = 0; d + 2 < left->Dims().size(); ++d) {
      if (left->Dims()[d] != output->Dims()[d]) {
        has_batch_reduction = true;
        break;
      }
    }
  }

  const auto l_layout = AnalyzeBatchedMatrixLayout(*left);
  const auto r_layout = AnalyzeBatchedMatrixLayout(*right);
  const auto o_layout = AnalyzeBatchedMatrixLayout(*output);
  if (!has_batch_reduction && l_layout.supported && r_layout.supported &&
      o_layout.supported) {
    if (!left->IsContiguous()) {
      FeedbackManager::Instance().RecordGemmFastPath(
          op_name, device.type(), *left, left_role,
          l_layout.mem_transposed ? "GEMM zero-copy transposed/strided view"
                                  : "GEMM zero-copy strided view");
    }
    if (!right->IsContiguous()) {
      FeedbackManager::Instance().RecordGemmFastPath(
          op_name, device.type(), *right, right_role,
          r_layout.mem_transposed ? "GEMM zero-copy transposed/strided view"
                                  : "GEMM zero-copy strided view");
    }
    if (!output->IsContiguous()) {
      FeedbackManager::Instance().RecordGemmFastPath(
          op_name, device.type(), *output, "output",
          "GEMM output-layout-aware zero-copy strided store");
    }
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        BuildColMajorGemmParams(left->DataPtr(), l_layout, want_left_trans,
                                right->DataPtr(), r_layout, want_right_trans,
                                output->DataPtr(), o_layout, m_out, n_out,
                                k_dim, input_dtype, output_dtype));
    return;
  }

  const auto plan_ptr = GetCachedMultiBatchGemmPlan(
      *left, *right, output->Dims(), output->Strides());
  const auto &plan = *plan_ptr;
  if (plan.supported) {
    // Adaptive cost check: when output is contiguous and non-reducing
    // multi-batch looping requires many calls on tiny tensors, selective
    // materialization into a single strided-batched GEMM can be faster.
    bool use_multi_batch = true;
    if (!has_batch_reduction && output->IsContiguous() && plan.loop_total > 1 &&
        !left->Impl()->HasBroadcastStride() &&
        !right->Impl()->HasBroadcastStride()) {
      const auto &cost = GemmHardwareCostModel::Default();
      int64_t copy_bytes = 0;
      if (!l_layout.supported) {
        copy_bytes += static_cast<int64_t>(left->SizeInBytes());
      }
      if (!r_layout.supported) {
        copy_bytes += static_cast<int64_t>(right->SizeInBytes());
      }
      const double multi_us =
          cost.EstimateMultiBatchOverheadUs(plan.loop_total);
      const double materialize_us = cost.EstimateCopyUs(copy_bytes) +
                                    cost.EstimateMultiBatchOverheadUs(1);
      if (copy_bytes > 0 && materialize_us < multi_us) {
        use_multi_batch = false;
        FeedbackManager::Instance().RecordPlannerDecision(
            op_name, device.type(), "materialize",
            static_cast<uint64_t>(copy_bytes),
            "Adaptive planner selected selective materialization over "
            "multi-batch GEMM");
      }
    }

    if (use_multi_batch) {
      if (!left->IsContiguous()) {
        FeedbackManager::Instance().RecordGemmFastPath(
            op_name, device.type(), *left, left_role,
            "GEMM multi-batch strided zero-copy view");
      }
      if (!right->IsContiguous()) {
        FeedbackManager::Instance().RecordGemmFastPath(
            op_name, device.type(), *right, right_role,
            "GEMM multi-batch strided zero-copy view");
      }
      if (!output->IsContiguous()) {
        FeedbackManager::Instance().RecordGemmFastPath(
            op_name, device.type(), *output, "output",
            "GEMM multi-batch output-layout-aware strided store");
      }
      const size_t in_elem_bytes = kDataTypeToSize.at(input_dtype);
      const size_t out_elem_bytes = kDataTypeToSize.at(output_dtype);
      const auto *l_base = static_cast<const uint8_t *>(left->DataPtr());
      const auto *r_base = static_cast<const uint8_t *>(right->DataPtr());
      auto *o_base = static_cast<uint8_t *>(output->DataPtr());

      auto l_inner = plan.left_inner;
      auto r_inner = plan.right_inner;
      auto o_inner = plan.out_inner;
      l_inner.batch_count = plan.gemm_batch_count;
      l_inner.batch_stride = plan.left_batch_stride;
      r_inner.batch_count = plan.gemm_batch_count;
      r_inner.batch_stride = plan.right_batch_stride;
      o_inner.batch_count = plan.gemm_batch_count;
      o_inner.batch_stride = plan.out_batch_stride;

      const size_t outer_rank = plan.outer_dims.size();
      const size_t reduce_rank = plan.reduce_dims.size();
      std::array<int64_t, 8> outer_idx{};
      std::array<int64_t, 8> red_idx{};
      CHECK_LE(outer_rank, outer_idx.size());
      CHECK_LE(reduce_rank, red_idx.size());
      for (int64_t o_iter = 0; o_iter < plan.outer_loop_total; ++o_iter) {
        int64_t l_outer_off = 0;
        int64_t r_outer_off = 0;
        int64_t o_off = 0;
        for (size_t d = 0; d < outer_rank; ++d) {
          l_outer_off += outer_idx[d] * plan.left_outer_strides[d];
          r_outer_off += outer_idx[d] * plan.right_outer_strides[d];
          o_off += outer_idx[d] * plan.out_outer_strides[d];
        }

        red_idx.fill(0);
        for (int64_t r_iter = 0; r_iter < plan.reduce_loop_total; ++r_iter) {
          int64_t l_off = l_outer_off;
          int64_t r_off = r_outer_off;
          for (size_t d = 0; d < reduce_rank; ++d) {
            l_off += red_idx[d] * plan.left_reduce_strides[d];
            r_off += red_idx[d] * plan.right_reduce_strides[d];
          }
          const float beta = (r_iter == 0) ? 0.0f : 1.0f;
          auto params = BuildColMajorGemmParams(
              l_base + static_cast<size_t>(l_off) * in_elem_bytes, l_inner,
              want_left_trans,
              r_base + static_cast<size_t>(r_off) * in_elem_bytes, r_inner,
              want_right_trans,
              o_base + static_cast<size_t>(o_off) * out_elem_bytes, o_inner,
              m_out, n_out, k_dim, input_dtype, output_dtype, /*alpha=*/1.0f,
              beta);
          Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device,
                                            params);

          for (int64_t d = static_cast<int64_t>(reduce_rank) - 1; d >= 0; --d) {
            if (++red_idx[d] < plan.reduce_dims[d]) {
              break;
            }
            red_idx[d] = 0;
          }
        }

        for (int64_t d = static_cast<int64_t>(outer_rank) - 1; d >= 0; --d) {
          if (++outer_idx[d] < plan.outer_dims[d]) {
            break;
          }
          outer_idx[d] = 0;
        }
      }
      return;
    }
  }

  CHECK(!has_batch_reduction)
      << "Batch-reducing GEMM fallback requires a supported multi-batch plan";

  GemmMatrixLayout prep_l_layout;
  GemmMatrixLayout prep_r_layout;
  auto prep_l = PrepareGemmOperand(left, /*allow_batched=*/true, 0, op_name,
                                   left_role, &prep_l_layout);
  auto prep_r = PrepareGemmOperand(right, /*allow_batched=*/true, 0, op_name,
                                   right_role, &prep_r_layout);
  if (o_layout.supported) {
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        BuildColMajorGemmParams(prep_l->DataPtr(), prep_l_layout,
                                want_left_trans, prep_r->DataPtr(),
                                prep_r_layout, want_right_trans,
                                output->DataPtr(), o_layout, m_out, n_out,
                                k_dim, input_dtype, output_dtype));
    return;
  }

  auto contig_out =
      std::make_shared<Tensor>(output->Dims(), output_dtype, device);
  Dispatcher::Instance().Call<void>(
      {device.type(), "Gemm"}, device,
      BuildColMajorGemmParams(prep_l->DataPtr(), prep_l_layout, want_left_trans,
                              prep_r->DataPtr(), prep_r_layout,
                              want_right_trans, contig_out->DataPtr(), m_out,
                              n_out, k_dim, input_dtype, output_dtype));
  output->CopyFrom(*contig_out);
}

}  // namespace infini_train::core
