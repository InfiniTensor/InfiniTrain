#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/stride_utils.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/gemm.cuh"

namespace infini_train::kernels::cuda {
namespace {

struct Prepared2DOperand {
  std::shared_ptr<Tensor> tensor;
  BlasMatrixLayout layout;
};

Prepared2DOperand PrepareFlattened2D(const std::shared_ptr<Tensor> &tensor,
                                     int64_t rows, int64_t cols,
                                     const char *op_name) {
  auto view_strides =
      ComputeViewStrides(tensor->Dims(), tensor->Strides(), {rows, cols});
  if (view_strides.has_value()) {
    auto layout = InspectBlasMatrixLayout(rows, cols, (*view_strides)[0],
                                          (*view_strides)[1]);
    if (layout.supported) {
      return {tensor, layout};
    }
  }
  auto contig =
      tensor->EnsureContiguous(op_name, FallbackReason::kInnerDimNonContiguous);
  auto c_layout =
      InspectBlasMatrixLayout(rows, cols, std::max<int64_t>(cols, 1), 1);
  return {contig, c_layout};
}

Prepared2DOperand PrepareWeight2D(const std::shared_ptr<Tensor> &weight,
                                  const char *op_name) {
  const auto &dims = weight->Dims();
  const auto &strides = weight->Strides();
  auto layout =
      InspectBlasMatrixLayout(dims[0], dims[1], strides[0], strides[1]);
  if (layout.supported) {
    return {weight, layout};
  }
  auto contig =
      weight->EnsureContiguous(op_name, FallbackReason::kInnerDimNonContiguous);
  auto c_layout = InspectBlasMatrixLayout(dims[0], dims[1],
                                          std::max<int64_t>(dims[1], 1), 1);
  return {contig, c_layout};
}

GemmTranspose SelectBlasTranspose(const BlasMatrixLayout &layout,
                                  bool want_transposed_in_col_major) {
  if (want_transposed_in_col_major) {
    return layout.is_row_major ? GemmTranspose::kNoTranspose
                               : GemmTranspose::kTranspose;
  }
  return layout.is_row_major ? GemmTranspose::kTranspose
                             : GemmTranspose::kNoTranspose;
}

bool ShouldPadUnalignedOutFeatures(bool transpose, bool has_bias,
                                   DataType dtype, int64_t bs,
                                   int64_t in_features, int64_t out_features) {
  return transpose && !has_bias &&
         (dtype == DataType::kBFLOAT16 || dtype == DataType::kFLOAT16) &&
         out_features >= 1024 && (out_features % 16) != 0 && bs >= 64 &&
         in_features > 0 &&
         !StrideFeedback::Instance().ForceContiguousFallback() &&
         static_cast<double>(bs) * static_cast<double>(out_features) *
                 static_cast<double>(in_features) >=
             67108864.0;
}

std::vector<int64_t> MakeRowPaddedStrides(const std::vector<int64_t> &dims,
                                          int64_t row_stride) {
  std::vector<int64_t> strides(dims.size(), 1);
  if (dims.size() >= 2) {
    strides[dims.size() - 2] = row_stride;
    for (int64_t i = static_cast<int64_t>(dims.size()) - 3; i >= 0; --i) {
      strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] *
                                        dims[static_cast<size_t>(i + 1)];
    }
  }
  return strides;
}

struct PaddedWeightCacheEntry {
  std::weak_ptr<Storage> src_storage;
  uint64_t src_version = 0;
  int64_t src_offset = 0;
  int64_t out_features = 0;
  int64_t in_features = 0;
  int64_t n_pad = 0;
  DataType dtype = DataType::kFLOAT32;
  Device device;
  cudaStream_t stream = nullptr;
  size_t total_bytes = 0;
  std::shared_ptr<Tensor> padded;
};

struct PaddedWeightCache {
  static constexpr size_t kMaxEntries = 8;
  static constexpr size_t kMaxTotalBytes = 256ULL * 1024ULL * 1024ULL;
  std::mutex mu;
  std::vector<PaddedWeightCacheEntry> entries;
  size_t total_bytes = 0;
};

PaddedWeightCache &GetPaddedWeightCache() {
  // Intentionally heap-allocated so cached CUDA tensors are not destroyed
  // after CUDA runtime teardown at process exit.
  static auto *cache = new PaddedWeightCache();
  return *cache;
}

std::shared_ptr<Tensor> MakeZeroPaddedWeight(const Prepared2DOperand &prep_w,
                                             int64_t out_features,
                                             int64_t in_features, int64_t n_pad,
                                             DataType dtype, Device device,
                                             cudaStream_t stream,
                                             const char *op_name) {
  const size_t elem_size = kDataTypeToSize.at(dtype);
  const size_t copy_bytes = static_cast<size_t>(out_features) *
                            static_cast<size_t>(in_features) * elem_size;
  const size_t pad_bytes = static_cast<size_t>(n_pad - out_features) *
                           static_cast<size_t>(in_features) * elem_size;
  const size_t total_bytes = copy_bytes + pad_bytes;

  const bool is_direct_contig =
      prep_w.layout.is_row_major && prep_w.layout.ld == in_features;
  const auto &src_storage = prep_w.tensor->GetStorage();
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const bool can_cache =
      is_direct_contig && src_storage != nullptr &&
      total_bytes <= PaddedWeightCache::kMaxTotalBytes &&
      cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
      cap_status == cudaStreamCaptureStatusNone;
  const uint64_t src_version = can_cache ? src_storage->Version() : 0;
  const int64_t src_offset = can_cache ? prep_w.tensor->StorageOffset() : 0;

  if (can_cache) {
    auto &cache = GetPaddedWeightCache();
    std::vector<std::shared_ptr<Tensor>> to_release;
    std::lock_guard<std::mutex> lock(cache.mu);
    for (size_t i = 0; i < cache.entries.size();) {
      auto locked = cache.entries[i].src_storage.lock();
      if (!locked) {
        cache.total_bytes -= cache.entries[i].total_bytes;
        to_release.push_back(std::move(cache.entries[i].padded));
        cache.entries.erase(cache.entries.begin() + static_cast<ptrdiff_t>(i));
        continue;
      }
      const auto &e = cache.entries[i];
      if (locked.get() == src_storage.get() && e.src_offset == src_offset &&
          e.out_features == out_features && e.in_features == in_features &&
          e.n_pad == n_pad && e.dtype == dtype && e.device == device &&
          e.stream == stream) {
        if (e.src_version == src_version) {
          auto hit = e.padded;
          if (i + 1 < cache.entries.size()) {
            auto entry = std::move(cache.entries[i]);
            cache.entries.erase(cache.entries.begin() +
                                static_cast<ptrdiff_t>(i));
            cache.entries.push_back(std::move(entry));
          }
          return hit;
        }
        // Evict stale version of the same weight before allocating replacement.
        cache.total_bytes -= e.total_bytes;
        to_release.push_back(std::move(cache.entries[i].padded));
        cache.entries.erase(cache.entries.begin() + static_cast<ptrdiff_t>(i));
        continue;
      }
      ++i;
    }
    while (
        !cache.entries.empty() &&
        (cache.entries.size() >= PaddedWeightCache::kMaxEntries ||
         cache.total_bytes + total_bytes > PaddedWeightCache::kMaxTotalBytes)) {
      cache.total_bytes -= cache.entries.front().total_bytes;
      to_release.push_back(std::move(cache.entries.front().padded));
      cache.entries.erase(cache.entries.begin());
    }
  }

  auto weight_pad = std::make_shared<Tensor>(
      std::vector<int64_t>{n_pad, in_features}, dtype, device);
  std::shared_ptr<Tensor> w_src = prep_w.tensor;
  if (!is_direct_contig) {
    w_src =
        prep_w.tensor->EnsureContiguous(op_name, FallbackReason::kUnadaptedOp);
  }
  CUDA_CHECK(cudaMemcpyAsync(weight_pad->DataPtr(), w_src->DataPtr(),
                             copy_bytes, cudaMemcpyDeviceToDevice, stream));
  CUDA_CHECK(
      cudaMemsetAsync(static_cast<char *>(weight_pad->DataPtr()) + copy_bytes,
                      0, pad_bytes, stream));
  if (can_cache && src_storage->Version() == src_version) {
    auto &cache = GetPaddedWeightCache();
    std::lock_guard<std::mutex> lock(cache.mu);
    if (cache.entries.size() < PaddedWeightCache::kMaxEntries &&
        cache.total_bytes + total_bytes <= PaddedWeightCache::kMaxTotalBytes) {
      cache.total_bytes += total_bytes;
      cache.entries.push_back(PaddedWeightCacheEntry{
          .src_storage = src_storage,
          .src_version = src_version,
          .src_offset = src_offset,
          .out_features = out_features,
          .in_features = in_features,
          .n_pad = n_pad,
          .dtype = dtype,
          .device = device,
          .stream = stream,
          .total_bytes = total_bytes,
          .padded = weight_pad,
      });
    }
  }
  return weight_pad;
}

bool CanUsePaddedGradOutput(const Prepared2DOperand &prep_go, int64_t bs,
                            int64_t n_pad, DataType dtype,
                            bool require_unique_storage) {
  if (!prep_go.layout.is_row_major || prep_go.layout.ld < n_pad ||
      (prep_go.layout.ld % 16) != 0) {
    return false;
  }
  const auto &storage = prep_go.tensor->GetStorage();
  if (!storage) {
    return false;
  }
  if (require_unique_storage && storage.use_count() != 1) {
    return false;
  }
  const int64_t offset = prep_go.tensor->StorageOffset();
  const int64_t needed_elems = offset + (bs - 1) * prep_go.layout.ld + n_pad;
  const size_t elem_size = kDataTypeToSize.at(dtype);
  return needed_elems >= 0 &&
         static_cast<size_t>(needed_elems) * elem_size <= storage->Size();
}

template <typename T>
__global__ void ZeroRowTailKernel(T *__restrict__ data, int64_t bs,
                                  int64_t row_stride, int64_t col_start,
                                  int64_t col_end) {
  const int64_t tail_cols = col_end - col_start;
  const int64_t total = bs * tail_cols;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int64_t r = idx / tail_cols;
    const int64_t c = col_start + (idx - r * tail_cols);
    data[r * row_stride + c] = common::cuda::Cast<T>(0.0f);
  }
}

}  // namespace

constexpr int64_t kMaxLinearGrid = 65535;
constexpr int kReduceTileX = 32;
constexpr int kReduceTileY = 8;

template <typename T, int N>
struct __align__(sizeof(T) * N) AlignedVec {
  T val[N];
};

inline bool IsAligned16(const void *ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) % 16ULL) == 0ULL;
}

template <typename T>
inline bool IsStrideAligned16(int64_t stride) {
  return stride >= 0 &&
         ((static_cast<uint64_t>(stride) * sizeof(T)) % 16ULL) == 0ULL;
}

inline dim3 PickBiasBlock(int64_t cols) {
  int bx = 1;
  while (bx < 256 && bx < cols) {
    bx <<= 1;
  }
  if (bx < 32 && cols >= 32) {
    bx = 32;
  }
  return dim3(static_cast<unsigned int>(bx),
              static_cast<unsigned int>(256 / bx));
}

template <int kVec, typename T>
__global__ void BiasCopyVecKernel(T *__restrict__ output,
                                  const T *__restrict__ bias, int64_t bs,
                                  int64_t num_vecs) {
  auto *out_v = reinterpret_cast<AlignedVec<T, kVec> *>(output);
  const auto *bias_v = reinterpret_cast<const AlignedVec<T, kVec> *>(bias);
  const int64_t stride_x = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t stride_y = static_cast<int64_t>(gridDim.y) * blockDim.y;
  for (int64_t v = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       v < num_vecs; v += stride_x) {
    const AlignedVec<T, kVec> val = bias_v[v];
    for (int64_t r =
             static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
         r < bs; r += stride_y) {
      out_v[r * num_vecs + v] = val;
    }
  }
}

template <typename T>
__global__ void BiasCopy2DKernel(T *__restrict__ output,
                                 const T *__restrict__ bias,
                                 int64_t bias_stride, int64_t bs,
                                 int64_t out_features) {
  const int64_t stride_x = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t stride_y = static_cast<int64_t>(gridDim.y) * blockDim.y;
  for (int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       c < out_features; c += stride_x) {
    const T val = bias[c * bias_stride];
    for (int64_t r =
             static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
         r < bs; r += stride_y) {
      output[r * out_features + c] = val;
    }
  }
}

template <typename T>
void LaunchBiasCopy(T *output, const T *bias, int64_t bias_stride, int64_t bs,
                    int64_t out_features, cudaStream_t stream) {
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, nv_bfloat16> ||
                std::is_same_v<T, __half>) {
    constexpr int kVec = std::is_same_v<T, float> ? 4 : 8;
    if (bias_stride == 1 && (out_features % kVec) == 0 && IsAligned16(output) &&
        IsAligned16(bias)) {
      const int64_t num_vecs = out_features / kVec;
      const dim3 block = PickBiasBlock(num_vecs);
      const int64_t rows_per_thread = (bs >= block.y * 16) ? 4 : 1;
      const dim3 grid(static_cast<unsigned int>(std::min<int64_t>(
                          (num_vecs + block.x - 1) / block.x, kMaxLinearGrid)),
                      static_cast<unsigned int>(std::min<int64_t>(
                          (bs + block.y * rows_per_thread - 1) /
                              (block.y * rows_per_thread),
                          kMaxLinearGrid)));
      BiasCopyVecKernel<kVec, T>
          <<<grid, block, 0, stream>>>(output, bias, bs, num_vecs);
      return;
    }
  }
  const dim3 block = PickBiasBlock(out_features);
  const int64_t rows_per_thread = (bs >= block.y * 16) ? 4 : 1;
  const dim3 grid(
      static_cast<unsigned int>(std::min<int64_t>(
          (out_features + block.x - 1) / block.x, kMaxLinearGrid)),
      static_cast<unsigned int>(std::min<int64_t>(
          (bs + block.y * rows_per_thread - 1) / (block.y * rows_per_thread),
          kMaxLinearGrid)));
  BiasCopy2DKernel<T>
      <<<grid, block, 0, stream>>>(output, bias, bias_stride, bs, out_features);
}

std::shared_ptr<Tensor> LinearForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      bool transpose,
                                      const std::shared_ptr<Tensor> &bias) {
  const auto &input_dims = input->Dims();
  CHECK_GE(input_dims.size(), 2);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  const int64_t in_features = *input_dims.rbegin();

  const auto &weight_dims = weight->Dims();
  CHECK_EQ(weight_dims.size(), 2);
  CHECK_EQ(in_features, weight_dims[transpose ? 1 : 0]);
  const int64_t out_features = weight_dims[transpose ? 0 : 1];

  auto dtype = input->Dtype();
  auto output_dims = input_dims;
  *output_dims.rbegin() = out_features;
  auto device = input->GetDevice();
  if (bs == 0 || out_features == 0) {
    return std::make_shared<Tensor>(output_dims, dtype, device);
  }

  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  if (bias) {
    CHECK_EQ(bias->Dims().size(), 1);
    CHECK_EQ(bias->Dims()[0], out_features);
  }

  auto copy_bias_to = [&](const std::shared_ptr<Tensor> &out_tensor) {
    const int64_t bias_stride = bias->Strides()[0];
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kBFLOAT16,
                                 DataType::kFLOAT16>(
        dtype,
        [=]<typename T>() {
          LaunchBiasCopy(static_cast<T *>(out_tensor->DataPtr()),
                         static_cast<const T *>(bias->DataPtr()), bias_stride,
                         bs, out_features, cuda_stream);
        },
        "CUDA LinearForward");
    CUDA_CHECK(cudaGetLastError());
  };

  if (in_features == 0) {
    auto output = std::make_shared<Tensor>(output_dims, dtype, device);
    if (bias) {
      copy_bias_to(output);
    } else {
      output->Fill(0.0f);
    }
    return output;
  }

  auto prep_in = PrepareFlattened2D(input, bs, in_features, "LinearForward");
  auto prep_w = PrepareWeight2D(weight, "LinearForward");

  if (ShouldPadUnalignedOutFeatures(transpose, bias != nullptr, dtype, bs,
                                    in_features, out_features)) {
    const int64_t n_pad = (out_features + 15) & ~int64_t{15};
    auto weight_pad =
        MakeZeroPaddedWeight(prep_w, out_features, in_features, n_pad, dtype,
                             device, cuda_stream, "LinearForward");
    auto out_buf = std::make_shared<Tensor>(std::vector<int64_t>{bs, n_pad},
                                            dtype, device);
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        GemmParams{
            .trans_a = GemmTranspose::kTranspose,
            .trans_b = SelectBlasTranspose(prep_in.layout, /*want_b_t=*/true),
            .m = static_cast<int>(n_pad),
            .n = static_cast<int>(bs),
            .k = static_cast<int>(in_features),
            .A = weight_pad->DataPtr(),
            .lda = static_cast<int>(in_features),
            .B = prep_in.tensor->DataPtr(),
            .ldb = static_cast<int>(prep_in.layout.ld),
            .C = out_buf->DataPtr(),
            .ldc = static_cast<int>(n_pad),
            .alpha = 1.0f,
            .beta = 0.0f,
            .batch_count = 1,
            .input_dtype = dtype,
            .output_dtype = dtype,
        });
    return std::make_shared<Tensor>(out_buf->GetStorage(), 0, output_dims,
                                    MakeRowPaddedStrides(output_dims, n_pad),
                                    dtype);
  }

  auto output = std::make_shared<Tensor>(output_dims, dtype, device);
  const bool use_sgemv =
      (bs == 1 && dtype == DataType::kFLOAT32 &&
       prep_in.tensor->IsContiguous() && prep_w.tensor->IsContiguous());

  if (bias && !use_sgemv && bias->Strides()[0] == 1 && bias->Dtype() == dtype &&
      (dtype == DataType::kBFLOAT16 || dtype == DataType::kFLOAT16 ||
       dtype == DataType::kFLOAT32)) {
    GemmParams lt_params{
        .trans_a = SelectBlasTranspose(prep_w.layout, !transpose),
        .trans_b = SelectBlasTranspose(prep_in.layout, /*want_b_t=*/true),
        .m = static_cast<int>(out_features),
        .n = static_cast<int>(bs),
        .k = static_cast<int>(in_features),
        .A = prep_w.tensor->DataPtr(),
        .lda = static_cast<int>(prep_w.layout.ld),
        .B = prep_in.tensor->DataPtr(),
        .ldb = static_cast<int>(prep_in.layout.ld),
        .C = output->DataPtr(),
        .ldc = static_cast<int>(out_features),
        .alpha = 1.0f,
        .beta = 0.0f,
        .batch_count = 1,
        .input_dtype = dtype,
        .output_dtype = dtype,
    };
    if (TryCublasLtGemmBias(device, lt_params, bias->DataPtr(),
                            bias->Dtype())) {
      return output;
    }
  }

  const float beta = bias ? 1.0f : 0.0f;
  if (bias) {
    copy_bias_to(output);
  }

  // Use cublasSgemv fast path only for contiguous bs==1 fp32 inputs/weights.
  if (use_sgemv) {
    SgemvCuda(
        device,
        SgemvParams{
            .trans = transpose ? GemmTranspose::kTranspose
                               : GemmTranspose::kNoTranspose,
            .m = static_cast<int>(transpose ? in_features : out_features),
            .n = static_cast<int>(transpose ? out_features : in_features),
            .A = static_cast<const float *>(prep_w.tensor->DataPtr()),
            .lda = static_cast<int>(transpose ? in_features : out_features),
            .x = static_cast<const float *>(prep_in.tensor->DataPtr()),
            .y = static_cast<float *>(output->DataPtr()),
            .alpha = 1.0f,
            .beta = beta,
        });
  } else {
    // transpose:  output.T = weight   * input.T (want_a_t = false)
    // !transpose: output.T = weight.T * input.T (want_a_t = true)
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        GemmParams{
            .trans_a = SelectBlasTranspose(prep_w.layout, !transpose),
            .trans_b = SelectBlasTranspose(prep_in.layout, /*want_b_t=*/true),
            .m = static_cast<int>(out_features),
            .n = static_cast<int>(bs),
            .k = static_cast<int>(in_features),
            .A = prep_w.tensor->DataPtr(),
            .lda = static_cast<int>(prep_w.layout.ld),
            .B = prep_in.tensor->DataPtr(),
            .ldb = static_cast<int>(prep_in.layout.ld),
            .C = output->DataPtr(),
            .ldc = static_cast<int>(out_features),
            .alpha = 1.0f,
            .beta = beta,
            .batch_count = 1,
            .input_dtype = dtype,
            .output_dtype = dtype,
        });
  }

  return output;
}

template <int BLOCK_SIZE, typename TIn, typename TOut>
__global__ void ReduceRowsKernel(const TIn *__restrict__ input,
                                 TOut *__restrict__ output, int64_t num_rows,
                                 int64_t row_stride, int64_t col_stride) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t col = blockIdx.x;
  float sum = 0.0f;

  for (int64_t row = threadIdx.x; row < num_rows; row += blockDim.x) {
    sum +=
        common::cuda::Cast<float>(input[row * row_stride + col * col_stride]);
  }

  float reduced = BlockReduce(temp_storage).Sum(sum);

  if (threadIdx.x == 0) {
    output[col] = common::cuda::Cast<TOut>(reduced);
  }
}

template <int kVec, typename TIn, typename TOut>
__global__ void ReduceRowsCoalescedVecKernel(
    const TIn *__restrict__ input, TOut *__restrict__ output, int64_t num_rows,
    int64_t row_stride, int64_t out_features, int64_t split_y) {
  __shared__ float smem[kReduceTileY][kVec][kReduceTileX];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int64_t by = blockIdx.y;
  const int64_t row_chunk = (num_rows + split_y - 1) / split_y;
  const int64_t row_start = by * row_chunk;
  const int64_t row_end =
      (row_start + row_chunk < num_rows) ? (row_start + row_chunk) : num_rows;
  const int64_t num_vecs = out_features / kVec;
  const int64_t tile_stride = static_cast<int64_t>(gridDim.x) * kReduceTileX;

  for (int64_t col_tile = static_cast<int64_t>(blockIdx.x) * kReduceTileX;
       col_tile < num_vecs; col_tile += tile_stride) {
    const int64_t v = col_tile + tx;
    float acc[kVec];
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      acc[k] = 0.0f;
    }
    if (v < num_vecs) {
      const int64_t col_off = v * kVec;
      for (int64_t r = row_start + ty; r < row_end; r += kReduceTileY) {
        const auto vec = *reinterpret_cast<const AlignedVec<TIn, kVec> *>(
            input + r * row_stride + col_off);
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
          acc[k] += common::cuda::Cast<float>(vec.val[k]);
        }
      }
    }
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      smem[ty][k][tx] = acc[k];
    }
    __syncthreads();

    if (ty == 0 && v < num_vecs) {
      const int64_t out_base = by * out_features + v * kVec;
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        float s = 0.0f;
#pragma unroll
        for (int y = 0; y < kReduceTileY; ++y) {
          s += smem[y][k][tx];
        }
        output[out_base + k] = common::cuda::Cast<TOut>(s);
      }
    }
    __syncthreads();
  }
}

template <typename TIn, typename TOut>
__global__ void ReduceRowsCoalescedScalarKernel(
    const TIn *__restrict__ input, TOut *__restrict__ output, int64_t num_rows,
    int64_t row_stride, int64_t out_features, int64_t split_y) {
  __shared__ float smem[kReduceTileY][kReduceTileX];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int64_t by = blockIdx.y;
  const int64_t row_chunk = (num_rows + split_y - 1) / split_y;
  const int64_t row_start = by * row_chunk;
  const int64_t row_end =
      (row_start + row_chunk < num_rows) ? (row_start + row_chunk) : num_rows;
  const int64_t tile_stride = static_cast<int64_t>(gridDim.x) * kReduceTileX;

  for (int64_t col_tile = static_cast<int64_t>(blockIdx.x) * kReduceTileX;
       col_tile < out_features; col_tile += tile_stride) {
    const int64_t col = col_tile + tx;
    float acc = 0.0f;
    if (col < out_features) {
      for (int64_t r = row_start + ty; r < row_end; r += kReduceTileY) {
        acc += common::cuda::Cast<float>(input[r * row_stride + col]);
      }
    }
    smem[ty][tx] = acc;
    __syncthreads();

    if (ty == 0 && col < out_features) {
      float s = 0.0f;
#pragma unroll
      for (int y = 0; y < kReduceTileY; ++y) {
        s += smem[y][tx];
      }
      output[by * out_features + col] = common::cuda::Cast<TOut>(s);
    }
    __syncthreads();
  }
}

template <typename TIn, typename TOut>
void LaunchReduceRowsSingle(const TIn *input, TOut *output, int64_t num_rows,
                            int64_t row_stride, int64_t out_features,
                            int64_t split_y, cudaStream_t stream) {
  const dim3 block(kReduceTileX, kReduceTileY);
  if constexpr (std::is_same_v<TIn, float> ||
                std::is_same_v<TIn, nv_bfloat16> ||
                std::is_same_v<TIn, __half>) {
    constexpr int kVec = std::is_same_v<TIn, float> ? 4 : 8;
    if ((out_features % kVec) == 0 && IsAligned16(input) &&
        IsStrideAligned16<TIn>(row_stride)) {
      const int64_t num_vecs = out_features / kVec;
      const int64_t gx = std::min<int64_t>(
          (num_vecs + kReduceTileX - 1) / kReduceTileX, kMaxLinearGrid);
      const dim3 grid(static_cast<unsigned int>(gx),
                      static_cast<unsigned int>(split_y));
      ReduceRowsCoalescedVecKernel<kVec, TIn, TOut><<<grid, block, 0, stream>>>(
          input, output, num_rows, row_stride, out_features, split_y);
      return;
    }
  }
  const int64_t gx = std::min<int64_t>(
      (out_features + kReduceTileX - 1) / kReduceTileX, kMaxLinearGrid);
  const dim3 grid(static_cast<unsigned int>(gx),
                  static_cast<unsigned int>(split_y));
  ReduceRowsCoalescedScalarKernel<TIn, TOut><<<grid, block, 0, stream>>>(
      input, output, num_rows, row_stride, out_features, split_y);
}

inline int64_t ComputeReduceSplitY(int64_t num_rows, int64_t eff_cols) {
  constexpr int64_t kTargetBlocks = 512;
  constexpr int64_t kMinRowsPerBlock = 32;
  constexpr int64_t kMaxSplitY = 256;
  const int64_t num_col_blocks = (eff_cols + kReduceTileX - 1) / kReduceTileX;
  int64_t split_y = 1;
  if (num_rows > kMinRowsPerBlock) {
    split_y = std::max<int64_t>(
        1, (kTargetBlocks + num_col_blocks - 1) / num_col_blocks);
    split_y = std::min<int64_t>(
        split_y, (num_rows + kMinRowsPerBlock - 1) / kMinRowsPerBlock);
    split_y =
        std::min<int64_t>(split_y, std::min<int64_t>(num_rows, kMaxSplitY));
  }
  return split_y;
}

template <int kVec, typename TCast>
__global__ void ReduceRowsCastVecKernel(const float *__restrict__ input,
                                        TCast *__restrict__ cast_out,
                                        float *__restrict__ bias_out,
                                        int64_t num_rows, int64_t row_stride,
                                        int64_t out_features, int64_t split_y) {
  __shared__ float smem[kReduceTileY][kVec][kReduceTileX];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int64_t by = blockIdx.y;
  const int64_t row_chunk = (num_rows + split_y - 1) / split_y;
  const int64_t row_start = by * row_chunk;
  const int64_t row_end =
      (row_start + row_chunk < num_rows) ? (row_start + row_chunk) : num_rows;
  const int64_t num_vecs = out_features / kVec;
  const int64_t tile_stride = static_cast<int64_t>(gridDim.x) * kReduceTileX;

  for (int64_t col_tile = static_cast<int64_t>(blockIdx.x) * kReduceTileX;
       col_tile < num_vecs; col_tile += tile_stride) {
    const int64_t v = col_tile + tx;
    float acc[kVec];
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      acc[k] = 0.0f;
    }
    if (v < num_vecs) {
      const int64_t col_off = v * kVec;
      static_assert(kVec == 4 || kVec == 8, "kVec must be 4 or 8");
      for (int64_t r = row_start + ty; r < row_end; r += kReduceTileY) {
        const float *in_row = input + r * row_stride + col_off;
        AlignedVec<TCast, kVec> cvec;
        if constexpr (kVec == 4) {
          const auto vec =
              *reinterpret_cast<const AlignedVec<float, 4> *>(in_row);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            acc[k] += vec.val[k];
            cvec.val[k] = common::cuda::Cast<TCast>(vec.val[k]);
          }
        } else {
          // Use two 16-byte loads so 16-byte alignment suffices.
          const auto v0 =
              *reinterpret_cast<const AlignedVec<float, 4> *>(in_row);
          const auto v1 =
              *reinterpret_cast<const AlignedVec<float, 4> *>(in_row + 4);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            acc[k] += v0.val[k];
            cvec.val[k] = common::cuda::Cast<TCast>(v0.val[k]);
            acc[k + 4] += v1.val[k];
            cvec.val[k + 4] = common::cuda::Cast<TCast>(v1.val[k]);
          }
        }
        *reinterpret_cast<AlignedVec<TCast, kVec> *>(
            cast_out + r * out_features + col_off) = cvec;
      }
    }
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      smem[ty][k][tx] = acc[k];
    }
    __syncthreads();

    if (ty == 0 && v < num_vecs) {
      const int64_t out_base = by * out_features + v * kVec;
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        float s = 0.0f;
#pragma unroll
        for (int y = 0; y < kReduceTileY; ++y) {
          s += smem[y][k][tx];
        }
        bias_out[out_base + k] = s;
      }
    }
    __syncthreads();
  }
}

struct ReduceDetScratch {
  float *partial = nullptr;
  unsigned int *counters = nullptr;
  size_t partial_elems = 0;
  size_t counter_elems = 0;
};

struct ReduceDetScratchKey {
  int device_idx = -1;
  cudaStream_t stream = nullptr;
  bool operator==(const ReduceDetScratchKey &o) const {
    return device_idx == o.device_idx && stream == o.stream;
  }
};

struct ReduceDetScratchCache {
  std::mutex mu;
  std::vector<std::pair<ReduceDetScratchKey, ReduceDetScratch>> entries;
};

ReduceDetScratchCache &GetReduceDetScratchCache() {
  static auto *cache = new ReduceDetScratchCache();
  return *cache;
}

constexpr int64_t kReduceDetCounterStride = 32;  // 128-byte cache-line padding.

// Legacy reduction order kept bit-exact with ReduceRowsCastVecKernel for FP32.
template <int kVec, typename TIn, typename TOut>
__global__ void ReduceRowsCoalescedVecDet1LaunchKernel(
    const TIn *__restrict__ input, TOut *__restrict__ output,
    float *__restrict__ partial, unsigned int *__restrict__ counters,
    int64_t num_rows, int64_t row_stride, int64_t out_features,
    int64_t split_y) {
  __shared__ float smem[kReduceTileY][kVec][kReduceTileX];
  __shared__ int is_last;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int64_t bx = blockIdx.x;
  const int64_t by = blockIdx.y;
  const int64_t row_chunk = (num_rows + split_y - 1) / split_y;
  const int64_t row_start = by * row_chunk;
  const int64_t row_end =
      (row_start + row_chunk < num_rows) ? (row_start + row_chunk) : num_rows;
  const int64_t num_vecs = out_features / kVec;
  const int64_t v = bx * kReduceTileX + tx;

  float acc[kVec];
#pragma unroll
  for (int k = 0; k < kVec; ++k) {
    acc[k] = 0.0f;
  }
  if (v < num_vecs) {
    const int64_t col_off = v * kVec;
    for (int64_t r = row_start + ty; r < row_end; r += kReduceTileY) {
      const auto vec = *reinterpret_cast<const AlignedVec<TIn, kVec> *>(
          input + r * row_stride + col_off);
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        acc[k] += common::cuda::Cast<float>(vec.val[k]);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < kVec; ++k) {
    smem[ty][k][tx] = acc[k];
  }
  __syncthreads();

  if (ty == 0 && v < num_vecs) {
    const int64_t out_base = by * out_features + v * kVec;
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      float s = 0.0f;
#pragma unroll
      for (int y = 0; y < kReduceTileY; ++y) {
        s += smem[y][k][tx];
      }
      partial[out_base + k] = s;
    }
  }
  __syncthreads();

  if (tx == 0 && ty == 0) {
    __threadfence();
    const int64_t cidx = bx * kReduceDetCounterStride;
    const unsigned int ticket = atomicAdd(&counters[cidx], 1u);
    if (ticket + 1u == static_cast<unsigned int>(split_y)) {
      counters[cidx] = 0u;
      is_last = 1;
    } else {
      is_last = 0;
    }
  }
  __syncthreads();

  if (!is_last) {
    return;
  }

  float p_acc[kVec];
#pragma unroll
  for (int k = 0; k < kVec; ++k) {
    p_acc[k] = 0.0f;
  }
  if (v < num_vecs) {
    const int64_t col_off = v * kVec;
    for (int64_t r = ty; r < split_y; r += kReduceTileY) {
      const float *p_ptr = partial + r * out_features + col_off;
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        p_acc[k] += __ldcg(p_ptr + k);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < kVec; ++k) {
    smem[ty][k][tx] = p_acc[k];
  }
  __syncthreads();

  if (ty == 0 && v < num_vecs) {
    const int64_t col_off = v * kVec;
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      float s = 0.0f;
#pragma unroll
      for (int y = 0; y < kReduceTileY; ++y) {
        s += smem[y][k][tx];
      }
      output[col_off + k] = common::cuda::Cast<TOut>(s);
    }
  }
}

template <int kTileX, int kTileY, int kVec, typename TIn, typename TOut>
__global__ void ReduceRowsCoalescedVecDetFastKernel(
    const TIn *__restrict__ input, TOut *__restrict__ output,
    float *__restrict__ partial, unsigned int *__restrict__ counters,
    int64_t num_rows, int64_t row_stride, int64_t out_features,
    int64_t split_y) {
  static_assert(kVec == 4 || kVec == 8, "kVec must be 4 or 8");
  constexpr int kColsPerBlock = kTileX * kVec;
  __shared__ float smem[kTileY][kColsPerBlock];
  __shared__ int is_last;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid = ty * kTileX + tx;
  const int64_t bx = blockIdx.x;
  const int64_t by = blockIdx.y;
  const int64_t row_start = (num_rows * by) / split_y;
  const int64_t row_end = (num_rows * (by + 1)) / split_y;
  const int64_t num_vecs = out_features / kVec;
  const int64_t v = bx * kTileX + tx;

  float acc[kVec];
#pragma unroll
  for (int k = 0; k < kVec; ++k) {
    acc[k] = 0.0f;
  }
  if (v < num_vecs) {
    const int64_t col_off = v * kVec;
    for (int64_t r = row_start + ty; r < row_end; r += kTileY) {
      const auto *ptr = input + r * row_stride + col_off;
      if constexpr (std::is_same_v<TIn, nv_bfloat16>) {
#if defined(__HPCC__) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
        const auto vec =
            *reinterpret_cast<const AlignedVec<nv_bfloat162, kVec / 2> *>(ptr);
#pragma unroll
        for (int k = 0; k < kVec / 2; ++k) {
          const float2 f = __bfloat1622float2(vec.val[k]);
          acc[2 * k] += f.x;
          acc[2 * k + 1] += f.y;
        }
#else
        const auto vec = *reinterpret_cast<const AlignedVec<TIn, kVec> *>(ptr);
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
          acc[k] += common::cuda::Cast<float>(vec.val[k]);
        }
#endif
      } else {
        const auto vec = *reinterpret_cast<const AlignedVec<TIn, kVec> *>(ptr);
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
          acc[k] += common::cuda::Cast<float>(vec.val[k]);
        }
      }
    }
  }
#pragma unroll
  for (int k = 0; k < kVec; ++k) {
    smem[ty][tx * kVec + k] = acc[k];
  }
  __syncthreads();

  if (ty == 0) {
    if (v < num_vecs) {
      float s[kVec];
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        s[k] = 0.0f;
      }
#pragma unroll
      for (int y = 0; y < kTileY; ++y) {
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
          s[k] += smem[y][tx * kVec + k];
        }
      }
      float *dst = partial + by * out_features + v * kVec;
      *reinterpret_cast<float4 *>(dst) = make_float4(s[0], s[1], s[2], s[3]);
      if constexpr (kVec == 8) {
        *reinterpret_cast<float4 *>(dst + 4) =
            make_float4(s[4], s[5], s[6], s[7]);
      }
    }
    __threadfence();
  }
  __syncthreads();

  if (tid == 0) {
    const int64_t cidx = bx * kReduceDetCounterStride;
    const unsigned int ticket = atomicAdd(&counters[cidx], 1u);
    if (ticket + 1u == static_cast<unsigned int>(split_y)) {
      counters[cidx] = 0u;
      is_last = 1;
    } else {
      is_last = 0;
    }
  }
  __syncthreads();

  if (!is_last) {
    return;
  }

  for (int c_local = tid; c_local < kColsPerBlock; c_local += kTileX * kTileY) {
    const int64_t c = bx * kColsPerBlock + c_local;
    if (c < out_features) {
      float sum = 0.0f;
      for (int64_t r = 0; r < split_y; ++r) {
        sum += __ldcg(partial + r * out_features + c);
      }
      output[c] = common::cuda::Cast<TOut>(sum);
    }
  }
}

ReduceDetScratch AcquireReduceDetScratch(int device_idx, cudaStream_t stream,
                                         size_t need_partial_elems,
                                         size_t need_counter_elems) {
  auto &cache = GetReduceDetScratchCache();
  const ReduceDetScratchKey key{device_idx, stream};
  std::lock_guard<std::mutex> lock(cache.mu);
  for (auto &entry : cache.entries) {
    if (entry.first == key) {
      auto &sc = entry.second;
      if (sc.partial_elems < need_partial_elems) {
        if (sc.partial != nullptr) {
          CUDA_CHECK(cudaFree(sc.partial));
        }
        const size_t alloc_elems =
            std::max(need_partial_elems, sc.partial_elems * 2);
        CUDA_CHECK(cudaMalloc(&sc.partial, alloc_elems * sizeof(float)));
        sc.partial_elems = alloc_elems;
      }
      if (sc.counter_elems < need_counter_elems) {
        if (sc.counters != nullptr) {
          CUDA_CHECK(cudaFree(sc.counters));
        }
        const size_t alloc_elems =
            std::max(need_counter_elems, sc.counter_elems * 2);
        CUDA_CHECK(
            cudaMalloc(&sc.counters, alloc_elems * sizeof(unsigned int)));
        CUDA_CHECK(cudaMemsetAsync(sc.counters, 0,
                                   alloc_elems * sizeof(unsigned int), stream));
        sc.counter_elems = alloc_elems;
      }
      return sc;
    }
  }
  ReduceDetScratch sc;
  CUDA_CHECK(cudaMalloc(&sc.partial, need_partial_elems * sizeof(float)));
  CUDA_CHECK(
      cudaMalloc(&sc.counters, need_counter_elems * sizeof(unsigned int)));
  CUDA_CHECK(cudaMemsetAsync(
      sc.counters, 0, need_counter_elems * sizeof(unsigned int), stream));
  sc.partial_elems = need_partial_elems;
  sc.counter_elems = need_counter_elems;
  cache.entries.emplace_back(key, sc);
  return sc;
}

template <typename TIn, typename TOut>
void LaunchReduceRowsCoalesced(const TIn *input, TOut *output, int64_t num_rows,
                               int64_t row_stride, int64_t out_features,
                               infini_train::core::DeviceGuardImpl *guard_impl,
                               infini_train::core::Stream *device_stream,
                               cudaStream_t cuda_stream) {
  if constexpr (std::is_same_v<TIn, nv_bfloat16> ||
                std::is_same_v<TIn, __half>) {
    auto try_launch_det =
        [&]<int kTileX, int kTileY, int kVec>(int64_t target_blocks) -> bool {
      constexpr size_t kAlign = static_cast<size_t>(kVec) * sizeof(TIn);
      if ((out_features % kVec) != 0 ||
          (reinterpret_cast<uintptr_t>(input) % kAlign) != 0ULL ||
          row_stride < 0 ||
          ((static_cast<uint64_t>(row_stride) * sizeof(TIn)) % kAlign) !=
              0ULL) {
        return false;
      }
      const int64_t num_vecs = out_features / kVec;
      const int64_t num_col_blocks = (num_vecs + kTileX - 1) / kTileX;
      if (num_col_blocks > kMaxLinearGrid) {
        return false;
      }
      constexpr int64_t kMinRowsPerBlock = 64;
      constexpr int64_t kMaxDetSplitY = 64;
      int64_t sy = 1;
      if (num_rows > kMinRowsPerBlock) {
        sy = std::max<int64_t>(
            1, (target_blocks + num_col_blocks - 1) / num_col_blocks);
        sy = std::min<int64_t>(
            sy, (num_rows + kMinRowsPerBlock - 1) / kMinRowsPerBlock);
        sy = std::min<int64_t>(sy, std::min<int64_t>(num_rows, kMaxDetSplitY));
      }
      if (sy <= 1) {
        return false;
      }
      cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(cuda_stream, &cap_status) != cudaSuccess ||
          cap_status != cudaStreamCaptureStatusNone) {
        return false;
      }
      int dev_idx = 0;
      CUDA_CHECK(cudaGetDevice(&dev_idx));
      const size_t need_partial =
          static_cast<size_t>(sy) * static_cast<size_t>(out_features);
      const size_t need_counters = static_cast<size_t>(num_col_blocks) *
                                   static_cast<size_t>(kReduceDetCounterStride);
      const auto scratch = AcquireReduceDetScratch(dev_idx, cuda_stream,
                                                   need_partial, need_counters);
      const dim3 block(kTileX, kTileY);
      const dim3 grid(static_cast<unsigned int>(num_col_blocks),
                      static_cast<unsigned int>(sy));
      ReduceRowsCoalescedVecDetFastKernel<kTileX, kTileY, kVec, TIn, TOut>
          <<<grid, block, 0, cuda_stream>>>(input, output, scratch.partial,
                                            scratch.counters, num_rows,
                                            row_stride, out_features, sy);
      return true;
    };
    if (out_features <= 1024) {
      if (try_launch_det.template operator()<16, 16, 4>(384)) {
        return;
      }
    } else if (try_launch_det.template operator()<16, 16, 8>(288)) {
      return;
    }
  }

  int64_t eff_cols = out_features;
  bool use_vec = false;
  if constexpr (std::is_same_v<TIn, float> ||
                std::is_same_v<TIn, nv_bfloat16> ||
                std::is_same_v<TIn, __half>) {
    constexpr int kVec = std::is_same_v<TIn, float> ? 4 : 8;
    if ((out_features % kVec) == 0 && IsAligned16(input) &&
        IsStrideAligned16<TIn>(row_stride)) {
      eff_cols = out_features / kVec;
      use_vec = true;
    }
  }
  const int64_t split_y = ComputeReduceSplitY(num_rows, eff_cols);

  if (split_y == 1) {
    LaunchReduceRowsSingle<TIn, TOut>(input, output, num_rows, row_stride,
                                      out_features, 1, cuda_stream);
    return;
  }

  if constexpr (std::is_same_v<TIn, float> ||
                std::is_same_v<TIn, nv_bfloat16> ||
                std::is_same_v<TIn, __half>) {
    constexpr int kVec = std::is_same_v<TIn, float> ? 4 : 8;
    const int64_t num_col_blocks = (eff_cols + kReduceTileX - 1) / kReduceTileX;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool not_capturing =
        cudaStreamIsCapturing(cuda_stream, &cap_status) == cudaSuccess &&
        cap_status == cudaStreamCaptureStatusNone;
    if (use_vec && not_capturing && num_col_blocks <= kMaxLinearGrid) {
      int dev_idx = 0;
      CUDA_CHECK(cudaGetDevice(&dev_idx));
      const size_t need_partial =
          static_cast<size_t>(split_y) * static_cast<size_t>(out_features);
      const size_t need_counters = static_cast<size_t>(num_col_blocks) *
                                   static_cast<size_t>(kReduceDetCounterStride);
      const auto scratch = AcquireReduceDetScratch(dev_idx, cuda_stream,
                                                   need_partial, need_counters);
      const dim3 block(kReduceTileX, kReduceTileY);
      const dim3 grid(static_cast<unsigned int>(num_col_blocks),
                      static_cast<unsigned int>(split_y));
      ReduceRowsCoalescedVecDet1LaunchKernel<kVec, TIn, TOut>
          <<<grid, block, 0, cuda_stream>>>(input, output, scratch.partial,
                                            scratch.counters, num_rows,
                                            row_stride, out_features, split_y);
      return;
    }
  }

  void *tmp_ptr = nullptr;
  const size_t tmp_bytes = static_cast<size_t>(split_y) *
                           static_cast<size_t>(out_features) * sizeof(float);
  guard_impl->MallocAsync(&tmp_ptr, tmp_bytes, device_stream);
  auto *partial = static_cast<float *>(tmp_ptr);
  LaunchReduceRowsSingle<TIn, float>(input, partial, num_rows, row_stride,
                                     out_features, split_y, cuda_stream);
  LaunchReduceRowsSingle<float, TOut>(partial, output, split_y, out_features,
                                      out_features, 1, cuda_stream);
  guard_impl->FreeAsync(tmp_ptr, device_stream);
}

namespace {

std::shared_ptr<Tensor> LinearBackwardInputImpl(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features,
    const std::vector<int64_t> &input_dims, DataType output_dtype) {
  CHECK_GE(input_dims.size(), 2);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});

  auto compute_dtype = weight->Dtype();
  auto grad_output_dtype = grad_output->Dtype();

  auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));

  auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype,
                                             grad_output->GetDevice());

  if (bs == 0 || in_features == 0) {
    return grad_input;
  }
  if (out_features == 0) {
    grad_input->Fill(0.0f);
    return grad_input;
  }

  auto prep_w = PrepareWeight2D(weight, "LinearBackwardInput");
  auto prep_go = PrepareFlattened2D(grad_output_promoted, bs, out_features,
                                    "LinearBackwardInput");

  if (ShouldPadUnalignedOutFeatures(transpose, /*has_bias=*/false,
                                    compute_dtype, bs, in_features,
                                    out_features)) {
    const int64_t n_pad = (out_features + 15) & ~int64_t{15};
    if (CanUsePaddedGradOutput(prep_go, bs, n_pad, compute_dtype,
                               /*require_unique_storage=*/true)) {
      auto device = grad_output->GetDevice();
      const auto cuda_stream =
          dynamic_cast<infini_train::core::cuda::CudaStream *>(
              infini_train::core::GetDeviceGuardImpl(device.type())
                  ->GetStream(device))
              ->cuda_stream();
      const int64_t total_tail = bs * (n_pad - out_features);
      constexpr int kThreads = 256;
      const int blocks = static_cast<int>(std::min<int64_t>(
          (total_tail + kThreads - 1) / kThreads, kMaxLinearGrid));
      core::cuda::DispatchCudaFunc<DataType::kBFLOAT16, DataType::kFLOAT16>(
          compute_dtype,
          [=]<typename T>() {
            ZeroRowTailKernel<T><<<blocks, kThreads, 0, cuda_stream>>>(
                static_cast<T *>(prep_go.tensor->DataPtr()), bs,
                prep_go.layout.ld, out_features, n_pad);
          },
          "CUDA LinearBackwardInput");
      CUDA_CHECK(cudaGetLastError());
      auto weight_pad = MakeZeroPaddedWeight(
          prep_w, out_features, in_features, n_pad, compute_dtype, device,
          cuda_stream, "LinearBackwardInput");
      Dispatcher::Instance().Call<void>(
          {device.type(), "Gemm"}, device,
          GemmParams{
              .trans_a = GemmTranspose::kNoTranspose,
              .trans_b = GemmTranspose::kNoTranspose,
              .m = static_cast<int>(in_features),
              .n = static_cast<int>(bs),
              .k = static_cast<int>(n_pad),
              .A = weight_pad->DataPtr(),
              .lda = static_cast<int>(in_features),
              .B = prep_go.tensor->DataPtr(),
              .ldb = static_cast<int>(prep_go.layout.ld),
              .C = grad_input->DataPtr(),
              .ldc = static_cast<int>(in_features),
              .alpha = 1.0f,
              .beta = 0.0f,
              .batch_count = 1,
              .input_dtype = compute_dtype,
              .output_dtype = output_dtype,
          });
      return grad_input;
    }
  }

  if (bs == 1 && compute_dtype == DataType::kFLOAT32 &&
      output_dtype == DataType::kFLOAT32 && prep_w.tensor->IsContiguous() &&
      prep_go.tensor->IsContiguous()) {
    SgemvCuda(
        grad_output->GetDevice(),
        SgemvParams{
            .trans = transpose ? GemmTranspose::kNoTranspose
                               : GemmTranspose::kTranspose,
            .m = static_cast<int>(transpose ? in_features : out_features),
            .n = static_cast<int>(transpose ? out_features : in_features),
            .A = static_cast<const float *>(prep_w.tensor->DataPtr()),
            .lda = static_cast<int>(transpose ? in_features : out_features),
            .x = static_cast<const float *>(prep_go.tensor->DataPtr()),
            .y = static_cast<float *>(grad_input->DataPtr()),
            .alpha = 1.0f,
            .beta = 0.0f,
        });
  } else {
    // transpose:  d_input.T = weight.T * d_output.T (want_a_t = true)
    // !transpose: d_input.T = weight   * d_output.T (want_a_t = false)
    Dispatcher::Instance().Call<void>(
        {grad_output->GetDevice().type(), "Gemm"}, grad_output->GetDevice(),
        GemmParams{
            .trans_a = SelectBlasTranspose(prep_w.layout, transpose),
            .trans_b = SelectBlasTranspose(prep_go.layout, /*want_b_t=*/true),
            .m = static_cast<int>(in_features),
            .n = static_cast<int>(bs),
            .k = static_cast<int>(out_features),
            .A = prep_w.tensor->DataPtr(),
            .lda = static_cast<int>(prep_w.layout.ld),
            .B = prep_go.tensor->DataPtr(),
            .ldb = static_cast<int>(prep_go.layout.ld),
            .C = grad_input->DataPtr(),
            .ldc = static_cast<int>(in_features),
            .alpha = 1.0f,
            .beta = 0.0f,
            .batch_count = 1,
            .input_dtype = compute_dtype,
            .output_dtype = output_dtype,
        });
  }

  return grad_input;
}

}  // namespace

std::shared_ptr<Tensor> LinearBackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features,
    const std::vector<int64_t> &input_dims) {
  const auto compute_dtype = weight->Dtype();
  const auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                                ? DataType::kFLOAT32
                                : compute_dtype;
  return LinearBackwardInputImpl(weight, grad_output, transpose, in_features,
                                 out_features, input_dims, output_dtype);
}

std::shared_ptr<Tensor> LinearBackwardInputWithDtype(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features,
    const std::vector<int64_t> &input_dims, DataType output_dtype) {
  const auto compute_dtype = weight->Dtype();
  CHECK(output_dtype == compute_dtype || output_dtype == DataType::kFLOAT32)
      << "LinearBackwardInputWithDtype expects output_dtype matching "
         "compute_dtype or FP32";
  return LinearBackwardInputImpl(weight, grad_output, transpose, in_features,
                                 out_features, input_dims, output_dtype);
}

std::shared_ptr<Tensor> LinearBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features) {
  const auto &grad_output_dims = grad_output->Dims();
  CHECK_GE(grad_output_dims.size(), 2);
  const int64_t bs =
      std::accumulate(grad_output_dims.rbegin() + 1, grad_output_dims.rend(),
                      int64_t{1}, std::multiplies<int64_t>{});

  auto compute_dtype = input->Dtype();
  auto grad_output_dtype = grad_output->Dtype();
  auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));

  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  const std::vector<int64_t> weight_dims =
      transpose ? std::vector<int64_t>{out_features, in_features}
                : std::vector<int64_t>{in_features, out_features};
  auto device = grad_output->GetDevice();
  if (in_features == 0 || out_features == 0) {
    return std::make_shared<Tensor>(weight_dims, output_dtype, device);
  }
  if (bs == 0) {
    auto grad_weight =
        std::make_shared<Tensor>(weight_dims, output_dtype, device);
    grad_weight->Fill(0.0f);
    return grad_weight;
  }

  auto prep_in =
      PrepareFlattened2D(input, bs, in_features, "LinearBackwardWeight");
  auto prep_go = PrepareFlattened2D(grad_output_promoted, bs, out_features,
                                    "LinearBackwardWeight");

  if (ShouldPadUnalignedOutFeatures(transpose, /*has_bias=*/false,
                                    compute_dtype, bs, in_features,
                                    out_features)) {
    const int64_t n_pad = (out_features + 15) & ~int64_t{15};
    if (CanUsePaddedGradOutput(prep_go, bs, n_pad, compute_dtype,
                               /*require_unique_storage=*/false)) {
      auto gw_buf = std::make_shared<Tensor>(
          std::vector<int64_t>{n_pad, in_features}, output_dtype, device);
      Dispatcher::Instance().Call<void>(
          {device.type(), "Gemm"}, device,
          GemmParams{
              .trans_a = SelectBlasTranspose(prep_in.layout, /*want_a_t=*/true),
              .trans_b = GemmTranspose::kTranspose,
              .m = static_cast<int>(in_features),
              .n = static_cast<int>(n_pad),
              .k = static_cast<int>(bs),
              .A = prep_in.tensor->DataPtr(),
              .lda = static_cast<int>(prep_in.layout.ld),
              .B = prep_go.tensor->DataPtr(),
              .ldb = static_cast<int>(prep_go.layout.ld),
              .C = gw_buf->DataPtr(),
              .ldc = static_cast<int>(in_features),
              .alpha = 1.0f,
              .beta = 0.0f,
              .batch_count = 1,
              .input_dtype = compute_dtype,
              .output_dtype = output_dtype,
          });
      return std::make_shared<Tensor>(
          gw_buf->GetStorage(), 0,
          std::vector<int64_t>{out_features, in_features},
          std::vector<int64_t>{in_features, 1}, output_dtype);
    }
  }

  auto grad_weight =
      std::make_shared<Tensor>(weight_dims, output_dtype, device);

  // transpose:  d_weight.T = input.T    * d_output (A=input.T,    B=d_output)
  // !transpose: d_weight.T = d_output.T * input    (A=d_output.T, B=input)
  const auto &op_a = transpose ? prep_in : prep_go;
  const auto &op_b = transpose ? prep_go : prep_in;

  Dispatcher::Instance().Call<void>(
      {grad_output->GetDevice().type(), "Gemm"}, grad_output->GetDevice(),
      GemmParams{
          .trans_a = SelectBlasTranspose(op_a.layout, /*want_a_t=*/true),
          .trans_b = SelectBlasTranspose(op_b.layout, /*want_b_t=*/false),
          .m = static_cast<int>(transpose ? in_features : out_features),
          .n = static_cast<int>(transpose ? out_features : in_features),
          .k = static_cast<int>(bs),
          .A = op_a.tensor->DataPtr(),
          .lda = static_cast<int>(op_a.layout.ld),
          .B = op_b.tensor->DataPtr(),
          .ldb = static_cast<int>(op_b.layout.ld),
          .C = grad_weight->DataPtr(),
          .ldc = static_cast<int>(transpose ? in_features : out_features),
          .alpha = 1.0f,
          .beta = 0.0f,
          .batch_count = 1,
          .input_dtype = compute_dtype,
          .output_dtype = output_dtype,
      });

  return grad_weight;
}

std::shared_ptr<Tensor> LinearBackwardBias(
    const std::shared_ptr<Tensor> &grad_output, int64_t out_features) {
  const auto &dims = grad_output->Dims();
  CHECK_GE(dims.size(), 2);
  CHECK_EQ(dims.back(), out_features);
  const int64_t bs = std::accumulate(dims.rbegin() + 1, dims.rend(), int64_t{1},
                                     std::multiplies<int64_t>{});

  auto compute_dtype = grad_output->Dtype();
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  auto grad_bias =
      std::make_shared<Tensor>(std::vector<int64_t>{out_features}, output_dtype,
                               grad_output->GetDevice());

  if (out_features == 0) {
    return grad_bias;
  }
  if (bs == 0) {
    grad_bias->Fill(0.0f);
    return grad_bias;
  }

  std::shared_ptr<Tensor> go_ref = grad_output;
  int64_t row_stride = out_features;
  int64_t col_stride = 1;
  auto view_strides =
      ComputeViewStrides(dims, grad_output->Strides(), {bs, out_features});
  if (view_strides.has_value()) {
    row_stride = (*view_strides)[0];
    col_stride = (*view_strides)[1];
  } else {
    go_ref = grad_output->EnsureContiguous(
        "LinearBackwardBias", FallbackReason::kInnerDimNonContiguous);
  }

  auto device = go_ref->GetDevice();
  auto *guard_impl = infini_train::core::GetDeviceGuardImpl(device.type());
  auto *device_stream = guard_impl->GetStream(device);
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(device_stream)
          ->cuda_stream();

  constexpr int BLOCK_SIZE = 256;
  const bool use_coalesced = (col_stride == 1 || out_features == 1);
  switch (compute_dtype) {
    DISPATCH_CASE(WRAP({
                    const auto *in_ptr =
                        static_cast<const float *>(go_ref->DataPtr());
                    auto *out_ptr = static_cast<float *>(grad_bias->DataPtr());
                    if (use_coalesced) {
                      LaunchReduceRowsCoalesced(in_ptr, out_ptr, bs, row_stride,
                                                out_features, guard_impl,
                                                device_stream, cuda_stream);
                    } else {
                      ReduceRowsKernel<BLOCK_SIZE>
                          <<<out_features, BLOCK_SIZE, 0, cuda_stream>>>(
                              in_ptr, out_ptr, bs, row_stride, col_stride);
                    }
                  }),
                  DataType::kFLOAT32)
    DISPATCH_CASE(WRAP({
                    const auto *in_ptr =
                        static_cast<const nv_bfloat16 *>(go_ref->DataPtr());
                    auto *out_ptr = static_cast<float *>(grad_bias->DataPtr());
                    if (use_coalesced) {
                      LaunchReduceRowsCoalesced(in_ptr, out_ptr, bs, row_stride,
                                                out_features, guard_impl,
                                                device_stream, cuda_stream);
                    } else {
                      ReduceRowsKernel<BLOCK_SIZE>
                          <<<out_features, BLOCK_SIZE, 0, cuda_stream>>>(
                              in_ptr, out_ptr, bs, row_stride, col_stride);
                    }
                  }),
                  DataType::kBFLOAT16)
    DISPATCH_CASE(WRAP({
                    const auto *in_ptr =
                        static_cast<const __half *>(go_ref->DataPtr());
                    auto *out_ptr = static_cast<__half *>(grad_bias->DataPtr());
                    if (use_coalesced) {
                      LaunchReduceRowsCoalesced(in_ptr, out_ptr, bs, row_stride,
                                                out_features, guard_impl,
                                                device_stream, cuda_stream);
                    } else {
                      ReduceRowsKernel<BLOCK_SIZE>
                          <<<out_features, BLOCK_SIZE, 0, cuda_stream>>>(
                              in_ptr, out_ptr, bs, row_stride, col_stride);
                    }
                  }),
                  DataType::kFLOAT16)
    default:
      LOG(FATAL) << "CUDA LinearBackwardBias: unsupported data type "
                 << static_cast<int>(compute_dtype);
  }
  CUDA_CHECK(cudaGetLastError());

  return grad_bias;
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
LinearBackwardCastAndBias(const std::shared_ptr<Tensor> &grad_output,
                          int64_t out_features, DataType cast_dtype) {
  const auto &dims = grad_output->Dims();
  CHECK_GE(dims.size(), 2);
  CHECK_EQ(dims.back(), out_features);
  const int64_t bs = std::accumulate(dims.rbegin() + 1, dims.rend(), int64_t{1},
                                     std::multiplies<int64_t>{});
  if (out_features == 0 || bs == 0) {
    auto device = grad_output->GetDevice();
    auto grad_cast = std::make_shared<Tensor>(dims, cast_dtype, device);
    auto bias_dtype = (grad_output->Dtype() == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : grad_output->Dtype();
    auto grad_bias = std::make_shared<Tensor>(
        std::vector<int64_t>{out_features}, bias_dtype, device);
    if (out_features > 0 && bs == 0) {
      grad_bias->Fill(0.0f);
    }
    return {std::move(grad_cast), std::move(grad_bias)};
  }

  const bool supported_dtype =
      grad_output->Dtype() == DataType::kFLOAT32 &&
      (cast_dtype == DataType::kBFLOAT16 || cast_dtype == DataType::kFLOAT16);
  auto view_strides =
      supported_dtype
          ? ComputeViewStrides(dims, grad_output->Strides(), {bs, out_features})
          : std::nullopt;
  if (supported_dtype && view_strides.has_value() && (*view_strides)[1] == 1 &&
      (out_features % 4) == 0 && IsAligned16(grad_output->DataPtr()) &&
      IsStrideAligned16<float>((*view_strides)[0])) {
    auto device = grad_output->GetDevice();
    auto grad_cast = std::make_shared<Tensor>(dims, cast_dtype, device);
    if (IsAligned16(grad_cast->DataPtr())) {
      auto grad_bias = std::make_shared<Tensor>(
          std::vector<int64_t>{out_features}, DataType::kFLOAT32, device);
      const int64_t row_stride = (*view_strides)[0];
      const bool use_vec8 = (out_features % 8) == 0;
      // Keep split_y identical to FP32 LinearBackwardBias (out_features / 4)
      // so partial-row reduction order remains bit-exact.
      const int64_t split_y = ComputeReduceSplitY(bs, out_features / 4);
      const dim3 block(kReduceTileX, kReduceTileY);

      auto *guard_impl = infini_train::core::GetDeviceGuardImpl(device.type());
      auto *device_stream = guard_impl->GetStream(device);
      const auto cuda_stream =
          dynamic_cast<infini_train::core::cuda::CudaStream *>(device_stream)
              ->cuda_stream();
      const auto *in_ptr = static_cast<const float *>(grad_output->DataPtr());
      auto *bias_ptr = static_cast<float *>(grad_bias->DataPtr());

      auto launch_vec = [&]<int kVec>(auto *cast_ptr) {
        using TCast = std::remove_pointer_t<decltype(cast_ptr)>;
        const int64_t num_vecs = out_features / kVec;
        const int64_t gx = std::min<int64_t>(
            (num_vecs + kReduceTileX - 1) / kReduceTileX, kMaxLinearGrid);
        const dim3 grid(static_cast<unsigned int>(gx),
                        static_cast<unsigned int>(split_y));
        if (split_y == 1) {
          ReduceRowsCastVecKernel<kVec, TCast><<<grid, block, 0, cuda_stream>>>(
              in_ptr, cast_ptr, bias_ptr, bs, row_stride, out_features, 1);
          return;
        }
        void *tmp_ptr = nullptr;
        const size_t tmp_bytes = static_cast<size_t>(split_y) *
                                 static_cast<size_t>(out_features) *
                                 sizeof(float);
        guard_impl->MallocAsync(&tmp_ptr, tmp_bytes, device_stream);
        auto *partial = static_cast<float *>(tmp_ptr);
        ReduceRowsCastVecKernel<kVec, TCast><<<grid, block, 0, cuda_stream>>>(
            in_ptr, cast_ptr, partial, bs, row_stride, out_features, split_y);
        LaunchReduceRowsSingle<float, float>(partial, bias_ptr, split_y,
                                             out_features, out_features, 1,
                                             cuda_stream);
        guard_impl->FreeAsync(tmp_ptr, device_stream);
      };
      auto launch = [&](auto *cast_ptr) {
        if (use_vec8) {
          launch_vec.template operator()<8>(cast_ptr);
        } else {
          launch_vec.template operator()<4>(cast_ptr);
        }
      };
      if (cast_dtype == DataType::kBFLOAT16) {
        launch(static_cast<nv_bfloat16 *>(grad_cast->DataPtr()));
      } else {
        launch(static_cast<__half *>(grad_cast->DataPtr()));
      }
      CUDA_CHECK(cudaGetLastError());
      return {std::move(grad_cast), std::move(grad_bias)};
    }
  }

  auto grad_cast = grad_output->Dtype() == cast_dtype
                       ? grad_output
                       : std::make_shared<Tensor>(grad_output->To(cast_dtype));
  auto grad_bias = LinearBackwardBias(grad_output, out_features);
  return {std::move(grad_cast), std::move(grad_bias)};
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_LINEAR_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_LINEAR_KERNEL(LinearForward)
REGISTER_CUDA_LINEAR_KERNEL(LinearBackwardInput)
REGISTER_CUDA_LINEAR_KERNEL(LinearBackwardInputWithDtype)
REGISTER_CUDA_LINEAR_KERNEL(LinearBackwardWeight)
REGISTER_CUDA_LINEAR_KERNEL(LinearBackwardBias)
REGISTER_CUDA_LINEAR_KERNEL(LinearBackwardCastAndBias)

#undef REGISTER_CUDA_LINEAR_KERNEL
