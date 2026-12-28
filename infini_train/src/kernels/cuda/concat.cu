#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
__device__ __forceinline__ int64_t UpperBoundI64(const int64_t *offsets,
                                                 int64_t n_plus_1, int64_t x) {
  // Return the largest s so that offsets[s] <= x
  // offsets[0] = 0, offsets is monotonically increasing
  // len(offsets) = num_inputs + 1
  int64_t l = 0, r = n_plus_1;  // start search in [0, n+1)
  while (l < r) {
    int64_t m = l + ((r - l) >> 1);
    if (offsets[m] <= x) {
      l = m + 1;
    } else {
      r = m;
    }
  }
  return l - 1;
}

template <typename T>
__global__ void ConcatForwardKernel(const T **inputs, T *output,
                                    const int64_t *offsets, int64_t N,
                                    int64_t D, int64_t num_inputs,
                                    int64_t K_total) {
  int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  int64_t total = N * K_total * D;
  if (idx >= total) {
    return;
  }

  int64_t d = idx % D;
  int64_t k = (idx / D) % K_total;
  int64_t n = idx / (D * K_total);

  // find the largest s so that offsets[s] <= k < offsets[s+1]
  int64_t s = UpperBoundI64(offsets, num_inputs + 1, k);
  int64_t k_local = k - offsets[s];
  int64_t Ki = offsets[s + 1] - offsets[s];

  const T *input = inputs[s];
  output[idx] = input[n * (Ki * D) + k_local * D + d];
}

namespace {

constexpr int kMaxFastConcatInputs = 4;

template <typename T>
struct ConcatSmallParams {
  const T *inputs[kMaxFastConcatInputs] = {};
  int64_t row_offsets[kMaxFastConcatInputs + 1] = {};
  int num_inputs = 0;
};

// 128-bit vectorized 2-way interleave for RoPE SplitBackward ConcatForward
// (num_inputs == 2, Ks == {1, 1}, D == 1): 8x fewer memory transactions and
// 100% thread utilization vs scalar ConcatSmallFastKernel.
__global__ void Concat2InterleaveU16Vec8Kernel(const uint4 *__restrict__ a,
                                               const uint4 *__restrict__ b,
                                               uint4 *__restrict__ out,
                                               int64_t num_vecs) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < num_vecs; i += stride) {
    const uint4 va = a[i];
    const uint4 vb = b[i];
    auto pack = [](uint32_t ax, uint32_t bx, uint32_t &lo, uint32_t &hi) {
      lo = (ax & 0xFFFFu) | ((bx & 0xFFFFu) << 16);
      hi = (ax >> 16) | (bx & 0xFFFF0000u);
    };
    uint4 o0, o1;
    pack(va.x, vb.x, o0.x, o0.y);
    pack(va.y, vb.y, o0.z, o0.w);
    pack(va.z, vb.z, o1.x, o1.y);
    pack(va.w, vb.w, o1.z, o1.w);
    out[2 * i] = o0;
    out[2 * i + 1] = o1;
  }
}

__global__ void Concat2InterleaveU32Vec4Kernel(const uint4 *__restrict__ a,
                                               const uint4 *__restrict__ b,
                                               uint4 *__restrict__ out,
                                               int64_t num_vecs) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < num_vecs; i += stride) {
    const uint4 va = a[i];
    const uint4 vb = b[i];
    out[2 * i] = make_uint4(va.x, vb.x, va.y, vb.y);
    out[2 * i + 1] = make_uint4(va.z, vb.z, va.w, vb.w);
  }
}

template <typename T>
__global__ void ConcatSmallFastKernel(ConcatSmallParams<T> params,
                                      T *__restrict__ output, int64_t N,
                                      int64_t total_cols) {
  const int64_t row_step = static_cast<int64_t>(gridDim.y) * blockDim.y;
  const int64_t col_step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t n_start =
      static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  for (int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       c < total_cols; c += col_step) {
    int s = 0;
    while (s + 1 < params.num_inputs && c >= params.row_offsets[s + 1]) {
      ++s;
    }
    const int64_t col_start = params.row_offsets[s];
    const int64_t in_row_len = params.row_offsets[s + 1] - col_start;
    const T *__restrict__ src_col = params.inputs[s] + (c - col_start);
    T *__restrict__ out_col = output + c;
    for (int64_t n = n_start; n < N; n += row_step) {
      out_col[n * total_cols] = src_col[n * in_row_len];
    }
  }
}

template <typename T, int N>
struct __align__(sizeof(T) * N) AlignedVec {
  T val[N];
};

template <typename Tdst>
__global__ void ConcatSmallFastCastVec8Kernel(ConcatSmallParams<float> params,
                                              Tdst *__restrict__ output,
                                              int64_t N,
                                              int64_t total_vec_cols) {
  using InVec = AlignedVec<float, 4>;
  using OutVec = AlignedVec<Tdst, 8>;
  const int64_t total_cols = total_vec_cols * 8;
  const int64_t row_step = static_cast<int64_t>(gridDim.y) * blockDim.y;
  const int64_t col_step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t n_start =
      static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  for (int64_t vc = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vc < total_vec_cols; vc += col_step) {
    int s = 0;
    while (s + 1 < params.num_inputs && vc >= params.row_offsets[s + 1]) {
      ++s;
    }
    const int64_t col_start = params.row_offsets[s];
    const int64_t in_row_len = (params.row_offsets[s + 1] - col_start) * 8;
    const float *__restrict__ src_col = params.inputs[s] + (vc - col_start) * 8;
    Tdst *__restrict__ out_col = output + vc * 8;
    for (int64_t n = n_start; n < N; n += row_step) {
      const float *src = src_col + n * in_row_len;
      const InVec v0 = *reinterpret_cast<const InVec *>(src);
      const InVec v1 = *reinterpret_cast<const InVec *>(src + 4);
      OutVec ov;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        ov.val[i] = common::cuda::Cast<Tdst>(v0.val[i]);
        ov.val[i + 4] = common::cuda::Cast<Tdst>(v1.val[i]);
      }
      *reinterpret_cast<OutVec *>(out_col + n * total_cols) = ov;
    }
  }
}

template <typename Tdst>
__global__ void ConcatSmallFastCastScalarKernel(ConcatSmallParams<float> params,
                                                Tdst *__restrict__ output,
                                                int64_t N, int64_t total_cols) {
  const int64_t row_step = static_cast<int64_t>(gridDim.y) * blockDim.y;
  const int64_t col_step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t n_start =
      static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  for (int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       c < total_cols; c += col_step) {
    int s = 0;
    while (s + 1 < params.num_inputs && c >= params.row_offsets[s + 1]) {
      ++s;
    }
    const int64_t col_start = params.row_offsets[s];
    const int64_t in_row_len = params.row_offsets[s + 1] - col_start;
    const float *__restrict__ src_col = params.inputs[s] + (c - col_start);
    Tdst *__restrict__ out_col = output + c;
    for (int64_t n = n_start; n < N; n += row_step) {
      out_col[n * total_cols] =
          common::cuda::Cast<Tdst>(src_col[n * in_row_len]);
    }
  }
}

}  // namespace

std::shared_ptr<Tensor> ConcatForward(
    const std::vector<std::shared_ptr<Tensor>> &inputs, int64_t dim) {
  CHECK(!inputs.empty());

  const auto &base_dims = inputs[0]->Dims();
  auto dtype = inputs[0]->Dtype();
  auto device = inputs[0]->GetDevice();

  if (dim < 0) {
    dim += static_cast<int64_t>(base_dims.size());
  }
  CHECK_GE(dim, 0);
  CHECK_LT(dim, static_cast<int64_t>(base_dims.size()));

  // Check shape requirements and save length along dim
  std::vector<int64_t> Ks;
  Ks.reserve(inputs.size());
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
    Ks.push_back(t->Dims()[dim]);
  }

  std::vector<int64_t> out_dims = base_dims;
  out_dims[dim] = std::accumulate(Ks.begin(), Ks.end(), int64_t{0});
  auto output = std::make_shared<Tensor>(out_dims, dtype, device);

  const int64_t N = std::accumulate(base_dims.begin(), base_dims.begin() + dim,
                                    1LL, std::multiplies<int64_t>());
  const int64_t D =
      std::accumulate(base_dims.begin() + dim + 1, base_dims.end(), 1LL,
                      std::multiplies<int64_t>());
  const int64_t num_inputs = static_cast<int64_t>(inputs.size());
  const int64_t K_total = out_dims[dim];
  const int64_t total = N * K_total * D;
  if (total == 0) {
    return output;
  }

  // offsets records the sum of Ks
  // offsets[i] = sum_{j < i} K_j
  std::vector<int64_t> host_offsets(num_inputs + 1, 0);
  for (int64_t i = 0; i < num_inputs; ++i) {
    host_offsets[i + 1] = host_offsets[i] + Ks[i];
  }

  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  // Fast path 0: 128-bit vectorized 2-way interleave for RoPE SplitBackward
  // (num_inputs == 2, Ks == {1, 1}, D == 1).
  if (num_inputs == 2 && Ks[0] == 1 && Ks[1] == 1 && D == 1) {
    const size_t elem_size = kDataTypeToSize.at(dtype);
    const auto a_addr = reinterpret_cast<uintptr_t>(inputs[0]->DataPtr());
    const auto b_addr = reinterpret_cast<uintptr_t>(inputs[1]->DataPtr());
    const auto out_addr = reinterpret_cast<uintptr_t>(output->DataPtr());
    if ((a_addr % 16 == 0) && (b_addr % 16 == 0) && (out_addr % 16 == 0)) {
      if (elem_size == 2 && N >= 8 && (N % 8 == 0)) {
        const int64_t num_vecs = N / 8;
        constexpr int kThreads = 256;
        const int blocks = static_cast<int>(
            std::min<int64_t>(CEIL_DIV(num_vecs, kThreads), 65535));
        Concat2InterleaveU16Vec8Kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<const uint4 *>(inputs[0]->DataPtr()),
            static_cast<const uint4 *>(inputs[1]->DataPtr()),
            static_cast<uint4 *>(output->DataPtr()), num_vecs);
        return output;
      }
      if (elem_size == 4 && N >= 4 && (N % 4 == 0)) {
        const int64_t num_vecs = N / 4;
        constexpr int kThreads = 256;
        const int blocks = static_cast<int>(
            std::min<int64_t>(CEIL_DIV(num_vecs, kThreads), 65535));
        Concat2InterleaveU32Vec4Kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<const uint4 *>(inputs[0]->DataPtr()),
            static_cast<const uint4 *>(inputs[1]->DataPtr()),
            static_cast<uint4 *>(output->DataPtr()), num_vecs);
        return output;
      }
    }
  }

  // Fast path: zero-H2D, 128-bit vectorized fused concat for <= 4 inputs
  // (eliminates cudaMallocAsync/cudaMemcpyAsync/cudaFreeAsync overhead and
  // maximizes bandwidth for fused QKV/RoPE SplitBackward).
  if (num_inputs <= kMaxFastConcatInputs) {
    auto pick_block = [](int64_t row_len) -> dim3 {
      int tx = 4;
      while (tx < 256 && tx < row_len) {
        tx <<= 1;
      }
      const int ty = 256 / tx;
      return dim3(tx, ty);
    };

    const size_t elem_size = kDataTypeToSize.at(dtype);
    bool vec16_ok = (reinterpret_cast<uintptr_t>(output->DataPtr()) % 16 == 0);
    for (int64_t i = 0; i < num_inputs && vec16_ok; ++i) {
      const size_t slice_row_bytes = static_cast<size_t>(Ks[i] * D) * elem_size;
      if ((slice_row_bytes % 16) != 0 ||
          (reinterpret_cast<uintptr_t>(inputs[i]->DataPtr()) % 16) != 0) {
        vec16_ok = false;
      }
    }

    if (vec16_ok) {
      ConcatSmallParams<uint4> params;
      params.num_inputs = static_cast<int>(num_inputs);
      params.row_offsets[0] = 0;
      for (int64_t i = 0; i < num_inputs; ++i) {
        params.inputs[i] = static_cast<const uint4 *>(inputs[i]->DataPtr());
        params.row_offsets[i + 1] =
            params.row_offsets[i] +
            static_cast<int64_t>((static_cast<size_t>(Ks[i] * D) * elem_size) /
                                 16);
      }
      const int64_t total_vec_cols = params.row_offsets[num_inputs];
      const dim3 block = pick_block(total_vec_cols);
      const int grid_x = static_cast<int>(
          std::min<int64_t>(CEIL_DIV(total_vec_cols, block.x), 65535));
      int64_t gy = CEIL_DIV(N, block.y);
      if (N >= 1024 && grid_x * CEIL_DIV(gy, 4) >= 1024) {
        gy = CEIL_DIV(gy, 4);
      }
      const int grid_y = static_cast<int>(std::min<int64_t>(gy, 65535));
      ConcatSmallFastKernel<uint4><<<dim3(grid_x, grid_y), block, 0, stream>>>(
          params, static_cast<uint4 *>(output->DataPtr()), N, total_vec_cols);
      return output;
    }

    const int64_t total_cols = K_total * D;
    const dim3 block = pick_block(total_cols);
    const int grid_x = static_cast<int>(
        std::min<int64_t>(CEIL_DIV(total_cols, block.x), 65535));
    const int grid_y =
        static_cast<int>(std::min<int64_t>(CEIL_DIV(N, block.y), 65535));
    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        dtype,
        [=, &inputs, &Ks]<typename T>() {
          ConcatSmallParams<T> params;
          params.num_inputs = static_cast<int>(num_inputs);
          params.row_offsets[0] = 0;
          for (int64_t i = 0; i < num_inputs; ++i) {
            params.inputs[i] = static_cast<const T *>(inputs[i]->DataPtr());
            params.row_offsets[i + 1] = params.row_offsets[i] + Ks[i] * D;
          }
          ConcatSmallFastKernel<T><<<dim3(grid_x, grid_y), block, 0, stream>>>(
              params, static_cast<T *>(output->DataPtr()), N, total_cols);
        },
        "CUDA ConcatForward");
    return output;
  }

  int threads_per_block = 256;
  int num_blocks =
      static_cast<int>((total + threads_per_block - 1) / threads_per_block);

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      dtype,
      [=, &inputs, &host_offsets]<typename T>() {
        std::vector<const T *> host_input_ptrs;
        host_input_ptrs.reserve(inputs.size());
        for (const auto &t : inputs) {
          host_input_ptrs.push_back(static_cast<const T *>(t->DataPtr()));
        }

        const T **device_input_ptrs = nullptr;
        int64_t *device_offsets = nullptr;

        CUDA_CHECK(cudaMallocAsync(&device_input_ptrs, sizeof(T *) * num_inputs,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(device_input_ptrs, host_input_ptrs.data(),
                                   sizeof(T *) * num_inputs,
                                   cudaMemcpyHostToDevice, stream));

        CUDA_CHECK(cudaMallocAsync(&device_offsets,
                                   sizeof(int64_t) * (num_inputs + 1), stream));
        CUDA_CHECK(cudaMemcpyAsync(device_offsets, host_offsets.data(),
                                   sizeof(int64_t) * (num_inputs + 1),
                                   cudaMemcpyHostToDevice, stream));

        ConcatForwardKernel<T><<<num_blocks, threads_per_block, 0, stream>>>(
            device_input_ptrs, static_cast<T *>(output->DataPtr()),
            device_offsets, N, D, num_inputs, K_total);

        CUDA_CHECK(cudaFreeAsync(device_input_ptrs, stream));
        CUDA_CHECK(cudaFreeAsync(device_offsets, stream));
      },
      "CUDA ConcatForward");

  return output;
}

std::shared_ptr<Tensor> ConcatForwardWithDtype(
    const std::vector<std::shared_ptr<Tensor>> &inputs, int64_t dim,
    DataType out_dtype) {
  CHECK(!inputs.empty());
  const DataType dtype = inputs[0]->Dtype();
  if (out_dtype == dtype) {
    return ConcatForward(inputs, dim);
  }
  const int64_t num_inputs = static_cast<int64_t>(inputs.size());
  bool all_f32_contig =
      (dtype == DataType::kFLOAT32) &&
      (out_dtype == DataType::kBFLOAT16 || out_dtype == DataType::kFLOAT16) &&
      (num_inputs <= kMaxFastConcatInputs);
  for (int64_t i = 0; i < num_inputs && all_f32_contig; ++i) {
    if (inputs[i]->Dtype() != DataType::kFLOAT32 ||
        !inputs[i]->IsContiguous()) {
      all_f32_contig = false;
    }
  }
  if (!all_f32_contig) {
    auto out = ConcatForward(inputs, dim);
    return std::make_shared<Tensor>(out->To(out_dtype));
  }

  const auto &base_dims = inputs[0]->Dims();
  const auto device = inputs[0]->GetDevice();
  if (dim < 0) {
    dim += static_cast<int64_t>(base_dims.size());
  }
  CHECK_GE(dim, 0);
  CHECK_LT(dim, static_cast<int64_t>(base_dims.size()));

  std::vector<int64_t> Ks;
  Ks.reserve(inputs.size());
  for (const auto &t : inputs) {
    CHECK_EQ(t->Dims().size(), base_dims.size());
    for (size_t ax = 0; ax < base_dims.size(); ++ax) {
      if (static_cast<int64_t>(ax) == dim) {
        continue;
      }
      CHECK_EQ(t->Dims()[ax], base_dims[ax])
          << "All non-concat dims must match";
    }
    Ks.push_back(t->Dims()[dim]);
  }

  std::vector<int64_t> out_dims = base_dims;
  out_dims[dim] = std::accumulate(Ks.begin(), Ks.end(), int64_t{0});
  auto output = std::make_shared<Tensor>(out_dims, out_dtype, device);

  const int64_t N = std::accumulate(base_dims.begin(), base_dims.begin() + dim,
                                    int64_t{1}, std::multiplies<int64_t>());
  const int64_t D =
      std::accumulate(base_dims.begin() + dim + 1, base_dims.end(), int64_t{1},
                      std::multiplies<int64_t>());
  const int64_t K_total = out_dims[dim];
  const int64_t total_cols = K_total * D;
  if (N * total_cols == 0) {
    return output;
  }

  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();
  auto pick_block = [](int64_t row_len) -> dim3 {
    int tx = 4;
    while (tx < 256 && tx < row_len) {
      tx <<= 1;
    }
    return dim3(tx, 256 / tx);
  };

  bool vec8_ok = (reinterpret_cast<uintptr_t>(output->DataPtr()) % 16U == 0U);
  for (int64_t i = 0; i < num_inputs && vec8_ok; ++i) {
    const int64_t slice_cols = Ks[i] * D;
    if ((slice_cols % 8) != 0 ||
        (inputs[i]->NumElements() > 0 &&
         (reinterpret_cast<uintptr_t>(inputs[i]->DataPtr()) % 16U != 0U))) {
      vec8_ok = false;
    }
  }

  auto launch = [&]<typename Tdst>() {
    Tdst *out_ptr = static_cast<Tdst *>(output->DataPtr());
    ConcatSmallParams<float> params;
    params.num_inputs = static_cast<int>(num_inputs);
    params.row_offsets[0] = 0;
    if (vec8_ok) {
      for (int64_t i = 0; i < num_inputs; ++i) {
        params.inputs[i] = static_cast<const float *>(inputs[i]->DataPtr());
        params.row_offsets[i + 1] = params.row_offsets[i] + (Ks[i] * D) / 8;
      }
      const int64_t total_vec_cols = params.row_offsets[num_inputs];
      const dim3 block = pick_block(total_vec_cols);
      const int grid_x = static_cast<int>(
          std::min<int64_t>(CEIL_DIV(total_vec_cols, block.x), 65535));
      int64_t gy = CEIL_DIV(N, block.y);
      if (N >= 1024 && grid_x * CEIL_DIV(gy, 4) >= 1024) {
        gy = CEIL_DIV(gy, 4);
      }
      const int grid_y = static_cast<int>(std::min<int64_t>(gy, 65535));
      ConcatSmallFastCastVec8Kernel<Tdst>
          <<<dim3(grid_x, grid_y), block, 0, stream>>>(params, out_ptr, N,
                                                       total_vec_cols);
      return;
    }
    for (int64_t i = 0; i < num_inputs; ++i) {
      params.inputs[i] = static_cast<const float *>(inputs[i]->DataPtr());
      params.row_offsets[i + 1] = params.row_offsets[i] + Ks[i] * D;
    }
    const dim3 block = pick_block(total_cols);
    const int grid_x = static_cast<int>(
        std::min<int64_t>(CEIL_DIV(total_cols, block.x), 65535));
    const int grid_y =
        static_cast<int>(std::min<int64_t>(CEIL_DIV(N, block.y), 65535));
    ConcatSmallFastCastScalarKernel<Tdst>
        <<<dim3(grid_x, grid_y), block, 0, stream>>>(params, out_ptr, N,
                                                     total_cols);
  };

  if (out_dtype == DataType::kBFLOAT16) {
    launch.template operator()<nv_bfloat16>();
  } else {
    launch.template operator()<half>();
  }
  return output;
}

template <typename T>
__global__ void ConcatBackwardKernel(const T *grad_output, T **grad_inputs,
                                     const int64_t *offsets, int64_t N,
                                     int64_t D, int64_t num_inputs,
                                     int64_t K_total) {
  int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  int64_t total = N * K_total * D;
  if (idx >= total) {
    return;
  }

  int64_t d = idx % D;
  int64_t k = (idx / D) % K_total;
  int64_t n = idx / (D * K_total);

  int64_t s = UpperBoundI64(offsets, num_inputs + 1, k);
  int64_t k_local = k - offsets[s];
  int64_t Ki = offsets[s + 1] - offsets[s];

  T *gi = grad_inputs[s];
  gi[n * (Ki * D) + k_local * D + d] = grad_output[idx];
}

std::vector<std::shared_ptr<Tensor>> ConcatBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<std::vector<int64_t>> &input_dims_list, int64_t dim) {
  CHECK(!input_dims_list.empty());

  auto dtype = grad_output->Dtype();
  const auto &output_dims = grad_output->Dims();
  if (dim < 0) {
    dim += static_cast<int64_t>(output_dims.size());
  }
  CHECK_GE(dim, 0);
  CHECK_LT(dim, static_cast<int64_t>(output_dims.size()));

  const auto &base_rank = input_dims_list[0].size();
  std::vector<int64_t> Ks;
  Ks.reserve(input_dims_list.size());
  for (const auto &dvec : input_dims_list) {
    CHECK_EQ(dvec.size(), base_rank);
    for (size_t ax = 0; ax < dvec.size(); ++ax) {
      if (static_cast<int64_t>(ax) == dim) {
        continue;
      }
      CHECK_EQ(dvec[ax], input_dims_list[0][ax]);
    }
    Ks.push_back(dvec[dim]);
  }

  auto device = grad_output->GetDevice();

  std::vector<std::shared_ptr<Tensor>> grads;
  grads.reserve(input_dims_list.size());
  for (const auto &dvec : input_dims_list) {
    auto t = std::make_shared<Tensor>(dvec, dtype, device);
    // ConcatBackwardKernel maps every grad_output element to exactly one grad
    // tensor element; no Fill is needed.
    grads.push_back(t);
  }

  const int64_t N = std::accumulate(input_dims_list[0].begin(),
                                    input_dims_list[0].begin() + dim, 1LL,
                                    std::multiplies<int64_t>());
  const int64_t D = std::accumulate(input_dims_list[0].begin() + dim + 1,
                                    input_dims_list[0].end(), 1LL,
                                    std::multiplies<int64_t>());
  const int64_t num_inputs = static_cast<int64_t>(input_dims_list.size());
  const int64_t K_total = std::accumulate(Ks.begin(), Ks.end(), int64_t{0});

  std::vector<int64_t> host_offsets(num_inputs + 1, 0);
  for (int64_t i = 0; i < num_inputs; ++i) {
    host_offsets[i + 1] = host_offsets[i] + Ks[i];
  }

  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  int64_t total = N * K_total * D;
  int threads_per_block = 256;
  int num_blocks =
      static_cast<int>((total + threads_per_block - 1) / threads_per_block);

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      dtype,
      [=, &grads, &host_offsets]<typename T>() {
        std::vector<T *> host_ptrs;
        host_ptrs.reserve(grads.size());
        for (auto &t : grads) {
          host_ptrs.push_back(static_cast<T *>(t->DataPtr()));
        }

        T **device_ptrs = nullptr;
        int64_t *device_offsets = nullptr;

        CUDA_CHECK(
            cudaMallocAsync(&device_ptrs, sizeof(T *) * num_inputs, stream));
        CUDA_CHECK(cudaMemcpyAsync(device_ptrs, host_ptrs.data(),
                                   sizeof(T *) * num_inputs,
                                   cudaMemcpyHostToDevice, stream));

        CUDA_CHECK(cudaMallocAsync(&device_offsets,
                                   sizeof(int64_t) * (num_inputs + 1), stream));
        CUDA_CHECK(cudaMemcpyAsync(device_offsets, host_offsets.data(),
                                   sizeof(int64_t) * (num_inputs + 1),
                                   cudaMemcpyHostToDevice, stream));

        ConcatBackwardKernel<T><<<num_blocks, threads_per_block, 0, stream>>>(
            static_cast<const T *>(grad_output->DataPtr()), device_ptrs,
            device_offsets, N, D, num_inputs, K_total);

        CUDA_CHECK(cudaFreeAsync(device_ptrs, stream));
        CUDA_CHECK(cudaFreeAsync(device_offsets, stream));
      },
      "CUDA ConcatBackward");

  return grads;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CONCAT_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CONCAT_KERNEL(ConcatForward)
REGISTER_CUDA_CONCAT_KERNEL(ConcatForwardWithDtype)
REGISTER_CUDA_CONCAT_KERNEL(ConcatBackward)

#undef REGISTER_CUDA_CONCAT_KERNEL
