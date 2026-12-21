#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/cub_compat.cuh"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/layout_cuda.cuh"

namespace infini_train::kernels::cuda {
namespace {
struct DenseRows {};
struct StridedRows {
  CudaUnaryLayout rows;
  int64_t axis_stride;
};

template <bool strided>
using RowLayout = std::conditional_t<strided, StridedRows, DenseRows>;

// Forward reads x. Backward reads the saved softmax output x and dy.
template <int BLOCK_SIZE, typename T, bool strided, bool backward,
          bool inner_one>
__global__ void SoftmaxKernel(
    T *dst, const T *x, const T *dy, int64_t total_rows, int64_t width,
    int64_t inner, const INFINITRAIN_GRID_CONSTANT RowLayout<strided> x_layout,
    const INFINITRAIN_GRID_CONSTANT RowLayout<strided> dy_layout) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage storage;
  __shared__ float reduced;
  __shared__ int64_t x_base, dy_base;

  const int64_t step = inner_one ? 1 : inner;
  for (int64_t row = blockIdx.x; row < total_rows; row += gridDim.x) {
    const int64_t base =
        inner_one ? row * width : (row / inner) * width * inner + row % inner;
    int64_t x_off = base, dy_off = base;
    int64_t x_step = step, dy_step = step;
    if constexpr (strided) {
      if (threadIdx.x == 0) {
        const auto &l = x_layout.rows;
        x_base = CudaOffset(row, l.ndim, l.out_strides, l.in_strides);
        if constexpr (backward) {
          const auto &g = dy_layout.rows;
          dy_base = CudaOffset(row, g.ndim, g.out_strides, g.in_strides);
        }
      }
      __syncthreads();
      x_off = x_base;
      x_step = x_layout.axis_stride;
      if constexpr (backward) {
        dy_off = dy_base;
        dy_step = dy_layout.axis_stride;
      }
    }

    float sum = 0;
    float row_max = 0, first_exp = 0;
    if constexpr (backward) {
      for (int64_t j = threadIdx.x; j < width; j += BLOCK_SIZE) {
        // Keep the product and the centering subtraction in FP32. A BF16
        // dot product can round all the way to dy on a saturated row.
        sum += common::cuda::Cast<float>(x[x_off + j * x_step]) *
               common::cuda::Cast<float>(dy[dy_off + j * dy_step]);
      }
    } else {
      float maximum = -INFINITY;
      for (int64_t j = threadIdx.x; j < width; j += BLOCK_SIZE) {
        maximum =
            fmaxf(maximum, common::cuda::Cast<float>(x[x_off + j * x_step]));
      }
      const float block_max = BlockReduce(storage).Reduce(maximum, CubMaxOp());
      if (threadIdx.x == 0) reduced = block_max;
      __syncthreads();
      row_max = reduced;
      for (int64_t j = threadIdx.x; j < width; j += BLOCK_SIZE) {
        const float v =
            expf(common::cuda::Cast<float>(x[x_off + j * x_step]) - row_max);
        // Cache the rounded numerator in a register to avoid an extra global
        // write. The denominator still sums the unrounded exponentials.
        if (j == threadIdx.x)
          first_exp = common::cuda::Cast<float>(common::cuda::Cast<T>(v));
        sum += v;
      }
      __syncthreads();
    }
    const float block_sum = BlockReduce(storage).Sum(sum);
    if (threadIdx.x == 0) reduced = block_sum;
    __syncthreads();
    for (int64_t j = threadIdx.x; j < width; j += BLOCK_SIZE) {
      const int64_t idx = base + j * step;
      if constexpr (backward) {
        const float probability =
            common::cuda::Cast<float>(x[x_off + j * x_step]);
        const float grad = common::cuda::Cast<float>(dy[dy_off + j * dy_step]);
        dst[idx] = common::cuda::Cast<T>(probability * (grad - reduced));
      } else {
        const float v =
            j == threadIdx.x
                ? first_exp
                : common::cuda::Cast<float>(common::cuda::Cast<T>(
                      expf(common::cuda::Cast<float>(x[x_off + j * x_step]) -
                           row_max)));
        dst[idx] = common::cuda::Cast<T>(v / reduced);
      }
    }
    if (row + gridDim.x < total_rows) __syncthreads();
  }
}

template <bool backward>
std::shared_ptr<Tensor> Softmax(const std::shared_ptr<Tensor> &x,
                                const std::shared_ptr<Tensor> &dy,
                                int64_t dim) {
  const auto &dims = x->Dims();
  dim = layout::NormalizeDim(dim, dims.size());
  auto device = x->GetDevice();
  auto dst = std::make_shared<Tensor>(dims, x->Dtype(), device);
  if (dst->NumElements() == 0) return dst;
  const int64_t width = dims[dim];
  const int64_t rows = dst->NumElements() / width;
  const int64_t inner = dst->Strides()[dim];
  const int blocks = static_cast<int>(
      std::min<int64_t>(rows, std::numeric_limits<int>::max()));
  const auto stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kBFLOAT16>(
      x->Dtype(),
      [&]<typename T>() {
        const auto launch = [&]<bool strided>(
                                const RowLayout<strided> &x_layout,
                                const RowLayout<strided> &dy_layout) {
          const auto run = [&]<bool inner_one>() {
            SoftmaxKernel<256, T, strided, backward, inner_one>
                <<<blocks, 256, 0, stream>>>(
                    static_cast<T *>(dst->DataPtr()),
                    static_cast<const T *>(x->DataPtr()),
                    dy ? static_cast<const T *>(dy->DataPtr()) : nullptr, rows,
                    width, inner, x_layout, dy_layout);
            CUDA_CHECK(cudaGetLastError());
          };
          if (inner == 1)
            run.template operator()<true>();
          else
            run.template operator()<false>();
        };
        if (x->IsContiguous() && (!dy || dy->IsContiguous())) {
          launch.template operator()<false>({}, {});
        } else {
          const auto row_layout = [&](const Tensor &tensor) {
            auto rows = MakeCudaUnaryLayout(
                dims, tensor.Strides(),
                [dim](size_t d) { return static_cast<int64_t>(d) != dim; });
            return StridedRows{rows, tensor.Strides()[dim]};
          };
          launch.template operator()<true>(
              row_layout(*x), dy ? row_layout(*dy) : StridedRows{});
        }
      },
      "CUDA Softmax");
  return dst;
}
}  // namespace

std::shared_ptr<Tensor> SoftmaxForward(const std::shared_ptr<Tensor> &input,
                                       int64_t dim) {
  return Softmax<false>(input, nullptr, dim);
}

std::shared_ptr<Tensor> SoftmaxBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &output, int64_t dim) {
  CHECK(grad_output->Dims() == output->Dims());
  auto dtype = PromoteDataTypes(grad_output->Dtype(), output->Dtype());
  auto promote = [dtype](const std::shared_ptr<Tensor> &t) {
    return t->Dtype() == dtype ? t : std::make_shared<Tensor>(t->To(dtype));
  };
  return Softmax<true>(promote(output), promote(grad_output), dim);
}

constexpr auto kSoftmaxCapabilities = DtypeCapabilities(
    true, AllowedDtypes<DataType::kFLOAT32, DataType::kBFLOAT16>());
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_SOFTMAX_KERNEL(kernel_name)           \
  REGISTER_KERNEL_WITH_CAPABILITIES(                        \
      infini_train::Device::DeviceType::kCUDA, kernel_name, \
      infini_train::kernels::cuda::kernel_name,             \
      infini_train::kernels::cuda::kSoftmaxCapabilities)

REGISTER_CUDA_SOFTMAX_KERNEL(SoftmaxForward)
REGISTER_CUDA_SOFTMAX_KERNEL(SoftmaxBackward)

#undef REGISTER_CUDA_SOFTMAX_KERNEL
