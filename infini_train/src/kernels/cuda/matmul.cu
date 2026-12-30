#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <vector>

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/stride_feedback.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/gemm.cuh"

namespace infini_train::kernels::cuda {

namespace {
struct GemmInput {
  std::shared_ptr<Tensor> tensor;
  GemmTranspose transpose;
  int leading_dim;
  int64_t batch_stride;
  bool indexed_batch = false;
};

GemmTranspose Invert(GemmTranspose transpose) {
  return transpose == GemmTranspose::kTranspose ? GemmTranspose::kNoTranspose
                                                : GemmTranspose::kTranspose;
}

std::optional<GemmInput> DescribeInput(const std::shared_ptr<Tensor> &tensor) {
  const auto &sizes = tensor->Dims();
  const auto &strides = tensor->Strides();
  const size_t row = sizes.size() - 2;
  const size_t col = sizes.size() - 1;

  auto transpose = GemmTranspose::kNoTranspose;
  int64_t leading_dim = sizes[row] == 1 ? sizes[col] : strides[row];
  if ((strides[col] != 1 && sizes[col] > 1) || leading_dim < sizes[col]) {
    transpose = GemmTranspose::kTranspose;
    leading_dim = sizes[col] == 1 ? sizes[row] : strides[col];
    if ((strides[row] != 1 && sizes[row] > 1) || leading_dim < sizes[row]) {
      return std::nullopt;
    }
  }
  if (leading_dim <= 0 || leading_dim > std::numeric_limits<int>::max()) {
    return std::nullopt;
  }

  int64_t batch_stride = 0;
  int64_t batch_extent = 1;
  for (size_t i = row; i > 0; --i) {
    if (sizes[i - 1] == 1) {
      continue;
    }
    if (batch_extent == 1) {
      batch_stride = strides[i - 1];
    } else if (strides[i - 1] % batch_extent != 0 ||
               strides[i - 1] / batch_extent != batch_stride) {
      // A [B,T,H,D] -> [B,H,T,D] view still has legal matrix strides,
      // but the start addresses of its B*H matrices are not equidistant.
      if (sizes.size() == 4 && tensor->Dtype() == DataType::kFLOAT32) {
        return GemmInput{tensor, transpose, static_cast<int>(leading_dim), 0,
                         true};
      }
      return std::nullopt;
    }
    batch_extent *= sizes[i - 1];
  }

  return GemmInput{tensor, transpose, static_cast<int>(leading_dim),
                   batch_stride};
}

GemmInput PrepareInput(const std::shared_ptr<Tensor> &tensor,
                       const char *phase) {
  if (auto layout = DescribeInput(tensor)) {
    if (layout->indexed_batch) {
      utils::StrideFeedback::Instance().Record(
          "MatmulFunction", phase, Device::DeviceType::kCUDA,
          utils::StrideSupportStatus::kDirectStrided,
          "batched_gemm_pointer_table", tensor->Dims(), tensor->Strides(),
          tensor->StorageOffset());
    }
    return *layout;
  }
  utils::StrideFeedback::Instance().Record(
      "MatmulFunction", phase, Device::DeviceType::kCUDA,
      utils::StrideSupportStatus::kMaterializedFallback,
      "unsupported_gemm_layout", tensor->Dims(), tensor->Strides(),
      tensor->StorageOffset());
  auto layout = DescribeInput(tensor->Detach()->Contiguous());
  CHECK(layout.has_value()) << "Unsupported CUDA GEMM dimensions";
  return *layout;
}

// One thread per matrix, with no operand copies or host pointer uploads.
// DataPtr already includes the view's storage offset. The two batch axes
// and the last two (matrix) axes are independent, even for transposed RHS.
__global__ void BuildMatmulPointers(const float *a, const float *b, float *c,
                                    const void **a_ptrs, const void **b_ptrs,
                                    void **c_ptrs, int count, int heads,
                                    int64_t a_batch, int64_t a_head,
                                    int64_t b_batch, int64_t b_head,
                                    int64_t c_stride) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  const int64_t batch = i / heads;
  const int64_t head = i % heads;
  a_ptrs[i] = a + batch * a_batch + head * a_head;
  b_ptrs[i] = b + batch * b_batch + head * b_head;
  c_ptrs[i] = c + i * c_stride;
}

// Each group of adjacent probability heads shares a single value pointer.
// The output matrices have disjoint columns within each [T, H*D] slab.
__global__ void BuildValuePointers(const nv_bfloat16 *prob,
                                   const nv_bfloat16 *values, nv_bfloat16 *out,
                                   const void **a, const void **b, void **c,
                                   int count, int heads, int replicas,
                                   int64_t time, int64_t keys, int64_t width) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  a[i] = values + (i / replicas) * keys * width;
  b[i] = prob + i * time * keys;
  c[i] = out + ((i / heads) * time * heads + i % heads) * width;
}

void RunMatmul(const GemmInput &a, const GemmInput &b, GemmTranspose trans_a,
               GemmTranspose trans_b, int64_t m, int64_t n, int64_t k,
               int64_t batches, const std::shared_ptr<Tensor> &output) {
  CHECK_LE(batches, std::numeric_limits<int>::max());
  CHECK_LE(m, std::numeric_limits<int>::max());
  CHECK_LE(n, std::numeric_limits<int>::max());
  CHECK_LE(k, std::numeric_limits<int>::max());
  const auto device = output->GetDevice();
  // cuBLAS uses one input type for both operands. The autocast boundary
  // must already have converted mixed inputs before either dispatch path.
  CHECK(a.tensor->Dtype() == b.tensor->Dtype());
  CHECK(a.tensor->GetDevice() == device && b.tensor->GetDevice() == device);
  const GemmParams p{
      .trans_a = trans_a,
      .trans_b = trans_b,
      .m = static_cast<int>(m),
      .n = static_cast<int>(n),
      .k = static_cast<int>(k),
      .A = a.tensor->DataPtr(),
      .lda = a.leading_dim,
      .B = b.tensor->DataPtr(),
      .ldb = b.leading_dim,
      .C = output->DataPtr(),
      .ldc = static_cast<int>(m),
      .batch_count = static_cast<int>(batches),
      .stride_a = a.batch_stride,
      .stride_b = b.batch_stride,
      .stride_c = batches > 1 ? m * n : 0,
      .input_dtype = b.tensor->Dtype(),
      .output_dtype = output->Dtype(),
  };
  if (!a.indexed_batch && !b.indexed_batch) {
    Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device, p);
    return;
  }

  CHECK(a.tensor->Dtype() == DataType::kFLOAT32 &&
        b.tensor->Dtype() == DataType::kFLOAT32 &&
        output->Dtype() == DataType::kFLOAT32);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto handle =
      dynamic_cast<core::cuda::CudaBlasHandle *>(impl->GetBlasHandle(device))
          ->cublas_handle();
  cudaStream_t stream;
  CUBLAS_CHECK(cublasGetStream(handle, &stream));
  const size_t bytes = static_cast<size_t>(batches) * sizeof(void *);
  char *table = nullptr;
  CUDA_CHECK(cudaMallocAsync(&table, 3 * bytes, stream));
  auto **a_ptrs = reinterpret_cast<const void **>(table);
  auto **b_ptrs = reinterpret_cast<const void **>(table + bytes);
  auto **c_ptrs = reinterpret_cast<void **>(table + 2 * bytes);
  const auto &sa = a.tensor->Strides();
  const auto &sb = b.tensor->Strides();
  constexpr int threads = 128;
  BuildMatmulPointers<<<1 + (p.batch_count - 1) / threads, threads, 0,
                        stream>>>(
      static_cast<const float *>(p.A), static_cast<const float *>(p.B),
      static_cast<float *>(p.C), a_ptrs, b_ptrs, c_ptrs, p.batch_count,
      static_cast<int>(a.tensor->Dims()[1]), sa[0], sa[1], sb[0], sb[1],
      p.stride_c);
  CUDA_CHECK(cudaGetLastError());
  CUBLAS_CHECK(cublasGemmBatchedEx(
      handle, trans_a == GemmTranspose::kTranspose ? CUBLAS_OP_T : CUBLAS_OP_N,
      trans_b == GemmTranspose::kTranspose ? CUBLAS_OP_T : CUBLAS_OP_N, p.m,
      p.n, p.k, &p.alpha, a_ptrs, CUDA_R_32F, p.lda, b_ptrs, CUDA_R_32F, p.ldb,
      &p.beta, c_ptrs, CUDA_R_32F, p.ldc, p.batch_count, CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT));
  CUDA_CHECK(cudaFreeAsync(table, stream));
}
}  // namespace

std::shared_ptr<Tensor> GroupedValueForward(std::shared_ptr<Tensor> prob,
                                            std::shared_ptr<Tensor> values,
                                            int64_t replicas) {
  const auto &p = prob->Dims();
  const auto &v = values->Dims();
  CHECK_EQ(p.size(), 4);
  CHECK_EQ(v.size(), 4);
  CHECK(prob->Dtype() == DataType::kBFLOAT16 &&
        values->Dtype() == DataType::kBFLOAT16);
  CHECK(prob->IsContiguous() && values->IsContiguous());
  CHECK(prob->GetDevice() == values->GetDevice());
  CHECK(p[0] == v[0] && p[1] == v[1] && p[3] == v[2]);
  CHECK(replicas > 1 && p[2] % replicas == 0);
  constexpr int64_t kMax = std::numeric_limits<int>::max();
  CHECK(p[0] > 0 && p[1] > 0 && p[2] > 0 && p[3] > 0 && v[3] > 0);
  CHECK(p[1] <= kMax / replicas && p[2] <= kMax && p[3] <= kMax);
  const auto heads = p[1] * replicas;
  CHECK(p[0] <= kMax / heads && v[3] <= kMax / heads);
  const int time = static_cast<int>(p[2] / replicas);
  const int keys = static_cast<int>(p[3]);
  const int width = static_cast<int>(v[3]);
  const int count = static_cast<int>(p[0] * heads);
  const auto device = prob->GetDevice();
  auto out = std::make_shared<Tensor>(
      std::vector<int64_t>{p[0], time, heads, width}, prob->Dtype(), device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto handle =
      dynamic_cast<core::cuda::CudaBlasHandle *>(impl->GetBlasHandle(device))
          ->cublas_handle();
  cudaStream_t stream;
  CUBLAS_CHECK(cublasGetStream(handle, &stream));
  const size_t bytes = sizeof(void *) * static_cast<size_t>(count);
  char *table = nullptr;
  CUDA_CHECK(cudaMallocAsync(&table, 3 * bytes, stream));
  auto **a = reinterpret_cast<const void **>(table);
  auto **b = reinterpret_cast<const void **>(table + bytes);
  auto **c = reinterpret_cast<void **>(table + 2 * bytes);
  constexpr int threads = 128;
  BuildValuePointers<<<1 + (count - 1) / threads, threads, 0, stream>>>(
      static_cast<const nv_bfloat16 *>(prob->DataPtr()),
      static_cast<const nv_bfloat16 *>(values->DataPtr()),
      static_cast<nv_bfloat16 *>(out->DataPtr()), a, b, c, count,
      static_cast<int>(heads), static_cast<int>(replicas), time, keys, width);
  CUDA_CHECK(cudaGetLastError());
  // Column-major V^T [D,S] * P^T [S,T]. Consecutive time positions of a
  // head are H*D elements apart, so the projection needs no transpose copy.
  const float alpha = 1.0f, beta = 0.0f;
  CUBLAS_CHECK(cublasGemmBatchedEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, width,
                                   time, keys, &alpha, a, CUDA_R_16BF, width, b,
                                   CUDA_R_16BF, keys, &beta, c, CUDA_R_16BF,
                                   static_cast<int>(heads * width), count,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  CUDA_CHECK(cudaFreeAsync(table, stream));
  return out;
}

std::shared_ptr<Tensor> MatmulForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &other) {
  /*
   output[*, m, n] = input[*, m, k] * other[*, k, n]
   */
  const auto &input_dims = input->Dims();
  const auto &other_dims = other->Dims();

  CHECK_GE(input_dims.size(), 2);
  CHECK_GE(other_dims.size(), 2);
  CHECK_EQ(input_dims.size(), other_dims.size());

  const int64_t m = input_dims[input_dims.size() - 2];
  const int64_t k = input_dims[input_dims.size() - 1];
  CHECK_EQ(k, other_dims[other_dims.size() - 2]);
  const int64_t n = other_dims[other_dims.size() - 1];

  const int64_t bs = std::accumulate(input_dims.rbegin() + 2, input_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  for (int64_t i = 0; i < static_cast<int64_t>(input_dims.size()) - 2; ++i) {
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto dtype = input->Dtype();
  std::vector<int64_t> output_dims = input_dims;
  output_dims[output_dims.size() - 1] = n;
  auto output =
      std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());

  // cuBLAS is colmun-major
  // output = input * other --> output.T = other.T * input.T
  // C = A * B ==> output.T[*, n, m] = other.T[*, n, k] * input.T[*, k, m]
  // C = output.T[*, n, m]
  // A = other.T[*, n, k]
  // B = input.T[*, k, m]
  // NOTE(zbl): the last cublasGemmAlgo_t param has no effect on GPU arch >=
  // sm_80(Ampere)
  if (output->NumElements() == 0) {
    return output;
  }
  if (k == 0) {
    output->Fill(0.0f);
    return output;
  }
  const auto a = PrepareInput(other, "forward");
  const auto b = PrepareInput(input, "forward");
  RunMatmul(a, b, a.transpose, b.transpose, n, m, k, bs, output);

  return output;
}

std::shared_ptr<Tensor> MatmulBackwardInput(
    const std::shared_ptr<Tensor> &other,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  /*
     grad_input[*, m, k] = grad_output[*, m, n] * other[*, k, n]^T
  */

  const auto &other_dims = other->Dims();
  const auto &grad_output_dims = grad_output->Dims();

  CHECK_GE(other_dims.size(), 2);
  CHECK_EQ(other_dims.size(), grad_output_dims.size());

  const int64_t m = grad_output_dims[grad_output_dims.size() - 2];
  const int64_t k = other_dims[other_dims.size() - 2];
  const int64_t n = other_dims[other_dims.size() - 1];
  CHECK_EQ(k, other_dims[other_dims.size() - 2]);
  CHECK_EQ(m, grad_output_dims[grad_output_dims.size() - 2]);
  CHECK_EQ(n, grad_output_dims[grad_output_dims.size() - 1]);

  const int64_t bs =
      std::accumulate(grad_output_dims.rbegin() + 2, grad_output_dims.rend(),
                      int64_t{1}, std::multiplies<int64_t>{});
  for (int64_t i = 0; i < static_cast<int64_t>(grad_output_dims.size()) - 2;
       ++i) {
    CHECK_EQ(grad_output_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto compute_dtype = other->Dtype();
  auto grad_output_dtype = grad_output->Dtype();
  auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));

  // For bf16 compute, output in fp32 to preserve accumulation precision.
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype,
                                             grad_output->GetDevice());

  // No Fill(0) needed: cuBLAS beta=0.0f means C is fully overwritten, never
  // read.

  // cuBLAS is colmun-major
  // grad_input = grad_output * other.T --> grad_input.T = other * grad_output.T
  // C = A.T * B ==> grad_input.T[*, k, m] = other[*, k, n] * grad_output.T[*,
  // n, m] C = grad_input.T[*, k, m] A = other.T[*, n, k] B = grad_output.T[*,
  // n, m]
  if (grad_input->NumElements() == 0) {
    return grad_input;
  }
  if (n == 0) {
    grad_input->Fill(0.0f);
    return grad_input;
  }
  const auto a = PrepareInput(other, "backward_input");
  const auto b = PrepareInput(grad_output_promoted, "backward_input");
  RunMatmul(a, b, Invert(a.transpose), b.transpose, k, m, n, bs, grad_input);

  return grad_input;
}

std::shared_ptr<Tensor> MatmulBackwardOther(
    const std::shared_ptr<Tensor> &input1,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &other_dims) {
  /*
     grad_other[*, k, n] = input[*, m, k]^T * grad_output[*, m, n]
  */

  const auto &input_dims = input1->Dims();
  const auto &grad_output_dims = grad_output->Dims();
  CHECK_GE(input_dims.size(), 2);
  CHECK_EQ(input_dims.size(), grad_output_dims.size());

  const int64_t m = input_dims[input_dims.size() - 2];
  const int64_t k = input_dims[input_dims.size() - 1];
  const int64_t n = grad_output_dims[grad_output_dims.size() - 1];
  CHECK_EQ(m, grad_output_dims[grad_output_dims.size() - 2]);
  CHECK_EQ(n, grad_output_dims[grad_output_dims.size() - 1]);
  CHECK_EQ(input_dims[input_dims.size() - 1],
           other_dims[other_dims.size() - 2]);

  const int64_t bs = std::accumulate(input_dims.rbegin() + 2, input_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  for (int64_t i = 0; i < static_cast<int64_t>(input_dims.size()) - 2; ++i) {
    CHECK_EQ(input_dims[i], grad_output_dims[i]) << "Batch dims must match";
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto compute_dtype = input1->Dtype();
  auto grad_output_dtype = grad_output->Dtype();
  auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));

  // For bf16 compute, output in fp32 to preserve accumulation precision.
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  auto grad_other = std::make_shared<Tensor>(other_dims, output_dtype,
                                             grad_output->GetDevice());

  // No Fill(0) needed: cuBLAS beta=0.0f means C is fully overwritten, never
  // read.

  // cuBLAS is colmun-major
  // grad_other = input.T * grad_output --> grad_other.T = grad_output.T * input
  // C = A * B.T ==> grad_other.T[*, n, k] = grad_output.T[*, n, m] * input[*,
  // m, k] C = grad_other.T[*, n, k] A = grad_output.T[*, n, m] B = input.T[*,
  // k, m]
  if (grad_other->NumElements() == 0) {
    return grad_other;
  }
  if (m == 0) {
    grad_other->Fill(0.0f);
    return grad_other;
  }
  const auto a = PrepareInput(grad_output_promoted, "backward_other");
  const auto b = PrepareInput(input1, "backward_other");
  RunMatmul(a, b, a.transpose, Invert(b.transpose), n, k, m, bs, grad_other);

  return grad_other;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_MATMUL_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_MATMUL_KERNEL(MatmulForward)
REGISTER_CUDA_MATMUL_KERNEL(GroupedValueForward)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardInput)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardOther)

#undef REGISTER_CUDA_MATMUL_KERNEL
