#include <array>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <unordered_map>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cublas_v2.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/gemm.cuh"

#include <cublasLt.h>

namespace infini_train::kernels::cuda {

template <typename T>
__global__ void BiasCopyKernel(T *output, const T *bias, int bs,
                               int out_features) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= bs * out_features) {
    return;
  }
  int j = idx % out_features;
  output[idx] = bias[j];
}

namespace {
// FP32 GEMM + bias epilogue via cuBLASLt, matching PyTorch's CUDA addmm path.
// The plain cublasGemmEx beta=1/pre-filled bias path rounds differently for
// larger batch shapes; cuBLASLt fuses the bias into the epilogue like PyTorch.
struct LtKey {
  int device = 0;
  int trans_a = 0;
  int m = 0;
  int n = 0;
  int k = 0;
  int lda = 0;
  int ldb = 0;
  int ldc = 0;
  bool operator==(const LtKey &) const = default;
};

struct LtKeyHash {
  size_t operator()(const LtKey &key) const {
    uint64_t h = static_cast<uint64_t>(key.device);
    for (int v :
         {key.trans_a, key.m, key.n, key.k, key.lda, key.ldb, key.ldc}) {
      h = (h ^ static_cast<uint64_t>(v)) * 0x9E3779B97F4A7C15ULL;
    }
    return static_cast<size_t>(h ^ (h >> 32));
  }
};

struct LtPlan {
  cublasLtMatrixLayout_t layout_a = nullptr;
  cublasLtMatrixLayout_t layout_b = nullptr;
  cublasLtMatrixLayout_t layout_c = nullptr;
  cublasLtMatmulDesc_t op_desc = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;
  cublasLtMatmulHeuristicResult_t result{};
  ~LtPlan() {
    if (pref != nullptr) {
      cublasLtMatmulPreferenceDestroy(pref);
    }
    if (op_desc != nullptr) {
      cublasLtMatmulDescDestroy(op_desc);
    }
    if (layout_c != nullptr) {
      cublasLtMatrixLayoutDestroy(layout_c);
    }
    if (layout_b != nullptr) {
      cublasLtMatrixLayoutDestroy(layout_b);
    }
    if (layout_a != nullptr) {
      cublasLtMatrixLayoutDestroy(layout_a);
    }
  }
};

void GemmAndBiasLt(const Device &device, GemmTranspose trans_a, int m, int n,
                   int k, const void *A, int lda, const void *B, int ldb,
                   const void *bias, void *C, int ldc, cudaStream_t stream) {
  static std::unordered_map<int, cublasLtHandle_t> handles;
  static std::mutex mutex;
  CHECK_GE(device.index(), 0);
  cublasLtHandle_t lt = nullptr;
  {
    std::lock_guard<std::mutex> lock(mutex);
    auto &handle = handles[device.index()];
    if (handle == nullptr) {
      CUBLAS_CHECK(cublasLtCreate(&handle));
    }
    lt = handle;
  }
  constexpr size_t kWorkspaceBytes = 1ull * 1024 * 1024;
  void *workspace = nullptr;
  CUDA_CHECK(cudaMallocAsync(&workspace, kWorkspaceBytes, stream));

  const cublasOperation_t op_a =
      trans_a == GemmTranspose::kTranspose ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_b = CUBLAS_OP_N;
  const LtKey key{
      device.index(), static_cast<int>(trans_a), m, n, k, lda, ldb, ldc};
  thread_local std::unordered_map<LtKey, std::unique_ptr<LtPlan>, LtKeyHash>
      plans;
  auto it = plans.find(key);
  LtPlan *plan = nullptr;
  if (it == plans.end()) {
    auto created = std::make_unique<LtPlan>();
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&created->layout_a, CUDA_R_32F,
                                            op_a == CUBLAS_OP_N ? m : k,
                                            op_a == CUBLAS_OP_N ? k : m, lda));
    CUBLAS_CHECK(
        cublasLtMatrixLayoutCreate(&created->layout_b, CUDA_R_32F, k, n, ldb));
    CUBLAS_CHECK(
        cublasLtMatrixLayoutCreate(&created->layout_c, CUDA_R_32F, m, n, ldc));
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&created->op_desc, CUBLAS_COMPUTE_32F,
                                          CUDA_R_32F));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        created->op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        created->op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)));
    const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(created->op_desc,
                                                CUBLASLT_MATMUL_DESC_EPILOGUE,
                                                &epilogue, sizeof(epilogue)));
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&created->pref));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        created->pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &kWorkspaceBytes, sizeof(kWorkspaceBytes)));
    int found = 0;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
        lt, created->op_desc, created->layout_a, created->layout_b,
        created->layout_c, created->layout_c, created->pref, 1,
        &created->result, &found));
    CHECK_GT(found, 0) << "cuBLASLt found no GEMM+bias algorithm";
    plan = created.get();
    plans.emplace(key, std::move(created));
  } else {
    plan = it->second.get();
  }
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
      plan->op_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
  const float alpha = 1.0f;
  const float beta = 0.0f;
  CUBLAS_CHECK(cublasLtMatmul(lt, plan->op_desc, &alpha, A, plan->layout_a, B,
                              plan->layout_b, &beta, C, plan->layout_c, C,
                              plan->layout_c, &plan->result.algo, workspace,
                              kWorkspaceBytes, stream));
  CUDA_CHECK(cudaFreeAsync(workspace, stream));
}
}  // namespace

std::shared_ptr<Tensor> LinearForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      bool transpose,
                                      const std::shared_ptr<Tensor> &bias) {
  /*
      !transpose: output = input * weight + bias
      output[*, out_features] = input[*, in_features] * weight[in_features,
     out_features] + bias[out_features]

      transpose:  output = input * weight^T + bias
      output[*, out_features] = input[*, in_features] * weight[out_features,
     in_features]^T + bias[out_features]
  */

  const auto &input_dims = input->Dims();
  CHECK_GE(input_dims.size(), 2);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     1, std::multiplies<int64_t>{});
  const int64_t in_features = *input_dims.rbegin();

  const auto &weight_dims = weight->Dims();
  CHECK_EQ(weight_dims.size(), 2);
  CHECK_EQ(in_features, weight_dims[transpose ? 1 : 0]);

  // As for cublas:
  // C = alpha * op(B) * op(A) + beta * C
  // Dimensions:
  //   input:  (bs, in_features)
  //   weight: (in_features, out_features) or (out_features, in_features) if
  //   transposed output: (bs, out_features)
  const int64_t out_features = weight_dims[transpose ? 0 : 1];

  auto dtype = input->Dtype();
  auto output_dims = input_dims;
  *output_dims.rbegin() = out_features;
  auto output =
      std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());

  auto device = input->GetDevice();
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  // For bs == 1 without bias, cublasSgemv avoids GEMM overhead. Any FP32 bias
  // uses the cuBLASLt epilogue instead of pre-filling the output and relying
  // on Sgemv beta=1, whose rounding differs by up to 1 ULP from PyTorch's
  // addmm output for the same shape.
  const bool use_sgemv = bs == 1 && dtype == DataType::kFLOAT32 && !bias;
  const float beta = bias ? 1.0f : 0.0f;
  const bool use_lt_bias = bias && dtype == DataType::kFLOAT32;
  if (bias) {
    CHECK_EQ(bias->Dims().size(), 1);
    CHECK_EQ(bias->Dims()[0], out_features);
    if (!use_lt_bias) {
      int threads_per_block = 256;
      int num_blocks =
          (bs * out_features + threads_per_block - 1) / threads_per_block;

      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          dtype,
          [=]<typename T>() {
            BiasCopyKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                static_cast<T *>(output->DataPtr()),
                static_cast<const T *>(bias->DataPtr()), bs, out_features);
          },
          "CUDA LinearForward");
    }
  }
  // In the no-bias path, beta=0 makes cuBLAS fully overwrite output; no Fill is
  // needed.

  // When bs==1, fp32, and bias-free, use cublasSgemv (more efficient than GEMM
  // for matrix-vector). cublasSgemv does not support bf16, so bf16 falls
  // through to Gemm.
  if (use_sgemv) {
    SgemvCuda(
        device,
        SgemvParams{
            .trans = transpose ? GemmTranspose::kTranspose
                               : GemmTranspose::kNoTranspose,
            .m = static_cast<int>(transpose ? in_features : out_features),
            .n = static_cast<int>(transpose ? out_features : in_features),
            .A = static_cast<const float *>(weight->DataPtr()),
            .lda = static_cast<int>(transpose ? in_features : out_features),
            .x = static_cast<const float *>(input->DataPtr()),
            .y = static_cast<float *>(output->DataPtr()),
            .alpha = 1.0f,
            .beta = beta,
        });
  } else if (use_lt_bias) {
    GemmAndBiasLt(
        device,
        transpose ? GemmTranspose::kTranspose : GemmTranspose::kNoTranspose,
        static_cast<int>(out_features), static_cast<int>(bs),
        static_cast<int>(in_features), weight->DataPtr(),
        static_cast<int>(transpose ? in_features : out_features),
        input->DataPtr(), static_cast<int>(in_features), bias->DataPtr(),
        output->DataPtr(), static_cast<int>(out_features), cuda_stream);
  } else {
    // cuBLAS is colmun-major
    // - if a is transposed:
    // weight is [out_features, in_features] here
    // output = input * weight.T --> output.T = weight * input.T
    // C = output.T[out_features, bs]
    // A = weight.T[in_features, out_features]
    // B = input.T[in_features, bs]
    //
    // - if a is not transposed:
    // output = input * weight --> output.T =  weight.T * input.T
    // C = output.T[out_features, bs]
    // A = weight.T[out_features, in_features]
    // B = input.T[in_features, bs]
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        GemmParams{
            .trans_a = transpose ? GemmTranspose::kTranspose
                                 : GemmTranspose::kNoTranspose,
            .trans_b = GemmTranspose::kNoTranspose,
            .m = static_cast<int>(out_features),
            .n = static_cast<int>(bs),
            .k = static_cast<int>(in_features),
            .A = weight->DataPtr(),
            .lda = static_cast<int>(transpose ? in_features : out_features),
            .B = input->DataPtr(),
            .ldb = static_cast<int>(in_features),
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
                                 int64_t num_cols) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t col = blockIdx.x;
  float sum = 0.0f;

  for (int64_t row = threadIdx.x; row < num_rows; row += blockDim.x) {
    sum += common::cuda::Cast<float>(input[row * num_cols + col]);
  }

  float reduced = BlockReduce(temp_storage).Sum(sum);

  if (threadIdx.x == 0) {
    output[col] = common::cuda::Cast<TOut>(reduced);
  }
}

// PyTorch's CUDA sum over dim 0 reduces each output with vt0=4 independent
// accumulators over the row index (stride 1 in the reduction iterator), then
// combines accumulators left-to-right. Matching that order keeps Linear bias
// gradients bitwise-aligned with the PyTorch CUDA reference.
__global__ void ReduceRowsPyTorchKernel(const float *__restrict__ input,
                                        float *__restrict__ output,
                                        int64_t num_rows, int64_t num_cols) {
  const int64_t col =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= num_cols) {
    return;
  }
  const float *col_ptr = input + col;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int64_t idx = 0;
  while (idx + 3 < num_rows) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[i] += col_ptr[(idx + i) * num_cols];
    }
    idx += 4;
  }
  for (int i = 0; i < 4 && idx < num_rows; ++i, ++idx) {
    acc[i] += col_ptr[idx * num_cols];
  }
  float total = acc[0];
  total += acc[1];
  total += acc[2];
  total += acc[3];
  output[col] = total;
}

std::shared_ptr<Tensor> LinearBackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features,
    const std::vector<int64_t> &input_dims) {
  CHECK_GE(input_dims.size(), 2);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     1, std::multiplies<int64_t>{});

  auto compute_dtype = weight->Dtype();
  auto grad_output_dtype = grad_output->Dtype();

  auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));

  // FIXME(cx): output dtype promotion is a temporary hack; revisit when
  // autograd/autocast is fixed.
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  // No Fill(0) needed: cuBLAS beta=0.0f fully overwrites output.
  auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype,
                                             grad_output->GetDevice());

  // When bs==1 and fp32, use cublasSgemv (more efficient than GEMM for
  // matrix-vector). cublasSgemv does not support bf16, so bf16 falls through to
  // Gemm.
  if (bs == 1 && compute_dtype == DataType::kFLOAT32) {
    SgemvCuda(
        grad_output->GetDevice(),
        SgemvParams{
            .trans = transpose ? GemmTranspose::kNoTranspose
                               : GemmTranspose::kTranspose,
            .m = static_cast<int>(transpose ? in_features : out_features),
            .n = static_cast<int>(transpose ? out_features : in_features),
            .A = static_cast<const float *>(weight->DataPtr()),
            .lda = static_cast<int>(transpose ? in_features : out_features),
            .x = static_cast<const float *>(grad_output_promoted->DataPtr()),
            .y = static_cast<float *>(grad_input->DataPtr()),
            .alpha = 1.0f,
            .beta = 0.0f,
        });
  } else {
    // - if transpose:
    // weight is [out_features, in_features] here
    // d_input = d_output * weight --> d_input.T = weight.T * d_output.T
    // C = d_input.T[in_features, bs]
    // A = weight.T[in_features, out_features]
    // B = d_output.T[out_features, bs]
    //
    // - if not transpose:
    // weight is [in_features, out_features] here
    // d_input = d_output * weight.T --> d_input.T = weight * d_output.T
    // C = d_input.T[in_features, bs]
    // A = weight.T[out_features, in_features]
    // B = d_output.T[out_features, bs]
    Dispatcher::Instance().Call<void>(
        {grad_output->GetDevice().type(), "Gemm"}, grad_output->GetDevice(),
        GemmParams{
            .trans_a = transpose ? GemmTranspose::kNoTranspose
                                 : GemmTranspose::kTranspose,
            .trans_b = GemmTranspose::kNoTranspose,
            .m = static_cast<int>(in_features),
            .n = static_cast<int>(bs),
            .k = static_cast<int>(out_features),
            .A = weight->DataPtr(),
            .lda = static_cast<int>(transpose ? in_features : out_features),
            .B = grad_output_promoted->DataPtr(),
            .ldb = static_cast<int>(out_features),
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

std::shared_ptr<Tensor> LinearBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features) {
  const auto &grad_output_dims = grad_output->Dims();
  CHECK_GE(grad_output_dims.size(), 2);
  const int64_t bs =
      std::accumulate(grad_output_dims.rbegin() + 1, grad_output_dims.rend(), 1,
                      std::multiplies<int64_t>{});

  auto compute_dtype = input->Dtype();
  auto grad_output_dtype = grad_output->Dtype();
  auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));

  // FIXME(cx): output dtype promotion is a temporary hack; revisit when
  // autograd/autocast is fixed.
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  const std::vector<int64_t> weight_dims =
      transpose ? std::vector<int64_t>{out_features, in_features}
                : std::vector<int64_t>{in_features, out_features};
  // No Fill(0) needed: cuBLAS beta=0.0f fully overwrites output.
  auto grad_weight = std::make_shared<Tensor>(weight_dims, output_dtype,
                                              grad_output->GetDevice());

  // - if transpose:
  // d_weight = d_output.T * input --> d_weight.T = input.T * d_output
  // C = d_weight.T[in_features, out_features]
  // A = input.T[in_features, bs]
  // B = d_output.T[out_features, bs]
  //
  // - if not transpose:
  // d_weight = input.T * d_output --> d_weight.T = d_output.T * input
  // C = d_weight.T[out_features, in_features]
  // A = d_output.T[out_features, bs]
  // B = input.T[in_features, bs]
  const void *a =
      transpose ? input->DataPtr() : grad_output_promoted->DataPtr();
  const void *b =
      transpose ? grad_output_promoted->DataPtr() : input->DataPtr();
  const int lda = static_cast<int>(transpose ? in_features : out_features);
  const int ldb = static_cast<int>(transpose ? out_features : in_features);

  Dispatcher::Instance().Call<void>(
      {grad_output->GetDevice().type(), "Gemm"}, grad_output->GetDevice(),
      GemmParams{
          .trans_a = GemmTranspose::kNoTranspose,
          .trans_b = GemmTranspose::kTranspose,
          .m = static_cast<int>(transpose ? in_features : out_features),
          .n = static_cast<int>(transpose ? out_features : in_features),
          .k = static_cast<int>(bs),
          .A = a,
          .lda = lda,
          .B = b,
          .ldb = ldb,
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
  // FIXME(cx): output dtype promotion is a temporary hack; revisit when
  // autograd/autocast is fixed.
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  auto grad_bias =
      std::make_shared<Tensor>(std::vector<int64_t>{out_features}, output_dtype,
                               grad_output->GetDevice());

  auto device = grad_output->GetDevice();
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  // d_bias = \sum_i(i=0, bs-1) d_output[i]
  // TODO(dcj): use thrust::fill or reduce kernel do this
  constexpr int BLOCK_SIZE = 256;
  switch (compute_dtype) {
    DISPATCH_CASE(
        WRAP({
          if (bs <= 1024) {
            ReduceRowsPyTorchKernel<<<(out_features + 127) / 128, 128, 0,
                                      cuda_stream>>>(
                static_cast<const float *>(grad_output->DataPtr()),
                static_cast<float *>(grad_bias->DataPtr()), bs, out_features);
          } else {
            ReduceRowsKernel<BLOCK_SIZE>
                <<<out_features, BLOCK_SIZE, 0, cuda_stream>>>(
                    static_cast<const float *>(grad_output->DataPtr()),
                    static_cast<float *>(grad_bias->DataPtr()), bs,
                    out_features);
          }
        }),
        DataType::kFLOAT32)
    DISPATCH_CASE(
        WRAP({
          ReduceRowsKernel<BLOCK_SIZE>
              <<<out_features, BLOCK_SIZE, 0, cuda_stream>>>(
                  static_cast<const nv_bfloat16 *>(grad_output->DataPtr()),
                  static_cast<float *>(grad_bias->DataPtr()), bs, out_features);
        }),
        DataType::kBFLOAT16)
  }

  return grad_bias;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_LINEAR_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_LINEAR_KERNEL(LinearForward)
REGISTER_CUDA_LINEAR_KERNEL(LinearBackwardInput)
REGISTER_CUDA_LINEAR_KERNEL(LinearBackwardWeight)
REGISTER_CUDA_LINEAR_KERNEL(LinearBackwardBias)

#undef REGISTER_CUDA_LINEAR_KERNEL
