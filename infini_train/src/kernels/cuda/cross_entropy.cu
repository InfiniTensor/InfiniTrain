#include <cmath>
#include <limits>
#include <memory>
#include <numeric>

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/cub_compat.cuh"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/launch.h"
#ifdef INFINI_TRAIN_TEST_CUDA_LAUNCH
#include "infini_train/src/kernels/cuda/common/launch_trace.h"
#endif
#include "infini_train/src/kernels/cuda/common/stride.cuh"

namespace infini_train::kernels::cuda {
namespace {
constexpr float kNegativeInfinity = -std::numeric_limits<float>::infinity();

template <typename TargetType>
__global__ void CheckLabelsKernel(const TargetType *labels,
                                  CrossEntropyShape shape, int *invalid) {
  const auto row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row < shape.rows && !ValidCrossEntropyLabel(labels[row], shape.classes))
    atomicExch(invalid, 1);
}

// A forward call reports its labels before this backward runs, and the
// backward kernel only compares the label, so it needs no second pass.
struct ValidatedLabels {
  std::weak_ptr<const Tensor> labels;
  uint64_t version = 0;
  int classes = 0;
};
thread_local ValidatedLabels validated;

bool AlreadyValidated(const std::shared_ptr<Tensor> &labels, int classes) {
  const auto cached = validated.labels.lock();
  return cached && cached == labels && validated.version == labels->Version() &&
         validated.classes == classes;
}

template <typename TargetType>
void CheckLabels(const TargetType *labels, CrossEntropyShape shape,
                 Device device, cudaStream_t stream) {
  Tensor status({}, DataType::kINT32, device);
  auto *flag = static_cast<int *>(status.DataPtr());
  int invalid = 0;
  CHECK_EQ(cudaMemsetAsync(flag, 0, sizeof(invalid), stream), cudaSuccess);
  const int blocks = 1 + (shape.rows - 1) / kCrossEntropyThreads;
  CheckLabelsKernel<<<blocks, kCrossEntropyThreads, 0, stream>>>(labels, shape,
                                                                 flag);
  CHECK_EQ(cudaGetLastError(), cudaSuccess);
  CHECK_EQ(cudaMemcpyAsync(&invalid, flag, sizeof(invalid),
                           cudaMemcpyDeviceToHost, stream),
           cudaSuccess);
  CHECK_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  CHECK_EQ(invalid, 0) << "Cross entropy label out of range [0, "
                       << shape.classes << ")";
}
}  // namespace

template <size_t BLOCK_SIZE, typename TargetType, typename InputType>
__global__ void CrossEntropyForwardKernel(
    const InputType *__restrict__ input_ptr,
    const TargetType *__restrict__ target_ptr, InputType *__restrict__ loss_ptr,
    int bs, int num_classes
#ifdef INFINI_TRAIN_TEST_CUDA_LAUNCH
    ,
    size_t *probe = nullptr
#endif
) {
  __shared__ struct {
    float max_logit;
    float sum_exp;
    TargetType target_class;
    bool valid;
    typename cub::BlockReduce<float, BLOCK_SIZE>::TempStorage reduce;
  } shared;

  const int sample_idx = blockIdx.x;
  if (sample_idx >= bs) {
    return;
  }

  const int tid = threadIdx.x;
  const size_t base = static_cast<size_t>(sample_idx) * num_classes;
#ifdef INFINI_TRAIN_TEST_CUDA_LAUNCH
  if (probe) {
    if (sample_idx == bs - 1 && tid == 0) *probe = base;
    return;
  }
#endif

  if (tid == 0) {
    shared.target_class = target_ptr[sample_idx];
    shared.valid = ValidCrossEntropyLabel(shared.target_class, num_classes);
    // Every offending block stores the same value into the trailing slot.
    if (!shared.valid) loss_ptr[bs] = common::cuda::Cast<InputType>(1.0f);
  }
  __syncthreads();

  // calculate the max
  float thread_max = kNegativeInfinity;
  for (int i = tid; i < num_classes; i += BLOCK_SIZE) {
    thread_max =
        fmaxf(thread_max, common::cuda::Cast<float>(input_ptr[base + i]));
  }
  const float block_max = cub::BlockReduce<float, BLOCK_SIZE>(shared.reduce)
                              .Reduce(thread_max, CubMaxOp());
  if (tid == 0) {
    shared.max_logit = block_max;
  }
  __syncthreads();

  // calculate the sum of exponents
  float thread_sum = 0.0f;
  for (int i = tid; i < num_classes; i += BLOCK_SIZE) {
    thread_sum +=
        expf(common::cuda::Cast<float>(input_ptr[base + i]) - shared.max_logit);
  }
  const float block_sum =
      cub::BlockReduce<float, BLOCK_SIZE>(shared.reduce).Sum(thread_sum);
  if (tid == 0) {
    shared.sum_exp = block_sum;
  }
  __syncthreads();

  // calculate the loss
  if (tid == 0) {
    // An out of range label is reported by the host; never index a row with it.
    float target_val = 0.0f;
    if (shared.valid) {
      const size_t column = common::cuda::Cast<size_t>(shared.target_class);
      target_val = common::cuda::Cast<float>(input_ptr[base + column]) -
                   shared.max_logit;
    }
    loss_ptr[sample_idx] = logf(shared.sum_exp) - target_val;
  }
}

#ifdef INFINI_TRAIN_TEST_CUDA_LAUNCH
size_t ProbeCrossEntropyOffset(int row, int classes) {
  size_t *probe = nullptr;
  size_t offset = 0;
  CHECK_EQ(cudaMalloc(&probe, sizeof(offset)), cudaSuccess);
  CrossEntropyForwardKernel<kCrossEntropyThreads, int64_t, float>
      <<<row + 1, kCrossEntropyThreads>>>(nullptr, nullptr, nullptr, row + 1,
                                          classes, probe);
  CHECK_EQ(cudaMemcpy(&offset, probe, sizeof(offset), cudaMemcpyDeviceToHost),
           cudaSuccess);
  CHECK_EQ(cudaFree(probe), cudaSuccess);
  return offset;
}
#endif

std::shared_ptr<Tensor> CrossEntropyForward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &target) {
  const auto shape = CheckedCrossEntropyShape(*input, *target);
  const auto labels = stride::Prepare(target);
  const int bs = shape.rows;
  const int num_classes = shape.classes;

  // One trailing slot carries an invalid label back with the losses.
  auto batched_output = std::make_shared<Tensor>(
      std::vector<int64_t>{bs + 1}, input->Dtype(), input->GetDevice());

  constexpr int threads_per_block = kCrossEntropyThreads;
  int num_blocks = bs;

  auto device = target->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  return core::cuda::DispatchCudaFunc<
      DataTypeList<DataType::kUINT8, DataType::kINT64>,
      DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {target->Dtype(), input->Dtype()},
      [=]<typename Ttarget, typename Tinput>() {
        const Ttarget *target_ptr =
            static_cast<const Ttarget *>(labels->DataPtr());
        CHECK_EQ(cudaMemsetAsync(
                     static_cast<Tinput *>(batched_output->DataPtr()) + bs, 0,
                     sizeof(Tinput), cuda_stream),
                 cudaSuccess);
        const Tinput *input_ptr = static_cast<const Tinput *>(input->DataPtr());
        Tinput *batched_loss_ptr =
            static_cast<Tinput *>(batched_output->DataPtr());
        // FIXME(dcj): Replace the host FP64 accumulation below with a GPU FP32
        // hierarchical reduction to remove the D2H/H2D transfers and host
        // synchronization.
        CrossEntropyForwardKernel<threads_per_block, Ttarget, Tinput>
            <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                input_ptr, target_ptr, batched_loss_ptr, bs, num_classes);

        // The flag rides along with the losses, so reporting costs no copy.
        auto loss_cpu = batched_output->To(Device());
        const auto *reported = static_cast<const Tinput *>(loss_cpu.DataPtr());
        CHECK_EQ(common::cuda::Cast<float>(reported[bs]), 0.0f)
            << "Cross entropy label out of range [0, " << num_classes << ")";
        validated = {labels, labels->Version(), num_classes};
        auto loss = std::make_shared<Tensor>(std::vector<int64_t>{},
                                             input->Dtype(), Device());
        auto loss_cpu_typed_ptr =
            static_cast<const Tinput *>(loss_cpu.DataPtr());
        const double loss_sum = std::accumulate(
            loss_cpu_typed_ptr, loss_cpu_typed_ptr + bs, 0.0,
            [](double acc, const Tinput &val) {
              return acc + static_cast<double>(common::cuda::Cast<float>(val));
            });
        const float loss_mean =
            static_cast<float>(loss_sum / static_cast<double>(bs));
        static_cast<Tinput *>(loss->DataPtr())[0] = loss_mean;

        return std::make_shared<Tensor>(loss->To(input->GetDevice()));
      },
      "CUDA CrossEntropyForward");
}

template <size_t BLOCK_SIZE, typename TargetType, typename InputType>
__global__ void CrossEntropyBackwardKernel(
    const InputType *__restrict__ input_ptr,
    InputType *__restrict__ input_grad_ptr,
    const TargetType *__restrict__ target_ptr,
    const InputType *__restrict__ output_grad_ptr, int bs, int num_classes,
    StrideLayout layout, size_t class_stride) {
  __shared__ struct {
    float max_logit;
    float sum_exp;
    int target_class;
    typename cub::BlockReduce<float, BLOCK_SIZE>::TempStorage reduce;
  } shared;

  const int tid = threadIdx.x;
  const int idx = blockIdx.x;

  if (idx >= bs) {
    return;
  }

  const size_t idx_base = static_cast<size_t>(idx) * num_classes;
  const auto *row = input_ptr + layout.Offset(idx_base);

  if (tid == 0) {
    shared.target_class = static_cast<int>(target_ptr[idx]);
  }
  __syncthreads();

  // calculate the max
  float thread_max = kNegativeInfinity;
  for (int i = tid; i < num_classes; i += BLOCK_SIZE) {
    thread_max =
        fmaxf(thread_max, common::cuda::Cast<float>(row[i * class_stride]));
  }
  const float block_max = cub::BlockReduce<float, BLOCK_SIZE>(shared.reduce)
                              .Reduce(thread_max, CubMaxOp());
  if (tid == 0) {
    shared.max_logit = block_max;
  }
  __syncthreads();

  // calculate the sum
  float thread_sum = 0.0f;
  for (int i = tid; i < num_classes; i += BLOCK_SIZE) {
    thread_sum += expf(common::cuda::Cast<float>(row[i * class_stride]) -
                       shared.max_logit);
  }

  const float block_sum =
      cub::BlockReduce<float, BLOCK_SIZE>(shared.reduce).Sum(thread_sum);
  if (tid == 0) {
    shared.sum_exp = block_sum;
  }
  __syncthreads();

  // calculate the gradient
  const float inv_bs = 1.0f / bs;
  const float scale = 1.0f / shared.sum_exp;
  const int target = shared.target_class;

  for (int i = tid; i < num_classes; i += BLOCK_SIZE) {
    const size_t global_idx = idx_base + i;
    const float exp_val = expf(
        common::cuda::Cast<float>(row[i * class_stride]) - shared.max_logit);
    input_grad_ptr[global_idx] = common::cuda::Cast<InputType>(
        (exp_val * scale - (i == target)) * inv_bs *
        common::cuda::Cast<float>(output_grad_ptr[0]));
  }
}

std::shared_ptr<Tensor> CrossEntropyBackward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &target,
    const std::shared_ptr<Tensor> &grad_output) {
  const auto shape =
      CheckedCrossEntropyShape(*input, *target, grad_output.get());
  const int bs = shape.rows;
  const int num_classes = shape.classes;

  auto input_casted =
      input->Dtype() == grad_output->Dtype()
          ? input
          : std::make_shared<Tensor>(input->To(grad_output->Dtype()));
  // A strided class axis makes every row read uncoalesced; one tiled packing
  // copy is cheaper than reading the logits in place.
  if (input->Dims().size() > 8 || input_casted->Strides().back() != 1)
    input_casted = stride::Prepare(input_casted);
  const auto layout = LayoutOf(input_casted);
  const auto class_stride = input_casted->Strides().back();
  const auto labels = stride::Prepare(target);

  auto grad_input = std::make_shared<Tensor>(
      input_casted->Dims(), input_casted->Dtype(), grad_output->GetDevice());

  constexpr int threads_per_block = kCrossEntropyThreads;
  int num_blocks = bs;

  auto device = target->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<DataTypeList<DataType::kUINT8, DataType::kINT64>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {target->Dtype(), input_casted->Dtype()},
      [=]<typename Ttarget, typename Tinput>() {
        // One sample block writes all of its num_classes gradient elements; no
        // Fill is needed.
        const Tinput *output_grad_ptr =
            static_cast<const Tinput *>(grad_output->DataPtr());
        const Ttarget *target_ptr =
            static_cast<const Ttarget *>(labels->DataPtr());
        if (!AlreadyValidated(labels, num_classes))
          CheckLabels(target_ptr, shape, device, cuda_stream);
        const Tinput *input_ptr =
            static_cast<const Tinput *>(input_casted->DataPtr());
        Tinput *input_grad_ptr = static_cast<Tinput *>(grad_input->DataPtr());

        CrossEntropyBackwardKernel<threads_per_block, Ttarget, Tinput>
            <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                input_ptr, input_grad_ptr, target_ptr, output_grad_ptr, bs,
                num_classes, layout, class_stride);
      },
      "CUDA CrossEntropyBackward");

  return {grad_input};
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CROSS_ENTROPY_KERNEL(kernel_name)                 \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyForward)
REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyBackward)
REGISTER_STRIDE_AWARE(infini_train::Device::DeviceType::kCUDA,
                      CrossEntropyBackward)

#undef REGISTER_CUDA_CROSS_ENTROPY_KERNEL
