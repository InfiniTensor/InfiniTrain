#include "infini_train/include/nn/modules/vision.h"

#include <stddef.h>
#include <stdint.h>

#include <atomic>
#include <cmath>
#include <memory>
#include <ostream>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/vision.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {

namespace {
int64_t PairFirst(const std::tuple<int64_t, int64_t> &t) {
  return std::get<0>(t);
}
int64_t PairSecond(const std::tuple<int64_t, int64_t> &t) {
  return std::get<1>(t);
}

// Deterministic, OMP_NUM_THREADS-independent uniform initialisation that gives
// every Conv2d layer an uncorrelated stream instead of reusing the same
// per-thread OpenMP seed across layers.
void FillUniformDeterministic(const std::shared_ptr<Tensor> &tensor, float low,
                              float high) {
  static std::atomic<uint32_t> next_seed{42};
  std::mt19937 gen(next_seed.fetch_add(1, std::memory_order_relaxed));
  std::uniform_real_distribution<float> dist(low, high);

  const auto numel = tensor->NumElements();
  auto host =
      std::make_shared<Tensor>(tensor->Dims(), DataType::kFLOAT32, Device());
  auto *dst = static_cast<float *>(host->DataPtr());
  for (size_t i = 0; i < numel; ++i) {
    dst[i] = dist(gen);
  }
  tensor->CopyFrom(*host);
}
}  // namespace

std::vector<std::shared_ptr<Tensor>> ReLU::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  return std::make_shared<autograd::ReLU>()->Apply(input_tensors);
}

std::vector<std::shared_ptr<Tensor>> ReLU6::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  return std::make_shared<autograd::ReLU6>()->Apply(input_tensors);
}

std::vector<std::shared_ptr<Tensor>> Flatten::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  return {input_tensors[0]->Flatten(start_dim_, end_dim_)};
}

MaxPool2d::MaxPool2d(std::tuple<int64_t, int64_t> kernel_size,
                     std::tuple<int64_t, int64_t> stride,
                     std::tuple<int64_t, int64_t> padding, bool ceil_mode)
    : CloneableModule(kType),
      kernel_h_(PairFirst(kernel_size)),
      kernel_w_(PairSecond(kernel_size)),
      stride_h_(PairFirst(stride)),
      stride_w_(PairSecond(stride)),
      pad_h_(PairFirst(padding)),
      pad_w_(PairSecond(padding)),
      ceil_mode_(ceil_mode) {
  // PyTorch: stride defaults to kernel_size; padding must not exceed half.
  if (stride_h_ == 0 && stride_w_ == 0) {
    stride_h_ = kernel_h_;
    stride_w_ = kernel_w_;
  }
  CHECK_LE(pad_h_, kernel_h_ / 2) << "padding must be at most half of kernel";
  CHECK_LE(pad_w_, kernel_w_ / 2) << "padding must be at most half of kernel";
  CHECK(!ceil_mode_) << "MaxPool2d ceil_mode is not supported";
}

MaxPool2d::MaxPool2d(int64_t kernel_size, int64_t stride, int64_t padding,
                     bool ceil_mode)
    : MaxPool2d({kernel_size, kernel_size}, {stride, stride},
                {padding, padding}, ceil_mode) {}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  return std::make_shared<autograd::MaxPool2d>(kernel_h_, kernel_w_, stride_h_,
                                               stride_w_, pad_h_, pad_w_)
      ->Apply(input_tensors);
}

int64_t MaxPool2d::kernel_h() const { return kernel_h_; }
int64_t MaxPool2d::kernel_w() const { return kernel_w_; }

AdaptiveAvgPool2d::AdaptiveAvgPool2d(std::tuple<int64_t, int64_t> output_size)
    : CloneableModule(kType),
      output_h_(PairFirst(output_size)),
      output_w_(PairSecond(output_size)) {
  CHECK_GT(output_h_, 0);
  CHECK_GT(output_w_, 0);
}

AdaptiveAvgPool2d::AdaptiveAvgPool2d(int64_t output_size)
    : AdaptiveAvgPool2d({output_size, output_size}) {}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  return std::make_shared<autograd::AdaptiveAvgPool2d>(output_h_, output_w_)
      ->Apply(input_tensors);
}

Conv2d::Conv2d(int64_t in_channels, int64_t out_channels,
               std::tuple<int64_t, int64_t> kernel_size,
               std::tuple<int64_t, int64_t> stride,
               std::tuple<int64_t, int64_t> padding,
               std::tuple<int64_t, int64_t> dilation, bool bias, int64_t groups,
               Device device)
    : CloneableModule(kType),
      in_channels_(in_channels),
      out_channels_(out_channels),
      kernel_h_(PairFirst(kernel_size)),
      kernel_w_(PairSecond(kernel_size)),
      stride_h_(PairFirst(stride)),
      stride_w_(PairSecond(stride)),
      pad_h_(PairFirst(padding)),
      pad_w_(PairSecond(padding)),
      dilation_h_(PairFirst(dilation)),
      dilation_w_(PairSecond(dilation)),
      groups_(groups),
      bias_(bias) {
  device_ = device;
  CHECK_GT(in_channels_, 0);
  CHECK_GT(out_channels_, 0);
  CHECK_GT(kernel_h_, 0);
  CHECK_GT(kernel_w_, 0);
  CHECK_GT(stride_h_, 0);
  CHECK_GT(stride_w_, 0);
  CHECK_GE(pad_h_, 0);
  CHECK_GE(pad_w_, 0);
  CHECK_GT(groups_, 0);
  CHECK_EQ(in_channels_ % groups_, 0)
      << "in_channels must be divisible by groups";
  CHECK_EQ(out_channels_ % groups_, 0)
      << "out_channels must be divisible by groups";
  CHECK_EQ(dilation_h_, 1) << "Conv2d dilation must be 1";
  CHECK_EQ(dilation_w_, 1) << "Conv2d dilation must be 1";

  // Parameters are leaves of the autograd graph, exactly like nn::Linear.
  parameters_[kParamWeightName] =
      std::make_shared<Tensor>(
          std::vector<int64_t>{out_channels_, in_channels_ / groups_, kernel_h_,
                               kernel_w_},
          DataType::kFLOAT32, device_)
          ->RequiresGrad();
  if (bias_) {
    parameters_[kParamBiasName] =
        std::make_shared<Tensor>(std::vector<int64_t>{out_channels_},
                                 DataType::kFLOAT32, device_)
            ->RequiresGrad();
  }
  ResetParameters();
}

Conv2d::Conv2d(int64_t in_channels, int64_t out_channels, int64_t kernel_size,
               int64_t stride, int64_t padding, int64_t dilation, bool bias,
               int64_t groups, Device device)
    : Conv2d(in_channels, out_channels, {kernel_size, kernel_size},
             {stride, stride}, {padding, padding}, {dilation, dilation}, bias,
             groups, device) {}

void Conv2d::ResetParameters() {
  // Same initialisation distribution as torch.nn.Conv2d.reset_parameters():
  // KaimingUniform(a = sqrt(5)) gives U(-1/sqrt(fan_in), 1/sqrt(fan_in)).
  const auto fan_in =
      init::CalculateFanInAndFanOut(parameters_[kParamWeightName]).first;
  CHECK_GT(fan_in, 0);
  const float bound = 1.0f / std::sqrt(static_cast<float>(fan_in));
  FillUniformDeterministic(parameters_[kParamWeightName], -bound, bound);
  if (bias_) {
    FillUniformDeterministic(parameters_[kParamBiasName], -bound, bound);
  }
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  std::vector<std::shared_ptr<Tensor>> inputs = input_tensors;
  inputs.push_back(parameters_.at(kParamWeightName));
  if (bias_) {
    inputs.push_back(parameters_.at(kParamBiasName));
  }
  return std::make_shared<autograd::Conv2d>(stride_h_, stride_w_, pad_h_,
                                            pad_w_, dilation_h_, dilation_w_,
                                            groups_)
      ->Apply(inputs);
}

bool Conv2d::has_bias() const { return bias_; }
int64_t Conv2d::in_channels() const { return in_channels_; }
int64_t Conv2d::out_channels() const { return out_channels_; }

BatchNorm2d::BatchNorm2d(int64_t num_features, float eps, float momentum,
                         bool affine, bool track_running_stats, Device device)
    : CloneableModule(kType),
      num_features_(num_features),
      eps_(eps),
      momentum_(momentum),
      affine_(affine),
      track_running_stats_(track_running_stats) {
  device_ = device;
  CHECK_GT(num_features_, 0);

  if (affine_) {
    parameters_[kParamWeightName] =
        std::make_shared<Tensor>(std::vector<int64_t>{num_features_},
                                 DataType::kFLOAT32, device_)
            ->RequiresGrad();
    parameters_[kParamBiasName] =
        std::make_shared<Tensor>(std::vector<int64_t>{num_features_},
                                 DataType::kFLOAT32, device_)
            ->RequiresGrad();
  }
  if (track_running_stats_) {
    // Buffers follow .To(device)/.To(dtype) and are saved in checkpoints, but
    // are never handed to the optimizer.
    RegisterBuffer(kBufferRunningMeanName,
                   std::make_shared<Tensor>(std::vector<int64_t>{num_features_},
                                            DataType::kFLOAT32, device_));
    RegisterBuffer(kBufferRunningVarName,
                   std::make_shared<Tensor>(std::vector<int64_t>{num_features_},
                                            DataType::kFLOAT32, device_));
    RegisterBuffer(kBufferNumBatchesName,
                   std::make_shared<Tensor>(std::vector<int64_t>{1},
                                            DataType::kINT64, device_));
  }
  ResetParameters();
}

void BatchNorm2d::ResetParameters() {
  if (affine_) {
    init::Ones(parameters_[kParamWeightName]);
    init::Zeros(parameters_[kParamBiasName]);
  }
  if (track_running_stats_) {
    init::Zeros(buffers_.at(kBufferRunningMeanName));
    init::Ones(buffers_.at(kBufferRunningVarName));
    auto host = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                         DataType::kINT64, Device());
    *static_cast<int64_t *>(host->DataPtr()) = 0;
    buffers_.at(kBufferNumBatchesName)->CopyFrom(*host);
    pending_batches_tracked_ = 0;
  }
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  CHECK_EQ(input_tensors[0]->Dims().size(), 4);
  CHECK_EQ(input_tensors[0]->Dims()[1], num_features_)
      << "BatchNorm2d channel mismatch";
  std::vector<std::shared_ptr<Tensor>> inputs = input_tensors;
  inputs.push_back(affine_ ? parameters_.at(kParamWeightName) : nullptr);
  inputs.push_back(affine_ ? parameters_.at(kParamBiasName) : nullptr);
  inputs.push_back(track_running_stats_ ? buffers_.at(kBufferRunningMeanName)
                                        : nullptr);
  inputs.push_back(track_running_stats_ ? buffers_.at(kBufferRunningVarName)
                                        : nullptr);

  // Running statistics are only meaningful while training. In eval mode the
  // module always uses the stored running statistics.
  const bool use_batch_stats = training_ || !track_running_stats_;
  auto outputs =
      std::make_shared<autograd::BatchNorm2d>(use_batch_stats, momentum_, eps_)
          ->Apply(inputs);

  // Host-side bookkeeping only; writing the device buffer here would force a
  // synchronisation on every step.
  if (track_running_stats_ && training_) {
    ++pending_batches_tracked_;
  }
  return {outputs[0]};
}

void BatchNorm2d::FlushNumBatchesTracked() const {
  if (!track_running_stats_ || pending_batches_tracked_ == 0) {
    return;
  }
  const auto &buf = buffers_.at(kBufferNumBatchesName);
  CHECK(buf->Dtype() == DataType::kINT64 && buf->NumElements() == 1);
  auto host = std::make_shared<Tensor>(buf->To(Device()));
  *static_cast<int64_t *>(host->DataPtr()) += pending_batches_tracked_;
  buf->CopyFrom(*host);
  pending_batches_tracked_ = 0;
}

const std::shared_ptr<Tensor> &BatchNorm2d::buffer(
    const std::string &name) const {
  if (name == kBufferNumBatchesName) {
    FlushNumBatchesTracked();
  }
  return Module::buffer(name);
}

ShardedStateDict BatchNorm2d::BuildShardedStateDict(
    const ShardedStateDictBuildContext &context) const {
  FlushNumBatchesTracked();
  return Module::BuildShardedStateDict(context);
}

int64_t BatchNorm2d::num_features() const { return num_features_; }
float BatchNorm2d::eps() const { return eps_; }
float BatchNorm2d::momentum() const { return momentum_; }

}  // namespace infini_train::nn
