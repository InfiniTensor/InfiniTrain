#include "infini_train/include/nn/modules/vision.h"

#include <cmath>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/vision.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {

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

Conv2d::Conv2d(int64_t in_channels, int64_t out_channels, int64_t kernel_h,
               int64_t kernel_w, int64_t stride_h, int64_t stride_w,
               int64_t pad_h, int64_t pad_w, int64_t groups, bool bias,
               Device device)
    : CloneableModule(kType),
      in_channels_(in_channels),
      out_channels_(out_channels),
      kernel_h_(kernel_h),
      kernel_w_(kernel_w),
      stride_h_(stride_h),
      stride_w_(stride_w),
      pad_h_(pad_h),
      pad_w_(pad_w),
      groups_(groups),
      bias_(bias) {
  CHECK_GT(groups_, 0);
  CHECK_EQ(in_channels_ % groups_, 0);
  CHECK_EQ(out_channels_ % groups_, 0);
  device_ = device;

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

void Conv2d::ResetParameters() {
  const int64_t fan_in = (in_channels_ / groups_) * kernel_h_ * kernel_w_;
  const float bound = fan_in > 0 ? 1.0f / std::sqrt(static_cast<float>(fan_in))
                                 : 0.0f;
  init::Uniform(parameters_[kParamWeightName], -bound, bound);
  if (bias_) {
    init::Uniform(parameters_[kParamBiasName], -bound, bound);
  }
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  auto fn = std::make_shared<autograd::Conv2d>(stride_h_, stride_w_, pad_h_,
                                               pad_w_, groups_, bias_);
  if (bias_) {
    return fn->Apply({input_tensors[0], parameters_[kParamWeightName],
                      parameters_[kParamBiasName]});
  }
  return fn->Apply({input_tensors[0], parameters_[kParamWeightName]});
}

BatchNorm2d::BatchNorm2d(int64_t num_features, float eps, float momentum,
                         Device device)
    : CloneableModule(kType),
      num_features_(num_features),
      eps_(eps),
      momentum_(momentum) {
  device_ = device;
  parameters_[kParamWeightName] =
      std::make_shared<Tensor>(std::vector<int64_t>{num_features_},
                               DataType::kFLOAT32, device_)
          ->RequiresGrad();
  parameters_[kParamBiasName] =
      std::make_shared<Tensor>(std::vector<int64_t>{num_features_},
                               DataType::kFLOAT32, device_)
          ->RequiresGrad();
  init::Ones(parameters_[kParamWeightName]);
  init::Zeros(parameters_[kParamBiasName]);

  auto rmean = std::make_shared<Tensor>(std::vector<int64_t>{num_features_},
                                        DataType::kFLOAT32, device_);
  auto rvar = std::make_shared<Tensor>(std::vector<int64_t>{num_features_},
                                       DataType::kFLOAT32, device_);
  auto nbt = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                      DataType::kINT64, device_);
  init::Zeros(rmean);
  init::Ones(rvar);
  nbt->Fill(int64_t{0});

  RegisterBuffer(kBufferRunningMeanName, rmean);
  RegisterBuffer(kBufferRunningVarName, rvar);
  RegisterBuffer(kBufferNumBatchesTrackedName, nbt);
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  if (training_ && buffers_[kBufferNumBatchesTrackedName]->GetDevice().IsCPU()) {
    static_cast<int64_t *>(
        buffers_[kBufferNumBatchesTrackedName]->DataPtr())[0] += 1;
  }
  auto fn = std::make_shared<autograd::BatchNorm2d>(
      buffers_[kBufferRunningMeanName], buffers_[kBufferRunningVarName],
      training_, momentum_, eps_);
  return fn->Apply({input_tensors[0], parameters_[kParamWeightName],
                    parameters_[kParamBiasName]});
}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  return std::make_shared<autograd::MaxPool2d>(kernel_h_, kernel_w_, stride_h_,
                                               stride_w_, pad_h_, pad_w_)
      ->Apply(input_tensors);
}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  return std::make_shared<autograd::AdaptiveAvgPool2d>(output_h_, output_w_)
      ->Apply(input_tensors);
}

}  // namespace infini_train::nn
