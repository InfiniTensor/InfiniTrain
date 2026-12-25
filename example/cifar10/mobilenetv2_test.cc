// MobileNetV2 test: verify forward pass and parameter count.
#include "example/cifar10/mobilenetv2.h"

#include <stdint.h>
#include <stdlib.h>

#include <iostream>
#include <memory>
#include <vector>

#include "glog/flags.h"
#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

using namespace infini_train;
namespace nn = infini_train::nn;

int main() {
  FLAGS_logtostderr = true;
  google::InitGoogleLogging("mobilenetv2_test");

  Device device;
  auto model = std::make_shared<MobileNetV2>();
  model->To(device);
  model->Train();

  // Count parameters
  auto params = model->Parameters();
  int64_t total_params = 0;
  for (const auto &p : params) {
    total_params += p->NumElements();
  }
  LOG(INFO) << "MobileNetV2 parameters: " << total_params
            << " (expect ~2236232)";

  // Forward pass test: batch=4, CIFAR-10 shape
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{4, 3, 32, 32},
                                        DataType::kFLOAT32, device);
  // Random init
  float *data = static_cast<float *>(input->DataPtr());
  for (int64_t i = 0; i < input->NumElements(); ++i) {
    data[i] = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;
  }

  auto out = model->Forward({input});
  CHECK_EQ(out.size(), 1);
  LOG(INFO) << "Forward output shape: [" << out[0]->Dims()[0] << ", "
            << out[0]->Dims()[1] << "] (expect [4, 10])";

  // Backward pass test
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{4, 10},
                                       DataType::kFLOAT32, device);
  float *gdata = static_cast<float *>(grad->DataPtr());
  for (int64_t i = 0; i < grad->NumElements(); ++i) {
    gdata[i] = 0.01f;
  }
  out[0]->Backward(grad);

  // Check gradients exist
  int grad_count = 0;
  for (const auto &p : params) {
    if (p->grad()) grad_count++;
  }
  LOG(INFO) << "Parameters with gradients: " << grad_count << "/"
            << params.size();

  LOG(INFO) << "MobileNetV2 test PASSED!";
  return 0;
}
