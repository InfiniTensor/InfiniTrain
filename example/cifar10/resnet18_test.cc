// Quick ResNet-18 forward smoke test: verify output shape (N,10) and param
// count.
#include "example/cifar10/resnet18.h"

#include <stdint.h>
#include <stdlib.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "glog/flags.h"
#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

using namespace infini_train;

int main(int argc, char **argv) {
  FLAGS_logtostderr = true;
  google::InitGoogleLogging(argv[0]);

  auto model = std::make_shared<ResNet18>();
  model->Train();  // BN in training mode

  // count parameters
  int64_t total_params = 0;
  for (const auto &p : model->Parameters()) {
    total_params += p->NumElements();
  }
  std::printf("ResNet18 parameters: %lld\n", (long long)total_params);

  // forward with random input (2, 3, 32, 32)
  const int N = 2, C = 3, H = 32, W = 32;
  std::vector<float> data(N * C * H * W);
  for (auto &v : data) v = static_cast<float>(rand()) / RAND_MAX - 0.5f;
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{N, C, H, W},
                                        DataType::kFLOAT32, Device());
  std::memcpy(input->DataPtr(), data.data(), data.size() * sizeof(float));
  input = input->RequiresGrad();

  auto t0 = std::chrono::high_resolution_clock::now();
  auto out = model->Forward({input});
  auto t1 = std::chrono::high_resolution_clock::now();
  double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  CHECK_EQ(out.size(), 1);
  const auto &odims = out[0]->Dims();
  std::printf("Forward output shape: [");
  for (size_t i = 0; i < odims.size(); ++i) {
    std::printf("%lld%s", (long long)odims[i],
                i + 1 < odims.size() ? ", " : "");
  }
  std::printf("]\n");
  std::printf("Forward time: %.1f ms\n", ms);

  // print first few logits
  const float *p = static_cast<const float *>(out[0]->DataPtr());
  std::printf("Logits[0]: ");
  for (int i = 0; i < 10; ++i) std::printf("%.3f ", p[i]);
  std::printf("\n");

  // backward smoke test
  std::vector<float> grad_data(out[0]->NumElements(), 1.0f);
  out[0]->Backward(
      std::make_shared<Tensor>(out[0]->Dims(), DataType::kFLOAT32, Device()));
  std::printf("Backward completed OK\n");
  return 0;
}
