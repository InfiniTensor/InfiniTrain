#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/mobilenetv2.h"
#include "example/cifar10/resnet18.h"

DEFINE_string(arch, "resnet18", "resnet18 or mobilenetv2");
DEFINE_int32(batch_size, 32, "Synthetic training batch size");
DEFINE_int32(warmup, 1, "Untimed training steps");
DEFINE_int32(steps, 3, "Timed training steps");

int main(int argc, char **argv) {
  using namespace infini_train;
  using Clock = std::chrono::steady_clock;
  google::InitGoogleLogging(argv[0]);
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  CHECK_GE(FLAGS_batch_size, 2);
  CHECK_GE(FLAGS_warmup, 1);
  CHECK_GE(FLAGS_steps, 1);
  CHECK(FLAGS_arch == "resnet18" || FLAGS_arch == "mobilenetv2");
  const int64_t batch = FLAGS_batch_size;
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{batch, 3, 32, 32},
                                    DataType::kFLOAT32, Device());
  auto y = std::make_shared<Tensor>(std::vector<int64_t>{batch},
                                    DataType::kINT64, Device());
  auto *pixels = static_cast<float *>(x->DataPtr());
  auto *labels = static_cast<int64_t *>(y->DataPtr());
  for (size_t i = 0; i < x->NumElements(); ++i) {
    pixels[i] = static_cast<float>(static_cast<int>(i % 251) - 125) / 128.0f;
  }
  for (int64_t i = 0; i < batch; ++i) labels[i] = i % 10;
  std::shared_ptr<nn::Module> model;
  if (FLAGS_arch == "resnet18") {
    model = std::make_shared<example::cifar10::CifarResNet18>();
  } else {
    model = std::make_shared<example::cifar10::CifarMobileNetV2>();
  }
  for (const auto &[name, param] : model->NamedParameters()) {
    auto *p = static_cast<float *>(param->DataPtr());
    if (param->Dims().size() == 1) {
      std::fill_n(p, param->NumElements(),
                  name.ends_with(".bias") ? 0.0f : 1.0f);
    } else {
      for (size_t i = 0; i < param->NumElements(); ++i) {
        p[i] = static_cast<float>(static_cast<int>(i % 29) - 14) / 512.0f;
      }
    }
  }
  model->Train();
  nn::CrossEntropyLoss criterion;
  optimizers::SGD sgd(model->Parameters(), 0.001f);
  for (int64_t i = 0; i < int64_t{FLAGS_warmup} + FLAGS_steps; ++i) {
    const auto begin = Clock::now();
    sgd.ZeroGrad();
    auto loss = criterion({(*model)({x})[0], y})[0];
    loss->Backward();
    sgd.Step();
    const double seconds =
        std::chrono::duration<double>(Clock::now() - begin).count();
    CHECK(std::isfinite(*static_cast<const float *>(loss->DataPtr())));
    if (i >= FLAGS_warmup) {
      std::cout << "step_seconds=" << std::setprecision(9) << seconds
                << std::endl;
    }
  }
}
