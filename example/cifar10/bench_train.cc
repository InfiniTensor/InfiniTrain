// Training-loop benchmark for the CIFAR-10 examples.
//
// Unlike main.cc this never copies loss/logits back to the host per step, so
// it measures the training step itself. Modes:
//   data    - dataset -> batch -> H2D only
//   compute - a fixed batch already on the device, full fwd/bwd/step
//   full    - data pipeline + training step
//
// Usage: ./bench_train --model=resnet18 --device=cuda --bs=128 --steps=50
#include <stdint.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dataloader.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"
#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif

#include "example/cifar10/dataset.h"
#include "example/cifar10/models.h"

using namespace infini_train;

namespace infini_train {
class Dataset;
}  // namespace infini_train

DEFINE_string(model, "resnet18", "resnet18 or mobilenetv2");
DEFINE_string(device, "cuda", "cpu or cuda");
DEFINE_string(mode, "compute", "data, compute or full");
DEFINE_string(data, "",
              "path to converted CIFAR-10 binary (empty = synthetic)");
DEFINE_int32(bs, 128, "batch size");
DEFINE_int32(steps, 50, "measured steps");
DEFINE_int32(warmup, 10, "warmup steps");
DEFINE_double(lr, 0.1, "SGD learning rate");
DEFINE_bool(sync_each, true, "synchronize after every measured step");

namespace {
std::shared_ptr<nn::Module> MakeModel(const std::string &name,
                                      const Device &device) {
  if (name == "resnet18") {
    auto model = std::make_shared<nn::ResNet18>(10, device);
    nn::InitModelParameters(*model, /*zero_init_bn2=*/true);
    return model;
  }
  if (name == "mobilenetv2") {
    auto model = std::make_shared<nn::MobileNetV2>(10, device);
    nn::InitModelParameters(*model, /*zero_init_bn2=*/false);
    return model;
  }
  LOG(FATAL) << "Unknown model: " << name;
  return nullptr;
}

double Seconds() {
  using clock = std::chrono::high_resolution_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

void Sync(const Device &device) {
  core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
}
}  // namespace

int main(int argc, char *argv[]) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging(argv[0]);
  nn::parallel::ModelParallelConfig parallel_config;
  nn::parallel::global::GlobalEnv::Instance().Init(1, parallel_config);

  const Device device =
      FLAGS_device == "cpu" ? Device() : Device(Device::DeviceType::kCUDA, 0);
  std::shared_ptr<Dataset> dataset;
  if (FLAGS_data.empty()) {
    dataset = std::make_shared<SyntheticCifarDataset>(
        static_cast<size_t>(FLAGS_bs) * (FLAGS_steps + FLAGS_warmup + 1));
  } else {
    dataset = std::make_shared<Cifar10Dataset>(FLAGS_data, /*train=*/true);
  }
  DataLoader loader(dataset, FLAGS_bs);

  double t0 = Seconds();
  double data_time = 0.0;
  double step_time = 0.0;
  int64_t measured = 0;

  auto it = loader.begin();
  auto end = loader.end();

  if (FLAGS_mode == "data") {
    for (int i = 0; i < FLAGS_steps + FLAGS_warmup; ++i) {
      if (!(it != end)) {
        it = loader.begin();
      }
      const auto &batch = *it;
      ++it;
      auto x = std::make_shared<Tensor>(batch.first->To(device));
      auto y = std::make_shared<Tensor>(batch.second->To(device));
      Sync(device);
      if (i == FLAGS_warmup) {
        t0 = Seconds();
      }
      if (i >= FLAGS_warmup) {
        ++measured;
      }
    }
    data_time = Seconds() - t0;
  } else {
    auto model = MakeModel(FLAGS_model, device);
    model->To(device);
    model->Train();
    auto loss_fn = nn::CrossEntropyLoss();
    loss_fn.To(device);
    auto optimizer = optimizers::SGD(model->Parameters(), FLAGS_lr);

    // Fixed device batch for the compute mode.
    std::shared_ptr<Tensor> fixed_x;
    std::shared_ptr<Tensor> fixed_y;
    if (FLAGS_mode == "compute") {
      std::vector<float> xv(static_cast<size_t>(FLAGS_bs) * 3 * 32 * 32, 0.1f);
      std::vector<int64_t> yv(FLAGS_bs, 1);
      fixed_x = std::make_shared<Tensor>(
          xv.data(), std::vector<int64_t>{FLAGS_bs, 3, 32, 32},
          DataType::kFLOAT32, device);
      auto labels = std::make_shared<Tensor>(std::vector<int64_t>{FLAGS_bs},
                                             DataType::kINT64, Device());
      std::memcpy(labels->DataPtr(), yv.data(), yv.size() * sizeof(int64_t));
      fixed_y = std::make_shared<Tensor>(labels->To(device));
    }

    auto run_step = [&](const std::shared_ptr<Tensor> &x,
                        const std::shared_ptr<Tensor> &y) {
      auto logits = model->Forward({x})[0];
      optimizer.ZeroGrad();
      auto loss = loss_fn.Forward({logits, y})[0];
      loss->Backward();
      optimizer.Step();
    };

    for (int i = 0; i < FLAGS_steps + FLAGS_warmup; ++i) {
      std::shared_ptr<Tensor> x;
      std::shared_ptr<Tensor> y;
      const double d0 = Seconds();
      if (FLAGS_mode == "compute") {
        x = fixed_x;
        y = fixed_y;
      } else {
        if (!(it != end)) {
          it = loader.begin();
        }
        const auto &batch = *it;
        ++it;
        const int64_t batch_n = batch.first->Dims()[0];
        auto img = std::make_shared<Tensor>(batch.first->To(device));
        auto lbl = std::make_shared<Tensor>(batch.second->To(device));
        x = img->View({batch_n, 3, 32, 32});
        y = lbl->View({batch_n});
      }
      Sync(device);
      const double d1 = Seconds();
      if (i == FLAGS_warmup) {
#ifdef PROFILE_MODE
        Profiler::Instance().Reset();
#endif
      }
      run_step(x, y);
      if (FLAGS_sync_each) {
        Sync(device);
      }
      const double d2 = Seconds();
      if (i >= FLAGS_warmup) {
        data_time += d1 - d0;
        step_time += d2 - d1;
        ++measured;
      }
    }
    Sync(device);
  }

  const double per_step = step_time / std::max<int64_t>(measured, 1);
  const double per_data = data_time / std::max<int64_t>(measured, 1);
  const double measured_seconds =
      (step_time + data_time) / std::max<int64_t>(measured, 1);
  std::printf("infini,%s,%s,bs%d,step_ms,%.4f,data_ms,%.4f,img_s,%.1f\n",
              FLAGS_model.c_str(), FLAGS_mode.c_str(), FLAGS_bs, per_step * 1e3,
              per_data * 1e3, FLAGS_bs / std::max(measured_seconds, 1e-9));
#ifdef PROFILE_MODE
  Profiler::Instance().Report(std::cout, Profiler::SortBy::kDeviceTimeTotal);
#endif
  return 0;
}
