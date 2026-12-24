#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/mobilenetv2.h"
#include "example/cifar10/resnet18.h"

namespace {
namespace nn = infini_train::nn;
namespace fs = std::filesystem;
using infini_train::DataType;
using infini_train::Device;
using infini_train::Tensor;
using infini_train::example::cifar10::CifarResNet18;

constexpr int64_t kDefaultBatchSize = 2;
constexpr int64_t kDefaultImageSize = 32;
constexpr float kLearningRate = 0.001f;

void SaveFloatState(const nn::Module &model, const fs::path &dir) {
  fs::create_directories(dir);
  for (const auto &[name, tensor] : model.StateDict()) {
    if (tensor->Dtype() == DataType::kFLOAT32) {
      tensor->SaveAsNpy((dir / (name + ".npy")).string());
    }
  }
}

void Synchronize(Device device) {
  if (device.IsCUDA())
    infini_train::core::GetDeviceGuardImpl(device.type())
        ->SynchronizeDevice(device);
}

Tensor Host(const Tensor &tensor) {
  Tensor host(tensor.Dims(), tensor.Dtype(), Device());
  host.CopyFrom(tensor);
  Synchronize(tensor.GetDevice());
  return host;
}

bool IsFinite(const Tensor &tensor) {
  const auto host = Host(tensor);
  const auto *values = static_cast<const float *>(host.DataPtr());
  for (size_t i = 0; i < tensor.NumElements(); ++i) {
    if (!std::isfinite(values[i])) {
      return false;
    }
  }
  return true;
}

template <size_t N>
void CheckValues(const Tensor &tensor, const std::array<float, N> &expected) {
  const auto host = Host(tensor);
  CHECK_EQ(host.NumElements(), N);
  const auto *values = static_cast<const float *>(host.DataPtr());
  for (size_t i = 0; i < N; ++i) CHECK_EQ(values[i], expected[i]) << i;
}

template <size_t N>
std::shared_ptr<Tensor> Spatial(const std::array<float, N> &values,
                                int64_t height, int64_t width, Device device) {
  const Tensor cpu(values.data(), std::vector<int64_t>{1, 1, height, width},
                   DataType::kFLOAT32, Device());
  auto tensor = std::make_shared<Tensor>(cpu.Dims(), cpu.Dtype(), device);
  tensor->CopyFrom(cpu);
  Synchronize(device);
  return tensor;
}

void CheckPooling(Device device) {
  auto x = Spatial(std::array{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f}, 3,
                   3, device);
  x->RequiresGrad();
  nn::AdaptiveAvgPool2d avg({2, 2});
  auto y = avg({x})[0];
  CHECK(y->GetDevice() == device);
  CheckValues(*y, std::array{3.f, 4.f, 6.f, 7.f});
  y->Backward(Spatial(std::array{1.f, 2.f, 3.f, 4.f}, 2, 2, device));
  CheckValues(*x->grad(),
              std::array{.25f, .75f, .5f, 1.f, 2.5f, 1.5f, .75f, 1.75f, 1.f});

  x = Spatial(std::array{-1.f, -1.f, -3.f, -4.f}, 2, 2, device);
  x->RequiresGrad();
  nn::MaxPool2d max({2, 2}, {1, 1}, {1, 1});
  y = max({x})[0];
  CHECK(y->GetDevice() == device);
  CheckValues(*y,
              std::array{-1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -3.f, -3.f, -4.f});
  y->Backward(Spatial(std::array{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f},
                      3, 3, device));
  CheckValues(*x->grad(), std::array{12.f, 9.f, 15.f, 9.f});
}

void InitializeMobileFixture(nn::Module *model) {
  uint32_t rng = 2026;
  for (const auto &[name, param] : model->NamedParameters()) {
    const auto &dims = param->Dims();
    auto *values = static_cast<float *>(param->DataPtr());
    if (dims.size() > 1) {
      int64_t fan_in = 1;
      for (size_t axis = 1; axis < dims.size(); ++axis) fan_in *= dims[axis];
      const float bound = 1.0f / std::sqrt(static_cast<float>(fan_in));
      for (size_t i = 0; i < param->NumElements(); ++i) {
        rng = rng * 1664525u + 1013904223u;
        values[i] =
            (static_cast<int32_t>(rng >> 16) - 32768) * (bound / 32768.0f);
      }
    } else {
      const bool bias = name.ends_with(".bias");
      const bool mobile_bn = !name.starts_with("features.21.");
      // Keep MobileNetV2's saved activations away from the ReLU6 kinks.
      std::fill_n(
          values, param->NumElements(),
          bias ? (mobile_bn ? 1.5f : 0.0f) : (mobile_bn ? 0.25f : 1.0f));
    }
  }
}
}  // namespace

int main(int argc, char **argv) {
  google::InitGoogleLogging(argv[0]);
  CHECK_LE(argc, 6)
      << "usage: cifar10_resnet18_smoke [new_dump_directory "
         "[resnet18|mobilenetv2 [cpu|cuda [batch_size [image_size]]]]]";
  const fs::path dump = argc >= 2 ? fs::path(argv[1]) : fs::path{};
  if (!dump.empty()) {
    CHECK(fs::create_directory(dump)) << "Dump directory must be new";
  }
  const int64_t batch_size =
      argc >= 5 ? std::stoll(argv[4]) : kDefaultBatchSize;
  const int64_t image_size =
      argc >= 6 ? std::stoll(argv[5]) : kDefaultImageSize;
  CHECK_GT(batch_size, 0);
  CHECK_GE(image_size, 16);
  std::vector<float> samples(static_cast<size_t>(batch_size) * 3 * image_size *
                             image_size);
  uint32_t rng = 19;
  for (auto &value : samples) {
    rng = rng * 1664525u + 1013904223u;
    value = (static_cast<int32_t>(rng >> 16) - 32768) / 32768.0f;
  }
  std::vector<int64_t> labels(static_cast<size_t>(batch_size));
  if (batch_size == 2) {
    labels = {1, 7};
  } else {
    for (int64_t i = 0; i < batch_size; ++i) {
      labels[static_cast<size_t>(i)] = (i * 7 + 1) % 10;
    }
  }
  auto input = std::make_shared<Tensor>(
      samples.data(),
      std::vector<int64_t>{batch_size, 3, image_size, image_size},
      DataType::kFLOAT32, Device());
  auto target = std::make_shared<Tensor>(std::vector<int64_t>{batch_size},
                                         DataType::kINT64, Device());
  std::copy(labels.begin(), labels.end(),
            static_cast<int64_t *>(target->DataPtr()));

  const std::string arch = argc >= 3 ? argv[2] : "resnet18";
  const std::string backend = argc >= 4 ? argv[3] : "cpu";
  CHECK(backend == "cpu" || backend == "cuda");
#ifndef USE_CUDA
  CHECK_NE(backend, "cuda") << "Build with USE_CUDA=ON first";
#endif
  const Device device =
      backend == "cuda" ? Device(Device::DeviceType::kCUDA, 0) : Device();
  CheckPooling(device);
  std::shared_ptr<nn::Module> model;
  if (arch == "resnet18")
    model = std::make_shared<CifarResNet18>();
  else {
    CHECK_EQ(arch, "mobilenetv2");
    model =
        std::make_shared<infini_train::example::cifar10::CifarMobileNetV2>();
  }
  if (arch == "mobilenetv2") InitializeMobileFixture(model.get());
  model->To(device);
  auto device_input = std::make_shared<Tensor>(input->To(device));
  auto device_target = std::make_shared<Tensor>(target->To(device));
  Synchronize(device);
  input = std::move(device_input);
  target = std::move(device_target);
  for (const auto &[name, t] : model->StateDict())
    CHECK(t->GetDevice() == device) << name;
  auto loss_fn = std::make_shared<nn::CrossEntropyLoss>();
  auto optimizer =
      infini_train::optimizers::SGD(model->Parameters(), kLearningRate);
  const auto stem = model->StateDict().at(
      arch == "resnet18" ? "conv1.weight" : "features.0.weight");
  const float first_weight =
      static_cast<const float *>(Host(*stem).DataPtr())[0];
  if (!dump.empty()) {
    SaveFloatState(*model, dump / "before");
    input->SaveAsNpy((dump / "input.npy").string());
    std::ofstream target_out(dump / "target.txt");
    for (int64_t label : labels) {
      target_out << label << '\n';
    }
  }
  model->Train();
  optimizer.ZeroGrad();
  const auto logits = (*model)({input})[0];
  const std::vector<int64_t> logits_shape{batch_size, 10};
  CHECK(logits->Dims() == logits_shape && logits->GetDevice() == device);
  const auto loss = (*loss_fn)({logits, target})[0];
  CHECK(loss->GetDevice() == device);
  CHECK(IsFinite(*logits));
  CHECK(IsFinite(*loss));
  loss->Backward();
  for (const auto &[name, param] : model->NamedParameters()) {
    CHECK(param->grad() != nullptr && param->grad()->GetDevice() == device &&
          IsFinite(*param->grad()))
        << name;
  }
  if (!dump.empty()) {
    logits->SaveAsNpy((dump / "logits.npy").string());
    loss->SaveAsNpy((dump / "loss.npy").string());
    fs::create_directory(dump / "grads");
    for (const auto &[name, param] : model->NamedParameters()) {
      param->grad()->SaveAsNpy((dump / "grads" / (name + ".npy")).string());
    }
  }
  optimizer.Step();
  const float next_weight =
      static_cast<const float *>(Host(*stem).DataPtr())[0];
  CHECK_NE(first_weight, next_weight) << "Stem weight was not updated";
  if (!dump.empty()) {
    SaveFloatState(*model, dump / "after");
  }
  model->Eval();
  {
    const infini_train::autograd::NoGradGuard no_grad;
    const auto eval_logits = (*model)({input})[0];
    CHECK(eval_logits->GetDevice() == device && IsFinite(*eval_logits));
    if (!dump.empty()) {
      eval_logits->SaveAsNpy((dump / "eval_logits.npy").string());
    }
  }
  const auto count = model->StateDict().at(
      arch == "resnet18" ? "bn1.num_batches_tracked"
                         : "features.1.num_batches_tracked");
  CHECK_EQ(*static_cast<const int64_t *>(Host(*count).DataPtr()), 1);
  std::cout << backend << " " << arch << " smoke: batch=" << batch_size
            << ", image=" << image_size << "x" << image_size
            << ", loss=" << *static_cast<const float *>(Host(*loss).DataPtr())
            << ", first stem weight " << first_weight << " -> " << next_weight
            << ", named parameter tensors=" << model->NamedParameters().size()
            << ", bn1 training batches=1\n";
}
