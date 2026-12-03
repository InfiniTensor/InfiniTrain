#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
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

constexpr int64_t kBatchSize = 2;
constexpr float kLearningRate = 0.001f;

void SaveFloatState(const nn::Module &model, const fs::path &dir) {
  fs::create_directories(dir);
  for (const auto &[name, tensor] : model.StateDict()) {
    if (tensor->Dtype() == DataType::kFLOAT32) {
      tensor->SaveAsNpy((dir / (name + ".npy")).string());
    }
  }
}

bool IsFinite(const std::shared_ptr<Tensor> &tensor) {
  const auto *values = static_cast<const float *>(tensor->DataPtr());
  for (size_t i = 0; i < tensor->NumElements(); ++i) {
    if (!std::isfinite(values[i])) {
      return false;
    }
  }
  return true;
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
  CHECK_LE(argc, 3) << "usage: cifar10_resnet18_smoke [new_dump_directory "
                       "[resnet18|mobilenetv2]]";
  const fs::path dump = argc >= 2 ? fs::path(argv[1]) : fs::path{};
  if (!dump.empty()) {
    CHECK(fs::create_directory(dump)) << "Dump directory must be new";
  }
  std::vector<float> samples(kBatchSize * 3 * 32 * 32);
  uint32_t rng = 19;
  for (auto &value : samples) {
    rng = rng * 1664525u + 1013904223u;
    value = (static_cast<int32_t>(rng >> 16) - 32768) / 32768.0f;
  }
  const std::array<int64_t, kBatchSize> labels{1, 7};
  auto input = std::make_shared<Tensor>(
      samples.data(), std::vector<int64_t>{kBatchSize, 3, 32, 32},
      DataType::kFLOAT32, Device());
  auto target = std::make_shared<Tensor>(std::vector<int64_t>{kBatchSize},
                                         DataType::kINT64, Device());
  std::copy(labels.begin(), labels.end(),
            static_cast<int64_t *>(target->DataPtr()));

  const std::string arch = argc == 3 ? argv[2] : "resnet18";
  std::shared_ptr<nn::Module> model;
  if (arch == "resnet18")
    model = std::make_shared<CifarResNet18>();
  else {
    CHECK_EQ(arch, "mobilenetv2");
    model =
        std::make_shared<infini_train::example::cifar10::CifarMobileNetV2>();
  }
  if (arch == "mobilenetv2") InitializeMobileFixture(model.get());
  auto loss_fn = std::make_shared<nn::CrossEntropyLoss>();
  auto optimizer =
      infini_train::optimizers::SGD(model->Parameters(), kLearningRate);
  const auto stem = model->StateDict().at(
      arch == "resnet18" ? "conv1.weight" : "features.0.weight");
  const float first_weight = static_cast<const float *>(stem->DataPtr())[0];
  if (!dump.empty()) {
    SaveFloatState(*model, dump / "before");
    input->SaveAsNpy((dump / "input.npy").string());
  }
  model->Train();
  optimizer.ZeroGrad();
  const auto logits = (*model)({input})[0];
  const std::vector<int64_t> logits_shape{kBatchSize, 10};
  CHECK(logits->Dims() == logits_shape);
  const auto loss = (*loss_fn)({logits, target})[0];
  CHECK(IsFinite(logits));
  CHECK(IsFinite(loss));
  loss->Backward();
  for (const auto &[name, param] : model->NamedParameters()) {
    CHECK(param->grad() != nullptr && IsFinite(param->grad())) << name;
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
  const float next_weight = static_cast<const float *>(stem->DataPtr())[0];
  CHECK_NE(first_weight, next_weight) << "Stem weight was not updated";
  if (!dump.empty()) {
    SaveFloatState(*model, dump / "after");
  }
  model->Eval();
  {
    const infini_train::autograd::NoGradGuard no_grad;
    const auto eval_logits = (*model)({input})[0];
    CHECK(IsFinite(eval_logits));
    if (!dump.empty()) {
      eval_logits->SaveAsNpy((dump / "eval_logits.npy").string());
    }
  }
  const auto count = model->StateDict().at(
      arch == "resnet18" ? "bn1.num_batches_tracked"
                         : "features.1.num_batches_tracked");
  CHECK_EQ(*static_cast<const int64_t *>(count->DataPtr()), 1);
  std::cout << "CPU " << arch << " smoke: batch=" << kBatchSize
            << ", loss=" << *static_cast<const float *>(loss->DataPtr())
            << ", first stem weight " << first_weight << " -> " << next_weight
            << ", named parameter tensors=" << model->NamedParameters().size()
            << ", bn1 training batches=1\n";
}
