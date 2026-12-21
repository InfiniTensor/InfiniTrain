#include <stdint.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <format>
#include <memory>
#include <string>

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/dataloader.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/vision.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/dataset.h"
#include "example/common/cli.h"

DEFINE_string(dataset, "", "CIFAR-10 binary dataset directory");
DEFINE_string(model, "resnet18", "model: resnet18 or mobilenetv2");
DEFINE_int32(batch_size, 128, "training batch size");
DEFINE_int32(epochs, 20, "number of training epochs");
DEFINE_double(lr, 0.1, "initial learning rate");
DEFINE_double(momentum, 0.9, "SGD momentum");
DEFINE_double(weight_decay, 5e-4, "SGD weight decay");
DEFINE_string(device, "cuda", "device: cpu or cuda");
DEFINE_bool(augmentation, true, "enable random crop and horizontal flip");
DEFINE_uint64(seed, 42, "dataset shuffle and augmentation seed");
DEFINE_string(checkpoint_dir, "", "directory used to save epoch checkpoints");
DEFINE_string(resume, "", "checkpoint directory to resume from");
DEFINE_bool(eval_only, false, "only evaluate a model loaded with --resume");
DEFINE_int32(max_steps, 0, "stop after this many global train steps (0=all)");
DEFINE_int32(max_eval_batches, 0, "evaluate only this many batches (0=all)");
DEFINE_int32(log_interval, 20, "training log interval in steps");

using namespace infini_train;

namespace {
constexpr int kNumClasses = 10;
constexpr int64_t kImageChannels = 3;
constexpr int64_t kImageHeight = 32;
constexpr int64_t kImageWidth = 32;

std::shared_ptr<nn::Module> CreateModel(const std::string &name) {
  if (name == "resnet18") {
    return std::make_shared<nn::ResNet18>(kNumClasses);
  }
  if (name == "mobilenetv2") {
    return std::make_shared<nn::MobileNetV2>(kNumClasses);
  }
  LOG(FATAL) << "Unsupported model: " << name;
  return nullptr;
}

Device ParseDevice(const std::string &name) {
  if (name == "cpu") {
    return Device();
  }
  if (name == "cuda") {
    return Device(Device::DeviceType::kCUDA, 0);
  }
  LOG(FATAL) << "Unsupported device: " << name;
  return Device();
}

float CosineLearningRate(int epoch) {
  constexpr double kPi = 3.14159265358979323846;
  return static_cast<float>(FLAGS_lr * 0.5 *
                            (1.0 + std::cos(kPi * epoch / FLAGS_epochs)));
}

std::shared_ptr<Tensor> PrepareImages(const std::shared_ptr<Tensor> &images,
                                      Device device) {
  const int64_t batch_size = images->Dims()[0];
  auto on_device = std::make_shared<Tensor>(images->To(device));
  return on_device->View(
      {batch_size, kImageChannels, kImageHeight, kImageWidth});
}

float Evaluate(nn::Module &model, nn::CrossEntropyLoss &loss_fn,
               const DataLoader &dataloader, Device device) {
  model.Eval();
  autograd::NoGradGuard no_grad;
  const Device cpu;
  int64_t correct = 0;
  int64_t total = 0;
  double loss_sum = 0.0;
  int batches = 0;
  for (const auto &[images, labels] : dataloader) {
    auto input = PrepareImages(images, device);
    auto target = std::make_shared<Tensor>(labels->To(device));
    auto output = model({input})[0];
    auto loss = loss_fn({output, target})[0]->To(cpu);
    auto output_cpu = output->To(cpu);
    const auto labels_cpu = labels->To(cpu);
    const int64_t batch_size = output_cpu.Dims()[0];
    const auto *scores = static_cast<const float *>(output_cpu.DataPtr());
    const auto *target_values =
        static_cast<const uint8_t *>(labels_cpu.DataPtr());
    for (int64_t sample = 0; sample < batch_size; ++sample) {
      const float *begin = scores + sample * kNumClasses;
      const int prediction = static_cast<int>(
          std::max_element(begin, begin + kNumClasses) - begin);
      correct += prediction == target_values[sample];
    }
    total += batch_size;
    loss_sum += static_cast<const float *>(loss.DataPtr())[0];
    ++batches;
    if (FLAGS_max_eval_batches > 0 && batches >= FLAGS_max_eval_batches) {
      break;
    }
  }
  const float accuracy =
      total == 0 ? 0.0f : static_cast<float>(correct) / total;
  LOG(ERROR) << std::format(
      "evaluation | samples {} | loss {:.6f} | accuracy {:.2f}%", total,
      batches == 0 ? 0.0 : loss_sum / batches, accuracy * 100.0f);
  return accuracy;
}
}  // namespace

DEFINE_validator(model, [](const char *, const std::string &value) {
  return value == "resnet18" || value == "mobilenetv2";
});
DEFINE_validator(device, [](const char *, const std::string &value) {
  return value == "cpu" || value == "cuda";
});

int main(int argc, char *argv[]) {
  gflags::SetUsageMessage(
      "Train CIFAR-10 ResNet18 or MobileNetV2 with InfiniTrain.\nUsage: " +
      std::string(argv[0]) + " --dataset=<cifar10_dir> [options]");
  example::ParseModelFlags(&argc, &argv, "example/cifar10/");
  google::InitGoogleLogging(argv[0]);
  nn::parallel::global::InitAllEnv(1);

  CHECK(!FLAGS_dataset.empty()) << "--dataset is required";
  CHECK_GT(FLAGS_batch_size, 0);
  CHECK_GT(FLAGS_epochs, 0);
  CHECK_GT(FLAGS_lr, 0.0);
  CHECK_GE(FLAGS_momentum, 0.0);
  CHECK_GE(FLAGS_weight_decay, 0.0);

  const Device device = ParseDevice(FLAGS_device);
  auto model = CreateModel(FLAGS_model);
  model->To(device);
  nn::CrossEntropyLoss loss_fn;
  loss_fn.To(device);
  optimizers::SGD optimizer(model->NamedParameters(),
                            static_cast<float>(FLAGS_lr),
                            static_cast<float>(FLAGS_momentum),
                            static_cast<float>(FLAGS_weight_decay));

  auto train_dataset = std::make_shared<CIFAR10Dataset>(
      FLAGS_dataset, true, FLAGS_augmentation, FLAGS_seed);
  auto test_dataset =
      std::make_shared<CIFAR10Dataset>(FLAGS_dataset, false, false, FLAGS_seed);
  DataLoader train_loader(train_dataset, FLAGS_batch_size);
  DataLoader test_loader(test_dataset, FLAGS_batch_size);

  TrainerState trainer_state;
  int start_epoch = 0;
  if (!FLAGS_resume.empty()) {
    Checkpoint::Load(FLAGS_resume, *model, &optimizer, trainer_state, nullptr);
    start_epoch = static_cast<int>(trainer_state.consumed_train_samples /
                                   train_dataset->Size());
    LOG(ERROR) << "resumed checkpoint " << FLAGS_resume << " at epoch "
               << start_epoch << ", global step " << trainer_state.global_step;
  }

  if (FLAGS_eval_only) {
    Evaluate(*model, loss_fn, test_loader, device);
    return 0;
  }

  bool stop_early = false;
  for (int epoch = start_epoch; epoch < FLAGS_epochs && !stop_early; ++epoch) {
    train_dataset->SetEpoch(epoch);
    model->Train();
    const float learning_rate = CosineLearningRate(epoch);
    optimizer.set_learning_rate(learning_rate);
    const auto start = std::chrono::steady_clock::now();
    double loss_sum = 0.0;
    int batches = 0;
    int64_t samples = 0;

    for (const auto &[images, labels] : train_loader) {
      auto input = PrepareImages(images, device);
      auto target = std::make_shared<Tensor>(labels->To(device));
      optimizer.ZeroGrad();
      auto output = (*model)({input})[0];
      auto loss = loss_fn({output, target})[0];
      loss->Backward();
      optimizer.Step();

      const auto loss_cpu = loss->To(Device());
      const float current_loss =
          static_cast<const float *>(loss_cpu.DataPtr())[0];
      loss_sum += current_loss;
      ++batches;
      samples += images->Dims()[0];
      ++trainer_state.global_step;
      trainer_state.consumed_train_samples += images->Dims()[0];
      if (FLAGS_log_interval > 0 &&
          trainer_state.global_step % FLAGS_log_interval == 0) {
        LOG(ERROR) << std::format(
            "epoch {:2d}/{:2d} | step {} | samples {}/{} | loss {:.6f} | lr "
            "{:.3e}",
            epoch + 1, FLAGS_epochs, trainer_state.global_step, samples,
            train_dataset->Size(), current_loss, learning_rate);
      }
      if (FLAGS_max_steps > 0 && trainer_state.global_step >= FLAGS_max_steps) {
        stop_early = true;
        break;
      }
    }

    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    LOG(ERROR) << std::format(
        "epoch {:2d}/{:2d} | train loss {:.6f} | {:.2f}s | {:.0f} samples/s",
        epoch + 1, FLAGS_epochs, loss_sum / std::max(1, batches), seconds,
        samples / std::max(seconds, 1e-9));
    Evaluate(*model, loss_fn, test_loader, device);

    if (!FLAGS_checkpoint_dir.empty()) {
      const auto path = std::filesystem::path(FLAGS_checkpoint_dir) /
                        std::format("epoch_{:03d}", epoch + 1);
      Checkpoint::Save(path, *model, &optimizer, trainer_state, nullptr);
      LOG(ERROR) << "saved checkpoint to " << path;
    }
  }

  gflags::ShutDownCommandLineFlags();
  google::ShutdownGoogleLogging();
  return 0;
}
