#include <stdint.h>

#include <algorithm>
#include <cmath>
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
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/dataset.h"
#include "example/cifar10/mobilenet.h"
#include "example/cifar10/resnet.h"
#include "example/common/cli.h"

DEFINE_string(dataset, "", "Directory containing the CIFAR-10 binary batches");
DEFINE_string(model, "resnet18", "Model: resnet18 or mobilenetv2");
DEFINE_string(device, "cpu", "Device: cpu or cuda (single GPU)");
DEFINE_int32(bs, 32, "Batch size");
DEFINE_int32(num_epoch, 1, "Total number of epochs, including resumed epochs");
DEFINE_double(lr, 0.001, "Adam learning rate");
DEFINE_uint32(seed, 42, "Base seed for epoch shuffle");
DEFINE_string(checkpoint_dir, "", "Save completed epochs below this directory");
DEFINE_string(resume, "", "Load a checkpoint saved at an epoch boundary");

namespace {
using namespace infini_train;
using example::CIFAR10Dataset;

std::shared_ptr<Tensor> Images(const std::shared_ptr<Tensor> &flat) {
  return flat->View({flat->Dims()[0], CIFAR10Dataset::kChannels,
                     CIFAR10Dataset::kSide, CIFAR10Dataset::kSide});
}

void Evaluate(nn::Module &model, nn::CrossEntropyLoss &loss,
              const DataLoader &loader, Device device) {
  autograd::NoGradGuard no_grad;
  model.Eval();
  int64_t total = 0;
  int64_t correct = 0;
  double total_loss = 0;
  for (const auto &[image, labels] : loader) {
    auto batch = std::make_shared<Tensor>(image->To(device));
    auto targets_device = std::make_shared<Tensor>(labels->To(device));
    const auto logits = model({Images(batch)}).front();
    const auto logits_cpu = logits->To(Device());
    const auto objective = loss({logits, targets_device}).front()->To(Device());
    const auto *predictions = static_cast<const float *>(logits_cpu.DataPtr());
    const auto *targets = static_cast<const uint8_t *>(labels->DataPtr());
    for (int64_t row = 0; row < logits->Dims()[0]; ++row) {
      const auto *start = predictions + row * CIFAR10Dataset::kClasses;
      correct +=
          std::max_element(start, start + CIFAR10Dataset::kClasses) - start ==
          targets[row];
    }
    total += logits->Dims()[0];
    total_loss +=
        *static_cast<const float *>(objective.DataPtr()) * logits->Dims()[0];
  }
  LOG(INFO) << "test_samples=" << total << " correct=" << correct
            << " accuracy=" << static_cast<double>(correct) / total
            << " test_loss=" << total_loss / total;
}
}  // namespace

int main(int argc, char **argv) {
  using namespace infini_train;
  gflags::SetUsageMessage("Train CIFAR-10 vision models using binary batches.");
  example::ParseModelFlags(&argc, &argv, "example/cifar10/");
  google::InitGoogleLogging(argv[0]);
  CHECK(!FLAGS_dataset.empty());
  CHECK_GT(FLAGS_bs, 0);
  CHECK_GT(FLAGS_num_epoch, 0);
  CHECK(std::isfinite(FLAGS_lr) && FLAGS_lr > 0);
  CHECK(FLAGS_model == "resnet18" || FLAGS_model == "mobilenetv2");
  CHECK(FLAGS_device == "cpu" || FLAGS_device == "cuda");
#ifndef USE_CUDA
  CHECK(FLAGS_device == "cpu") << "Rebuild with USE_CUDA=ON to use CUDA";
#endif
  const Device device =
      FLAGS_device == "cuda" ? Device(Device::DeviceType::kCUDA, 0) : Device();
  nn::parallel::global::GlobalEnv::Instance().Init(
      1, nn::parallel::ModelParallelConfig{});

  auto train = std::make_shared<example::CIFAR10Dataset>(FLAGS_dataset, true);
  auto test = std::make_shared<example::CIFAR10Dataset>(FLAGS_dataset, false);
  const DataLoader train_loader(train, FLAGS_bs);
  const DataLoader test_loader(test, FLAGS_bs);
  const auto samples = static_cast<int64_t>(train->Size());
  const auto steps_per_epoch = (samples - 1) / FLAGS_bs + 1;

  std::shared_ptr<nn::Module> model;
  if (FLAGS_model == "resnet18") {
    model = std::make_shared<example::CIFARResNet18>(device);
  } else {
    model = std::make_shared<example::CIFARMobileNetV2>(device);
  }
  nn::CrossEntropyLoss loss;
  optimizers::Adam optimizer(model->NamedParameters(), FLAGS_lr);
  TrainerState state;
  if (!FLAGS_resume.empty()) {
    Checkpoint::Load(FLAGS_resume, *model, &optimizer, state, nullptr);
  }
  CHECK_GE(state.consumed_train_samples, 0);
  CHECK_EQ(state.consumed_train_samples % samples, 0);
  const auto first_epoch = state.consumed_train_samples / samples;
  CHECK_EQ(state.global_step, first_epoch * steps_per_epoch)
      << "Resume with the original dataset and batch size";
  CHECK_LE(first_epoch, FLAGS_num_epoch);

  for (auto epoch = first_epoch; epoch < FLAGS_num_epoch; ++epoch) {
    train->Shuffle(FLAGS_seed + static_cast<uint32_t>(epoch));
    model->Train();
    double total_loss = 0;
    for (const auto &[image, labels] : train_loader) {
      optimizer.ZeroGrad();
      auto batch = std::make_shared<Tensor>(image->To(device));
      auto targets = std::make_shared<Tensor>(labels->To(device));
      const auto logits = (*model)({Images(batch)}).front();
      const auto objective = loss({logits, targets}).front();
      objective->Backward();
      const auto objective_cpu = objective->To(Device());
      const auto value = *static_cast<const float *>(objective_cpu.DataPtr());
      CHECK(std::isfinite(value)) << "Non-finite training loss";
      optimizer.Step();
      state.consumed_train_samples += image->Dims()[0];
      ++state.global_step;
      total_loss += value * image->Dims()[0];
    }
    LOG(INFO) << "epoch=" << epoch + 1 << " global_step=" << state.global_step
              << " train_loss=" << total_loss / samples;
    Evaluate(*model, loss, test_loader, device);
    if (!FLAGS_checkpoint_dir.empty()) {
      const auto path = std::filesystem::path(FLAGS_checkpoint_dir) /
                        std::format("epoch-{}", epoch + 1);
      CHECK(!std::filesystem::exists(path)) << "Checkpoint exists: " << path;
      Checkpoint::Save(path, *model, &optimizer, state, nullptr);
    }
  }
  if (first_epoch == FLAGS_num_epoch) {
    Evaluate(*model, loss, test_loader, device);
  }
  return 0;
}
