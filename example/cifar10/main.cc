#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numbers>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dataloader.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/dataset.h"
#include "example/cifar10/net.h"
#include "example/common/cli.h"

DEFINE_string(dataset, "", "Directory containing CIFAR-10 binary batches");
DEFINE_string(model, "resnet18", "Model architecture: resnet18 or mobilenetv2");
DEFINE_string(config, "example/cifar10/resnet18.cfg",
              "Shared ResNet configuration");
DEFINE_string(device, "cpu", "Device (cpu/cuda)");
DEFINE_int32(bs, 128, "Batch size");
DEFINE_int32(num_epoch, 20, "Number of epochs");
DEFINE_double(lr, 0.1, "Initial learning rate for plain SGD with cosine decay");
DEFINE_double(momentum, 0.9, "SGD momentum");
DEFINE_double(weight_decay, 5e-4, "SGD weight decay");
DEFINE_double(mixup_alpha, 0.0,
              "MixUp Beta distribution alpha; zero disables MixUp");
DEFINE_double(cutmix_alpha, 0.0,
              "CutMix Beta distribution alpha; zero disables CutMix");
DEFINE_string(checkpoint_dir, "", "Directory for epoch-boundary checkpoints");
DEFINE_string(resume, "", "Resume from an epoch-boundary checkpoint");
DEFINE_uint32(seed, 42, "Model and augmentation seed");
DEFINE_bool(augment, true, "Random crop (padding 4) and horizontal flip");
DEFINE_uint64(train_limit, 0, "Training subset size, zero selects all 50000");
DEFINE_uint64(test_limit, 0, "Test subset size, zero selects all 10000");
DEFINE_uint64(validation_size, 0,
              "Hold out this many CIFAR-10 training samples for validation");
DEFINE_int32(log_interval, 50, "Training steps between log messages");

using namespace infini_train;

namespace {
float ReadLoss(const std::shared_ptr<Tensor> &loss) {
  const auto host = loss->To(Device());
  const float value = *static_cast<const float *>(host.DataPtr());
  CHECK(std::isfinite(value)) << "Non-finite loss";
  return value;
}

std::pair<double, double> Evaluate(nn::Module *network,
                                   const DataLoader &loader, Device device) {
  network->Eval();
  autograd::NoGradGuard no_grad;
  nn::CrossEntropyLoss criterion;
  double loss_sum = 0.0;
  size_t correct = 0;
  size_t count = 0;
  for (const auto &[images, labels] : loader) {
    const size_t batch = images->Dims()[0];
    auto input = std::make_shared<Tensor>(images->To(device));
    input = input->View({static_cast<int64_t>(batch), 3, 32, 32});
    auto target = std::make_shared<Tensor>(labels->To(device));
    auto logits = (*network)({input})[0];
    loss_sum += ReadLoss(criterion({logits, target})[0]) * batch;
    const auto host = logits->To(Device());
    const auto *values = static_cast<const float *>(host.DataPtr());
    const auto *classes = static_cast<const int64_t *>(labels->DataPtr());
    for (size_t index = 0; index < batch; ++index) {
      const auto *row = values + index * 10;
      correct += std::max_element(row, row + 10) - row == classes[index];
    }
    count += batch;
  }
  return {loss_sum / count, static_cast<double>(correct) / count};
}
}  // namespace

int main(int argc, char **argv) {
  example::ParseModelFlags(&argc, &argv, "example/cifar10/");
  google::InitGoogleLogging(argv[0]);
  CHECK(FLAGS_device == "cpu" || FLAGS_device == "cuda");
  CHECK_GT(FLAGS_bs, 0);
  CHECK_GT(FLAGS_num_epoch, 0);
  CHECK_GT(FLAGS_lr, 0.0);
  CHECK_GE(FLAGS_mixup_alpha, 0.0);
  CHECK_GE(FLAGS_cutmix_alpha, 0.0);
  CHECK(!(FLAGS_mixup_alpha > 0.0 && FLAGS_cutmix_alpha > 0.0))
      << "Enable either MixUp or CutMix in one training run";
  CHECK_GT(FLAGS_log_interval, 0);
  nn::parallel::ModelParallelConfig parallel_config;
  nn::parallel::global::GlobalEnv::Instance().Init(1, parallel_config);
  const Device device(FLAGS_device == "cuda" ? Device::DeviceType::kCUDA
                                             : Device::DeviceType::kCPU,
                      0);
  const bool use_validation = FLAGS_validation_size > 0;
  constexpr size_t kTrainingSampleCount = 50000;
  CHECK_LT(FLAGS_validation_size, kTrainingSampleCount);
  const size_t training_limit =
      use_validation && FLAGS_train_limit == 0
          ? kTrainingSampleCount - FLAGS_validation_size
          : FLAGS_train_limit;
  CHECK_LE(training_limit, kTrainingSampleCount - FLAGS_validation_size);
  auto train = std::make_shared<example::cifar10::CIFAR10Dataset>(
      FLAGS_dataset, true, FLAGS_augment, FLAGS_seed, training_limit);
  auto evaluation =
      use_validation
          ? std::make_shared<example::cifar10::CIFAR10Dataset>(
                FLAGS_dataset, true, false, FLAGS_seed, FLAGS_validation_size,
                training_limit)
          : std::make_shared<example::cifar10::CIFAR10Dataset>(
                FLAGS_dataset, false, false, FLAGS_seed, FLAGS_test_limit);
  const DataLoader train_loader(train, FLAGS_bs);
  const DataLoader evaluation_loader(evaluation, FLAGS_bs);
  CHECK(FLAGS_model == "resnet18" || FLAGS_model == "mobilenetv2")
      << "Unsupported model: " << FLAGS_model;
  std::shared_ptr<nn::Module> network;
  if (FLAGS_model == "resnet18") {
    network = std::make_shared<example::cifar10::ResNet18>(
        example::cifar10::ReadResNetConfig(FLAGS_config), FLAGS_seed);
  } else {
    auto mobilenet = std::make_shared<example::cifar10::MobileNetV2>(10);
    mobilenet->InitializeWeights(FLAGS_seed);
    network = std::move(mobilenet);
  }
  network->To(device);
  optimizers::SGD optimizer(network->NamedParameters(), FLAGS_lr,
                            FLAGS_momentum, FLAGS_weight_decay);
  nn::CrossEntropyLoss criterion;
  auto *runtime = core::GetDeviceGuardImpl(device.type());
  std::cout << std::setprecision(8) << "model=" << FLAGS_model
            << " optimizer=sgd"
            << " train_samples=" << train->Size()
            << (use_validation ? " validation_samples=" : " test_samples=")
            << evaluation->Size() << " bs=" << FLAGS_bs
            << " validation_size=" << FLAGS_validation_size
            << " augment=" << FLAGS_augment << " seed=" << FLAGS_seed
            << " momentum=" << FLAGS_momentum
            << " weight_decay=" << FLAGS_weight_decay
            << " mixup_alpha=" << FLAGS_mixup_alpha
            << " cutmix_alpha=" << FLAGS_cutmix_alpha
            << " device=" << FLAGS_device << std::endl;
  int64_t step = 0;
  int first_epoch = 0;
  if (!FLAGS_resume.empty()) {
    TrainerState trainer_state;
    Checkpoint::Load(FLAGS_resume, *network, &optimizer, trainer_state,
                     nullptr);
    step = trainer_state.global_step;
    CHECK_GT(train->Size(), 0U);
    CHECK_EQ(trainer_state.consumed_train_samples % train->Size(), 0)
        << "CIFAR-10 checkpoint must be saved at an epoch boundary";
    first_epoch =
        static_cast<int>(trainer_state.consumed_train_samples / train->Size());
    CHECK_LE(first_epoch, FLAGS_num_epoch);
    std::cout << "resumed_epoch=" << first_epoch << " step=" << step
              << std::endl;
  }
  for (int epoch = first_epoch; epoch < FLAGS_num_epoch; ++epoch) {
    network->Train();
    train->SetEpoch(epoch);
    const float lr =
        FLAGS_lr * 0.5 *
        (1.0 + std::cos(std::numbers::pi * epoch / FLAGS_num_epoch));
    optimizer.set_learning_rate(lr);
    runtime->SynchronizeDevice(device);
    if (device.type() == Device::DeviceType::kCUDA) {
      runtime->ResetMemPoolHighWatermarks(device);
    }
    const auto start = std::chrono::steady_clock::now();
    double loss_sum = 0.0;
    size_t samples = 0;
    size_t batch_index = 0;
    for (const auto &[images, labels] : train_loader) {
      const int64_t batch = images->Dims()[0];
      std::shared_ptr<Tensor> input;
      float mixup_lambda = 1.0f;
      std::shared_ptr<Tensor> mixed_targets;
      if (FLAGS_mixup_alpha > 0.0) {
        std::seed_seq seed_sequence{FLAGS_seed, static_cast<uint32_t>(epoch),
                                    static_cast<uint32_t>(batch_index)};
        std::mt19937 generator(seed_sequence);
        std::gamma_distribution<double> gamma(FLAGS_mixup_alpha, 1.0);
        const double first = gamma(generator);
        const double second = gamma(generator);
        mixup_lambda = static_cast<float>(first / (first + second));

        std::vector<int64_t> permutation(static_cast<size_t>(batch));
        std::iota(permutation.begin(), permutation.end(), 0);
        std::shuffle(permutation.begin(), permutation.end(), generator);

        auto mixed_images = std::make_shared<Tensor>(
            images->Dims(), images->Dtype(), images->GetDevice());
        mixed_targets = std::make_shared<Tensor>(
            labels->Dims(), labels->Dtype(), labels->GetDevice());
        const auto *image_values =
            static_cast<const float *>(images->DataPtr());
        const auto *label_values =
            static_cast<const int64_t *>(labels->DataPtr());
        auto *mixed_image_values =
            static_cast<float *>(mixed_images->DataPtr());
        auto *mixed_target_values =
            static_cast<int64_t *>(mixed_targets->DataPtr());
        const size_t image_size = images->NumElements() / batch;
        for (int64_t sample = 0; sample < batch; ++sample) {
          const auto paired_sample = permutation[static_cast<size_t>(sample)];
          mixed_target_values[sample] = label_values[paired_sample];
          for (size_t pixel = 0; pixel < image_size; ++pixel) {
            const size_t offset =
                static_cast<size_t>(sample) * image_size + pixel;
            const size_t paired_offset =
                static_cast<size_t>(paired_sample) * image_size + pixel;
            mixed_image_values[offset] =
                mixup_lambda * image_values[offset] +
                (1.0f - mixup_lambda) * image_values[paired_offset];
          }
        }
        input = std::make_shared<Tensor>(mixed_images->To(device));
      } else if (FLAGS_cutmix_alpha > 0.0) {
        std::seed_seq seed_sequence{FLAGS_seed, static_cast<uint32_t>(epoch),
                                    static_cast<uint32_t>(batch_index)};
        std::mt19937 generator(seed_sequence);
        std::gamma_distribution<double> gamma(FLAGS_cutmix_alpha, 1.0);
        const double first = gamma(generator);
        const double second = gamma(generator);
        const float sampled_lambda =
            static_cast<float>(first / (first + second));

        std::vector<int64_t> permutation(static_cast<size_t>(batch));
        std::iota(permutation.begin(), permutation.end(), 0);
        std::shuffle(permutation.begin(), permutation.end(), generator);

        std::uniform_int_distribution<int> center(0, 31);
        const int center_x = center(generator);
        const int center_y = center(generator);
        const int cut_width = static_cast<int>(
            std::round(32.0 * std::sqrt(1.0 - sampled_lambda)));
        const int cut_height = cut_width;
        const int x1 = std::max(center_x - cut_width / 2, 0);
        const int y1 = std::max(center_y - cut_height / 2, 0);
        const int x2 = std::min(center_x + (cut_width + 1) / 2, 32);
        const int y2 = std::min(center_y + (cut_height + 1) / 2, 32);
        mixup_lambda =
            1.0f - static_cast<float>((x2 - x1) * (y2 - y1)) / 1024.0f;

        auto mixed_images = std::make_shared<Tensor>(
            images->Dims(), images->Dtype(), images->GetDevice());
        mixed_targets = std::make_shared<Tensor>(
            labels->Dims(), labels->Dtype(), labels->GetDevice());
        const auto *image_values =
            static_cast<const float *>(images->DataPtr());
        const auto *label_values =
            static_cast<const int64_t *>(labels->DataPtr());
        auto *mixed_image_values =
            static_cast<float *>(mixed_images->DataPtr());
        auto *mixed_target_values =
            static_cast<int64_t *>(mixed_targets->DataPtr());
        const size_t image_size = images->NumElements() / batch;
        for (int64_t sample = 0; sample < batch; ++sample) {
          const auto paired_sample = permutation[static_cast<size_t>(sample)];
          mixed_target_values[sample] = label_values[paired_sample];
          for (size_t pixel = 0; pixel < image_size; ++pixel) {
            const size_t row = (pixel % 1024) / 32;
            const size_t column = pixel % 32;
            const bool in_cutmix_box = row >= static_cast<size_t>(y1) &&
                                       row < static_cast<size_t>(y2) &&
                                       column >= static_cast<size_t>(x1) &&
                                       column < static_cast<size_t>(x2);
            const size_t offset =
                static_cast<size_t>(sample) * image_size + pixel;
            const size_t paired_offset =
                static_cast<size_t>(paired_sample) * image_size + pixel;
            mixed_image_values[offset] = in_cutmix_box
                                             ? image_values[paired_offset]
                                             : image_values[offset];
          }
        }
        input = std::make_shared<Tensor>(mixed_images->To(device));
      } else {
        input = std::make_shared<Tensor>(images->To(device));
      }
      input = input->View({batch, 3, 32, 32});
      auto target = std::make_shared<Tensor>(labels->To(device));
      if (mixed_targets != nullptr) {
        mixed_targets = std::make_shared<Tensor>(mixed_targets->To(device));
      }
      optimizer.ZeroGrad();
      auto logits = (*network)({input})[0];
      auto loss = criterion({logits, target})[0];
      if (mixed_targets != nullptr) {
        auto paired_loss = criterion({logits, mixed_targets})[0];
        loss = mixup_lambda * loss + (1.0f - mixup_lambda) * paired_loss;
      }
      loss->Backward();
      optimizer.Step();
      const float current_loss = ReadLoss(loss);
      loss_sum += current_loss * batch;
      samples += batch;
      ++step;
      if (step % FLAGS_log_interval == 0) {
        std::cout << "epoch=" << epoch + 1 << " step=" << step << " lr=" << lr
                  << " train_loss=" << current_loss << std::endl;
      }
      ++batch_index;
    }
    runtime->SynchronizeDevice(device);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    size_t peak_used_mb = 0;
    size_t peak_reserved_mb = 0;
    if (device.type() == Device::DeviceType::kCUDA) {
      const auto peaks = runtime->GetMemPoolPeakMB(device);
      peak_used_mb = peaks.first;
      peak_reserved_mb = peaks.second;
    }
    const auto [evaluation_loss, accuracy] =
        Evaluate(network.get(), evaluation_loader, device);
    std::cout << "epoch=" << epoch + 1 << " step=" << step << " lr=" << lr
              << " train_loss=" << loss_sum / samples
              << (use_validation ? " validation_loss=" : " test_loss=")
              << evaluation_loss
              << (use_validation ? " validation_accuracy=" : " test_accuracy=")
              << accuracy << " train_seconds=" << seconds
              << " train_samples_per_second=" << samples / seconds
              << " mean_step_ms="
              << seconds * 1000.0 / ((samples + FLAGS_bs - 1) / FLAGS_bs)
              << " peak_pool_used_mb=" << peak_used_mb
              << " peak_pool_reserved_mb=" << peak_reserved_mb << std::endl;

    if (!FLAGS_checkpoint_dir.empty()) {
      TrainerState trainer_state;
      trainer_state.global_step = step;
      trainer_state.consumed_train_samples =
          static_cast<int64_t>((epoch + 1) * train->Size());
      Checkpoint::Save(FLAGS_checkpoint_dir, *network, &optimizer,
                       trainer_state, nullptr);
      std::cout << "checkpoint_saved=" << FLAGS_checkpoint_dir
                << " completed_epoch=" << epoch + 1 << std::endl;
    }
  }
}
#include <stddef.h>
