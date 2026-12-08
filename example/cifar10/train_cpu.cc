#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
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
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/dataset.h"
#include "example/cifar10/mobilenetv2.h"
#include "example/cifar10/resnet18.h"
#include "example/common/cli.h"

DEFINE_string(arch, "resnet18", "Architecture: resnet18 or mobilenetv2");
DEFINE_string(dataset, "", "Path to the extracted cifar-10-batches-bin");
DEFINE_int32(batch_size, 8, "Mini-batch size");
DEFINE_string(device, "cpu", "Training backend: cpu or cuda (device 0)");
DEFINE_int32(epochs, 0,
             "Total training epochs (if > 0, overrides --train_steps)");
DEFINE_int32(train_steps, 16,
             "Training steps to run in this invocation when --epochs=0");
DEFINE_int32(eval_batches, 16,
             "Held-out batches per evaluation (0 = full test split)");
DEFINE_bool(eval_each_epoch, true,
            "Evaluate test set at the end of every completed epoch");
DEFINE_bool(augment, true,
            "Enable CIFAR-10 random crop (pad=4) and horizontal flip");
DEFINE_int32(log_interval, 1,
             "Steps between D2H loss sync and step log emission");
DEFINE_double(lr, 0.01, "Initial SGD learning rate");
DEFINE_double(momentum, 0.9, "SGD momentum; set 0 for plain SGD");
DEFINE_double(weight_decay, 0.0005, "Coupled SGD weight decay");
DEFINE_int32(schedule_steps, 0,
             "Cosine decay horizon in steps; 0 = constant LR, <0 = auto total");
DEFINE_string(save_checkpoint, "",
              "Save final state to a framework checkpoint directory");
DEFINE_string(resume_checkpoint, "",
              "Resume from a framework checkpoint directory");
DEFINE_uint32(seed, 2026,
              "Seed for weight initialization, shuffle, augmentation");

namespace {
using infini_train::Device;
using infini_train::Tensor;
using infini_train::example::cifar10::CifarMobileNetV2;
using infini_train::example::cifar10::CifarResNet18;
namespace nn = infini_train::nn;

std::shared_ptr<Tensor> AsNchw(const std::shared_ptr<Tensor> &batch) {
  // Existing DataLoader stacks examples into contiguous [N, 3072].
  CHECK_EQ(batch->Dims().size(), 2);
  CHECK_EQ(batch->Dims()[1], 3 * 32 * 32);
  return batch->View({batch->Dims()[0], 3, 32, 32});
}

std::shared_ptr<Tensor> ToDevice(const std::shared_ptr<Tensor> &source,
                                 Device device) {
  if (source->GetDevice() == device) {
    return source;
  }
  return std::make_shared<Tensor>(source->To(device));
}

void Sync(Device device) {
  if (device.IsCUDA()) {
    infini_train::core::GetDeviceGuardImpl(device.type())
        ->SynchronizeDevice(device);
  }
}

size_t PeakMemMB(Device device) {
  if (!device.IsCUDA()) {
    return 0;
  }
  return infini_train::core::GetDeviceGuardImpl(device.type())
      ->GetMemPoolPeakMB(device)
      .first;
}

void SeedWeights(nn::Module *model, uint32_t seed) {
  std::mt19937 generator(seed);
  for (const auto &[name, param] : model->NamedParameters()) {
    const auto &dims = param->Dims();
    if (dims.size() == 4) {
      const auto fan_out = static_cast<float>(dims[0] * dims[2] * dims[3]);
      nn::init::Normal(param, 0.0f, std::sqrt(2.0f / fan_out),
                       std::mt19937(generator()));
    } else if (name == "fc.weight" || name == "fc.bias") {
      const float bound =
          1.0f / std::sqrt(static_cast<float>(
                     model->StateDict().at("fc.weight")->Dims()[1]));
      nn::init::Uniform(param, -bound, bound, std::mt19937(generator()));
    }
  }
}

struct Metrics {
  double loss_sum = 0.0;
  int64_t correct = 0;
  int64_t samples = 0;
};

Metrics Eval(nn::Module *model, nn::CrossEntropyLoss *loss_fn,
             const infini_train::DataLoader &loader, int max_batches,
             Device device) {
  model->Eval();
  const infini_train::autograd::NoGradGuard no_grad;
  Metrics result;
  int batches = 0;
  for (auto it = loader.begin(); it != loader.end() && batches < max_batches;
       ++it, ++batches) {
    const auto [batch, labels] = *it;
    const auto x = ToDevice(AsNchw(batch), device);
    const auto target = ToDevice(labels, device);
    const auto logits = (*model)({x})[0];
    CHECK(logits->GetDevice() == device);
    const auto loss = (*loss_fn)({logits, target})[0];
    const auto host_loss = ToDevice(loss, Device());
    const auto host_logits = ToDevice(logits, Device());
    Sync(device);
    const float value = *static_cast<const float *>(host_loss->DataPtr());
    CHECK(std::isfinite(value));
    const auto n = logits->Dims()[0];
    const auto *scores = static_cast<const float *>(host_logits->DataPtr());
    const auto *targets = static_cast<const int64_t *>(labels->DataPtr());
    for (int64_t i = 0; i < n; ++i) {
      const auto *row = scores + i * 10;
      result.correct += std::max_element(row, row + 10) - row == targets[i];
    }
    result.samples += n;
    result.loss_sum += static_cast<double>(value) * n;
  }
  CHECK_GT(result.samples, 0);
  return result;
}

void PrintEval(const char *label, const Metrics &metrics) {
  const double test_loss = metrics.loss_sum / metrics.samples;
  const double test_accuracy = 100.0 * metrics.correct / metrics.samples;
  std::cout << label << " samples=" << metrics.samples
            << " test_loss=" << test_loss << " test_accuracy=" << test_accuracy
            << " eval_loss=" << test_loss
            << " eval_accuracy_pct=" << test_accuracy << '\n';
}
}  // namespace

int main(int argc, char **argv) {
  infini_train::example::ParseModelFlags(&argc, &argv,
                                         "example/cifar10/train_cpu.cc");
  google::InitGoogleLogging(argv[0]);
  infini_train::nn::parallel::ModelParallelConfig model_parallel_config;
  infini_train::nn::parallel::global::GlobalEnv::Instance().Init(
      /*nthread_per_process=*/1, model_parallel_config);

  CHECK(FLAGS_arch == "resnet18" || FLAGS_arch == "mobilenetv2");
  CHECK(FLAGS_device == "cpu" || FLAGS_device == "cuda");
#ifndef USE_CUDA
  CHECK_NE(FLAGS_device, "cuda") << "Build with USE_CUDA=ON first";
#endif
  const Device device =
      FLAGS_device == "cuda" ? Device(Device::DeviceType::kCUDA, 0) : Device();
  CHECK(!FLAGS_dataset.empty()) << "Pass --dataset=cifar-10-batches-bin";
  CHECK_GT(FLAGS_batch_size, 0);
  CHECK_GE(FLAGS_epochs, 0);
  if (FLAGS_epochs == 0) {
    CHECK_GT(FLAGS_train_steps, 0);
  }
  CHECK_GE(FLAGS_eval_batches, 0);
  CHECK_GT(FLAGS_log_interval, 0);
  CHECK(std::isfinite(FLAGS_lr) && FLAGS_lr > 0.0);

  auto train = std::make_shared<infini_train::example::cifar10::Cifar10Dataset>(
      std::filesystem::path(FLAGS_dataset), true, FLAGS_seed, FLAGS_augment);
  auto test = std::make_shared<infini_train::example::cifar10::Cifar10Dataset>(
      std::filesystem::path(FLAGS_dataset), false, FLAGS_seed, false);
  infini_train::DataLoader train_loader(train, FLAGS_batch_size);
  const infini_train::DataLoader test_loader(test, FLAGS_batch_size);

  const auto batch_size = static_cast<int64_t>(FLAGS_batch_size);
  const auto batches_per_epoch =
      (static_cast<int64_t>(train->Size()) - 1) / batch_size + 1;
  const int eval_batch_limit = FLAGS_eval_batches == 0
                                   ? std::numeric_limits<int>::max()
                                   : FLAGS_eval_batches;

  const auto base_lr = static_cast<float>(FLAGS_lr);
  const auto momentum = static_cast<float>(FLAGS_momentum);
  const auto weight_decay = static_cast<float>(FLAGS_weight_decay);

  std::shared_ptr<nn::Module> model;
  if (FLAGS_arch == "resnet18") {
    model = std::make_shared<CifarResNet18>();
  } else {
    model = std::make_shared<CifarMobileNetV2>();
  }
  if (FLAGS_resume_checkpoint.empty()) {
    SeedWeights(model.get(), FLAGS_seed);
  }
  model->To(device);
  Sync(device);

  auto optimizer = std::make_shared<infini_train::optimizers::SGD>(
      model->NamedParameters(), base_lr, momentum, weight_decay);

  const int64_t effective_schedule_steps =
      FLAGS_schedule_steps < 0
          ? (FLAGS_epochs > 0
                 ? static_cast<int64_t>(FLAGS_epochs) * batches_per_epoch
                 : static_cast<int64_t>(FLAGS_train_steps))
          : static_cast<int64_t>(FLAGS_schedule_steps);
  auto scheduler = infini_train::CreateLRScheduler(
      optimizer,
      {.lr_decay_style = effective_schedule_steps > 0 ? "cosine" : "constant",
       .lr = base_lr,
       .lr_decay_iters = std::max<int64_t>(effective_schedule_steps, 1)});

  int64_t step = 0;
  int64_t consumed_samples = 0;
  if (!FLAGS_resume_checkpoint.empty()) {
    infini_train::TrainerState trainer_state;
    infini_train::Checkpoint::Load(FLAGS_resume_checkpoint, *model,
                                   optimizer.get(), trainer_state,
                                   scheduler.get());
    CHECK_EQ(trainer_state.rng_seed, static_cast<uint64_t>(FLAGS_seed))
        << "Checkpoint rng_seed does not match --seed";
    step = trainer_state.global_step;
    consumed_samples = trainer_state.consumed_train_samples;
    Sync(device);
  }

  int64_t end_step = 0;
  if (FLAGS_epochs > 0) {
    end_step = static_cast<int64_t>(FLAGS_epochs) * batches_per_epoch;
  } else {
    CHECK_LE(step, std::numeric_limits<int64_t>::max() - FLAGS_train_steps);
    end_step = step + FLAGS_train_steps;
  }

  nn::CrossEntropyLoss loss_fn;
  std::cout << std::setprecision(std::numeric_limits<float>::max_digits10)
            << "train_split=" << train->Size() << " test_split=" << test->Size()
            << " batch_size=" << FLAGS_batch_size
            << " augment=" << (FLAGS_augment ? "true" : "false")
            << " lr=" << FLAGS_lr << " momentum=" << FLAGS_momentum
            << " weight_decay=" << FLAGS_weight_decay
            << " schedule_steps=" << effective_schedule_steps
            << " seed=" << FLAGS_seed << " start_step=" << step
            << " target_step=" << end_step << '\n';
  std::cout << "device=" << FLAGS_device << '\n';

  PrintEval("before",
            Eval(model.get(), &loss_fn, test_loader, eval_batch_limit, device));

  using Clock = std::chrono::steady_clock;
  double total_train_seconds = 0.0;
  int64_t trained = 0;
  model->Train();

  while (step < end_step) {
    const int64_t epoch = step / batches_per_epoch;
    CHECK_LE(epoch, std::numeric_limits<uint32_t>::max());
    train->SetEpoch(static_cast<uint32_t>(epoch));
    int64_t batch_index = step % batches_per_epoch;
    auto it = train_loader.begin();
    for (int64_t skip = 0; skip < batch_index; ++skip) {
      ++it;  // No decoding or augmentation on skipped samples.
    }

    const auto epoch_begin = Clock::now();
    int64_t epoch_samples = 0;
    float last_loss = 0.0f;
    float last_lr = optimizer->learning_rate();

    for (; it != train_loader.end() && step < end_step; ++it, ++batch_index) {
      const auto [batch, target] = *it;
      const auto sample_count = batch->Dims()[0];
      const auto offset = batch_index * batch_size;
      uint64_t order_hash = 14695981039346656037ull;
      for (int64_t j = 0; j < sample_count; ++j) {
        order_hash =
            (order_hash ^ train->SampleIndex(offset + j)) * 1099511628211ull;
      }
      const float lr = optimizer->learning_rate();
      last_lr = lr;
      optimizer->ZeroGrad();
      const auto x = ToDevice(AsNchw(batch), device);
      const auto labels = ToDevice(target, device);
      const auto logits = (*model)({x})[0];
      CHECK(logits->GetDevice() == device);
      const auto loss = loss_fn({logits, labels})[0];
      loss->Backward();
      optimizer->Step();
      scheduler->Step();

      trained += sample_count;
      consumed_samples += sample_count;
      epoch_samples += sample_count;
      ++step;

      const bool is_epoch_end = (step % batches_per_epoch == 0);
      const bool is_final_step = (step == end_step);
      const bool should_log =
          (step % FLAGS_log_interval == 0) || is_epoch_end || is_final_step;
      if (should_log) {
        const auto host_loss = ToDevice(loss, Device());
        Sync(device);
        const float value = *static_cast<const float *>(host_loss->DataPtr());
        CHECK(std::isfinite(value)) << "Non-finite loss at step " << step;
        last_loss = value;
        std::cout << "step=" << step << " epoch=" << epoch
                  << " sample_order_hash=" << order_hash << " lr=" << lr
                  << " train_loss=" << value << '\n';
      }
    }

    Sync(device);
    const double epoch_seconds =
        std::chrono::duration<double>(Clock::now() - epoch_begin).count();
    total_train_seconds += epoch_seconds;

    if (FLAGS_eval_each_epoch && (step % batches_per_epoch == 0)) {
      const double epoch_ips = epoch_samples / std::max(epoch_seconds, 1e-9);
      const auto eval_metrics =
          Eval(model.get(), &loss_fn, test_loader, eval_batch_limit, device);
      const double test_loss = eval_metrics.loss_sum / eval_metrics.samples;
      const double test_accuracy =
          100.0 * eval_metrics.correct / eval_metrics.samples;
      std::cout << "epoch_summary epoch=" << (epoch + 1) << " step=" << step
                << " lr=" << last_lr << " train_loss=" << last_loss
                << " test_loss=" << test_loss
                << " test_accuracy=" << test_accuracy
                << " images_per_second=" << epoch_ips
                << " peak_mem_mb=" << PeakMemMB(device) << '\n';
      model->Train();
    }
  }

  std::cout << "train_samples=" << trained
            << " train_seconds=" << total_train_seconds << " images_per_second="
            << (trained > 0 ? trained / std::max(total_train_seconds, 1e-9)
                            : 0.0)
            << " peak_mem_mb=" << PeakMemMB(device) << std::endl;

  if (!FLAGS_save_checkpoint.empty()) {
    infini_train::TrainerState trainer_state;
    trainer_state.global_step = step;
    trainer_state.consumed_train_samples = consumed_samples;
    trainer_state.epoch = step / batches_per_epoch;
    trainer_state.rng_seed = FLAGS_seed;
    infini_train::Checkpoint::Save(FLAGS_save_checkpoint, *model,
                                   optimizer.get(), trainer_state,
                                   scheduler.get());
    std::cout << "checkpoint_saved_at_step=" << step << '\n';
  }

  PrintEval("after",
            Eval(model.get(), &loss_fn, test_loader, eval_batch_limit, device));
}
