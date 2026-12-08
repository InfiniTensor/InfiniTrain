#include <algorithm>
#include <chrono>
#include <cmath>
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

DEFINE_string(arch, "resnet18", "Architecture: resnet18 or mobilenetv2");
DEFINE_string(dataset, "", "Path to the extracted cifar-10-batches-bin");
DEFINE_int32(batch_size, 8, "Mini-batch size");
DEFINE_string(device, "cpu", "Training backend: cpu or cuda (device 0)");
DEFINE_int32(train_steps, 16, "Training steps to run in this invocation");
DEFINE_int32(eval_batches, 16, "Number of held-out batches per evaluation");
DEFINE_double(lr, 0.01, "Initial SGD learning rate");
DEFINE_double(momentum, 0.9, "SGD momentum; set 0 for plain SGD");
DEFINE_double(weight_decay, 0.0005, "Coupled SGD weight decay");
DEFINE_int32(schedule_steps, 0,
             "Cosine decay horizon in steps; 0 is constant LR");
DEFINE_string(save_checkpoint, "",
              "Save final state to a framework checkpoint directory");
DEFINE_string(resume_checkpoint, "",
              "Resume from a framework checkpoint directory");
DEFINE_uint32(seed, 2026,
              "Seed for weight initialization, shuffle, augmentation");

namespace {
using infini_train::Device;
using infini_train::Tensor;
using infini_train::example::cifar10::CifarResNet18;
namespace nn = infini_train::nn;

std::shared_ptr<Tensor> AsNchw(const std::shared_ptr<Tensor> &batch) {
  // Existing DataLoader stacks examples into contiguous [N, 3072].
  CHECK_EQ(batch->Dims().size(), 2);
  CHECK_EQ(batch->Dims()[1], 3 * 32 * 32);
  return batch->View({batch->Dims()[0], 3, 32, 32});
}

std::shared_ptr<Tensor> On(const std::shared_ptr<Tensor> &source,
                           Device device) {
  if (source->GetDevice() == device) return source;
  auto out = std::make_shared<Tensor>(source->Dims(), source->Dtype(), device);
  out->CopyFrom(*source);
  return out;
}

void Sync(Device device) {
  if (device.IsCUDA())
    infini_train::core::GetDeviceGuardImpl(device.type())
        ->SynchronizeDevice(device);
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
    const auto x = On(AsNchw(batch), device);
    const auto target = On(labels, device);
    const auto logits = (*model)({x})[0];
    CHECK(logits->GetDevice() == device);
    const auto loss = (*loss_fn)({logits, target})[0];
    const auto host_loss = On(loss, Device());
    const auto host_logits = On(logits, Device());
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
  std::cout << label << " samples=" << metrics.samples
            << " eval_loss=" << metrics.loss_sum / metrics.samples
            << " eval_accuracy_pct="
            << (100.0 * metrics.correct / metrics.samples) << '\n';
}
}  // namespace

int main(int argc, char **argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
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
  CHECK_GT(FLAGS_train_steps, 0);
  CHECK_GT(FLAGS_eval_batches, 0);
  CHECK(std::isfinite(FLAGS_lr) && FLAGS_lr > 0.0);
  auto train = std::make_shared<infini_train::example::cifar10::Cifar10Dataset>(
      std::filesystem::path(FLAGS_dataset), true, FLAGS_seed);
  auto test = std::make_shared<infini_train::example::cifar10::Cifar10Dataset>(
      std::filesystem::path(FLAGS_dataset), false, FLAGS_seed);
  infini_train::DataLoader train_loader(train, FLAGS_batch_size);
  const infini_train::DataLoader test_loader(test, FLAGS_batch_size);

  CHECK_GE(FLAGS_schedule_steps, 0);
  const auto batch_size = static_cast<int64_t>(FLAGS_batch_size);
  const auto batches_per_epoch =
      (static_cast<int64_t>(train->Size()) - 1) / batch_size + 1;
  const auto base_lr = static_cast<float>(FLAGS_lr);
  const auto momentum = static_cast<float>(FLAGS_momentum);
  const auto weight_decay = static_cast<float>(FLAGS_weight_decay);
  std::shared_ptr<nn::Module> model;
  if (FLAGS_arch == "resnet18")
    model = std::make_shared<CifarResNet18>();
  else
    model =
        std::make_shared<infini_train::example::cifar10::CifarMobileNetV2>();
  if (FLAGS_resume_checkpoint.empty()) SeedWeights(model.get(), FLAGS_seed);
  model->To(device);
  Sync(device);
  auto optimizer = std::make_shared<infini_train::optimizers::SGD>(
      model->NamedParameters(), base_lr, momentum, weight_decay);
  auto scheduler = infini_train::CreateLRScheduler(
      optimizer,
      {.lr_decay_style = FLAGS_schedule_steps > 0 ? "cosine" : "constant",
       .lr = base_lr,
       .lr_decay_iters = std::max<int64_t>(FLAGS_schedule_steps, 1)});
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
  CHECK_LE(step, std::numeric_limits<int64_t>::max() - FLAGS_train_steps);
  const int64_t end_step = step + FLAGS_train_steps;
  nn::CrossEntropyLoss loss_fn;
  std::cout << std::setprecision(std::numeric_limits<float>::max_digits10)
            << "train_split=" << train->Size() << " test_split=" << test->Size()
            << " batch_size=" << FLAGS_batch_size << " lr=" << FLAGS_lr
            << " momentum=" << FLAGS_momentum
            << " weight_decay=" << FLAGS_weight_decay
            << " schedule_steps=" << FLAGS_schedule_steps
            << " seed=" << FLAGS_seed << " start_step=" << step << '\n';
  std::cout << "device=" << FLAGS_device << '\n';
  PrintEval("before", Eval(model.get(), &loss_fn, test_loader,
                           FLAGS_eval_batches, device));
  using Clock = std::chrono::steady_clock;
  const auto begin = Clock::now();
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
      optimizer->ZeroGrad();
      const auto x = On(AsNchw(batch), device);
      const auto labels = On(target, device);
      const auto logits = (*model)({x})[0];
      CHECK(logits->GetDevice() == device);
      const auto loss = loss_fn({logits, labels})[0];
      loss->Backward();
      optimizer->Step();
      scheduler->Step();
      const auto host_loss = On(loss, Device());
      Sync(device);
      const float value = *static_cast<const float *>(host_loss->DataPtr());
      CHECK(std::isfinite(value)) << "Non-finite loss at step " << step;
      trained += sample_count;
      consumed_samples += sample_count;
      std::cout << "step=" << ++step << " epoch=" << epoch
                << " sample_order_hash=" << order_hash << " lr=" << lr
                << " train_loss=" << value << '\n';
    }
  }
  const double duration =
      std::chrono::duration<double>(Clock::now() - begin).count();
  std::cout << "train_samples=" << trained << " train_seconds=" << duration
            << " images_per_second=" << trained / duration << '\n';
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
  PrintEval("after", Eval(model.get(), &loss_fn, test_loader,
                          FLAGS_eval_batches, device));
}
