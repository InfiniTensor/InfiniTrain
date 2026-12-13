#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <numbers>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef USE_OMP
#include <omp.h>
#endif

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dataloader.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/parallel/comm.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel_config.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/rank.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/nn/parallel/utils.h"
#include "infini_train/include/nn/parallel/work.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/dataset.h"
#include "example/cifar10/net.h"
#include "example/common/cli.h"

DEFINE_string(dataset, "", "Directory containing CIFAR-10 binary batches");
DEFINE_string(model, "resnet18", "Model architecture: resnet18 or mobilenetv2");
DEFINE_bool(
    mobilenet_cifar_stem, false,
    "Use stride-one MobileNetV2 CIFAR stem and first downsampling block");
DEFINE_string(config, "example/cifar10/resnet18.cfg",
              "Shared ResNet configuration");
DEFINE_string(device, "cpu", "Device (cpu/cuda)");
DEFINE_string(dtype, "float32", "Training compute dtype: float32 or bfloat16");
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
DEFINE_int32(nthread_per_process, 1,
             "Number of threads (GPUs) per process for DDP");
DEFINE_int64(max_steps, 0,
             "Maximum training steps to run, zero means unlimited");
DEFINE_string(
    dump_sample_indices_dir, "",
    "If non-empty, dump per-rank consumed original sample indices per epoch");
DEFINE_string(dump_first_step_grads_dir, "",
              "If non-empty, dump step-0 parameter gradients after "
              "FinalizeModelGrads on main rank");
DEFINE_bool(freeze_bn_stats, false,
            "Keep model in eval mode during training steps for deterministic "
            "DDP vs single-GPU gradient checks");

using namespace infini_train;

namespace {
void SyncAllRanks(Device device) {
  if (nn::parallel::global::GetWorldSize() > 1) {
    auto token = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                          DataType::kFLOAT32, device);
    token->Fill(1.0f);
    nn::parallel::comm::AllReduce(token, nn::parallel::comm::ReduceOpType::kSum,
                                  nullptr, true)
        ->Synchronize();
  }
}

void DumpGradients(const nn::Module &module, const std::filesystem::path &dir) {
  std::filesystem::create_directories(dir);
  std::ofstream manifest(dir / "manifest.json");
  CHECK(manifest.is_open());
  manifest << "{\"parameters\":[\n";
  const auto parameters = module.NamedParameters();
  for (size_t index = 0; index < parameters.size(); ++index) {
    const auto &[name, parameter] = parameters[index];
    const auto gradient = parameter->grad();
    CHECK(gradient) << "Missing gradient for " << name;
    CHECK(gradient->Dtype() == DataType::kFLOAT32);
    auto contiguous = gradient->Contiguous();
    const auto host = contiguous->To(Device());
    const auto filename = std::to_string(index) + ".bin";
    std::ofstream output(dir / filename, std::ios::binary);
    CHECK(output.is_open());
    output.write(
        static_cast<const char *>(host.DataPtr()),
        static_cast<std::streamsize>(host.NumElements() * sizeof(float)));
    output.close();
    CHECK(output.good());
    if (index != 0) manifest << ",\n";
    manifest << "{\"name\":" << std::quoted(name) << ",\"shape\":[";
    for (size_t dim = 0; dim < host.Dims().size(); ++dim) {
      if (dim != 0) manifest << ',';
      manifest << host.Dims()[dim];
    }
    manifest << "],\"numel\":" << host.NumElements()
             << ",\"file\":" << std::quoted(filename) << '}';
  }
  manifest << "\n]}\n";
  manifest.close();
  CHECK(manifest.good());
}

float ReadLoss(const std::shared_ptr<Tensor> &loss) {
  const auto float_loss =
      loss->Dtype() == DataType::kFLOAT32
          ? loss
          : std::make_shared<Tensor>(loss->To(DataType::kFLOAT32));
  const auto host = float_loss->To(Device());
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
    std::shared_ptr<Tensor> logits;
    std::shared_ptr<Tensor> loss;
    {
      std::unique_ptr<AutocastGuard> autocast;
      if (FLAGS_dtype == "bfloat16") {
        autocast =
            std::make_unique<AutocastGuard>(device.type(), DataType::kBFLOAT16);
      }
      logits = (*network)({input})[0];
      loss = criterion({logits, target})[0];
    }
    loss_sum += ReadLoss(loss) * batch;
    const auto float_logits =
        logits->Dtype() == DataType::kFLOAT32
            ? logits
            : std::make_shared<Tensor>(logits->To(DataType::kFLOAT32));
    const auto host = float_logits->To(Device());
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
void Train(const nn::parallel::Rank &rank) {
  nn::parallel::global::thread_global_rank = rank.GlobalRank();
  const int ddp_world_size = nn::parallel::global::GetWorldSize();
  CHECK_EQ(ddp_world_size, nn::parallel::global::GetDataParallelSize());
  const int ddp_rank = rank.GlobalRank();
  if (ddp_world_size > 1) CHECK_EQ(FLAGS_device, "cuda");
  const Device device(FLAGS_device == "cuda" ? Device::DeviceType::kCUDA
                                             : Device::DeviceType::kCPU,
                      ddp_world_size > 1 ? nn::parallel::global::GetDeviceIndex(
                                               rank.thread_rank())
                                         : 0);
  auto *runtime = core::GetDeviceGuardImpl(device.type());
  runtime->SetDevice(device);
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
  std::shared_ptr<DataLoader> train_loader;
  if (ddp_world_size > 1) {
    train_loader = std::make_shared<DistributedDataLoader>(
        train, FLAGS_bs, ddp_rank, ddp_world_size);
  } else {
    train_loader = std::make_shared<DataLoader>(train, FLAGS_bs);
  }
  const size_t global_batch_size =
      static_cast<size_t>(ddp_world_size) * FLAGS_bs;
  const size_t samples_per_epoch =
      ddp_world_size > 1 ? train->Size() / global_batch_size * global_batch_size
                         : train->Size();
  CHECK_GT(samples_per_epoch, 0U);
  const DataLoader evaluation_loader(evaluation, FLAGS_bs);
  CHECK(FLAGS_model == "resnet18" || FLAGS_model == "mobilenetv2")
      << "Unsupported model: " << FLAGS_model;
  std::shared_ptr<nn::Module> base_module;
  {
    static std::mutex model_init_mutex;
    std::lock_guard<std::mutex> lock(model_init_mutex);
#ifdef USE_OMP
    const int previous_threads = omp_get_max_threads();
    omp_set_num_threads(1);
#endif
    if (FLAGS_model == "resnet18") {
      base_module = std::make_shared<example::cifar10::ResNet18>(
          example::cifar10::ReadResNetConfig(FLAGS_config), FLAGS_seed);
    } else {
      auto mobilenet = std::make_shared<example::cifar10::MobileNetV2>(
          10, FLAGS_mobilenet_cifar_stem);
      mobilenet->InitializeWeights(FLAGS_seed);
      base_module = std::move(mobilenet);
    }
#ifdef USE_OMP
    omp_set_num_threads(previous_threads);
#endif
  }
  base_module->To(device);
  std::shared_ptr<nn::Module> model = base_module;
  if (ddp_world_size > 1) {
    const auto *process_group =
        nn::parallel::ProcessGroupFactory::Instance()->GetOrCreate(
            nn::parallel::GetDataParallelWithContextProcessGroupName(ddp_rank),
            nn::parallel::GetDataParallelWithContextGroupRanks(ddp_rank));
    process_group->Broadcast(base_module->Parameters(), 0, true)->Synchronize();
    process_group->Broadcast(base_module->Buffers(), 0, true)->Synchronize();
    nn::parallel::DistributedDataParallelConfig ddp_config{.zero_stage = 0};
    model = std::make_shared<nn::parallel::DistributedDataParallel>(
        base_module, rank, ddp_config);
  }
  optimizers::SGD optimizer(model->NamedParameters(), FLAGS_lr, FLAGS_momentum,
                            FLAGS_weight_decay);
  nn::CrossEntropyLoss criterion;
  if (rank.IsMainRank())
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
              << " device=" << FLAGS_device << " dtype=" << FLAGS_dtype
              << std::endl;
  int64_t step = 0;
  int first_epoch = 0;
  if (!FLAGS_resume.empty()) {
    TrainerState trainer_state;
    Checkpoint::Load(FLAGS_resume, *model, &optimizer, trainer_state, nullptr);
    step = trainer_state.global_step;
    CHECK_GE(trainer_state.consumed_train_samples, 0);
    CHECK_EQ(trainer_state.consumed_train_samples % samples_per_epoch, 0)
        << "CIFAR-10 checkpoint must be saved at an epoch boundary";
    first_epoch = static_cast<int>(trainer_state.consumed_train_samples /
                                   samples_per_epoch);
    CHECK_LE(first_epoch, FLAGS_num_epoch);
    if (rank.IsMainRank())
      std::cout << "resumed_epoch=" << first_epoch << " step=" << step
                << std::endl;
  }
  for (int epoch = first_epoch;
       epoch < FLAGS_num_epoch &&
       (FLAGS_max_steps == 0 || step < FLAGS_max_steps);
       ++epoch) {
    model->Train();
    if (FLAGS_freeze_bn_stats) model->Eval();
    train->SetEpoch(epoch);
    const size_t batches_per_epoch =
        ddp_world_size > 1 ? samples_per_epoch / global_batch_size
                           : (samples_per_epoch + FLAGS_bs - 1) / FLAGS_bs;
    const size_t batches_to_run =
        FLAGS_max_steps > 0
            ? std::min(batches_per_epoch,
                       static_cast<size_t>(FLAGS_max_steps - step))
            : batches_per_epoch;
    if (!FLAGS_dump_sample_indices_dir.empty()) {
      std::filesystem::create_directories(FLAGS_dump_sample_indices_dir);
      const auto path = std::filesystem::path(FLAGS_dump_sample_indices_dir) /
                        ("rank_" + std::to_string(ddp_rank) + "_epoch_" +
                         std::to_string(epoch) + ".txt");
      std::ofstream output(path);
      CHECK(output.is_open());
      for (size_t b = 0; b < batches_to_run; ++b) {
        const size_t start_index = (b * ddp_world_size + ddp_rank) * FLAGS_bs;
        const size_t end_index =
            std::min(start_index + FLAGS_bs, train->Size());
        for (size_t index = start_index; index < end_index; ++index) {
          output << train->SampleIndex(index) << '\n';
        }
      }
      output.close();
      CHECK(output.good());
    }
    const float lr =
        FLAGS_lr * 0.5 *
        (1.0 + std::cos(std::numbers::pi * epoch / FLAGS_num_epoch));
    optimizer.set_learning_rate(lr);
    runtime->SynchronizeDevice(device);
    if (device.type() == Device::DeviceType::kCUDA) {
      runtime->ResetMemPoolHighWatermarks(device);
    }
    SyncAllRanks(device);
    const auto start = std::chrono::steady_clock::now();
    auto loss_accumulator = std::make_shared<Tensor>(
        std::vector<int64_t>{}, DataType::kFLOAT32, device);
    loss_accumulator->Fill(0.0f);
    float logged_loss_sum = 0.0f;
    size_t logged_samples = 0;
    size_t samples = 0;
    size_t batch_index = 0;
    for (const auto &[images, labels] : *train_loader) {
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
      std::shared_ptr<Tensor> loss;
      {
        std::unique_ptr<AutocastGuard> autocast;
        if (FLAGS_dtype == "bfloat16") {
          autocast = std::make_unique<AutocastGuard>(device.type(),
                                                     DataType::kBFLOAT16);
        }
        auto logits = (*model)({input})[0];
        loss = criterion({logits, target})[0];
        if (mixed_targets != nullptr) {
          auto paired_loss = criterion({logits, mixed_targets})[0];
          loss = mixup_lambda * loss + (1.0f - mixup_lambda) * paired_loss;
        }
      }
      loss->Backward();
      if (ddp_world_size > 1) nn::parallel::FinalizeModelGrads({model});
      if (!FLAGS_dump_first_step_grads_dir.empty() && step == 0 &&
          rank.IsMainRank()) {
        runtime->SynchronizeDevice(device);
        DumpGradients(*base_module, FLAGS_dump_first_step_grads_dir);
      }
      optimizer.Step();
      {
        autograd::NoGradGuard no_grad;
        const auto float_loss =
            loss->Dtype() == DataType::kFLOAT32
                ? loss
                : std::make_shared<Tensor>(loss->To(DataType::kFLOAT32));
        loss_accumulator =
            loss_accumulator->Add(float_loss->Mul(static_cast<float>(batch)));
      }
      samples += batch;
      ++step;
      if (rank.IsMainRank() && step % FLAGS_log_interval == 0) {
        const float cumulative_loss = ReadLoss(loss_accumulator);
        const float interval_loss = cumulative_loss - logged_loss_sum;
        const size_t interval_samples = samples - logged_samples;
        std::cout << "epoch=" << epoch + 1 << " step=" << step << " lr=" << lr
                  << " train_loss="
                  << interval_loss / static_cast<float>(interval_samples)
                  << std::endl;
        logged_loss_sum = cumulative_loss;
        logged_samples = samples;
      }
      ++batch_index;
      if (FLAGS_max_steps > 0 && step >= FLAGS_max_steps) break;
    }
    runtime->SynchronizeDevice(device);
    SyncAllRanks(device);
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
    if (rank.IsMainRank()) {
      if (logged_samples != samples) {
        logged_loss_sum = ReadLoss(loss_accumulator);
      }
      const double train_loss = logged_loss_sum / samples;
      const auto [evaluation_loss, accuracy] =
          Evaluate(base_module.get(), evaluation_loader, device);
      std::cout << "epoch=" << epoch + 1 << " step=" << step << " lr=" << lr
                << " train_loss=" << train_loss
                << (use_validation ? " validation_loss=" : " test_loss=")
                << evaluation_loss
                << (use_validation ? " validation_accuracy="
                                   : " test_accuracy=")
                << accuracy << " train_seconds=" << seconds
                << " train_samples_per_second="
                << samples * ddp_world_size / seconds << " mean_step_ms="
                << seconds * 1000.0 / ((samples + FLAGS_bs - 1) / FLAGS_bs)
                << " peak_pool_used_mb=" << peak_used_mb
                << " peak_pool_reserved_mb=" << peak_reserved_mb
                << " world_size=" << ddp_world_size << std::endl;
    }

    if (!FLAGS_checkpoint_dir.empty() && batch_index == batches_per_epoch) {
      TrainerState trainer_state;
      trainer_state.global_step = step;
      trainer_state.consumed_train_samples =
          static_cast<int64_t>((epoch + 1) * samples_per_epoch);
      trainer_state.ddp_size = ddp_world_size;
      Checkpoint::Save(FLAGS_checkpoint_dir, *model, &optimizer, trainer_state,
                       nullptr);
      if (rank.IsMainRank())
        std::cout << "checkpoint_saved=" << FLAGS_checkpoint_dir
                  << " completed_epoch=" << epoch + 1 << std::endl;
    }
  }
}
}  // namespace

int main(int argc, char **argv) {
  example::ParseModelFlags(&argc, &argv, "example/cifar10/");
  google::InitGoogleLogging(argv[0]);
  CHECK(FLAGS_device == "cpu" || FLAGS_device == "cuda");
  CHECK(FLAGS_dtype == "float32" || FLAGS_dtype == "bfloat16");
  if (FLAGS_dtype == "bfloat16") CHECK_EQ(FLAGS_device, "cuda");
  CHECK_GT(FLAGS_bs, 0);
  CHECK_GT(FLAGS_num_epoch, 0);
  CHECK_GT(FLAGS_nthread_per_process, 0);
  CHECK_GE(FLAGS_max_steps, 0);
  CHECK_GT(FLAGS_lr, 0.0);
  CHECK_GE(FLAGS_mixup_alpha, 0.0);
  CHECK_GE(FLAGS_cutmix_alpha, 0.0);
  CHECK(!(FLAGS_mixup_alpha > 0.0 && FLAGS_cutmix_alpha > 0.0))
      << "Enable either MixUp or CutMix in one training run";
  CHECK_GT(FLAGS_log_interval, 0);
  nn::parallel::ModelParallelConfig parallel_config;
  nn::parallel::global::InitAllEnv(FLAGS_nthread_per_process, parallel_config);
  if (nn::parallel::global::GetWorldSize() > 1) {
    CHECK_EQ(FLAGS_device, "cuda");
    nn::parallel::ProcessGroupFactory::Instance(Device::DeviceType::kCUDA);
  }
  if (FLAGS_nthread_per_process > 1) {
    std::vector<std::thread> threads;
    for (int index = 0; index < FLAGS_nthread_per_process; ++index) {
      nn::parallel::Rank rank(nn::parallel::global::GetGlobalProcRank(), index,
                              nn::parallel::global::GetNprocPerNode(),
                              FLAGS_nthread_per_process);
      threads.emplace_back(Train, rank);
    }
    for (auto &thread : threads) thread.join();
  } else {
    nn::parallel::Rank rank(nn::parallel::global::GetGlobalProcRank(), 0,
                            nn::parallel::global::GetNprocPerNode(),
                            FLAGS_nthread_per_process);
    Train(rank);
  }
}
