#include "example/cifar10/vision_runner.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/dropout.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/lr_scheduler.h"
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
#include "infini_train/include/optimizer.h"
#include "infini_train/include/profiler.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/cifar10_dataset.h"
#include "example/cifar10/weight_io.h"
#include "example/common/cli.h"

DEFINE_string(data_dir, "", "Path to cifar-10-batches-bin directory");
DEFINE_string(device, "cuda", "Compute device: cuda or cpu");
DEFINE_string(dtype, "float32", "Compute dtype: float32 or bfloat16");
DEFINE_string(stem, "cifar", "Model stem: cifar (32x32) or imagenet (224x224)");
DEFINE_int32(num_classes, 10, "Number of classification classes");
DEFINE_int32(image_size, 32, "Input spatial resolution (32, 64, or 224)");
DEFINE_int32(batch_size, 128, "Per-rank mini-batch size");
DEFINE_int32(epochs, 20, "Number of epochs (0 uses --num_iteration)");
DEFINE_int32(num_iteration, 0, "Max iterations when > 0 (overrides --epochs)");
DEFINE_double(lr, 0.1, "Initial learning rate");
DEFINE_double(min_lr, 0.0, "Minimum learning rate for decay");
DEFINE_string(lr_decay_style, "cosine",
              "LR scheduler style: cosine, linear, constant");
DEFINE_int32(lr_decay_iters, 0,
             "Optional LR decay total iterations (0 uses total_steps)");
DEFINE_int32(warmup_iters, 0, "Warmup iterations");
DEFINE_double(momentum, 0.9, "SGD momentum");
DEFINE_double(weight_decay, 5e-4, "SGD weight decay");
DEFINE_bool(nesterov, false, "Use Nesterov SGD");
DEFINE_double(width_mult, 1.0, "Width multiplier for MobileNetV2");
DEFINE_double(dropout, 0.2, "Classifier dropout rate (MobileNetV2)");
DEFINE_bool(normalize, true, "Normalize CIFAR-10 channels");
DEFINE_bool(augment, true, "Enable RandomCrop(pad=4) + RandomHorizontalFlip");
DEFINE_bool(shuffle, true, "Shuffle training dataset each epoch");
DEFINE_string(load_weights, "", "Optional ITWT .bin weights file to load");
DEFINE_string(save_weights, "", "Optional ITWT .bin weights file to save");
DEFINE_string(load_batch, "",
              "Optional ITWT .bin file providing exact batch_x/batch_y");
DEFINE_string(save_step_dir, "",
              "Optional dir to save step-0 logits/grads/weights/losses");
DEFINE_bool(eval_mode_step, false,
            "Run step-0 alignment in model->Eval() mode (forward only)");
DEFINE_string(save_checkpoint, "",
              "Optional directory to save native full checkpoint");
DEFINE_string(resume_checkpoint, "",
              "Optional directory to resume native full checkpoint");
DEFINE_int32(save_every_epoch, 0,
             "Save full checkpoint every N epochs into --save_checkpoint");
DEFINE_bool(eval_only, false, "Run test evaluation only");
DEFINE_int32(eval_interval, 1, "Evaluate every N epochs (0 disables)");
DEFINE_int32(log_interval, 50, "Log training stats every N steps");
DEFINE_bool(synthetic, false, "Use deterministic synthetic benchmark batches");
DEFINE_bool(cuda_graph, true,
            "Capture and replay CUDA Graph for single-GPU steady-state steps");
DEFINE_bool(profile, false, "Print InfiniTrain profiler report at end");
DEFINE_uint64(seed, 42, "Deterministic random seed");
DEFINE_int32(nthread_per_process, 1,
             "Number of DDP worker threads per process (multi-GPU)");
DEFINE_bool(print_shard_indices, false,
            "Print and save per-rank dataset shard indices for DDP validation");

namespace infini_train::vision {
namespace {
struct VisionTrainerResumeMeta {
  int64_t next_epoch = 0;
  int64_t global_step = 0;
  int64_t consumed_samples = 0;
  uint64_t loader_epoch = 0;
  size_t loader_cursor = 0;
  uint64_t loader_seed = 42;
  uint64_t dropout_seed_counter = 1337;
  bool has_dropout_seed = false;
  bool mid_epoch = false;
};

void WriteVisionResumeMeta(const std::filesystem::path &ckpt_dir,
                           const VisionTrainerResumeMeta &meta) {
  std::ofstream ofs(ckpt_dir / "vision_trainer_state.txt");
  CHECK(ofs.is_open()) << "Failed to write vision_trainer_state.txt";
  ofs << "next_epoch " << meta.next_epoch << "\n"
      << "global_step " << meta.global_step << "\n"
      << "consumed_samples " << meta.consumed_samples << "\n"
      << "loader_epoch " << meta.loader_epoch << "\n"
      << "loader_cursor " << meta.loader_cursor << "\n"
      << "loader_seed " << meta.loader_seed << "\n"
      << "dropout_seed_counter " << meta.dropout_seed_counter << "\n"
      << "mid_epoch " << (meta.mid_epoch ? 1 : 0) << "\n";
}

VisionTrainerResumeMeta ReadVisionResumeMeta(
    const std::filesystem::path &ckpt_dir) {
  VisionTrainerResumeMeta meta;
  const auto path = ckpt_dir / "vision_trainer_state.txt";
  if (!std::filesystem::exists(path)) {
    return meta;
  }
  std::ifstream ifs(path);
  CHECK(ifs.is_open()) << "Failed to read " << path;
  std::string key;
  while (ifs >> key) {
    if (key == "next_epoch") {
      ifs >> meta.next_epoch;
    } else if (key == "global_step") {
      ifs >> meta.global_step;
    } else if (key == "consumed_samples") {
      ifs >> meta.consumed_samples;
    } else if (key == "loader_epoch") {
      ifs >> meta.loader_epoch;
    } else if (key == "loader_cursor") {
      ifs >> meta.loader_cursor;
    } else if (key == "loader_seed") {
      ifs >> meta.loader_seed;
    } else if (key == "dropout_seed_counter") {
      ifs >> meta.dropout_seed_counter;
      meta.has_dropout_seed = true;
    } else if (key == "mid_epoch") {
      int flag = 0;
      ifs >> flag;
      meta.mid_epoch = (flag != 0);
    }
  }
  return meta;
}

float ReadScalarLoss(const std::shared_ptr<Tensor> &loss,
                     const Device &device) {
  if (!device.IsCPU()) {
    core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
  }
  autograd::NoGradGuard no_grad;
  auto fp32_loss = loss->Dtype() == DataType::kFLOAT32
                       ? loss
                       : std::make_shared<Tensor>(loss->To(DataType::kFLOAT32));
  auto cpu_loss = fp32_loss->GetDevice().IsCPU()
                      ? fp32_loss
                      : std::make_shared<Tensor>(fp32_loss->To(Device()));
  return *static_cast<const float *>(cpu_loss->DataPtr());
}

size_t CountCorrectTop1(const std::shared_ptr<Tensor> &logits,
                        const std::shared_ptr<Tensor> &targets_cpu,
                        const Device &device) {
  if (!device.IsCPU()) {
    core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
  }
  autograd::NoGradGuard no_grad;
  auto logits_fp32 =
      logits->Dtype() == DataType::kFLOAT32
          ? logits
          : std::make_shared<Tensor>(logits->To(DataType::kFLOAT32));
  auto logits_cpu = logits_fp32->GetDevice().IsCPU()
                        ? logits_fp32
                        : std::make_shared<Tensor>(logits_fp32->To(Device()));
  const int64_t B = logits_cpu->Dims()[0];
  const int64_t C = logits_cpu->Dims()[1];
  const float *p = static_cast<const float *>(logits_cpu->DataPtr());
  const int64_t *t = static_cast<const int64_t *>(targets_cpu->DataPtr());

  size_t correct = 0;
  for (int64_t b = 0; b < B; ++b) {
    const float *row = p + b * C;
    int64_t best_c = 0;
    float best_v = row[0];
    for (int64_t c = 1; c < C; ++c) {
      if (row[c] > best_v) {
        best_v = row[c];
        best_c = c;
      }
    }
    if (best_c == t[b]) {
      ++correct;
    }
  }
  return correct;
}

std::pair<float, double> EvaluateDataset(
    const std::shared_ptr<nn::Module> &raw_model, VisionBatchLoader *loader,
    const Device &device, DataType autocast_dtype, bool use_autocast) {
  autograd::NoGradGuard no_grad;
  raw_model->Eval();
  nn::CrossEntropyLoss criterion;
  loader->ResetEpoch(0);

  double loss_sum = 0.0;
  size_t total_samples = 0;
  size_t total_correct = 0;

  while (loader->HasNext()) {
    auto [x_cpu, y_cpu] = loader->NextBatch();
    const size_t bs = static_cast<size_t>(x_cpu->Dims()[0]);
    auto x_dev =
        device.IsCPU() ? x_cpu : std::make_shared<Tensor>(x_cpu->To(device));
    auto y_dev =
        device.IsCPU() ? y_cpu : std::make_shared<Tensor>(y_cpu->To(device));

    std::shared_ptr<Tensor> logits;
    std::shared_ptr<Tensor> loss;
    if (use_autocast) {
      AutocastGuard guard(device.type(), autocast_dtype);
      logits = raw_model->Forward({x_dev})[0];
      loss = criterion.Forward({logits, y_dev})[0];
    } else {
      logits = raw_model->Forward({x_dev})[0];
      loss = criterion.Forward({logits, y_dev})[0];
    }

    loss_sum += static_cast<double>(ReadScalarLoss(loss, device)) * bs;
    total_correct += CountCorrectTop1(logits, y_cpu, device);
    total_samples += bs;
  }

  raw_model->Train();
  const float avg_loss =
      total_samples > 0 ? static_cast<float>(loss_sum / total_samples) : 0.0f;
  const double acc =
      total_samples > 0 ? (100.0 * total_correct / total_samples) : 0.0;
  return {avg_loss, acc};
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MakeSyntheticBatch(
    int64_t batch_size, int64_t image_size, int64_t num_classes, int64_t step,
    int rank) {
  auto x = std::make_shared<Tensor>(
      std::vector<int64_t>{batch_size, 3, image_size, image_size},
      DataType::kFLOAT32, Device());
  auto y = std::make_shared<Tensor>(std::vector<int64_t>{batch_size},
                                    DataType::kINT64, Device());
  float *xp = static_cast<float *>(x->DataPtr());
  const size_t n_elems = x->NumElements();
  const size_t offset = static_cast<size_t>(step * 17 + rank * 31);
  for (size_t i = 0; i < n_elems; ++i) {
    xp[i] = static_cast<float>((i + offset) % 251) / 251.0f - 0.5f;
  }
  int64_t *yp = static_cast<int64_t *>(y->DataPtr());
  for (int64_t b = 0; b < batch_size; ++b) {
    yp[b] = (b + step + rank) % num_classes;
  }
  return {x, y};
}

void DumpShardIndices(const std::vector<size_t> &indices, int ddp_rank,
                      int ddp_world_size, const std::string &save_dir) {
  std::cout << "[shard rank=" << ddp_rank << "/" << ddp_world_size
            << "] count=" << indices.size();
  if (!indices.empty()) {
    std::cout << " first=[";
    const size_t n_show = std::min<size_t>(5, indices.size());
    for (size_t i = 0; i < n_show; ++i) {
      std::cout << (i > 0 ? "," : "") << indices[i];
    }
    std::cout << "] last=" << indices.back();
  }
  std::cout << "\n";

  if (!save_dir.empty()) {
    std::filesystem::create_directories(save_dir);
    std::ofstream ofs(std::filesystem::path(save_dir) /
                      ("shard_rank_" + std::to_string(ddp_rank) + ".txt"));
    for (const size_t idx : indices) {
      ofs << idx << "\n";
    }
  }
}

void TrainWorker(const nn::parallel::Rank &rank, const char *model_name,
                 const ModelFactory &factory) {
  nn::parallel::global::thread_global_rank = rank.GlobalRank();

  const auto device_opt = Device::ParseType(FLAGS_device);
  CHECK(device_opt.has_value()) << "Unsupported --device=" << FLAGS_device;
  const Device::DeviceType device_type = device_opt.value();

  const int ddp_world_size = nn::parallel::global::GetDataParallelSize();
  int ddp_rank = 0;
  const nn::parallel::ProcessGroup *ddp_pg = nullptr;
  Device device(device_type, 0);

  if (rank.IsParallel()) {
    CHECK(device_type != Device::DeviceType::kCPU)
        << "DDP parallel training requires CUDA backend";
    device = Device(device_type,
                    nn::parallel::global::GetDeviceIndex(rank.thread_rank()));
    auto *pg_factory =
        nn::parallel::ProcessGroupFactory::Instance(device.type());
    if (ddp_world_size > 1) {
      ddp_pg = pg_factory->GetOrCreate(
          nn::parallel::GetDataParallelProcessGroupName(rank.GlobalRank()),
          nn::parallel::GetDataParallelGroupRanks(rank.GlobalRank()));
      ddp_rank = ddp_pg->GetGroupRank(rank.GlobalRank());
    }
  }

  core::DeviceGuard device_guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());

  const bool use_autocast = (FLAGS_dtype == "bfloat16");
  if (FLAGS_dtype != "float32" && FLAGS_dtype != "bfloat16") {
    LOG(FATAL) << "Unsupported --dtype=" << FLAGS_dtype
               << " (expected float32 or bfloat16)";
  }
  const DataType autocast_dtype = DataType::kBFLOAT16;

  bool cifar_stem = true;
  if (FLAGS_stem == "cifar") {
    cifar_stem = true;
  } else if (FLAGS_stem == "imagenet") {
    cifar_stem = false;
  } else {
    LOG(FATAL) << "Unsupported --stem=" << FLAGS_stem
               << " (expected cifar or imagenet)";
  }

  CHECK(FLAGS_synthetic || !FLAGS_load_batch.empty() || !FLAGS_data_dir.empty())
      << "Specify --data_dir=/path/to/cifar-10-batches-bin, --load_batch, or "
         "--synthetic";

  std::shared_ptr<nn::Module> raw_model = factory(
      FLAGS_num_classes, cifar_stem, static_cast<float>(FLAGS_width_mult),
      static_cast<float>(FLAGS_dropout), device, FLAGS_seed);
  if (!FLAGS_load_weights.empty()) {
    LoadModuleStateFromFile(FLAGS_load_weights, raw_model, device);
  }

  std::shared_ptr<nn::Module> model = raw_model;
  if (ddp_world_size > 1) {
    nn::parallel::DistributedDataParallelConfig ddp_config;
    model = std::make_shared<nn::parallel::DistributedDataParallel>(
        raw_model, rank, ddp_config);
  }

  std::unordered_map<std::string, std::shared_ptr<Tensor>> fixed_batches;
  if (!FLAGS_load_batch.empty()) {
    fixed_batches = LoadTensorMap(FLAGS_load_batch, Device());
  }

  std::shared_ptr<CIFAR10Dataset> train_ds;
  std::shared_ptr<CIFAR10Dataset> test_ds;
  std::unique_ptr<VisionBatchLoader> train_loader;
  std::unique_ptr<VisionBatchLoader> test_loader;

  if (!FLAGS_synthetic && FLAGS_load_batch.empty()) {
    if (!FLAGS_eval_only) {
      train_ds = std::make_shared<CIFAR10Dataset>(FLAGS_data_dir, true);
      train_loader = std::make_unique<VisionBatchLoader>(
          train_ds, VisionLoaderConfig{
                        .batch_size = static_cast<size_t>(FLAGS_batch_size),
                        .shuffle = FLAGS_shuffle,
                        .random_crop = FLAGS_augment,
                        .random_horizontal_flip = FLAGS_augment,
                        .normalize = FLAGS_normalize,
                        .image_size = FLAGS_image_size,
                        .drop_last = (ddp_world_size > 1),
                        .seed = FLAGS_seed,
                        .rank = ddp_rank,
                        .world_size = ddp_world_size,
                    });
      if (FLAGS_print_shard_indices) {
        DumpShardIndices(train_loader->RankSampleIndices(), ddp_rank,
                         ddp_world_size, FLAGS_save_step_dir);
      }
    }
    test_ds = std::make_shared<CIFAR10Dataset>(FLAGS_data_dir, false);
    test_loader = std::make_unique<VisionBatchLoader>(
        test_ds, VisionLoaderConfig{
                     .batch_size = static_cast<size_t>(FLAGS_batch_size),
                     .shuffle = false,
                     .random_crop = false,
                     .random_horizontal_flip = false,
                     .normalize = FLAGS_normalize,
                     .image_size = FLAGS_image_size,
                     .drop_last = false,
                     .seed = FLAGS_seed,
                     .rank = 0,
                     .world_size = 1,
                 });
  }

  if (FLAGS_eval_only) {
    if (rank.IsMainRank()) {
      CHECK_NOTNULL(test_loader);
      impl->ResetMemPoolHighWatermarks(device);
      const auto t0 = std::chrono::steady_clock::now();
      const auto [test_loss, test_acc] = EvaluateDataset(
          raw_model, test_loader.get(), device, autocast_dtype, use_autocast);
      const double elapsed_s =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
              .count();
      const auto [used_mb, reserved_mb] = impl->GetMemPoolPeakMB(device);
      std::cout << "[" << model_name << " eval] test_loss=" << std::fixed
                << std::setprecision(5) << test_loss
                << " test_acc=" << std::setprecision(2) << test_acc
                << "% peak_used_mb=" << used_mb
                << " peak_reserved_mb=" << reserved_mb
                << " elapsed=" << elapsed_s << "s\n";
    }
    return;
  }

  if (FLAGS_eval_mode_step) {
    raw_model->Eval();
  } else {
    raw_model->Train();
  }

  auto optimizer = std::make_shared<optimizers::SGD>(
      model->NamedParameters(), static_cast<float>(FLAGS_lr),
      static_cast<float>(FLAGS_momentum),
      static_cast<float>(FLAGS_weight_decay), FLAGS_nesterov);

  const int64_t batches_per_epoch =
      train_loader ? static_cast<int64_t>(train_loader->NumBatches()) : 1;
  const int64_t total_steps =
      FLAGS_num_iteration > 0
          ? static_cast<int64_t>(FLAGS_num_iteration)
          : (FLAGS_epochs > 0
                 ? static_cast<int64_t>(FLAGS_epochs) * batches_per_epoch
                 : 100);

  const int64_t lr_decay_iters =
      FLAGS_lr_decay_iters > 0 ? static_cast<int64_t>(FLAGS_lr_decay_iters)
                               : std::max<int64_t>(1, total_steps);
  auto scheduler = CreateLRScheduler(
      optimizer,
      TrainingLRSchedulerConfig{
          .lr_decay_style = FLAGS_lr_decay_style,
          .lr = static_cast<float>(FLAGS_lr),
          .min_lr = static_cast<float>(FLAGS_min_lr),
          .lr_decay_iters = lr_decay_iters,
          .lr_warmup_iters = std::max<int64_t>(0, FLAGS_warmup_iters),
          .lr_warmup_init = 0.0f,
      });

  int64_t start_epoch = 0;
  int64_t global_step = 0;
  int64_t consumed_samples = 0;
  bool resumed_mid_epoch = false;

  if (!FLAGS_resume_checkpoint.empty()) {
    TrainerState loaded_state;
    Checkpoint::Load(FLAGS_resume_checkpoint, *model, optimizer.get(),
                     loaded_state, scheduler.get());
    const auto meta = ReadVisionResumeMeta(FLAGS_resume_checkpoint);
    start_epoch = meta.next_epoch;
    global_step =
        meta.global_step > 0 ? meta.global_step : loaded_state.global_step;
    consumed_samples = meta.consumed_samples > 0
                           ? meta.consumed_samples
                           : loaded_state.consumed_train_samples;
    if (meta.has_dropout_seed && rank.IsMainRank()) {
      autograd::SetDropoutSeedCounter(meta.dropout_seed_counter);
    }
    if (train_loader && meta.mid_epoch) {
      train_loader->RestoreState(VisionLoaderState{
          .epoch = meta.loader_epoch,
          .cursor = meta.loader_cursor,
          .seed = meta.loader_seed,
      });
      resumed_mid_epoch = true;
    }
    if (rank.IsMainRank()) {
      std::cout << "[" << model_name
                << " resume] dir=" << FLAGS_resume_checkpoint
                << " start_epoch=" << start_epoch
                << " global_step=" << global_step
                << " lr=" << optimizer->learning_rate() << "\n";
    }
  }

  const bool env_shadow_disabled = []() {
    const char *env = std::getenv("INFINITRAIN_BF16_SHADOW_WEIGHTS");
    return env != nullptr &&
           (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0);
  }();
  if (use_autocast && autocast_dtype == DataType::kBFLOAT16 &&
      !device.IsCPU() && !FLAGS_eval_mode_step && !env_shadow_disabled) {
    optimizer->EnableBF16ShadowWeights();
  }

  nn::CrossEntropyLoss criterion;

  const bool env_graph_disabled = []() {
    const char *env = std::getenv("INFINITRAIN_CUDA_GRAPH");
    return env != nullptr &&
           (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0);
  }();
  const bool use_cuda_graph =
      FLAGS_cuda_graph && !env_graph_disabled && impl->SupportsGraphCapture() &&
      ddp_world_size == 1 && !FLAGS_eval_mode_step && !FLAGS_profile;

  if (rank.IsMainRank()) {
    std::cout << "[" << model_name << "] device=" << device.ToString()
              << " ddp_world_size=" << ddp_world_size
              << " dtype=" << FLAGS_dtype << " stem=" << FLAGS_stem
              << " image_size=" << FLAGS_image_size
              << " batch_size=" << FLAGS_batch_size
              << " total_steps=" << total_steps
              << " cuda_graph=" << (use_cuda_graph ? 1 : 0) << "\n";
  }

  std::ofstream step_losses_ofs;
  if (rank.IsMainRank() && !FLAGS_save_step_dir.empty()) {
    std::filesystem::create_directories(FLAGS_save_step_dir);
    step_losses_ofs.open(std::filesystem::path(FLAGS_save_step_dir) /
                         "step_losses.txt");
  }

  const int64_t num_epochs_loop = (FLAGS_num_iteration > 0)
                                      ? 1000000LL
                                      : std::max<int64_t>(1, FLAGS_epochs);

  const auto train_start = std::chrono::steady_clock::now();
  int64_t last_epoch_executed = start_epoch;

  auto get_next_batch = [&](int64_t step_idx)
      -> std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> {
    if (!fixed_batches.empty()) {
      const std::string rxk = "batch_x_rank" + std::to_string(ddp_rank) + "_" +
                              std::to_string(step_idx);
      const std::string ryk = "batch_y_rank" + std::to_string(ddp_rank) + "_" +
                              std::to_string(step_idx);
      if (fixed_batches.contains(rxk) && fixed_batches.contains(ryk)) {
        return {fixed_batches.at(rxk), fixed_batches.at(ryk)};
      }
      const std::string xk = "batch_x_" + std::to_string(step_idx);
      const std::string yk = "batch_y_" + std::to_string(step_idx);
      if (fixed_batches.contains(xk) && fixed_batches.contains(yk)) {
        return {fixed_batches.at(xk), fixed_batches.at(yk)};
      }
      CHECK(fixed_batches.contains("batch_x") &&
            fixed_batches.contains("batch_y"))
          << "load_batch file missing batch_x/batch_y";
      return {fixed_batches.at("batch_x"), fixed_batches.at("batch_y")};
    }
    if (train_loader) {
      return train_loader->NextBatch();
    }
    return MakeSyntheticBatch(FLAGS_batch_size, FLAGS_image_size,
                              FLAGS_num_classes, step_idx, ddp_rank);
  };

  auto save_ckpt = [&](const std::filesystem::path &ckpt_dir, int64_t epoch_idx,
                       bool mid_epoch) {
    TrainerState state;
    state.global_step = global_step;
    state.consumed_train_samples = consumed_samples;
    state.ddp_size = ddp_world_size;
    Checkpoint::Save(ckpt_dir, *model, optimizer.get(), state, scheduler.get());
    if (rank.IsMainRank()) {
      VisionLoaderState ls =
          train_loader ? train_loader->GetState()
                       : VisionLoaderState{static_cast<uint64_t>(epoch_idx), 0,
                                           FLAGS_seed};
      WriteVisionResumeMeta(
          ckpt_dir,
          VisionTrainerResumeMeta{
              .next_epoch = mid_epoch ? epoch_idx : (epoch_idx + 1),
              .global_step = global_step,
              .consumed_samples = consumed_samples,
              .loader_epoch = ls.epoch,
              .loader_cursor = ls.cursor,
              .loader_seed = ls.seed,
              .dropout_seed_counter = autograd::GetDropoutSeedCounter(),
              .has_dropout_seed = true,
              .mid_epoch = mid_epoch,
          });
    }
  };

  std::shared_ptr<Tensor> cached_syn_x_cpu;
  std::shared_ptr<Tensor> cached_syn_y_cpu;
  std::shared_ptr<Tensor> cached_syn_x_dev;
  std::shared_ptr<Tensor> cached_syn_y_dev;
  if (FLAGS_synthetic && fixed_batches.empty()) {
    auto [sx, sy] = MakeSyntheticBatch(FLAGS_batch_size, FLAGS_image_size,
                                       FLAGS_num_classes, 0, ddp_rank);
    cached_syn_x_cpu = sx;
    cached_syn_y_cpu = sy;
    cached_syn_x_dev =
        device.IsCPU() ? sx : std::make_shared<Tensor>(sx->To(device));
    cached_syn_y_dev =
        device.IsCPU() ? sy : std::make_shared<Tensor>(sy->To(device));
  }

  void *graph_exec = nullptr;
  size_t graph_captured_bs = 0;
  uint64_t graph_captured_dropout_calls = 0;
  uint64_t graph_workspace_gen = 0;
  int64_t graph_local_steps = 0;
  constexpr int64_t kGraphWarmupSteps = 3;
  std::shared_ptr<Tensor> graph_x;
  std::shared_ptr<Tensor> graph_y;
  std::shared_ptr<Tensor> graph_lr_dev;
  std::shared_ptr<Tensor> graph_seed_dev;
  std::shared_ptr<Tensor> graph_logits;
  std::shared_ptr<Tensor> graph_loss;
  std::vector<int64_t> captured_logits_dims;
  std::vector<int64_t> captured_loss_dims;
  DataType captured_logits_dtype = DataType::kFLOAT32;
  DataType captured_loss_dtype = DataType::kFLOAT32;

  for (int64_t epoch = start_epoch;
       epoch < num_epochs_loop && global_step < total_steps; ++epoch) {
    last_epoch_executed = epoch;
    if (train_loader) {
      if (resumed_mid_epoch) {
        resumed_mid_epoch = false;
      } else {
        train_loader->ResetEpoch(static_cast<uint64_t>(epoch));
      }
    }

    double epoch_loss = 0.0;
    size_t epoch_correct = 0;
    size_t epoch_samples = 0;
    size_t epoch_metric_samples = 0;
    impl->ResetMemPoolHighWatermarks(device);
    const auto epoch_start = std::chrono::steady_clock::now();
    auto window_t0 = epoch_start;
    int64_t window_steps = 0;

    const bool use_prefetch =
        (train_loader != nullptr && FLAGS_num_iteration == 0 &&
         fixed_batches.empty() && !FLAGS_synthetic && !device.IsCPU());
    using BatchPair =
        std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>;
    std::deque<BatchPair> prefetch_queue;
    std::mutex prefetch_mu;
    std::condition_variable prefetch_cv;
    bool prefetch_done = false;
    bool prefetch_stop = false;
    std::thread prefetch_thread;
    if (use_prefetch) {
      constexpr size_t kMaxPrefetch = 3;
      prefetch_thread = std::thread([&]() {
        while (true) {
          {
            std::unique_lock<std::mutex> lk(prefetch_mu);
            prefetch_cv.wait(lk, [&]() {
              return prefetch_stop || prefetch_queue.size() < kMaxPrefetch;
            });
            if (prefetch_stop) {
              break;
            }
          }
          if (!train_loader->HasNext()) {
            std::lock_guard<std::mutex> lk(prefetch_mu);
            prefetch_done = true;
            prefetch_cv.notify_all();
            break;
          }
          BatchPair batch = train_loader->NextBatch();
          {
            std::lock_guard<std::mutex> lk(prefetch_mu);
            prefetch_queue.push_back(std::move(batch));
          }
          prefetch_cv.notify_all();
        }
      });
    }

    auto pop_prefetched = [&](BatchPair *out) -> bool {
      std::unique_lock<std::mutex> lk(prefetch_mu);
      prefetch_cv.wait(
          lk, [&]() { return !prefetch_queue.empty() || prefetch_done; });
      if (prefetch_queue.empty()) {
        return false;
      }
      *out = std::move(prefetch_queue.front());
      prefetch_queue.pop_front();
      lk.unlock();
      prefetch_cv.notify_all();
      return true;
    };

    while (global_step < total_steps &&
           (!train_loader || use_prefetch || train_loader->HasNext())) {
      std::shared_ptr<Tensor> x_cpu;
      std::shared_ptr<Tensor> y_cpu;
      std::shared_ptr<Tensor> x_dev;
      std::shared_ptr<Tensor> y_dev;
      if (cached_syn_x_dev) {
        x_cpu = cached_syn_x_cpu;
        y_cpu = cached_syn_y_cpu;
        x_dev = cached_syn_x_dev;
        y_dev = cached_syn_y_dev;
      } else {
        BatchPair host_batch;
        if (use_prefetch) {
          if (!pop_prefetched(&host_batch)) {
            break;
          }
        } else {
          host_batch = get_next_batch(global_step);
        }
        x_cpu = std::move(host_batch.first);
        y_cpu = std::move(host_batch.second);
      }
      const size_t bs = static_cast<size_t>(x_cpu->Dims()[0]);

      if (global_step == 0 && rank.IsMainRank() &&
          !FLAGS_save_step_dir.empty()) {
        std::unordered_map<std::string, std::shared_ptr<Tensor>> init_sd;
        for (const auto &[k, v] : raw_model->StateDict()) {
          init_sd.emplace(k, v);
        }
        SaveTensorMap(
            (std::filesystem::path(FLAGS_save_step_dir) / "init_state.bin")
                .string(),
            init_sd);
      }

      if (graph_exec != nullptr &&
          core::GetWorkspaceGeneration() != graph_workspace_gen) {
        impl->SynchronizeDevice(device);
        impl->GraphDestroy(graph_exec);
        graph_exec = nullptr;
      }

      bool graph_just_captured = false;
      if (use_cuda_graph && graph_exec == nullptr &&
          graph_local_steps >= kGraphWarmupSteps &&
          bs == static_cast<size_t>(FLAGS_batch_size) &&
          !captured_logits_dims.empty()) {
        bool all_params_ready = true;
        for (const auto &[_, param] : model->NamedParameters()) {
          if (param->GetDevice() != device ||
              param->Dtype() != DataType::kFLOAT32) {
            all_params_ready = false;
            break;
          }
        }
        if (all_params_ready) {
          optimizer->ZeroGrad(/*set_to_none=*/true);
          graph_x =
              std::make_shared<Tensor>(x_cpu->Dims(), x_cpu->Dtype(), device);
          graph_y =
              std::make_shared<Tensor>(y_cpu->Dims(), y_cpu->Dtype(), device);
          graph_lr_dev = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                                  DataType::kFLOAT32, device);
          graph_seed_dev = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                                    DataType::kINT64, device);
          graph_logits = std::make_shared<Tensor>(
              captured_logits_dims, captured_logits_dtype, device);
          graph_loss = std::make_shared<Tensor>(captured_loss_dims,
                                                captured_loss_dtype, device);

          if (cached_syn_x_dev) {
            graph_x->CopyFrom(*cached_syn_x_dev);
            graph_y->CopyFrom(*cached_syn_y_dev);
          } else {
            graph_x->CopyFrom(*x_cpu);
            graph_y->CopyFrom(*y_cpu);
          }
          graph_lr_dev->Fill(optimizer->learning_rate());
          graph_seed_dev->Fill(
              static_cast<int64_t>(autograd::GetDropoutSeedCounter()));

          auto *stream = impl->GetStream(device);
          impl->SynchronizeStream(stream);
          optimizer->SetDeviceLearningRate(graph_lr_dev);
          autograd::BeginDropoutGraphCapture(graph_seed_dev);
          impl->GraphBeginCapture(stream);
          {
            // Keep grads as set_to_none=true inside capture so Backward writes
            // directly into graph-owned buffers (eliminating MultiTensorZero +
            // 62-158 AccumulateGrad kernels and ~45 MB persistent grad VRAM),
            // then ZeroGrad(true) frees them inside the graph before end.
            std::shared_ptr<Tensor> cap_logits;
            std::shared_ptr<Tensor> cap_loss;
            if (use_autocast) {
              AutocastContext ac_ctx;
              ac_ctx.enabled = true;
              ac_ctx.device_type = device.type();
              ac_ctx.autocast_dtype = autocast_dtype;
              ac_ctx.shadow_cast_map = optimizer->bf16_shadow_map();
              AutocastGuard guard(ac_ctx);
              cap_logits = (*model)({graph_x})[0];
              cap_loss = criterion.Forward({cap_logits, graph_y})[0];
            } else {
              cap_logits = (*model)({graph_x})[0];
              cap_loss = criterion.Forward({cap_logits, graph_y})[0];
            }
            graph_logits->CopyFrom(cap_logits);
            graph_loss->CopyFrom(cap_loss);
            cap_loss->Backward();
            optimizer->Step();
            optimizer->ZeroGrad(/*set_to_none=*/true);
          }
          graph_exec = impl->GraphEndCaptureAndInstantiate(stream);
          graph_captured_dropout_calls = autograd::EndDropoutGraphCapture();
          optimizer->SetDeviceLearningRate(nullptr);
          graph_captured_bs = bs;
          graph_workspace_gen = core::GetWorkspaceGeneration();
          graph_just_captured = true;
        }
      }

      std::shared_ptr<Tensor> logits;
      std::shared_ptr<Tensor> loss;
      if (graph_exec != nullptr && bs == graph_captured_bs) {
        if (!cached_syn_x_dev && !graph_just_captured) {
          graph_x->CopyFrom(*x_cpu);
          graph_y->CopyFrom(*y_cpu);
        }
        graph_lr_dev->Fill(optimizer->learning_rate());
        if (graph_captured_dropout_calls > 0) {
          const uint64_t base_seed = autograd::GetDropoutSeedCounter();
          graph_seed_dev->Fill(static_cast<int64_t>(base_seed));
          autograd::SetDropoutSeedCounter(base_seed +
                                          graph_captured_dropout_calls);
        }
        impl->GraphLaunch(graph_exec, impl->GetStream(device));
        scheduler->Step();
        logits = graph_logits;
        loss = graph_loss;
      } else {
        if (!cached_syn_x_dev) {
          x_dev = device.IsCPU() ? x_cpu
                                 : std::make_shared<Tensor>(x_cpu->To(device));
          y_dev = device.IsCPU() ? y_cpu
                                 : std::make_shared<Tensor>(y_cpu->To(device));
        }

        optimizer->ZeroGrad(/*set_to_none=*/(ddp_world_size == 1));

        if (use_autocast) {
          AutocastContext ac_ctx;
          ac_ctx.enabled = true;
          ac_ctx.device_type = device.type();
          ac_ctx.autocast_dtype = autocast_dtype;
          ac_ctx.shadow_cast_map = optimizer->bf16_shadow_map();
          AutocastGuard guard(ac_ctx);
          logits = (*model)({x_dev})[0];
          loss = criterion.Forward({logits, y_dev})[0];
        } else {
          logits = (*model)({x_dev})[0];
          loss = criterion.Forward({logits, y_dev})[0];
        }
        if (use_cuda_graph && graph_exec == nullptr &&
            bs == static_cast<size_t>(FLAGS_batch_size)) {
          captured_logits_dims = logits->Dims();
          captured_logits_dtype = logits->Dtype();
          captured_loss_dims = loss->Dims();
          captured_loss_dtype = loss->Dtype();
        }

        if (!FLAGS_eval_mode_step) {
          loss->Backward();
          if (ddp_world_size > 1) {
            nn::parallel::FinalizeModelGrads({model});
          }
        }

        if (global_step == 0 && rank.IsMainRank() &&
            !FLAGS_save_step_dir.empty()) {
          std::unordered_map<std::string, std::shared_ptr<Tensor>> step_extra;
          step_extra["batch_x"] = x_cpu;
          step_extra["batch_y"] = y_cpu;
          step_extra["logits"] = logits;
          step_extra["loss"] = loss;
          SaveModuleStepDiagnostics(FLAGS_save_step_dir, model, step_extra);
        }

        if (!FLAGS_eval_mode_step) {
          optimizer->Step();
          scheduler->Step();
        }
      }
      ++graph_local_steps;

      if (global_step == 0 && rank.IsMainRank() &&
          !FLAGS_save_step_dir.empty()) {
        std::unordered_map<std::string, std::shared_ptr<Tensor>> updated_sd;
        for (const auto &[k, v] : raw_model->StateDict()) {
          updated_sd.emplace(k, v);
        }
        SaveTensorMap(
            (std::filesystem::path(FLAGS_save_step_dir) / "updated_state.bin")
                .string(),
            updated_sd);
      }

      const int64_t next_step = global_step + 1;
      const bool should_log = FLAGS_log_interval > 0 &&
                              (next_step % FLAGS_log_interval == 0 ||
                               next_step == 1 || next_step == total_steps);
      const bool need_metrics = should_log || step_losses_ofs.is_open();

      float loss_val = 0.0f;
      size_t correct = 0;
      if (need_metrics) {
        loss_val = ReadScalarLoss(loss, device);
        if (ddp_world_size > 1 && ddp_pg != nullptr) {
          auto loss_t = std::make_shared<Tensor>(
              &loss_val, std::vector<int64_t>{}, DataType::kFLOAT32, device);
          nn::parallel::comm::AllReduce(
              loss_t, nn::parallel::comm::ReduceOpType::kAvg, ddp_pg);
          loss_val = ReadScalarLoss(loss_t, device);
        }

        if (step_losses_ofs.is_open()) {
          step_losses_ofs << global_step << " " << std::setprecision(9)
                          << loss_val << "\n";
        }

        correct = CountCorrectTop1(logits, y_cpu, device);
        epoch_loss += static_cast<double>(loss_val) * bs;
        epoch_correct += correct;
        epoch_metric_samples += bs;
      }

      epoch_samples += bs;
      consumed_samples += static_cast<int64_t>(bs) * ddp_world_size;
      ++global_step;
      ++window_steps;

      if (should_log) {
        if (!device.IsCPU()) {
          impl->SynchronizeDevice(device);
        }
        const auto now = std::chrono::steady_clock::now();
        const double window_ms =
            std::chrono::duration<double, std::milli>(now - window_t0).count();
        const double step_ms =
            window_steps > 0 ? (window_ms / static_cast<double>(window_steps))
                             : 0.0;
        window_t0 = now;
        window_steps = 0;

        if (rank.IsMainRank()) {
          const auto [used_mb, reserved_mb] = impl->GetMemPoolPeakMB(device);
          const double global_bs = static_cast<double>(bs * ddp_world_size);
          const double img_s =
              step_ms > 0.0 ? (global_bs * 1000.0 / step_ms) : 0.0;
          std::cout << "step=" << global_step << "/" << total_steps
                    << " epoch=" << epoch << " lr=" << std::scientific
                    << std::setprecision(3) << optimizer->learning_rate()
                    << " loss=" << std::fixed << std::setprecision(5)
                    << loss_val << " batch_acc=" << std::setprecision(2)
                    << (100.0 * correct / bs) << "% step_ms=" << step_ms
                    << " throughput=" << std::setprecision(1) << img_s
                    << " img/s peak_used_mb=" << used_mb
                    << " peak_reserved_mb=" << reserved_mb << "\n";
        }
      }
    }

    if (prefetch_thread.joinable()) {
      {
        std::lock_guard<std::mutex> lk(prefetch_mu);
        prefetch_stop = true;
      }
      prefetch_cv.notify_all();
      prefetch_thread.join();
    }

    if (!device.IsCPU()) {
      impl->SynchronizeDevice(device);
    }

    if (FLAGS_num_iteration == 0 && epoch_samples > 0) {
      const double ep_s = std::chrono::duration<double>(
                              std::chrono::steady_clock::now() - epoch_start)
                              .count();
      const auto [used_mb, reserved_mb] = impl->GetMemPoolPeakMB(device);
      const double total_ep_imgs =
          static_cast<double>(epoch_samples * ddp_world_size);
      const double metric_denom =
          epoch_metric_samples > 0 ? static_cast<double>(epoch_metric_samples)
                                   : 1.0;

      if (rank.IsMainRank()) {
        std::cout << "[epoch " << epoch << "] lr=" << std::scientific
                  << std::setprecision(3) << optimizer->learning_rate()
                  << " train_loss=" << std::fixed << std::setprecision(5)
                  << (epoch_loss / metric_denom)
                  << " train_acc=" << std::setprecision(2)
                  << (100.0 * epoch_correct / metric_denom)
                  << "% epoch_s=" << ep_s
                  << " throughput=" << std::setprecision(1)
                  << (ep_s > 0.0 ? total_ep_imgs / ep_s : 0.0)
                  << " img/s peak_used_mb=" << used_mb
                  << " peak_reserved_mb=" << reserved_mb;

        if (test_loader && FLAGS_eval_interval > 0 &&
            ((epoch + 1) % FLAGS_eval_interval == 0 ||
             epoch + 1 == FLAGS_epochs)) {
          const auto [test_loss, test_acc] =
              EvaluateDataset(raw_model, test_loader.get(), device,
                              autocast_dtype, use_autocast);
          std::cout << " | test_loss=" << std::setprecision(5) << test_loss
                    << " test_acc=" << std::setprecision(2) << test_acc << "%";
        }
        std::cout << "\n";
      }

      if (!FLAGS_save_checkpoint.empty() && FLAGS_save_every_epoch > 0 &&
          (epoch + 1) % FLAGS_save_every_epoch == 0) {
        const auto ep_dir = std::filesystem::path(FLAGS_save_checkpoint) /
                            ("epoch_" + std::to_string(epoch + 1));
        save_ckpt(ep_dir, epoch, false);
      }
    }
  }

  if (!FLAGS_save_checkpoint.empty() && FLAGS_save_every_epoch == 0) {
    const bool mid_epoch =
        (FLAGS_num_iteration > 0 && train_loader && train_loader->HasNext());
    save_ckpt(FLAGS_save_checkpoint, last_epoch_executed, mid_epoch);
  }

  if (graph_exec != nullptr) {
    impl->SynchronizeDevice(device);
    impl->GraphDestroy(graph_exec);
    graph_exec = nullptr;
  }

  if (rank.IsMainRank()) {
    const double total_s = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - train_start)
                               .count();
    const auto [used_mb, reserved_mb] = impl->GetMemPoolPeakMB(device);
    std::cout << "[" << model_name << " done] steps=" << global_step
              << " total_time=" << std::fixed << std::setprecision(3) << total_s
              << "s peak_used_mb=" << used_mb
              << " peak_reserved_mb=" << reserved_mb << "\n";

    if (!FLAGS_save_weights.empty()) {
      SaveTensorMap(FLAGS_save_weights, raw_model->StateDict());
    }
    if (FLAGS_profile) {
      Profiler::Instance().Report(std::cout);
    }
  }
}
}  // namespace

int RunVisionTrainingCLI(int argc, char **argv, const char *model_name,
                         const char *restrict_path,
                         const ModelFactory &factory) {
  google::InitGoogleLogging(argv[0]);
  example::ParseModelFlags(&argc, &argv, restrict_path);

#ifdef _OPENMP
  // Prevent OpenMP thread over-subscription & CFS quota throttling on high-core
  // containerized hosts (e.g., 384-vCPU hosts with 16-32 CPU cgroup limits).
  // Set process-wide env var as well so worker threads do not default to nproc.
  if (std::getenv("OMP_NUM_THREADS") == nullptr) {
    const int max_t = omp_get_max_threads();
    const int target_t =
        (FLAGS_device != "cpu") ? std::min(max_t, 4) : std::min(max_t, 16);
#ifndef _WIN32
    setenv("OMP_NUM_THREADS", std::to_string(target_t).c_str(), 0);
#endif
    omp_set_num_threads(target_t);
  }
#endif

  nn::parallel::ModelParallelConfig mp_config;
  nn::parallel::global::InitAllEnv(FLAGS_nthread_per_process, mp_config);

  if (FLAGS_nthread_per_process > 1) {
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(FLAGS_nthread_per_process));
    for (int tid = 0; tid < FLAGS_nthread_per_process; ++tid) {
      nn::parallel::Rank rank(nn::parallel::global::GetGlobalProcRank(), tid,
                              nn::parallel::global::GetNprocPerNode(),
                              FLAGS_nthread_per_process);
      threads.emplace_back(TrainWorker, rank, model_name, std::cref(factory));
    }
    for (auto &t : threads) {
      t.join();
    }
  } else {
    nn::parallel::Rank rank(nn::parallel::global::GetGlobalProcRank(), 0,
                            nn::parallel::global::GetNprocPerNode(), 1);
    TrainWorker(rank, model_name, factory);
  }

  gflags::ShutDownCommandLineFlags();
  google::ShutdownGoogleLogging();
  return 0;
}
}  // namespace infini_train::vision
