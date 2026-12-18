#include <algorithm>
#include <chrono>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <ostream>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/amp/grad_scaler.h"
#include "infini_train/include/autocast.h"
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
#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif
#include "infini_train/include/tensor.h"

#include "example/cifar10/alignment.h"
#include "example/cifar10/dataset.h"
#include "example/cifar10/models.h"
#include "example/common/cli.h"

// Model & dataset flags
DEFINE_string(model, "resnet18", "model architecture: resnet18|mobilenet_v2");
DEFINE_string(model_config, "",
              "path to shared model_config.json (auto-resolved if empty)");
DEFINE_double(width_mult, -1.0,
              "override MobileNetV2 width_mult (> 0 to override config)");
DEFINE_string(dataset, "data/cifar10/cifar-10-batches-bin",
              "path to CIFAR-10 binary dataset directory");
DEFINE_string(device, "cuda", "device type: cpu|cuda");
DEFINE_string(dtype, "float32", "compute dtype: float32|bfloat16|float16");
DEFINE_string(grad_scaler, "auto", "FP16 GradScaler mode: auto|true|false");
DEFINE_double(init_scale, 65536.0, "GradScaler initial loss scale");
DEFINE_int64(growth_interval, 2000, "GradScaler growth interval");
DEFINE_string(profile_report_path, "",
              "Profiler report output prefix (requires PROFILE_MODE=ON)");
DEFINE_bool(synthetic_data, false,
            "use deterministic synthetic tensors instead of CIFAR-10 files");
DEFINE_int32(image_size, 32,
             "input spatial resolution H=W for synthetic_data mode");

// Training hyperparameters
DEFINE_int32(
    batch_size, 128,
    "per-rank training/eval batch size (global batch = batch_size * ddp_size)");
DEFINE_int32(epochs, 20, "number of training epochs");
DEFINE_int64(max_steps, 0,
             "optional max optimizer steps (0 = train full --epochs)");
DEFINE_int64(warmup_steps, 0,
             "optional benchmark warmup steps (> 0 emits BENCH_SUMMARY)");
DEFINE_double(lr, 0.1, "initial learning rate");
DEFINE_double(min_lr, 0.0, "minimum learning rate for cosine/linear decay");
DEFINE_string(lr_decay_style, "cosine",
              "LR decay style: none|constant|linear|cosine");
DEFINE_int64(lr_decay_iters, 0,
             "total LR decay steps (0 = epochs * steps_per_epoch)");
DEFINE_double(momentum, 0.9, "SGD momentum");
DEFINE_double(weight_decay, 5e-4, "SGD weight decay");
DEFINE_uint32(seed, 42, "base RNG seed for init, shuffle, and augmentation");
DEFINE_bool(
    augment, true,
    "enable deterministic RandomCrop(32, pad=4) + RandomHorizontalFlip");
DEFINE_bool(shuffle, true, "enable per-epoch dataset shuffling");

// Distributed Data Parallel (DDP) flags
DEFINE_int32(nthread_per_process, 1,
             "number of threads per process (> 1 enables threaded DDP)");
DEFINE_bool(
    broadcast_buffers, true,
    "broadcast BatchNorm buffers from rank 0 before each DDP training forward");
DEFINE_bool(overlap_grad_reduce, true,
            "overlap DDP gradient allreduce with backward pass");
DEFINE_bool(gradient_bucketing, true, "enable DDP gradient bucketing");

// Logging, evaluation, checkpointing, and DDP sharding hooks
DEFINE_int32(log_interval, 50, "log training metrics every N steps");
DEFINE_int32(eval_every, 1, "evaluate test set every N epochs (0 = disabled)");
DEFINE_int32(eval_max_batches, 0,
             "cap test evaluation batches per rank (0 = full test shard)");
DEFINE_string(save, "", "checkpoint directory to save to");
DEFINE_int64(save_interval, 0,
             "save checkpoint every N steps (0 = save once at end if --save)");
DEFINE_string(load, "", "checkpoint directory to resume from");
DEFINE_string(dump_indices_dir, "",
              "optional directory to dump per-epoch per-rank sample indices");

// PyTorch numerical alignment & DDP equivalence flags
DEFINE_string(init_weights, "",
              "optional .bin state_dict file to initialize model weights");
DEFINE_string(align_input, "",
              "optional .bin file with input tensor(s) for alignment mode");
DEFINE_string(align_target, "",
              "optional .bin file with target tensor(s) for alignment mode");
DEFINE_string(align_dump_dir, "",
              "directory to write alignment output .bin files");
DEFINE_int64(align_steps, 1, "number of steps to execute in alignment mode");
DEFINE_bool(align_eval_mode, false,
            "run alignment mode with model->Eval() instead of model->Train()");
DEFINE_bool(align_dump_pre_acts, false,
            "dump pre-ReLU/ReLU6 activations in single-step alignment mode");

using namespace infini_train;
using namespace infini_train::example::cifar10;

namespace {

const std::unordered_set<std::string> kSupportedModels = {"resnet18",
                                                          "mobilenet_v2"};
const std::unordered_set<std::string> kSupportedLRStyles = {"none", "constant",
                                                            "linear", "cosine"};

struct EvalResult {
  double avg_loss = 0.0;
  double accuracy_pct = 0.0;
  int64_t correct = 0;
  int64_t total = 0;
  double duration_ms = 0.0;
};

void AllReduceDoubles(std::vector<double> *values,
                      nn::parallel::comm::ReduceOpType op, const Device &device,
                      const nn::parallel::ProcessGroup *pg) {
  if (pg == nullptr || values->empty()) {
    return;
  }
  const Device cpu_device;
  auto cpu_t = std::make_shared<Tensor>(
      std::vector<int64_t>{static_cast<int64_t>(values->size())},
      DataType::kFLOAT64, cpu_device);
  std::copy(values->begin(), values->end(),
            static_cast<double *>(cpu_t->DataPtr()));
  auto dev_t = std::make_shared<Tensor>(cpu_t->To(device));
  nn::parallel::comm::AllReduce(dev_t, op, pg);
  auto out_cpu = dev_t->To(cpu_device);
  const auto *out_ptr = static_cast<const double *>(out_cpu.DataPtr());
  std::copy(out_ptr, out_ptr + values->size(), values->begin());
}

void AppendSortedTensors(
    std::vector<std::pair<std::string, std::shared_ptr<Tensor>>> named_tensors,
    std::vector<std::shared_ptr<Tensor>> *out) {
  std::sort(named_tensors.begin(), named_tensors.end(),
            [](const auto &a, const auto &b) { return a.first < b.first; });
  out->reserve(out->size() + named_tensors.size());
  for (auto &[_, tensor] : named_tensors) {
    out->push_back(std::move(tensor));
  }
}

// Broadcasts sorted parameters + buffers from dp_rank 0 before DDP wrapping so
// every rank starts with identical weights and BatchNorm statistics.
void BroadcastParametersAndBuffers(const nn::Module &module,
                                   const nn::parallel::ProcessGroup *pg) {
  if (pg == nullptr) {
    return;
  }
  std::vector<std::shared_ptr<Tensor>> tensors;
  AppendSortedTensors(module.NamedParameters(), &tensors);
  AppendSortedTensors(module.NamedBuffers(), &tensors);
  if (!tensors.empty()) {
    pg->Broadcast(tensors, /*root_rank_in_group=*/0);
  }
}

void BroadcastBufferList(const std::vector<std::shared_ptr<Tensor>> &buffers,
                         const nn::parallel::ProcessGroup *pg) {
  if (pg != nullptr && !buffers.empty()) {
    pg->Broadcast(buffers, /*root_rank_in_group=*/0);
  }
}

void SaveCheckpointWithBufferSync(
    const std::filesystem::path &save_dir,
    const std::vector<std::shared_ptr<Tensor>> &cached_buffers,
    const nn::Module &exec_model, Optimizer *optimizer,
    const TrainerState &state, LRScheduler *scheduler,
    const nn::parallel::ProcessGroup *ddp_pg) {
  // Sync rank-0 BN buffers before save so continuous and resumed runs stay
  // bitwise equal even when --broadcast_buffers=false.
  BroadcastBufferList(cached_buffers, ddp_pg);
  Checkpoint::Save(save_dir, exec_model, optimizer, state, scheduler);
}

void SaveTrainingCheckpoint(
    const std::filesystem::path &save_dir,
    const std::vector<std::shared_ptr<Tensor>> &cached_buffers,
    const nn::Module &exec_model, Optimizer *optimizer,
    const TrainerState &base_state, const CIFAR10BatchLoader &train_loader,
    LRScheduler *scheduler, const amp::GradScaler *scaler,
    const nn::parallel::ProcessGroup *ddp_pg) {
  TrainerState save_state = base_state;
  save_state.epoch = train_loader.HasNext() ? train_loader.CurrentEpoch()
                                            : (train_loader.CurrentEpoch() + 1);
  StoreGradScalerState(scaler, &save_state);
  save_state.rng_state = train_loader.SerializeState();
  SaveCheckpointWithBufferSync(save_dir, cached_buffers, exec_model, optimizer,
                               save_state, scheduler, ddp_pg);
}

int64_t GlobalStepSampleCount(size_t total_samples, int world_size,
                              size_t local_batch_size, size_t cursor_before) {
  int64_t global_bs = 0;
  for (int r = 0; r < world_size; ++r) {
    const size_t rank_count =
        CIFAR10BatchLoader::ShardSampleCount(total_samples, r, world_size);
    if (cursor_before < rank_count) {
      global_bs += static_cast<int64_t>(
          std::min<size_t>(local_batch_size, rank_count - cursor_before));
    }
  }
  return global_bs;
}

std::shared_ptr<LRScheduler> BuildScheduler(
    const std::shared_ptr<Optimizer> &optimizer, int64_t decay_iters) {
  TrainingLRSchedulerConfig cfg;
  cfg.lr = static_cast<float>(FLAGS_lr);
  cfg.min_lr = static_cast<float>(FLAGS_min_lr);
  cfg.lr_decay_style = FLAGS_lr_decay_style;
  cfg.lr_decay_iters = std::max<int64_t>(1, decay_iters);
  cfg.lr_warmup_iters = 0;
  cfg.lr_warmup_init = 0.0f;
  return CreateLRScheduler(optimizer, cfg);
}

// Evaluates the unwrapped module (ddp->module() in DDP mode, never
// ddp->Forward()) over this rank's test shard and sums metrics across ddp_pg.
EvalResult Evaluate(nn::Module &raw_model, nn::CrossEntropyLoss &loss_fn,
                    CIFAR10BatchLoader &test_loader, const Device &device,
                    core::DeviceGuardImpl *impl, int max_batches,
                    const nn::parallel::ProcessGroup *ddp_pg,
                    DataType compute_dtype) {
  const bool prev_training = raw_model.training();
  raw_model.Eval();
  autograd::NoGradGuard no_grad;

  test_loader.StartEpoch(0);
  impl->SynchronizeDevice(device);
  const auto t0 = std::chrono::high_resolution_clock::now();

  double loss_sum = 0.0;
  int64_t correct = 0;
  int64_t total = 0;
  int batches = 0;
  const Device cpu_device;
  const int64_t max_bs = static_cast<int64_t>(test_loader.LocalBatchSize());
  auto eval_images_staging = std::make_shared<Tensor>(
      std::vector<int64_t>{max_bs, CIFAR10Dataset::kChannels,
                           CIFAR10Dataset::kHeight, CIFAR10Dataset::kWidth},
      DataType::kFLOAT32, cpu_device);
  auto eval_labels_staging = std::make_shared<Tensor>(
      std::vector<int64_t>{max_bs}, DataType::kINT64, cpu_device);

  while (test_loader.HasNext()) {
    if (max_batches > 0 && batches >= max_batches) {
      break;
    }
    auto [images_cpu, labels_cpu] =
        test_loader.NextBatchInto(eval_images_staging, eval_labels_staging);
    const int64_t bs = images_cpu->Dims()[0];

    auto images = std::make_shared<Tensor>(images_cpu->To(device));
    auto labels = std::make_shared<Tensor>(labels_cpu->To(device));

    std::shared_ptr<Tensor> logits;
    std::shared_ptr<Tensor> loss;
    {
      AutocastGuard autocast_guard(device.type(), compute_dtype,
                                   compute_dtype != DataType::kFLOAT32);
      logits = raw_model({images})[0];
      loss = loss_fn({logits, labels})[0];
    }

    auto logits_fp32 =
        logits->Dtype() == DataType::kFLOAT32
            ? logits
            : std::make_shared<Tensor>(logits->To(DataType::kFLOAT32));
    auto loss_fp32 =
        loss->Dtype() == DataType::kFLOAT32
            ? loss
            : std::make_shared<Tensor>(loss->To(DataType::kFLOAT32));
    auto logits_cpu = logits_fp32->To(cpu_device);
    auto loss_cpu = loss_fp32->To(cpu_device);
    const float batch_loss = static_cast<const float *>(loss_cpu.DataPtr())[0];
    loss_sum += static_cast<double>(batch_loss) * static_cast<double>(bs);

    const int64_t num_classes = logits_cpu.Dims()[1];
    const auto *logits_ptr = static_cast<const float *>(logits_cpu.DataPtr());
    const auto *labels_ptr =
        static_cast<const int64_t *>(labels_cpu->DataPtr());
    for (int64_t i = 0; i < bs; ++i) {
      const float *row = logits_ptr + i * num_classes;
      const int64_t pred = std::max_element(row, row + num_classes) - row;
      if (pred == labels_ptr[i]) {
        ++correct;
      }
    }
    total += bs;
    ++batches;
  }

  if (ddp_pg != nullptr) {
    std::vector<double> metrics = {loss_sum, static_cast<double>(correct),
                                   static_cast<double>(total)};
    AllReduceDoubles(&metrics, nn::parallel::comm::ReduceOpType::kSum, device,
                     ddp_pg);
    loss_sum = metrics[0];
    correct = static_cast<int64_t>(metrics[1] + 0.5);
    total = static_cast<int64_t>(metrics[2] + 0.5);
  }

  impl->SynchronizeDevice(device);
  const auto t1 = std::chrono::high_resolution_clock::now();
  const double duration_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();

  raw_model.Train(prev_training);

  EvalResult res;
  res.avg_loss = total > 0 ? loss_sum / static_cast<double>(total) : 0.0;
  res.accuracy_pct = total > 0 ? 100.0 * static_cast<double>(correct) /
                                     static_cast<double>(total)
                               : 0.0;
  res.correct = correct;
  res.total = total;
  res.duration_ms = duration_ms;
  return res;
}

int RunWorker(const nn::parallel::Rank &rank) {
  using namespace nn::parallel;

  global::thread_global_rank = rank.GlobalRank();

  const auto device_type = Device::ParseType(FLAGS_device).value();
  const int ddp_world_size = global::GetDataParallelSize();
  CHECK_EQ(ddp_world_size, global::GetWorldSize())
      << "CIFAR-10 example supports pure data parallelism only";

  int ddp_rank = 0;
  const ProcessGroup *ddp_pg = nullptr;
  Device device;
  if (rank.IsParallel()) {
    CHECK(device_type != Device::DeviceType::kCPU)
        << "DDP training requires an accelerator device (--device=cuda)";
    device = Device(device_type, global::GetDeviceIndex(rank.thread_rank()));
    auto *pg_factory = ProcessGroupFactory::Instance(device.type());
    ddp_pg = pg_factory->GetOrCreate(
        GetDataParallelProcessGroupName(rank.GlobalRank()),
        GetDataParallelGroupRanks(rank.GlobalRank()));
    ddp_rank = ddp_pg->GetGroupRank(rank.GlobalRank());
  } else {
    device = device_type == Device::DeviceType::kCPU ? Device()
                                                     : Device(device_type, 0);
  }

  core::DeviceGuard device_guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  const bool is_main_rank = (ddp_rank == 0);

  const Cifar10ModelConfigs configs = LoadModelConfigs(FLAGS_model_config);
  auto raw_model =
      CreateCifar10Model(FLAGS_model, configs, FLAGS_seed,
                         static_cast<float>(FLAGS_width_mult), Device());
  raw_model->To(device);

  if (!FLAGS_init_weights.empty() && FLAGS_load.empty()) {
    if (is_main_rank) {
      LOG(INFO) << "Loading initial weights from " << FLAGS_init_weights;
      raw_model->LoadStateDict(
          Checkpoint::LoadStateDictFile(FLAGS_init_weights));
      impl->SynchronizeDevice(device);
    }
  }

  // Synchronize initial parameters and BatchNorm buffers across all DDP ranks
  // BEFORE wrapping with DistributedDataParallel so every rank starts
  // identical.
  if (ddp_pg != nullptr) {
    BroadcastParametersAndBuffers(*raw_model, ddp_pg);
  }

  std::shared_ptr<nn::Module> exec_model = raw_model;
  std::shared_ptr<DistributedDataParallel> ddp_model = nullptr;
  if (ddp_world_size > 1) {
    DistributedDataParallelConfig ddp_config;
    ddp_config.zero_stage = 0;
    ddp_config.gradient_bucketing_enabled = FLAGS_gradient_bucketing;
    ddp_config.overlap_grad_reduce = FLAGS_overlap_grad_reduce;
    ddp_model =
        std::make_shared<DistributedDataParallel>(raw_model, rank, ddp_config);
    exec_model = ddp_model;
  }

  // Construct SGD after model->To(device) so momentum buffers are allocated on
  // the target device and ready for Checkpoint::Load before step 1.
  auto optimizer = optimizers::SGD::CreateNamed(
      static_cast<float>(FLAGS_lr), static_cast<float>(FLAGS_momentum),
      static_cast<float>(FLAGS_weight_decay))(raw_model->NamedParameters());

  auto loss_fn = nn::CrossEntropyLoss();
  loss_fn.To(device);

  std::vector<std::shared_ptr<Tensor>> cached_buffers;
  if (ddp_pg != nullptr) {
    AppendSortedTensors(raw_model->NamedBuffers(), &cached_buffers);
  }

  // Alignment mode bypasses dataset loading and uses exported .bin tensors.
  if (!FLAGS_align_input.empty()) {
    const int64_t decay_iters = FLAGS_lr_decay_iters > 0
                                    ? FLAGS_lr_decay_iters
                                    : std::max<int64_t>(1, FLAGS_align_steps);
    auto scheduler = BuildScheduler(optimizer, decay_iters);

    TrainerState state;
    state.ddp_size = ddp_world_size;
    if (!FLAGS_load.empty()) {
      Checkpoint::Load(FLAGS_load, *exec_model, optimizer.get(), state,
                       scheduler.get());
      impl->SynchronizeDevice(device);
    }
    AlignmentOptions align_options;
    align_options.input_path = FLAGS_align_input;
    align_options.target_path = FLAGS_align_target;
    align_options.dump_dir = FLAGS_align_dump_dir;
    align_options.save_dir = FLAGS_save;
    align_options.steps = FLAGS_align_steps;
    align_options.eval_mode = FLAGS_align_eval_mode;
    align_options.dump_pre_acts = FLAGS_align_dump_pre_acts;
    align_options.broadcast_buffers = FLAGS_broadcast_buffers;
    const DataType align_dtype = ParseDtype(FLAGS_dtype);
    align_options.compute_dtype = align_dtype;
    align_options.enable_grad_scaler =
        (FLAGS_grad_scaler == "true") ||
        (FLAGS_grad_scaler == "auto" && align_dtype == DataType::kFLOAT16);
    align_options.init_scale = static_cast<float>(FLAGS_init_scale);
    align_options.growth_interval = FLAGS_growth_interval;

    AlignmentContext align_ctx;
    align_ctx.raw_model = raw_model;
    align_ctx.exec_model = exec_model;
    align_ctx.ddp_model = ddp_model;
    align_ctx.optimizer = optimizer;
    align_ctx.scheduler = scheduler;
    align_ctx.loss_fn = &loss_fn;
    align_ctx.state = &state;
    align_ctx.device = device;
    align_ctx.device_guard_impl = impl;
    align_ctx.ddp_rank = ddp_rank;
    align_ctx.ddp_world_size = ddp_world_size;
    align_ctx.broadcast_buffers = [&]() {
      BroadcastBufferList(cached_buffers, ddp_pg);
    };
    align_ctx.save_checkpoint = [&](const std::filesystem::path &save_dir,
                                    const TrainerState &save_state) {
      SaveCheckpointWithBufferSync(save_dir, cached_buffers, *exec_model,
                                   optimizer.get(), save_state, scheduler.get(),
                                   ddp_pg);
    };
    return RunAlignmentMode(align_options, align_ctx);
  }

  // Standard CIFAR-10 training & evaluation mode (or synthetic resolution
  // smoke/matrix mode).
  CHECK_GT(FLAGS_batch_size, 0);
  const size_t local_batch_size = static_cast<size_t>(FLAGS_batch_size);
  const size_t global_batch_size =
      local_batch_size * static_cast<size_t>(ddp_world_size);

  const DataType compute_dtype = ParseDtype(FLAGS_dtype);
  const bool enable_grad_scaler =
      (FLAGS_grad_scaler == "true") ||
      (FLAGS_grad_scaler == "auto" && compute_dtype == DataType::kFLOAT16);

  std::shared_ptr<CIFAR10Dataset> train_dataset;
  std::shared_ptr<CIFAR10Dataset> test_dataset;
  std::unique_ptr<CIFAR10BatchLoader> train_loader;
  std::unique_ptr<CIFAR10BatchLoader> test_loader;
  size_t dataset_train_size = 50000;
  int64_t steps_per_epoch = 0;

  if (FLAGS_synthetic_data) {
    steps_per_epoch = FLAGS_max_steps > 0 ? FLAGS_max_steps : 10;
  } else {
    train_dataset = std::make_shared<CIFAR10Dataset>(
        FLAGS_dataset, /*train=*/true, configs.dataset.mean,
        configs.dataset.std);
    test_dataset = std::make_shared<CIFAR10Dataset>(
        FLAGS_dataset, /*train=*/false, configs.dataset.mean,
        configs.dataset.std);
    dataset_train_size = train_dataset->Size();

    // Verify every DDP rank executes the exact same number of steps per epoch
    // so collective calls never diverge (no drop_last).
    const size_t max_rank_samples = CIFAR10BatchLoader::ShardSampleCount(
        train_dataset->Size(), /*rank=*/0, ddp_world_size);
    const size_t min_rank_samples = CIFAR10BatchLoader::ShardSampleCount(
        train_dataset->Size(), ddp_world_size - 1, ddp_world_size);
    const size_t min_batches =
        (min_rank_samples + local_batch_size - 1) / local_batch_size;
    const size_t max_batches =
        (max_rank_samples + local_batch_size - 1) / local_batch_size;
    CHECK_EQ(min_batches, max_batches)
        << "Unequal batches per epoch across DDP ranks (" << min_batches
        << " vs " << max_batches << "); choose --batch_size accordingly.";

    train_loader = std::make_unique<CIFAR10BatchLoader>(
        train_dataset, local_batch_size, FLAGS_shuffle, FLAGS_augment,
        FLAGS_seed, ddp_rank, ddp_world_size, FLAGS_dump_indices_dir);
    test_loader = std::make_unique<CIFAR10BatchLoader>(
        test_dataset, local_batch_size, /*shuffle=*/false, /*augment=*/false,
        FLAGS_seed, ddp_rank, ddp_world_size);
    steps_per_epoch = static_cast<int64_t>(train_loader->NumBatchesPerEpoch());
  }

  const int64_t decay_iters =
      FLAGS_lr_decay_iters > 0
          ? FLAGS_lr_decay_iters
          : static_cast<int64_t>(FLAGS_epochs) * steps_per_epoch;
  auto scheduler = BuildScheduler(optimizer, decay_iters);

  TrainerState state;
  state.ddp_size = ddp_world_size;
  int64_t start_epoch = 0;
  const bool loaded_checkpoint = !FLAGS_load.empty();
  if (loaded_checkpoint) {
    Checkpoint::Load(FLAGS_load, *exec_model, optimizer.get(), state,
                     scheduler.get());
    impl->SynchronizeDevice(device);
  }
  auto scaler = BuildGradScaler(
      enable_grad_scaler, static_cast<float>(FLAGS_init_scale),
      FLAGS_growth_interval, loaded_checkpoint ? &state : nullptr,
      /*warn_missing_state=*/is_main_rank, FLAGS_load);
  if (loaded_checkpoint) {
    if (!state.rng_state.empty() && train_loader != nullptr) {
      train_loader->RestoreState(state.rng_state, &start_epoch);
    } else {
      start_epoch = state.epoch;
    }
    if (is_main_rank) {
      LOG(ERROR) << std::format(
          "Resumed checkpoint from {} | epoch={} | global_step={} | "
          "consumed_samples={} | lr={:.6f} | scaler_scale={:.1f}",
          FLAGS_load, start_epoch, state.global_step,
          state.consumed_train_samples,
          scheduler ? scheduler->learning_rate() : static_cast<float>(FLAGS_lr),
          scaler.scale());
    }
  }

  const int64_t input_h = FLAGS_synthetic_data
                              ? static_cast<int64_t>(FLAGS_image_size)
                              : CIFAR10Dataset::kHeight;
  const int64_t input_w = FLAGS_synthetic_data
                              ? static_cast<int64_t>(FLAGS_image_size)
                              : CIFAR10Dataset::kWidth;

  if (is_main_rank) {
    size_t total_params = 0;
    for (const auto &p : raw_model->Parameters()) {
      total_params += p->NumElements();
    }
    LOG(ERROR) << std::format(
        "CIFAR-10 Training | model={} | params={} | device={} | dtype={} | "
        "grad_scaler={} | ddp={} | local_bs={} | global_bs={} | image={}x{} | "
        "epochs={} | steps/epoch={} | lr={:.4f} | momentum={:.2f} | "
        "wd={:.1e} | augment={} | broadcast_buffers={} | seed={}",
        FLAGS_model, total_params, FLAGS_device, FLAGS_dtype,
        enable_grad_scaler ? "true" : "false", ddp_world_size, local_batch_size,
        global_batch_size, input_h, input_w, FLAGS_epochs, steps_per_epoch,
        FLAGS_lr, FLAGS_momentum, FLAGS_weight_decay,
        FLAGS_augment ? "true" : "false",
        FLAGS_broadcast_buffers ? "true" : "false", FLAGS_seed);
  }

  const Device cpu_device;
  auto train_images_staging = std::make_shared<Tensor>(
      std::vector<int64_t>{static_cast<int64_t>(local_batch_size),
                           CIFAR10Dataset::kChannels, input_h, input_w},
      DataType::kFLOAT32, cpu_device);
  auto train_labels_staging = std::make_shared<Tensor>(
      std::vector<int64_t>{static_cast<int64_t>(local_batch_size)},
      DataType::kINT64, cpu_device);
  if (FLAGS_synthetic_data) {
    std::mt19937 syn_gen(FLAGS_seed + static_cast<uint32_t>(ddp_rank) * 997u);
    std::normal_distribution<float> syn_dist(0.0f, 1.0f);
    auto *img_ptr = static_cast<float *>(train_images_staging->DataPtr());
    const size_t img_elems = train_images_staging->NumElements();
    for (size_t i = 0; i < img_elems; ++i) {
      img_ptr[i] = syn_dist(syn_gen);
    }
    auto *lbl_ptr = static_cast<int64_t *>(train_labels_staging->DataPtr());
    for (size_t i = 0; i < local_batch_size; ++i) {
      lbl_ptr[i] = static_cast<int64_t>(
          (i + static_cast<size_t>(ddp_rank)) %
          static_cast<size_t>(configs.dataset.num_classes));
    }
  }

  bool reached_max_steps =
      FLAGS_max_steps > 0 && state.global_step >= FLAGS_max_steps;

  // Optional steady-state benchmark timing window (enabled by --warmup_steps or
  // --synthetic_data).
  bool bench_active = false;
  bool bench_recorded = false;
  auto bench_start = std::chrono::high_resolution_clock::now();
  double bench_ms = 0.0;
  size_t bench_used_mb = 0;
  size_t bench_reserved_mb = 0;
  int64_t bench_steps = 0;
  int64_t bench_global_samples = 0;
  double last_step_loss = 0.0;

#ifdef PROFILE_MODE
  const bool profile_enabled = !FLAGS_profile_report_path.empty();
  if (profile_enabled && is_main_rank) {
    Profiler::Instance().Reset();
    Profiler::Instance().SetTag(FLAGS_warmup_steps > 0 ? "Warmup"
                                                       : "Train_SteadyState");
  }
#else
  if (!FLAGS_profile_report_path.empty() && is_main_rank) {
    LOG(WARNING)
        << "--profile_report_path was specified, but binary was built without "
           "-DPROFILE_MODE=ON; no profile report will be written.";
  }
#endif

  if (FLAGS_synthetic_data && FLAGS_warmup_steps == 0 && !reached_max_steps) {
    if (ddp_pg != nullptr) {
      std::vector<double> barrier = {1.0};
      AllReduceDoubles(&barrier, comm::ReduceOpType::kSum, device, ddp_pg);
    }
    impl->SynchronizeDevice(device);
    impl->ResetMemPoolHighWatermarks(device);
    bench_start = std::chrono::high_resolution_clock::now();
    bench_active = true;
  }

  for (int64_t epoch = start_epoch; epoch < FLAGS_epochs && !reached_max_steps;
       ++epoch) {
    raw_model->Train();
    if (train_loader != nullptr &&
        !train_loader->IsEpochInitializedFor(epoch)) {
      train_loader->StartEpoch(epoch);
    }

    if (!bench_active) {
      impl->ResetMemPoolHighWatermarks(device);
    }
    impl->SynchronizeDevice(device);
    const auto epoch_start = std::chrono::high_resolution_clock::now();

    double epoch_loss_sum = 0.0;
    int64_t epoch_local_samples = 0;
    float last_lr =
        scheduler ? scheduler->learning_rate() : static_cast<float>(FLAGS_lr);
    int64_t synthetic_epoch_step = 0;

    while (FLAGS_synthetic_data ? (synthetic_epoch_step < steps_per_epoch)
                                : train_loader->HasNext()) {
      if (FLAGS_max_steps > 0 && state.global_step >= FLAGS_max_steps) {
        reached_max_steps = true;
        break;
      }

      const auto step_start = std::chrono::high_resolution_clock::now();
      std::shared_ptr<Tensor> images_cpu;
      std::shared_ptr<Tensor> labels_cpu;
      int64_t bs = 0;
      int64_t global_bs = 0;
      if (FLAGS_synthetic_data) {
        images_cpu = train_images_staging;
        labels_cpu = train_labels_staging;
        bs = static_cast<int64_t>(local_batch_size);
        global_bs = static_cast<int64_t>(global_batch_size);
        ++synthetic_epoch_step;
      } else {
        const size_t cursor_before = train_loader->Cursor();
        std::tie(images_cpu, labels_cpu) = train_loader->NextBatchInto(
            train_images_staging, train_labels_staging);
        bs = images_cpu->Dims()[0];
        global_bs = GlobalStepSampleCount(train_dataset->Size(), ddp_world_size,
                                          local_batch_size, cursor_before);
      }

      auto images = std::make_shared<Tensor>(images_cpu->To(device));
      auto labels = std::make_shared<Tensor>(labels_cpu->To(device));

      last_lr =
          scheduler ? scheduler->learning_rate() : static_cast<float>(FLAGS_lr);

      if (ddp_pg != nullptr && FLAGS_broadcast_buffers) {
        BroadcastBufferList(cached_buffers, ddp_pg);
      }

      optimizer->ZeroGrad();
      std::shared_ptr<Tensor> logits;
      std::shared_ptr<Tensor> loss;
      {
        AutocastGuard autocast_guard(device.type(), compute_dtype,
                                     compute_dtype != DataType::kFLOAT32);
        logits = (*exec_model)({images})[0];
        loss = loss_fn({logits, labels})[0];
      }
      scaler.Scale(loss)->Backward();
      if (ddp_model != nullptr) {
        FinalizeModelGrads({ddp_model});
      }
      scaler.Step(optimizer.get());
      scaler.Update();
      if (scheduler) {
        scheduler->Step();
      }

      // Read scalar loss after backward/step to avoid syncing mid-graph.
      auto loss_fp32 =
          loss->Dtype() == DataType::kFLOAT32
              ? loss
              : std::make_shared<Tensor>(loss->To(DataType::kFLOAT32));
      auto loss_cpu = loss_fp32->To(cpu_device);
      const float step_loss = static_cast<const float *>(loss_cpu.DataPtr())[0];
      last_step_loss = static_cast<double>(step_loss);
      epoch_loss_sum +=
          static_cast<double>(step_loss) * static_cast<double>(bs);
      epoch_local_samples += bs;

      ++state.global_step;
      state.consumed_train_samples += global_bs;
      state.epoch = epoch;
      state.ddp_size = ddp_world_size;

      if (bench_active) {
        ++bench_steps;
        bench_global_samples += global_bs;
      } else if (FLAGS_warmup_steps > 0 &&
                 state.global_step == FLAGS_warmup_steps) {
        if (ddp_pg != nullptr) {
          std::vector<double> barrier = {1.0};
          AllReduceDoubles(&barrier, comm::ReduceOpType::kSum, device, ddp_pg);
        }
        impl->SynchronizeDevice(device);
        impl->ResetMemPoolHighWatermarks(device);
#ifdef PROFILE_MODE
        if (profile_enabled && is_main_rank) {
          Profiler::Instance().Reset();
          Profiler::Instance().SetTag("Train_SteadyState");
        }
#endif
        bench_start = std::chrono::high_resolution_clock::now();
        bench_active = true;
      }

      if (FLAGS_log_interval > 0 &&
          (state.global_step == 1 ||
           state.global_step % FLAGS_log_interval == 0)) {
        double reported_loss = static_cast<double>(step_loss);
        if (ddp_pg != nullptr) {
          std::vector<double> step_metrics = {
              static_cast<double>(step_loss) * static_cast<double>(bs),
              static_cast<double>(bs)};
          AllReduceDoubles(&step_metrics, comm::ReduceOpType::kSum, device,
                           ddp_pg);
          reported_loss =
              step_metrics[1] > 0.0 ? step_metrics[0] / step_metrics[1] : 0.0;
        }
        impl->SynchronizeDevice(device);
        const auto step_end = std::chrono::high_resolution_clock::now();
        const double step_ms =
            std::chrono::duration<double, std::milli>(step_end - step_start)
                .count();
        const double step_sps =
            step_ms > 0.0 ? static_cast<double>(global_bs) / (step_ms / 1e3)
                          : 0.0;
        const auto [used_mb, reserved_mb] = impl->GetMemPoolPeakMB(device);
        if (is_main_rank) {
          LOG(ERROR) << std::format(
              "epoch {:2d}/{} | step {:5d} | lr {:.5f} | train loss {:.6f} | "
              "{:.2f} ms/step | {:.1f} samples/s | peak mem used/res: {}/{} MB",
              epoch + 1, FLAGS_epochs, state.global_step, last_lr,
              reported_loss, step_ms, step_sps, used_mb, reserved_mb);
        }
      }

      if (!FLAGS_save.empty() && FLAGS_save_interval > 0 &&
          state.global_step % FLAGS_save_interval == 0 &&
          train_loader != nullptr) {
        const auto step_dir =
            std::filesystem::path(FLAGS_save) /
            std::format("checkpoint_step_{:06d}", state.global_step);
        SaveTrainingCheckpoint(step_dir, cached_buffers, *exec_model,
                               optimizer.get(), state, *train_loader,
                               scheduler.get(), &scaler, ddp_pg);
      }

      if (FLAGS_max_steps > 0 && state.global_step >= FLAGS_max_steps) {
        reached_max_steps = true;
        break;
      }
    }

    impl->SynchronizeDevice(device);
    const auto epoch_end = std::chrono::high_resolution_clock::now();
    if (bench_active && !bench_recorded &&
        (reached_max_steps || epoch + 1 == FLAGS_epochs)) {
      bench_ms =
          std::chrono::duration<double, std::milli>(epoch_end - bench_start)
              .count();
      std::tie(bench_used_mb, bench_reserved_mb) =
          impl->GetMemPoolPeakMB(device);
      bench_recorded = true;
    }
    double epoch_ms =
        std::chrono::duration<double, std::milli>(epoch_end - epoch_start)
            .count();

    double global_loss_sum = epoch_loss_sum;
    double global_epoch_samples = static_cast<double>(epoch_local_samples);
    auto [used_mb, reserved_mb] = impl->GetMemPoolPeakMB(device);

    if (ddp_pg != nullptr) {
      std::vector<double> sum_metrics = {global_loss_sum, global_epoch_samples};
      AllReduceDoubles(&sum_metrics, comm::ReduceOpType::kSum, device, ddp_pg);
      global_loss_sum = sum_metrics[0];
      global_epoch_samples = sum_metrics[1];

      std::vector<double> max_metrics = {epoch_ms, static_cast<double>(used_mb),
                                         static_cast<double>(reserved_mb)};
      AllReduceDoubles(&max_metrics, comm::ReduceOpType::kMax, device, ddp_pg);
      epoch_ms = max_metrics[0];
      used_mb = static_cast<size_t>(max_metrics[1] + 0.5);
      reserved_mb = static_cast<size_t>(max_metrics[2] + 0.5);
    }

    const double throughput =
        epoch_ms > 0.0 ? global_epoch_samples / (epoch_ms / 1e3) : 0.0;
    const double avg_train_loss = global_epoch_samples > 0.0
                                      ? global_loss_sum / global_epoch_samples
                                      : 0.0;

    const bool do_eval = !FLAGS_synthetic_data && FLAGS_eval_every > 0 &&
                         (((epoch + 1) % FLAGS_eval_every == 0) ||
                          (epoch + 1 == FLAGS_epochs) || reached_max_steps);
    if (do_eval) {
      // Broadcast rank-0 BN buffers and evaluate via unwrapped raw_model
      // (ddp->module()), never ddp->Forward().
      BroadcastBufferList(cached_buffers, ddp_pg);
#ifdef PROFILE_MODE
      if (profile_enabled && is_main_rank) {
        Profiler::Instance().SetTag("Eval");
      }
#endif
      const EvalResult eval =
          Evaluate(*raw_model, loss_fn, *test_loader, device, impl,
                   FLAGS_eval_max_batches, ddp_pg, compute_dtype);
#ifdef PROFILE_MODE
      if (profile_enabled && is_main_rank) {
        Profiler::Instance().SetTag("Train_SteadyState");
      }
#endif
      if (is_main_rank) {
        LOG(ERROR) << std::format(
            "epoch {:2d}/{} | step {:5d} | lr {:.5f} | train loss {:.6f} | "
            "test loss {:.6f} | test acc {:.2f}% ({}/{}) | epoch {:.1f} ms | "
            "{:.1f} samples/s | peak mem used/res: {}/{} MB",
            epoch + 1, FLAGS_epochs, state.global_step, last_lr, avg_train_loss,
            eval.avg_loss, eval.accuracy_pct, eval.correct, eval.total,
            epoch_ms, throughput, used_mb, reserved_mb);
      }
    } else if (is_main_rank) {
      LOG(ERROR) << std::format(
          "epoch {:2d}/{} | step {:5d} | lr {:.5f} | train loss {:.6f} | "
          "epoch {:.1f} ms | {:.1f} samples/s | peak mem used/res: {}/{} MB",
          epoch + 1, FLAGS_epochs, state.global_step, last_lr, avg_train_loss,
          epoch_ms, throughput, used_mb, reserved_mb);
    }
  }

  if (bench_active && bench_steps > 0) {
    if (!bench_recorded) {
      impl->SynchronizeDevice(device);
      const auto bench_end = std::chrono::high_resolution_clock::now();
      bench_ms =
          std::chrono::duration<double, std::milli>(bench_end - bench_start)
              .count();
      std::tie(bench_used_mb, bench_reserved_mb) =
          impl->GetMemPoolPeakMB(device);
    }
    if (ddp_pg != nullptr) {
      std::vector<double> max_metrics = {
          bench_ms, static_cast<double>(bench_used_mb),
          static_cast<double>(bench_reserved_mb)};
      AllReduceDoubles(&max_metrics, comm::ReduceOpType::kMax, device, ddp_pg);
      bench_ms = max_metrics[0];
      bench_used_mb = static_cast<size_t>(max_metrics[1] + 0.5);
      bench_reserved_mb = static_cast<size_t>(max_metrics[2] + 0.5);
    }
    const double step_ms = bench_ms / static_cast<double>(bench_steps);
    const double sps =
        bench_ms > 0.0
            ? static_cast<double>(bench_global_samples) / (bench_ms / 1e3)
            : 0.0;
    const double est_epoch_s =
        sps > 0.0 ? static_cast<double>(dataset_train_size) / sps : 0.0;
    if (is_main_rank) {
      LOG(ERROR) << std::format(
          "BENCH_SUMMARY | model={} | device={} | ddp={} | local_bs={} | "
          "global_bs={} | warmup={} | steps={} | samples={} | total_ms={:.3f} "
          "| step_ms={:.3f} | samples_per_sec={:.2f} | est_epoch_s={:.3f} | "
          "peak_used_mb={} | peak_reserved_mb={} | dtype={} | "
          "final_loss={:.6f} | skipped_steps={}",
          FLAGS_model, FLAGS_device, ddp_world_size, local_batch_size,
          global_batch_size, FLAGS_warmup_steps, bench_steps,
          bench_global_samples, bench_ms, step_ms, sps, est_epoch_s,
          bench_used_mb, bench_reserved_mb, FLAGS_dtype, last_step_loss,
          scaler.skipped_steps());
    }
  }

  if (!FLAGS_save.empty() && FLAGS_save_interval == 0 &&
      train_loader != nullptr) {
    SaveTrainingCheckpoint(FLAGS_save, cached_buffers, *exec_model,
                           optimizer.get(), state, *train_loader,
                           scheduler.get(), &scaler, ddp_pg);
    if (is_main_rank) {
      LOG(ERROR) << "Saved final checkpoint to " << FLAGS_save;
    }
  }

#ifdef PROFILE_MODE
  if (profile_enabled) {
    impl->SynchronizeDevice(device);
    if (is_main_rank) {
      Profiler::Instance().Report(FLAGS_profile_report_path,
                                  Profiler::SortBy::kDeviceTimePercentage);
    }
  }
#endif

  return 0;
}

}  // namespace

DEFINE_validator(model, [](const char *, const std::string &value) {
  return kSupportedModels.contains(value);
});
DEFINE_validator(device, [](const char *, const std::string &value) {
  return value == "cpu" || value == "cuda";
});
DEFINE_validator(dtype, [](const char *, const std::string &value) {
  return value == "float32" || value == "bfloat16" || value == "float16";
});
DEFINE_validator(grad_scaler, [](const char *, const std::string &value) {
  return value == "auto" || value == "true" || value == "false";
});
DEFINE_validator(init_scale,
                 [](const char *, double value) { return value > 0.0; });
DEFINE_validator(growth_interval,
                 [](const char *, int64_t value) { return value >= 1; });
DEFINE_validator(image_size,
                 [](const char *, int32_t value) { return value >= 8; });
DEFINE_validator(lr_decay_style, [](const char *, const std::string &value) {
  return kSupportedLRStyles.contains(value);
});
DEFINE_validator(nthread_per_process,
                 [](const char *, int32_t value) { return value >= 1; });
DEFINE_validator(lr, [](const char *, double value) { return value > 0.0; });
DEFINE_validator(min_lr,
                 [](const char *, double value) { return value >= 0.0; });
DEFINE_validator(momentum,
                 [](const char *, double value) { return value >= 0.0; });
DEFINE_validator(weight_decay,
                 [](const char *, double value) { return value >= 0.0; });
DEFINE_validator(epochs,
                 [](const char *, int32_t value) { return value >= 0; });
DEFINE_validator(align_steps,
                 [](const char *, int64_t value) { return value >= 1; });
DEFINE_validator(max_steps,
                 [](const char *, int64_t value) { return value >= 0; });
DEFINE_validator(warmup_steps,
                 [](const char *, int64_t value) { return value >= 0; });
DEFINE_validator(save_interval,
                 [](const char *, int64_t value) { return value >= 0; });
DEFINE_validator(log_interval,
                 [](const char *, int32_t value) { return value >= 0; });
DEFINE_validator(eval_every,
                 [](const char *, int32_t value) { return value >= 0; });
DEFINE_validator(eval_max_batches,
                 [](const char *, int32_t value) { return value >= 0; });

int main(int argc, char *argv[]) {
  gflags::SetUsageMessage(
      "Train and evaluate ResNet-18 / MobileNetV2 on CIFAR-10 with "
      "InfiniTrain.\nUsage: " +
      std::string(argv[0]) +
      " --model=resnet18|mobilenet_v2 --dataset=<dir> [options]\n"
      "Model options: --help\nAll options: --helpfull");
  example::ParseModelFlags(&argc, &argv, "example/cifar10/");
  google::InitGoogleLogging(argv[0]);
  CHECK_LE(FLAGS_min_lr, FLAGS_lr) << "--min_lr (" << FLAGS_min_lr
                                   << ") must be <= --lr (" << FLAGS_lr << ")";

  nn::parallel::ModelParallelConfig model_parallel_config;
  nn::parallel::global::InitAllEnv(FLAGS_nthread_per_process,
                                   model_parallel_config);

  int rc = 0;
  if (FLAGS_nthread_per_process > 1) {
    std::vector<std::thread> threads;
    std::vector<int> thread_rcs(static_cast<size_t>(FLAGS_nthread_per_process),
                                0);
    threads.reserve(static_cast<size_t>(FLAGS_nthread_per_process));
    for (int idx = 0; idx < FLAGS_nthread_per_process; ++idx) {
      nn::parallel::Rank rank(nn::parallel::global::GetGlobalProcRank(), idx,
                              nn::parallel::global::GetNprocPerNode(),
                              FLAGS_nthread_per_process);
      threads.emplace_back(
          [rank, &slot = thread_rcs[static_cast<size_t>(idx)]]() {
            slot = RunWorker(rank);
          });
    }
    for (auto &t : threads) {
      t.join();
    }
    for (const int code : thread_rcs) {
      if (code != 0) {
        rc = code;
        break;
      }
    }
  } else {
    nn::parallel::Rank rank(nn::parallel::global::GetGlobalProcRank(), 0,
                            nn::parallel::global::GetNprocPerNode(),
                            FLAGS_nthread_per_process);
    rc = RunWorker(rank);
  }

  gflags::ShutDownCommandLineFlags();
  google::ShutdownGoogleLogging();
  return rc;
}
