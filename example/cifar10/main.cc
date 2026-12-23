#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dataloader.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/grad_scaler.h"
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
#include "infini_train/include/nn/parallel/work.h"
#include "infini_train/include/optimizer.h"
#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif
#include "infini_train/include/tensor.h"

#include "example/cifar10/dataset.h"
#include "example/cifar10/net.h"

DEFINE_string(dataset, "", "CIFAR-10 binary directory (or its parent)");
DEFINE_string(model, "resnet18", "resnet18 or mobilenetv2");
DEFINE_int32(bs, 128, "per-rank batch size");
DEFINE_int32(num_epoch, 20, "number of epochs");
DEFINE_double(lr, 0.1, "initial learning rate (cosine schedule)");
DEFINE_double(momentum, 0.9, "SGD momentum");
DEFINE_double(weight_decay, 5e-4, "SGD weight decay");
DEFINE_string(device, "cuda", "device type (cpu/cuda)");
DEFINE_int32(seed, 0, "seed for shuffling and data augmentation");
DEFINE_bool(augment, true, "random crop (padding 4) and horizontal flip");
DEFINE_string(save, "", "directory to write per-epoch checkpoints into");
DEFINE_string(load, "", "checkpoint directory to resume from");
DEFINE_int32(log_every, 1,
             "sample train loss every N steps (1 for full epoch mean)");
DEFINE_bool(eval_only, false, "skip training and only evaluate --load");
DEFINE_bool(shuffle, true, "shuffle the training set every epoch");
DEFINE_int32(limit_batches, 0,
             "stop each epoch after N training batches (0 = all); a debugging "
             "aid for overfitting a small subset");
DEFINE_string(dump_indices, "",
              "if non-empty, write epoch-0 sample indices per rank to "
              "<prefix>_rank_<rank>.txt");
DEFINE_string(dtype, "fp32", "compute precision: fp32, bf16, or fp16");
DEFINE_double(init_loss_scale, 65536.0,
              "initial GradScaler loss scale for fp16 mixed precision");
DEFINE_int64(growth_interval, 2000,
             "GradScaler growth interval (steps) for fp16 mixed precision");
DEFINE_string(profile_report, "",
              "if non-empty and built with -DPROFILE_MODE=ON, write operator "
              "profile report to this path");
DEFINE_bool(skip_eval, false,
            "skip test evaluation between epochs (useful for pure throughput "
            "or profiling benchmarks)");
DEFINE_validator(device, [](const char *, const std::string &value) {
  return value == "cpu" || value == "cuda";
});
DEFINE_validator(bs, [](const char *, int32_t value) { return value > 0; });
DEFINE_validator(num_epoch,
                 [](const char *, int32_t value) { return value > 0; });
DEFINE_validator(log_every,
                 [](const char *, int32_t value) { return value > 0; });
DEFINE_validator(limit_batches,
                 [](const char *, int32_t value) { return value >= 0; });
DEFINE_validator(model, [](const char *, const std::string &value) {
  return value == "resnet18" || value == "mobilenetv2";
});
DEFINE_validator(dtype, [](const char *, const std::string &value) {
  return value == "fp32" || value == "float32" || value == "bf16" ||
         value == "bfloat16" || value == "fp16" || value == "float16";
});

using namespace infini_train;

namespace {

constexpr int64_t kNumClasses = 10;
constexpr double kPi = 3.14159265358979323846;
constexpr char kRngStateFilename[] = "rng_state.dat";
constexpr char kScalerFilename[] = "grad_scaler.dat";

std::shared_ptr<Tensor> MoveTo(const std::shared_ptr<Tensor> &tensor,
                               Device device) {
  if (tensor->GetDevice() == device) {
    return tensor;
  }
  return std::make_shared<Tensor>(tensor->To(device));
}

DataType ParseComputeDtype(const std::string &value) {
  if (value == "bf16" || value == "bfloat16") {
    return DataType::kBFLOAT16;
  }
  if (value == "fp16" || value == "float16") {
    return DataType::kFLOAT16;
  }
  return DataType::kFLOAT32;
}

std::shared_ptr<nn::Module> CreateModel(const std::string &name) {
  if (name == "resnet18") {
    return std::make_shared<ResNet18>(kNumClasses);
  }
  return std::make_shared<MobileNetV2>(kNumClasses);
}

struct EvalResult {
  double loss = 0.0;
  double accuracy = 0.0;
};

EvalResult Evaluate(nn::Module *model, nn::Module *loss_fn,
                    const DataLoader &loader, Device device) {
  model->eval();
  autograd::NoGradGuard no_grad;
  auto cpu = Device();
  double total_loss = 0.0;
  int64_t correct = 0;
  int64_t total = 0;
  for (const auto &[image, label] : loader) {
    auto x = MoveTo(image, device);
    auto y = MoveTo(label, device);
    auto logits = (*model)({x})[0];
    auto loss = (*loss_fn)({logits, y})[0];

    auto logits_cpu = logits->To(cpu);
    auto label_cpu = y->To(cpu);
    auto loss_cpu = loss->To(cpu);
    const int64_t batch = logits_cpu.Dims()[0];
    total_loss += batch * static_cast<double>(
                              *static_cast<const float *>(loss_cpu.DataPtr()));
    const auto *values = static_cast<const float *>(logits_cpu.DataPtr());
    const auto *targets = static_cast<const int64_t *>(label_cpu.DataPtr());
    for (int64_t i = 0; i < batch; ++i) {
      const auto *row = values + i * kNumClasses;
      const int64_t predicted = std::max_element(row, row + kNumClasses) - row;
      correct += predicted == targets[i] ? 1 : 0;
    }
    total += batch;
  }
  return {.loss = total == 0 ? 0.0 : total_loss / total,
          .accuracy = total == 0 ? 0.0 : static_cast<double>(correct) / total};
}

std::filesystem::path RngStatePath(const std::filesystem::path &dir,
                                   int global_rank, int world_size) {
  if (world_size <= 1) {
    return dir / kRngStateFilename;
  }
  return dir / std::format("rng_state_rank_{:06d}.dat", global_rank);
}

void SaveRngState(const std::filesystem::path &dir,
                  const CIFAR10Dataset &dataset, int global_rank,
                  int world_size) {
  const auto path = RngStatePath(dir, global_rank, world_size);
  std::ofstream ofs(path);
  CHECK(ofs.is_open()) << "Cannot write " << path;
  ofs << dataset.RngState();
}

bool LoadRngState(const std::filesystem::path &dir, CIFAR10Dataset *dataset,
                  int global_rank, int world_size) {
  auto path = RngStatePath(dir, global_rank, world_size);
  if (!std::filesystem::exists(path) && world_size > 1) {
    path = dir / kRngStateFilename;
  }
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    LOG(WARNING) << "No augmentation RNG state in " << dir
                 << "; resumed augmentations will differ";
    return false;
  }
  std::string state((std::istreambuf_iterator<char>(ifs)),
                    std::istreambuf_iterator<char>());
  dataset->SetRngState(state);
  return true;
}

void SynchronizeRanks(Device device, const nn::parallel::ProcessGroup *pg) {
  if (pg == nullptr) {
    return;
  }
  auto token = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                        DataType::kFLOAT32, device);
  token->Fill(1.0f);
  nn::parallel::comm::AllReduce(token, nn::parallel::comm::ReduceOpType::kSum,
                                pg, /*async_op=*/true)
      ->Synchronize();
}

double AllReduceScalar(double value, Device device,
                       const nn::parallel::ProcessGroup *pg,
                       nn::parallel::comm::ReduceOpType op) {
  if (pg == nullptr) {
    return value;
  }
  const float fval = static_cast<float>(value);
  auto tensor = std::make_shared<Tensor>(&fval, std::vector<int64_t>{1},
                                         DataType::kFLOAT32, device);
  nn::parallel::comm::AllReduce(tensor, op, pg);
  auto host = tensor->To(Device());
  return static_cast<double>(*static_cast<const float *>(host.DataPtr()));
}

void DumpIndices(const std::string &prefix, int global_rank,
                 const std::vector<size_t> &indices) {
  const std::filesystem::path path(
      std::format("{}_rank_{}.txt", prefix, global_rank));
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path());
  }
  std::ofstream ofs(path);
  CHECK(ofs.is_open()) << "Cannot write sample index file " << path;
  for (size_t idx : indices) {
    ofs << idx << "\n";
  }
  std::string preview;
  const size_t head = std::min<size_t>(indices.size(), 5);
  for (size_t i = 0; i < head; ++i) {
    if (i > 0) {
      preview += ",";
    }
    preview += std::to_string(indices[i]);
  }
  if (indices.size() > 10) {
    preview += ",...,";
    for (size_t i = indices.size() - 5; i < indices.size(); ++i) {
      if (i > indices.size() - 5) {
        preview += ",";
      }
      preview += std::to_string(indices[i]);
    }
  }
  LOG(ERROR) << std::format(
      "rank {} dumped {} sample indices to {} (preview: [{}])", global_rank,
      indices.size(), path.string(), preview);
}

}  // namespace

int main(int argc, char *argv[]) {
  gflags::SetUsageMessage(
      "Train ResNet-18 or MobileNetV2 on CIFAR-10 with InfiniTrain.\n"
      "Usage: " +
      std::string(argv[0]) +
      " --dataset=<cifar-10-batches-bin> [options]\nAll options: --helpfull");
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging(argv[0]);
  CHECK(!FLAGS_dataset.empty()) << "--dataset is required";

  // Checkpointing and the parallel modules read their topology from GlobalEnv.
  // Single-process runs default to world_size=1; infini_run sets WORLD_SIZE,
  // RANK, LOCAL_WORLD_SIZE, and LOCAL_RANK for multi-process DDP.
  nn::parallel::global::InitAllEnv(1, nn::parallel::ModelParallelConfig{});
  const nn::parallel::Rank rank(nn::parallel::global::GetGlobalProcRank(), 0,
                                nn::parallel::global::GetNprocPerNode(), 1);
  nn::parallel::global::thread_global_rank = rank.GlobalRank();

  const int ddp_world_size = nn::parallel::global::GetDataParallelSize();
  int ddp_rank = 0;
  const nn::parallel::ProcessGroup *ddp_pg = nullptr;

  Device device;
  if (rank.IsParallel()) {
    CHECK(FLAGS_device == "cuda")
        << "Distributed CIFAR-10 training requires --device=cuda";
    device = Device(Device::DeviceType::kCUDA,
                    nn::parallel::global::GetDeviceIndex(rank.thread_rank()));
    auto *pg_factory =
        nn::parallel::ProcessGroupFactory::Instance(device.type());
    ddp_pg = pg_factory->GetOrCreate(
        nn::parallel::GetDataParallelProcessGroupName(rank.GlobalRank()),
        nn::parallel::GetDataParallelGroupRanks(rank.GlobalRank()));
    ddp_rank = ddp_pg->GetGroupRank(rank.GlobalRank());
  } else {
    device =
        FLAGS_device == "cpu" ? Device() : Device(Device::DeviceType::kCUDA, 0);
  }

  core::DeviceGuard device_guard(device);
  const Device cpu = Device();
  const auto impl = core::GetDeviceGuardImpl(device.type());

  CIFAR10Dataset::Options train_options;
  train_options.train = true;
  train_options.augment = FLAGS_augment;
  // Rank 0 preserves the exact single-GPU augmentation seed; other ranks draw
  // independent augmentation streams.
  train_options.seed = static_cast<uint64_t>(FLAGS_seed) +
                       static_cast<uint64_t>(ddp_rank) * 100003ULL;
  auto train_dataset =
      std::make_shared<CIFAR10Dataset>(FLAGS_dataset, train_options);
  CIFAR10Dataset::Options test_options;
  test_options.train = false;
  test_options.augment = false;
  test_options.seed = static_cast<uint64_t>(FLAGS_seed);
  auto test_dataset =
      std::make_shared<CIFAR10Dataset>(FLAGS_dataset, test_options);

  const size_t batch_size = static_cast<size_t>(FLAGS_bs);
  DistributedDataLoader train_loader(
      train_dataset, batch_size, static_cast<size_t>(ddp_rank),
      static_cast<size_t>(ddp_world_size), FLAGS_shuffle,
      static_cast<uint64_t>(FLAGS_seed), /*drop_last=*/false);
  DataLoader test_loader(test_dataset, batch_size, /*shuffle=*/false,
                         static_cast<uint64_t>(FLAGS_seed));

  auto base_model = CreateModel(FLAGS_model);
  base_model->To(device);
  std::shared_ptr<nn::Module> model = base_model;
  if (ddp_pg != nullptr) {
    // Ensure identical initial parameters and BatchNorm buffers on all ranks.
    ddp_pg->Broadcast(base_model->Parameters(), /*root_rank_in_group=*/0,
                      /*async_op=*/false);
    const auto buffers = base_model->Buffers();
    if (!buffers.empty()) {
      ddp_pg->Broadcast(buffers, /*root_rank_in_group=*/0, /*async_op=*/false);
    }
    nn::parallel::DistributedDataParallelConfig ddp_config;
    model = std::make_shared<nn::parallel::DistributedDataParallel>(
        base_model, rank, ddp_config);
  }
  auto loss_fn = std::make_shared<nn::CrossEntropyLoss>();
  loss_fn->To(device);

  auto optimizer = std::make_shared<optimizers::SGD>(
      model->NamedParameters(), static_cast<float>(FLAGS_lr),
      static_cast<float>(FLAGS_momentum), /*dampening=*/0.0f,
      static_cast<float>(FLAGS_weight_decay), /*nesterov=*/false);

  // Cosine decay over the whole run, stepped every iteration.
  const int64_t steps_per_epoch =
      FLAGS_limit_batches > 0
          ? std::min<int64_t>(FLAGS_limit_batches, train_loader.NumBatches())
          : static_cast<int64_t>(train_loader.NumBatches());
  const int64_t total_iters =
      static_cast<int64_t>(FLAGS_num_epoch) * steps_per_epoch;
  if (!FLAGS_eval_only && FLAGS_model == "mobilenetv2") {
    // The last feature map is 1x1. Each rank needs at least two samples,
    // including in a partial final batch. Validate before the first update.
    const size_t tail = train_dataset->Size() % (batch_size * ddp_world_size);
    const bool use_tail =
        steps_per_epoch == static_cast<int64_t>(train_loader.NumBatches());
    CHECK(batch_size > 1 && !(use_tail && tail / ddp_world_size == 1))
        << "MobileNetV2 training requires at least two samples per rank in "
           "every batch for BatchNorm2d. Choose another --bs (e.g. 128).";
  }
  auto scheduler = lr_schedulers::LambdaLR::Create<lr_schedulers::LambdaLR>(
      optimizer, [total_iters](int64_t step) {
        const double progress = total_iters == 0
                                    ? 0.0
                                    : std::min<double>(step, total_iters) /
                                          static_cast<double>(total_iters);
        return static_cast<float>(0.5 * (1.0 + std::cos(kPi * progress)));
      });

  int64_t start_epoch = 0;
  int64_t global_step = 0;
  int64_t consumed_samples = 0;
  if (!FLAGS_load.empty()) {
    TrainerState state;
    Checkpoint::Load(FLAGS_load, *model, optimizer.get(), state,
                     scheduler.get());
    global_step = state.global_step;
    start_epoch = steps_per_epoch == 0 ? 0 : global_step / steps_per_epoch;
    if (!FLAGS_eval_only) {
      LoadRngState(FLAGS_load, train_dataset.get(), rank.GlobalRank(),
                   ddp_world_size);
      consumed_samples = state.consumed_train_samples;
      // Earlier checkpoints counted the partial final batch as a full batch.
      if (steps_per_epoch == static_cast<int64_t>(train_loader.NumBatches()) &&
          consumed_samples == global_step * FLAGS_bs * ddp_world_size) {
        consumed_samples = start_epoch * train_dataset->Size();
      }
    }
    if (rank.GlobalRank() == 0) {
      LOG(ERROR) << "Resumed from " << FLAGS_load << " at epoch " << start_epoch
                 << ", step " << global_step;
    }
  }

  const DataType compute_dtype = ParseComputeDtype(FLAGS_dtype);
  const bool use_autocast = compute_dtype != DataType::kFLOAT32;
  if (use_autocast) {
    CHECK(FLAGS_device == "cuda")
        << "Mixed-precision training (--dtype=" << FLAGS_dtype
        << ") requires --device=cuda";
  }
  GradScaler scaler(/*enabled=*/compute_dtype == DataType::kFLOAT16,
                    static_cast<float>(FLAGS_init_loss_scale),
                    /*growth_factor=*/2.0f, /*backoff_factor=*/0.5f,
                    FLAGS_growth_interval);
  if (scaler.enabled() && !FLAGS_load.empty() && !FLAGS_eval_only) {
    const auto path = std::filesystem::path(FLAGS_load) / kScalerFilename;
    if (std::filesystem::exists(path)) {
      std::ifstream in(path);
      scaler.Load(in);
    } else {
      LOG(WARNING)
          << "No GradScaler state in checkpoint, using initial loss scale";
    }
  }

  if (rank.GlobalRank() == 0) {
    LOG(ERROR) << "Model: " << FLAGS_model << ", device: " << device.ToString()
               << ", dtype: " << kDataTypeToDesc.at(compute_dtype)
               << ", world_size: " << ddp_world_size
               << ", per_rank_bs: " << batch_size
               << ", global_bs: " << (batch_size * ddp_world_size)
               << ", train batches: " << train_loader.NumBatches()
               << ", test batches: " << test_loader.NumBatches()
               << ", augmentation: " << (FLAGS_augment ? "on" : "off");
  }

  if (FLAGS_eval_only) {
    if (rank.GlobalRank() == 0) {
      const auto result =
          Evaluate(base_model.get(), loss_fn.get(), test_loader, device);
      LOG(ERROR) << "test loss " << result.loss << " | test accuracy "
                 << result.accuracy;
    }
    SynchronizeRanks(device, ddp_pg);
    return 0;
  }

  for (int64_t epoch = start_epoch; epoch < FLAGS_num_epoch; ++epoch) {
    // Re-seeding per epoch makes the shuffle order a pure function of
    // (seed, epoch), so all ranks share the same permutation and resumed runs
    // revisit the exact same shards.
    train_loader.set_seed(static_cast<uint64_t>(FLAGS_seed) +
                          static_cast<uint64_t>(epoch));
    model->train();

    const bool record_indices =
        !FLAGS_dump_indices.empty() && epoch == start_epoch;
    std::vector<size_t> epoch_indices;

    SynchronizeRanks(device, ddp_pg);
    impl->ResetMemPoolHighWatermarks(device);
    impl->SynchronizeDevice(device);
    const auto epoch_start = std::chrono::high_resolution_clock::now();
    double sampled_loss = 0.0;
    int64_t sampled_samples = 0;
    int64_t processed_samples = 0;
    size_t step = 0;
    for (auto it = train_loader.begin(); it != train_loader.end(); ++it) {
#ifdef PROFILE_MODE
      if (!FLAGS_profile_report.empty()) {
        if (epoch == start_epoch + 1 && step == 0) {
          Profiler::Instance().Reset();
        }
        Profiler::Instance().SetTag(
            std::format("Epoch_{}_Step_{}", epoch, step));
      }
#endif
      if (record_indices) {
        const auto batch_indices = it.BatchIndices();
        epoch_indices.insert(epoch_indices.end(), batch_indices.begin(),
                             batch_indices.end());
      }
      auto [image, label] = *it;
      auto x = MoveTo(image, device);
      auto y = MoveTo(label, device);

      optimizer->ZeroGrad();
      std::shared_ptr<Tensor> loss;
      {
        std::unique_ptr<AutocastGuard> autocast_guard;
        if (use_autocast) {
          autocast_guard =
              std::make_unique<AutocastGuard>(device.type(), compute_dtype);
        }
        auto logits = (*model)({x})[0];
        loss = (*loss_fn)({logits, y})[0];
      }
      auto scaled_loss = scaler.Scale(loss);
      scaled_loss->Backward();
      if (ddp_pg != nullptr) {
        nn::parallel::FinalizeModelGrads({model});
      }
      bool found_inf = false;
      if (scaler.enabled()) {
        found_inf = scaler.UnscaleAndCheckInf(base_model->Parameters());
        if (ddp_pg != nullptr) {
          found_inf =
              AllReduceScalar(found_inf ? 1.0 : 0.0, device, ddp_pg,
                              nn::parallel::comm::ReduceOpType::kSum) > 0.0;
        }
        scaler.Update(found_inf);
      }
      if (!found_inf) {
        optimizer->Step();
        scheduler->Step();
      }
      ++global_step;
      processed_samples += image->Dims()[0];

      // Weigh each batch mean by its actual size, including the partial tail.
      if (step % static_cast<size_t>(FLAGS_log_every) == 0) {
        sampled_loss +=
            image->Dims()[0] * static_cast<double>(*static_cast<const float *>(
                                   loss->To(cpu).DataPtr()));
        sampled_samples += image->Dims()[0];
      }
      ++step;
      if (FLAGS_limit_batches > 0 &&
          step >= static_cast<size_t>(FLAGS_limit_batches)) {
        break;
      }
    }
    impl->SynchronizeDevice(device);
    SynchronizeRanks(device, ddp_pg);
    const auto epoch_end = std::chrono::high_resolution_clock::now();
    const double seconds =
        std::chrono::duration<double>(epoch_end - epoch_start).count();
    const auto [peak_used_mb, peak_reserved_mb] =
        impl->GetMemPoolPeakMB(device);

    const double loss_sum = AllReduceScalar(
        sampled_loss, device, ddp_pg, nn::parallel::comm::ReduceOpType::kSum);
    const double loss_count =
        AllReduceScalar(sampled_samples, device, ddp_pg,
                        nn::parallel::comm::ReduceOpType::kSum);
    const double global_avg_loss = loss_sum / loss_count;
    const double global_samples =
        AllReduceScalar(static_cast<double>(processed_samples), device, ddp_pg,
                        nn::parallel::comm::ReduceOpType::kSum);
    consumed_samples += static_cast<int64_t>(global_samples);

    if (record_indices) {
      DumpIndices(FLAGS_dump_indices, rank.GlobalRank(), epoch_indices);
    }

    if (rank.GlobalRank() == 0) {
      if (scaler.enabled()) {
        LOG(ERROR) << std::format(
            "epoch {:2d}/{} | step {} | lr {:.6f} | train loss {:.6f} | {:.1f} "
            "samples/s | {:.2f} s | peak mem {} MB (reserved {} MB) | "
            "loss_scale {:.0f} (skipped {})",
            epoch, FLAGS_num_epoch - 1, global_step, scheduler->learning_rate(),
            global_avg_loss, global_samples / seconds, seconds, peak_used_mb,
            peak_reserved_mb, scaler.scale(), scaler.skipped_steps());
      } else {
        LOG(ERROR) << std::format(
            "epoch {:2d}/{} | step {} | lr {:.6f} | train loss {:.6f} | {:.1f} "
            "samples/s | {:.2f} s | peak mem {} MB (reserved {} MB)",
            epoch, FLAGS_num_epoch - 1, global_step, scheduler->learning_rate(),
            global_avg_loss, global_samples / seconds, seconds, peak_used_mb,
            peak_reserved_mb);
      }

      if (!FLAGS_skip_eval) {
        const auto test =
            Evaluate(base_model.get(), loss_fn.get(), test_loader, device);
        LOG(ERROR) << std::format(
            "eval epoch {:2d}/{} | test loss {:.6f} | test "
            "acc {:.4f}",
            epoch, FLAGS_num_epoch - 1, test.loss, test.accuracy);
      }
    }

    if (!FLAGS_save.empty()) {
      const auto dir = std::filesystem::path(FLAGS_save) /
                       std::format("epoch_{:03d}", epoch + 1);
      TrainerState state;
      state.global_step = global_step;
      state.consumed_train_samples = consumed_samples;
      state.ddp_size = ddp_world_size;
      std::filesystem::create_directories(dir);
      if (rank.GlobalRank() == 0) {
        const auto path = dir / kScalerFilename;
        if (scaler.enabled()) {
          std::ofstream out(path);
          scaler.Save(out);
          out.close();
          CHECK(out.good()) << "Cannot write " << path;
        } else {
          std::filesystem::remove(path);
        }
      }
      SaveRngState(dir, *train_dataset, rank.GlobalRank(), ddp_world_size);
      Checkpoint::Save(dir, *model, optimizer.get(), state, scheduler.get());
      if (rank.GlobalRank() == 0) {
        LOG(ERROR) << "Saved checkpoint to " << dir;
      }
    }
  }

  SynchronizeRanks(device, ddp_pg);
#ifdef PROFILE_MODE
  if (!FLAGS_profile_report.empty()) {
    const std::filesystem::path report_path(FLAGS_profile_report);
    if (report_path.has_parent_path()) {
      std::filesystem::create_directories(report_path.parent_path());
    }
    Profiler::Instance().Report(FLAGS_profile_report,
                                Profiler::SortBy::kDeviceTimePercentage);
    if (rank.GlobalRank() == 0) {
      LOG(ERROR) << "Saved profiler report to " << FLAGS_profile_report;
    }
  }
#endif
  gflags::ShutDownCommandLineFlags();
  google::ShutdownGoogleLogging();
  return 0;
}
