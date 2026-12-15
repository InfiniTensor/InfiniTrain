#include "example/cifar10/trainer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/checkpoint/constants.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/parallel/comm.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel_config.h"
#include "infini_train/include/nn/parallel/rank.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/nn/parallel/utils.h"
#include "infini_train/include/optimizer.h"
#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif
#include "infini_train/include/tensor.h"

#include "example/cifar10/dataset.h"
#include "example/cifar10/eval_and_align.h"
#include "example/cifar10/grad_scaler.h"
#include "example/cifar10/net.h"
#include "example/cifar10/vision_dataloader.h"

namespace infini_train::vision {

TrainingLRSchedulerConfig MakeSchedulerConfig(const Cifar10Config &cfg,
                                              int64_t steps_per_epoch) {
  // The execution cap must not shorten the original decay schedule.
  TrainingLRSchedulerConfig plan;
  plan.lr_decay_style = cfg.lr_decay_style;
  plan.lr = static_cast<float>(cfg.lr);
  plan.min_lr = static_cast<float>(cfg.min_lr);
  plan.lr_decay_iters = std::max<int64_t>(1, steps_per_epoch * cfg.num_epoch);
  plan.lr_warmup_iters = cfg.lr_warmup_iters;
  return plan;
}

void SaveRankBuffers(const std::filesystem::path &dir, const nn::Module &model,
                     int rank) {
  std::filesystem::create_directories(dir);
  const auto path = dir / std::format("buffers_dp_{:06d}.bin", rank);
  const auto tmp = dir / std::format("buffers_dp_{:06d}.bin.tmp", rank);
  const auto buffers = model.NamedBuffers();
  CHECK(!buffers.empty());
  const auto device = buffers.front().second->GetDevice();
  std::unordered_map<std::string, std::shared_ptr<Tensor>> host;
  for (const auto &[name, buffer] : buffers) {
    host.emplace(name, std::make_shared<Tensor>(buffer->To(Device())));
  }
  core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
  Checkpoint::SaveStateDictFile(tmp, host);
  std::filesystem::rename(tmp, path);
}

void LoadRankBuffers(const std::filesystem::path &dir, nn::Module &model,
                     int rank) {
  const auto path = dir / std::format("buffers_dp_{:06d}.bin", rank);
  CHECK(std::filesystem::exists(path))
      << "Missing rank buffers for mid-epoch DDP resume: " << path;
  const auto host = Checkpoint::LoadStateDictFile(path);
  const auto buffers = model.NamedBuffers();
  CHECK(!buffers.empty());
  CHECK_EQ(host.size(), buffers.size()) << "Rank buffer count mismatch";
  for (const auto &[name, buffer] : buffers) {
    CHECK(host.contains(name)) << "Missing rank buffer: " << name;
    buffer->CopyFrom(*host.at(name));
  }
  const auto device = buffers.front().second->GetDevice();
  core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
}

std::filesystem::path ResolveCheckpointDir(const std::filesystem::path &root) {
  const auto latest_path = root / checkpoint::kLatestIterationFilename;
  if (!std::filesystem::exists(latest_path)) {
    return root;
  }
  std::ifstream ifs(latest_path);
  CHECK(ifs.is_open()) << "Failed to open " << latest_path;
  int64_t iteration = 0;
  CHECK(static_cast<bool>(ifs >> iteration))
      << "Failed to parse checkpoint iteration from " << latest_path;
  const auto iter_dir = root / std::format("iter_{:07d}", iteration);
  CHECK(std::filesystem::exists(iter_dir))
      << "Resolved latest checkpoint directory does not exist: " << iter_dir;
  return iter_dir;
}

void WriteLatestIterationFile(const std::filesystem::path &root,
                              int64_t global_step) {
  std::filesystem::create_directories(root);
  const auto latest = root / checkpoint::kLatestIterationFilename;
  const auto tmp = root / checkpoint::kTemporaryLatestIterationFilename;
  {
    std::ofstream ofs(tmp, std::ios::out | std::ios::trunc);
    CHECK(ofs.is_open()) << "Failed to open " << tmp;
    ofs << global_step;
    ofs.flush();
    CHECK(ofs.good()) << "Failed to write " << tmp;
  }
  // Atomically replace any existing latest pointer so an interruption never
  // leaves the checkpoint root without a valid pointer file.
  std::filesystem::rename(tmp, latest);
}

void RunTrainMode(const Cifar10Config &cfg, const nn::parallel::Rank &rank,
                  Device device, DataType compute_dtype, int ddp_rank,
                  int ddp_world_size,
                  const nn::parallel::ProcessGroup *ddp_pg) {
  ValidateVisionDeviceAndDtype(device, compute_dtype);
  CHECK(!cfg.dataset.empty()) << "--dataset is required in train mode";
  CHECK_GT(cfg.batch_size, 0)
      << "--batch_size must be > 0, got " << cfg.batch_size;
  CHECK_GT(cfg.eval_batch_size, 0)
      << "--eval_batch_size must be > 0, got " << cfg.eval_batch_size;
  CHECK_GE(cfg.num_epoch, 0)
      << "--num_epoch must be >= 0, got " << cfg.num_epoch;
  CHECK_GE(cfg.max_steps, 0)
      << "--max_steps must be >= 0, got " << cfg.max_steps;
  CHECK_GE(cfg.save_every_epoch, 0)
      << "--save_every_epoch must be >= 0, got " << cfg.save_every_epoch;
  auto *impl = core::GetDeviceGuardImpl(device.type());
  const bool use_prefetch = cfg.prefetch && !device.IsCPU();

  auto raw_model =
      CreateVisionModel(cfg.model, Cifar10Dataset::kNumClasses, device);
  if (!cfg.load_weights_bin.empty()) {
    raw_model->LoadStateDict(
        Checkpoint::LoadStateDictFile(cfg.load_weights_bin));
  } else if (ddp_world_size > 1 && cfg.load.empty()) {
    BroadcastInitialModelFromRank0(raw_model, ddp_rank, ddp_pg, device);
  }

  std::shared_ptr<nn::Module> model = raw_model;
  if (ddp_world_size > 1) {
    nn::parallel::DistributedDataParallelConfig ddp_config;
    ddp_config.zero_stage = 0;
    model = std::make_shared<nn::parallel::DistributedDataParallel>(
        raw_model, rank, ddp_config);
  }

  auto loss_fn = std::make_shared<nn::CrossEntropyLoss>();
  loss_fn->To(device);

  auto test_dataset = std::make_shared<Cifar10Dataset>(
      cfg.dataset, /*train=*/false, /*augment=*/false);
  VisionDataLoader test_loader(
      test_dataset, static_cast<size_t>(cfg.eval_batch_size),
      /*shuffle=*/false, /*drop_last=*/false, ddp_rank, ddp_world_size,
      static_cast<uint64_t>(cfg.seed), use_prefetch,
      /*equalize_ddp_shards=*/false);

  if (cfg.eval_only) {
    if (!cfg.load.empty()) {
      TrainerState state;
      Checkpoint::Load(ResolveCheckpointDir(cfg.load), *model, nullptr, state,
                       nullptr);
    }
    const auto eval = Evaluate(model, loss_fn, test_loader, device,
                               compute_dtype, ddp_world_size, ddp_pg);
    if (rank.IsMainRank()) {
      LOG(ERROR) << std::format(
          "[EVAL] model={} samples={} test_loss={:.6f} test_acc={:.2f}%",
          cfg.model, eval.total_samples, eval.loss, eval.accuracy * 100.0);
    }
    return;
  }

  auto train_dataset = std::make_shared<Cifar10Dataset>(
      cfg.dataset, /*train=*/true, cfg.augment);
  VisionDataLoader train_loader(
      train_dataset, static_cast<size_t>(cfg.batch_size),
      /*shuffle=*/true, /*drop_last=*/false, ddp_rank, ddp_world_size,
      static_cast<uint64_t>(cfg.seed), use_prefetch,
      /*equalize_ddp_shards=*/true);

  auto optimizer = std::make_shared<optimizers::SGD>(
      model->NamedParameters(), static_cast<float>(cfg.lr),
      static_cast<float>(cfg.momentum), static_cast<float>(cfg.weight_decay));

  GradScaler scaler(compute_dtype == DataType::kFLOAT16 && cfg.grad_scaler,
                    static_cast<float>(cfg.grad_scaler_init_scale),
                    /*growth_factor=*/2.0f,
                    /*backoff_factor=*/0.5f, cfg.grad_scaler_growth_interval);

  const int64_t steps_per_epoch =
      static_cast<int64_t>(train_loader.NumBatches());
  auto scheduler =
      CreateLRScheduler(optimizer, MakeSchedulerConfig(cfg, steps_per_epoch));

  TrainerState state;
  int64_t start_epoch = 0;
  int64_t start_batch_cursor = 0;
  int64_t global_step = 0;
  int64_t consumed_samples = 0;

  if (!cfg.load.empty()) {
    const auto ckpt_dir = ResolveCheckpointDir(cfg.load);
    Checkpoint::Load(ckpt_dir, *model, optimizer.get(), state, scheduler.get());
    start_epoch = state.epoch;
    start_batch_cursor = state.batch_cursor;
    CHECK_GE(start_batch_cursor, 0)
        << "Checkpoint batch_cursor must be non-negative";
    if (start_batch_cursor > 0) {
      CHECK_EQ(state.ddp_size, ddp_world_size)
          << "Mid-epoch resume requires the original DDP world size";
      CHECK_LT(start_batch_cursor, steps_per_epoch);
      CHECK_EQ(state.global_step,
               start_epoch * steps_per_epoch + start_batch_cursor)
          << "Checkpoint cursor does not match the training plan";
      const auto rank_samples =
          static_cast<int64_t>(train_loader.NumRankSamples());
      const auto consumed_per_rank =
          start_epoch * rank_samples + start_batch_cursor * cfg.batch_size;
      CHECK_EQ(state.consumed_train_samples, consumed_per_rank * ddp_world_size)
          << "Mid-epoch resume requires the original batch size";
      if (ddp_world_size > 1) {
        LoadRankBuffers(ckpt_dir, *raw_model, ddp_rank);
      }
    }
    global_step = state.global_step;
    consumed_samples = state.consumed_train_samples;
    train_loader.DeserializeRngState(state.rng_state);
    if (scaler.enabled() && state.grad_scaler_scale > 0.0f) {
      scaler.LoadState(state.grad_scaler_scale,
                       state.grad_scaler_growth_tracker,
                       state.grad_scaler_skipped_steps);
    }
    if (rank.IsMainRank()) {
      LOG(ERROR) << std::format(
          "Resumed checkpoint from {}: start_epoch={}, start_batch_cursor={}, "
          "global_step={}, consumed_samples={}, lr={:.6g}, grad_scale={:.0f}",
          ckpt_dir.string(), start_epoch, start_batch_cursor, global_step,
          consumed_samples, optimizer->learning_rate(),
          scaler.enabled() ? scaler.scale() : 1.0f);
    }
  }

  auto stats_kernel = Dispatcher::Instance().GetKernel(
      {device.type(), "AccumulateClassificationStats"});
  auto train_stats_dev = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                                  DataType::kFLOAT32, device);
  const auto train_run_start = std::chrono::steady_clock::now();

  for (int64_t epoch = start_epoch; epoch < cfg.num_epoch; ++epoch) {
    if (cfg.max_steps > 0 && global_step >= cfg.max_steps) {
      break;
    }

    train_loader.SetEpoch(epoch);
    if (start_batch_cursor > 0) {
      train_loader.SetBatchCursor(static_cast<size_t>(start_batch_cursor));
      start_batch_cursor = 0;
    }
    if (!cfg.dump_indices_dir.empty()) {
      const auto dump_path =
          std::filesystem::path(cfg.dump_indices_dir) /
          std::format("rank_{}_epoch_{}.txt", ddp_rank, epoch);
      train_loader.DumpRankIndices(dump_path);
    }

    model->Train();
    train_stats_dev->Fill(0.0f);
    impl->ResetMemPoolHighWatermarks(device);
    const int64_t skipped_before = scaler.skipped_steps();
    const auto epoch_start = std::chrono::steady_clock::now();

    int64_t train_samples = 0;
    int64_t epoch_steps = 0;
    int64_t step_in_epoch = static_cast<int64_t>(train_loader.BatchCursor());

    while (train_loader.HasNext()) {
      if (cfg.max_steps > 0 && global_step >= cfg.max_steps) {
        break;
      }

#ifdef PROFILE_MODE
      Profiler::Instance().SetTag("Epoch_" + std::to_string(epoch) + "_Step_" +
                                  std::to_string(global_step));
#endif

      auto batch = train_loader.NextBatch();
      auto x_dev = std::make_shared<Tensor>(batch.images->To(device));
      auto y_dev = std::make_shared<Tensor>(batch.labels->To(device));

      optimizer->ZeroGrad();
      std::shared_ptr<Tensor> logits;
      std::shared_ptr<Tensor> loss;
      {
        std::optional<AutocastGuard> autocast_guard;
        if (compute_dtype != DataType::kFLOAT32) {
          autocast_guard.emplace(device.type(), compute_dtype);
        }
        logits = (*model)({x_dev})[0];
        loss = (*loss_fn)({logits, y_dev})[0];
      }

      scaler.ScaleAndBackward(loss);
      if (ddp_world_size > 1) {
        nn::parallel::FinalizeModelGrads({model});
      }
      const bool stepped =
          scaler.UnscaleAndStep(*optimizer, device, ddp_world_size, ddp_pg);
      if (stepped && scheduler != nullptr) {
        scheduler->Step();
      }

      {
        core::DeviceGuard guard(device);
        stats_kernel.Call<void>(logits, y_dev, loss, train_stats_dev);
      }
      train_samples += static_cast<int64_t>(batch.batch_size);

      ++global_step;
      ++epoch_steps;
      ++step_in_epoch;
      consumed_samples +=
          static_cast<int64_t>(batch.batch_size) * ddp_world_size;

      if (rank.IsMainRank() && cfg.log_interval > 0 &&
          (step_in_epoch == 1 || step_in_epoch % cfg.log_interval == 0)) {
        const float batch_loss = ReadScalarFloat(loss, device);
        LOG(INFO) << std::format(
            "epoch {:2d}/{} step {:4d}/{} | batch_loss {:.5f} | lr {:.4e}",
            epoch + 1, cfg.num_epoch, step_in_epoch, steps_per_epoch,
            batch_loss, optimizer->learning_rate());
      }
    }

    Tensor stats_cpu = train_stats_dev->To(Device());
    impl->SynchronizeDevice(device);
    const auto epoch_end = std::chrono::steady_clock::now();
    const double epoch_ms =
        std::chrono::duration<double, std::milli>(epoch_end - epoch_start)
            .count();

    const float *local_stats = static_cast<const float *>(stats_cpu.DataPtr());
    double train_loss_sum = static_cast<double>(local_stats[0]);
    int64_t train_correct = static_cast<int64_t>(std::llround(local_stats[1]));

    if (ddp_world_size > 1 && ddp_pg != nullptr) {
      float stats[3] = {static_cast<float>(train_loss_sum),
                        static_cast<float>(train_correct),
                        static_cast<float>(train_samples)};
      auto stats_tensor = std::make_shared<Tensor>(
          stats, std::vector<int64_t>{3}, DataType::kFLOAT32, device);
      nn::parallel::comm::AllReduce(
          stats_tensor, nn::parallel::comm::ReduceOpType::kSum, ddp_pg);
      Tensor reduced_cpu = stats_tensor->To(Device());
      impl->SynchronizeDevice(device);
      const float *ptr = static_cast<const float *>(reduced_cpu.DataPtr());
      train_loss_sum = static_cast<double>(ptr[0]);
      train_correct = static_cast<int64_t>(std::llround(ptr[1]));
      train_samples = static_cast<int64_t>(std::llround(ptr[2]));
    }

    const double train_loss =
        train_samples > 0 ? train_loss_sum / static_cast<double>(train_samples)
                          : 0.0;
    const double train_acc = train_samples > 0
                                 ? static_cast<double>(train_correct) /
                                       static_cast<double>(train_samples)
                                 : 0.0;
    const double throughput =
        epoch_ms > 0.0 ? static_cast<double>(train_samples) / (epoch_ms / 1e3)
                       : 0.0;
    const auto [peak_used_mb, peak_reserved_mb] =
        impl->GetMemPoolPeakMB(device);

    const bool epoch_completed = !train_loader.HasNext();
    const bool should_save =
        !cfg.save.empty() && cfg.save_every_epoch > 0 &&
        (((epoch + 1) % cfg.save_every_epoch == 0) ||
         (epoch + 1 == cfg.num_epoch) ||
         (cfg.max_steps > 0 && global_step >= cfg.max_steps));
    const auto iter_dir = std::filesystem::path(cfg.save) /
                          std::format("iter_{:07d}", global_step);
    const auto snapshot_start = std::chrono::steady_clock::now();
    // Evaluation pools BN moments in place. A mid-epoch restart must instead
    // continue from each replica's local statistics, including the counter.
    if (should_save && !epoch_completed && ddp_world_size > 1) {
      SaveRankBuffers(iter_dir, *raw_model, ddp_rank);
    }
    const auto eval_start = std::chrono::steady_clock::now();
    SynchronizeModelBuffers(model, ddp_world_size, ddp_pg, device);
    const auto eval = Evaluate(model, loss_fn, test_loader, device,
                               compute_dtype, ddp_world_size, ddp_pg);
    const auto eval_end = std::chrono::steady_clock::now();
    const double eval_ms =
        std::chrono::duration<double, std::milli>(eval_end - eval_start)
            .count();

    const auto save_start = std::chrono::steady_clock::now();
    if (should_save) {
      const int64_t cur_cursor =
          static_cast<int64_t>(train_loader.BatchCursor());
      TrainerState save_state;
      save_state.global_step = global_step;
      save_state.consumed_train_samples = consumed_samples;
      save_state.ddp_size = ddp_world_size;
      save_state.epoch = epoch_completed ? (epoch + 1) : epoch;
      save_state.batch_cursor = epoch_completed ? 0 : cur_cursor;
      save_state.rng_state = train_loader.SerializeRngState();
      if (scaler.enabled()) {
        save_state.grad_scaler_scale = scaler.scale();
        save_state.grad_scaler_growth_tracker = scaler.growth_tracker();
        save_state.grad_scaler_skipped_steps = scaler.skipped_steps();
      }
      Checkpoint::Save(iter_dir, *model, optimizer.get(), save_state,
                       scheduler.get());
      if (rank.IsMainRank()) {
        WriteLatestIterationFile(cfg.save, global_step);
        LOG(ERROR) << "Saved checkpoint to " << iter_dir;
      }
    }
    const auto save_end = std::chrono::steady_clock::now();
    const double save_ms =
        should_save
            ? std::chrono::duration<double, std::milli>(
                  (eval_start - snapshot_start) + (save_end - save_start))
                  .count()
            : 0.0;
    const double epoch_wall_ms =
        std::chrono::duration<double, std::milli>(save_end - epoch_start)
            .count();
    const double cumulative_wall_ms =
        std::chrono::duration<double, std::milli>(save_end - train_run_start)
            .count();
    const int64_t epoch_skipped_steps = scaler.skipped_steps() - skipped_before;
    const int64_t updated_steps = epoch_steps - epoch_skipped_steps;

    if (rank.IsMainRank()) {
      const std::string scaler_suffix =
          scaler.enabled() ? std::format(" | scale {:.0f} (skip {})",
                                         scaler.scale(), scaler.skipped_steps())
                           : "";
      LOG(ERROR) << std::format(
          "epoch {:2d}/{} | train_loss {:.5f} train_acc {:.2f}% | "
          "test_loss {:.5f} test_acc {:.2f}% | lr {:.4e} | "
          "train {:.1f} ms ({:.1f} img/s) eval {:.1f} ms save {:.1f} ms "
          "wall {:.1f} ms | peak used {} MB / res {} MB | DP={}{}",
          epoch + 1, cfg.num_epoch, train_loss, train_acc * 100.0, eval.loss,
          eval.accuracy * 100.0, optimizer->learning_rate(), epoch_ms,
          throughput, eval_ms, save_ms, epoch_wall_ms, peak_used_mb,
          peak_reserved_mb, ddp_world_size, scaler_suffix);

      AppendJsonLine(
          cfg.metrics_jsonl,
          std::format(
              "{{\"mode\":\"train\",\"model\":\"{}\",\"device\":\"{}\","
              "\"dtype\":\"{}\",\"epoch\":{},\"global_step\":{},"
              "\"train_samples\":{},\"epoch_steps\":{},\"updated_steps\":{},"
              "\"epoch_skipped_steps\":{},\"train_loss\":{:.6f},"
              "\"train_acc\":{:.6f},\"test_loss\":{:.6f},\"test_acc\":{:.6f},"
              "\"lr\":{:.8g},\"epoch_ms\":{:.2f},\"eval_ms\":{:.2f},"
              "\"save_ms\":{:.2f},\"epoch_wall_ms\":{:.2f},"
              "\"cumulative_wall_ms\":{:.2f},\"images_per_sec\":{:.2f},"
              "\"peak_used_mb\":{},\"peak_reserved_mb\":{},\"dp_size\":{},"
              "\"grad_scale\":{:.1f},\"skipped_steps\":{}}}",
              cfg.model, cfg.device, cfg.dtype, epoch + 1, global_step,
              train_samples, epoch_steps, updated_steps, epoch_skipped_steps,
              train_loss, train_acc, eval.loss, eval.accuracy,
              optimizer->learning_rate(), epoch_ms, eval_ms, save_ms,
              epoch_wall_ms, cumulative_wall_ms, throughput, peak_used_mb,
              peak_reserved_mb, ddp_world_size,
              scaler.enabled() ? scaler.scale() : 1.0f,
              scaler.skipped_steps()));
    }
  }

  if (rank.IsMainRank() && !cfg.save_state_dict_bin.empty()) {
    const std::filesystem::path out_sd_path(cfg.save_state_dict_bin);
    if (out_sd_path.has_parent_path()) {
      std::filesystem::create_directories(out_sd_path.parent_path());
    }
    Checkpoint::SaveStateDictFile(out_sd_path, raw_model->StateDict());
    LOG(ERROR) << "Saved raw model state_dict to " << out_sd_path;
  }

#ifdef PROFILE_MODE
  if (rank.IsMainRank()) {
    Profiler::Instance().Report("cifar10.report",
                                Profiler::SortBy::kDeviceTimePercentage);
    Profiler::Instance().PrintRecords("cifar10.records.log");
  }
#endif
}

}  // namespace infini_train::vision
