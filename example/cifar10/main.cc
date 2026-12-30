#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/autograd/conv.h"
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
#include "infini_train/include/nn/parallel/work.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"
#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif

#include "example/cifar10/dataset.h"
#include "example/cifar10/net.h"
#include "example/common/cli.h"

DEFINE_string(dataset, "", "Path to CIFAR-10 binary directory");
DEFINE_string(model, "resnet18", "Model architecture: resnet18|mobilenetv2");
DEFINE_double(width_mult, 1.0, "Width multiplier for MobileNetV2");
DEFINE_string(device, "cuda", "Device type: cpu|cuda");
DEFINE_string(dtype, "float32", "Training precision: float32|bfloat16|float16");
DEFINE_string(conv_backend, "auto",
              "CUDA Conv2d backend: auto|cudnn|im2col|naive");
DEFINE_int32(batch_size, 128, "Per-rank batch size");
DEFINE_int32(epochs, 20, "Number of training epochs");
DEFINE_double(lr, 0.1, "Initial learning rate");
DEFINE_double(min_lr, 0.0, "Minimum learning rate for cosine schedule");
DEFINE_double(momentum, 0.9, "SGD momentum");
DEFINE_double(weight_decay, 5e-4, "SGD weight decay");
DEFINE_string(lr_decay_style, "cosine",
              "LR decay style: cosine|constant|linear|none");
DEFINE_bool(augment, true, "Enable CIFAR-10 RandomCrop(pad=4) + HFlip");
DEFINE_uint32(seed, 42, "Random seed for initialization and data shuffling");
DEFINE_int32(log_interval, 50, "Log training stats every N steps");

// Checkpoint & resume
DEFINE_string(save, "", "Directory to save checkpoints");
DEFINE_string(load, "", "Checkpoint directory to resume from");
DEFINE_int32(save_every_epoch, 0,
             "Save checkpoint every N epochs (0=last only)");
DEFINE_int32(stop_after_epoch, 0,
             "Optional early stop after N epochs (for resume test)");

// Parallel / DDP
DEFINE_int32(nthread_per_process, 1,
             "Threads per process (>1 enables multi-thread DDP)");
DEFINE_string(log_shard_dir, "",
              "If set, write per-rank epoch 0 sample indices here");
DEFINE_bool(verify_ddp_grad_sync, false,
            "Run 1-step distinct-input DDP gradient sync verification");

// Alignment & benchmark helpers
DEFINE_string(align_ref_dir, "",
              "Directory containing PyTorch init_weights.bin & inputs.bin");
DEFINE_string(align_out_dir, "",
              "Directory to write InfiniTrain alignment dumps");
DEFINE_int32(align_steps, 5, "Number of alignment steps to run");
DEFINE_bool(eval_mode, false, "Run alignment in eval() mode");
DEFINE_bool(benchmark_only, false,
            "Run synthetic throughput/memory benchmark only");
DEFINE_int32(warmup_steps, 10, "Warmup steps for benchmark mode");
DEFINE_int32(bench_steps, 50, "Timed steps for benchmark mode");

namespace {

using namespace infini_train;
namespace nn = infini_train::nn;

DataType ParseVisionDtype(const std::string &dtype_str) {
  if (dtype_str == "float32") {
    return DataType::kFLOAT32;
  }
  if (dtype_str == "bfloat16") {
    return DataType::kBFLOAT16;
  }
  if (dtype_str == "float16") {
    return DataType::kFLOAT16;
  }
  LOG(FATAL) << "Unsupported dtype: " << dtype_str;
  return DataType::kFLOAT32;
}

void RestoreCheckpointRngStates(const std::string &checkpoint_dir,
                                const std::string &trainer_rng_state,
                                int ddp_rank, int ddp_world_size,
                                std::mt19937 *shuffle_rng,
                                std::mt19937 *aug_rng) {
  const auto sep = trainer_rng_state.find('|');
  if (!trainer_rng_state.empty()) {
    const std::string shuffle_state = (sep == std::string::npos)
                                          ? trainer_rng_state
                                          : trainer_rng_state.substr(0, sep);
    vision::DeserializeRngState(shuffle_state, shuffle_rng);
  }
  if (!vision::LoadRankAugRngState(checkpoint_dir, ddp_rank, aug_rng)) {
    if (ddp_world_size == 1 && sep != std::string::npos) {
      vision::DeserializeRngState(trainer_rng_state.substr(sep + 1), aug_rng);
    } else {
      LOG(WARNING) << "Per-rank augmentation RNG state not found for ddp_rank="
                   << ddp_rank << " in " << checkpoint_dir
                   << "; keeping deterministic rank-seeded aug_rng.";
    }
  }
}

float ReadScalarFloat(const std::shared_ptr<Tensor> &t) {
  Tensor cpu = t->To(Device());
  if (cpu.Dtype() != DataType::kFLOAT32) {
    cpu = cpu.To(DataType::kFLOAT32);
  }
  return *static_cast<const float *>(cpu.DataPtr());
}

void RunAlignmentMode(const Device &device) {
  CHECK(!FLAGS_align_ref_dir.empty() && !FLAGS_align_out_dir.empty());
  std::filesystem::create_directories(FLAGS_align_out_dir);

  auto model = vision::BuildCifarModel(
      FLAGS_model, 10, static_cast<float>(FLAGS_width_mult), FLAGS_seed);
  const auto init_sd = Checkpoint::LoadStateDictFile(
      std::filesystem::path(FLAGS_align_ref_dir) / "init_weights.bin");
  model->LoadStateDict(init_sd);
  model->To(device);

  if (FLAGS_eval_mode) {
    model->eval();
  } else {
    model->train();
  }

  auto loss_fn = std::make_shared<nn::CrossEntropyLoss>();
  loss_fn->To(device);

  auto optimizer = std::make_shared<optimizers::SGD>(
      model->NamedParameters(), static_cast<float>(FLAGS_lr),
      static_cast<float>(FLAGS_momentum),
      static_cast<float>(FLAGS_weight_decay));

  const auto inputs_sd = Checkpoint::LoadStateDictFile(
      std::filesystem::path(FLAGS_align_ref_dir) / "inputs.bin");

  std::vector<float> step_losses;
  for (int step = 0; step < FLAGS_align_steps; ++step) {
    const std::string x_key = "input_" + std::to_string(step);
    const std::string y_key = "target_" + std::to_string(step);
    if (!inputs_sd.contains(x_key) || !inputs_sd.contains(y_key)) {
      break;
    }
    auto x = std::make_shared<Tensor>(inputs_sd.at(x_key)->To(device));
    auto y = std::make_shared<Tensor>(inputs_sd.at(y_key)->To(device));

    optimizer->ZeroGrad();
    auto outputs = (*model)({x});
    auto loss = loss_fn->Forward({outputs[0], y})[0];
    const float loss_val = ReadScalarFloat(loss);
    step_losses.push_back(loss_val);

    if (step == 0) {
      auto loss_1d = std::make_shared<Tensor>(
          &loss_val, std::vector<int64_t>{1}, DataType::kFLOAT32, Device());
      Checkpoint::SaveStateDictFile(
          std::filesystem::path(FLAGS_align_out_dir) / "it_step0_forward.bin",
          {{"logits", outputs[0]}, {"loss", loss_1d}});
    }

    if (!FLAGS_eval_mode) {
      loss->Backward();
      if (step == 0) {
        std::unordered_map<std::string, std::shared_ptr<Tensor>> grads;
        for (const auto &[name, param] : model->NamedParameters()) {
          if (param->grad() != nullptr) {
            grads.emplace(name, param->grad());
          }
        }
        Checkpoint::SaveStateDictFile(
            std::filesystem::path(FLAGS_align_out_dir) / "it_step0_grads.bin",
            grads);
      }
      optimizer->Step();
      if (step == 0) {
        Checkpoint::SaveStateDictFile(
            std::filesystem::path(FLAGS_align_out_dir) /
                "it_step0_after_step.bin",
            model->StateDict());
      }
    }
  }

  std::ofstream meta_ofs(std::filesystem::path(FLAGS_align_out_dir) /
                         "it_meta.json");
  meta_ofs << "{\n  \"step_losses\": [";
  for (size_t i = 0; i < step_losses.size(); ++i) {
    meta_ofs << std::format("{:.9g}", step_losses[i])
             << (i + 1 < step_losses.size() ? ", " : "");
  }
  meta_ofs << "]\n}\n";
  LOG(ERROR) << "Alignment dumps saved to " << FLAGS_align_out_dir;
}

void RunBenchmarkMode(const nn::parallel::Rank &rank, const Device &device,
                      const nn::parallel::ProcessGroup *ddp_pg,
                      int ddp_world_size) {
  const DataType dtype = ParseVisionDtype(FLAGS_dtype);
  auto base_model = vision::BuildCifarModel(
      FLAGS_model, 10, static_cast<float>(FLAGS_width_mult), FLAGS_seed);
  base_model->To(device);
  base_model->train();

  std::shared_ptr<nn::Module> model = base_model;
  if (ddp_world_size > 1) {
    if (ddp_pg != nullptr) {
      auto params = base_model->Parameters();
      if (!params.empty()) {
        if (auto w =
                ddp_pg->Broadcast(params, /*root_rank_in_group=*/0, false)) {
          w->Synchronize();
        }
      }
      auto bufs = base_model->Buffers();
      if (!bufs.empty()) {
        if (auto w = ddp_pg->Broadcast(bufs, /*root_rank_in_group=*/0, false)) {
          w->Synchronize();
        }
      }
    }
    model = std::make_shared<nn::parallel::DistributedDataParallel>(
        base_model, rank, nn::parallel::DistributedDataParallelConfig{});
  }

  auto loss_fn = std::make_shared<nn::CrossEntropyLoss>();
  loss_fn->To(device);
  auto optimizer = std::make_shared<optimizers::SGD>(
      model->NamedParameters(), static_cast<float>(FLAGS_lr),
      static_cast<float>(FLAGS_momentum),
      static_cast<float>(FLAGS_weight_decay));

  auto x = std::make_shared<Tensor>(
      std::vector<int64_t>{FLAGS_batch_size, 3, 32, 32}, DataType::kFLOAT32,
      Device());
  x->Uniform(-1.0f, 1.0f, std::mt19937(FLAGS_seed));
  auto x_dev = std::make_shared<Tensor>(x->To(device));
  if (dtype != DataType::kFLOAT32) {
    x_dev = std::make_shared<Tensor>(x_dev->To(dtype));
  }
  auto y_cpu = std::make_shared<Tensor>(std::vector<int64_t>{FLAGS_batch_size},
                                        DataType::kINT64, Device());
  auto *y_ptr = static_cast<int64_t *>(y_cpu->DataPtr());
  for (int i = 0; i < FLAGS_batch_size; ++i) {
    y_ptr[i] = i % 10;
  }
  auto y_dev = std::make_shared<Tensor>(y_cpu->To(device));

  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto run_step = [&]() {
    optimizer->ZeroGrad();
    auto outputs = (*model)({x_dev});
    auto logits = outputs[0];
    auto loss = loss_fn->Forward({logits, y_dev})[0];
    loss->Backward();
    if (auto ddp =
            std::dynamic_pointer_cast<nn::parallel::DistributedDataParallel>(
                model)) {
      ddp->FinishGradSync();
    }
    optimizer->Step();
  };

  for (int i = 0; i < FLAGS_warmup_steps; ++i) {
    run_step();
  }
  if (!device.IsCPU()) {
    impl->SynchronizeDevice(device);
  }
  if (ddp_pg != nullptr) {
    auto barrier = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                            DataType::kFLOAT32, device);
    barrier->Fill(1.0f);
    nn::parallel::comm::AllReduce(
        barrier, nn::parallel::comm::ReduceOpType::kSum, ddp_pg, true)
        ->Synchronize();
  }

  const auto t0 = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < FLAGS_bench_steps; ++i) {
    run_step();
  }
  if (!device.IsCPU()) {
    impl->SynchronizeDevice(device);
  }
  const auto t1 = std::chrono::high_resolution_clock::now();

  const double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
  const double step_ms = (elapsed_s / FLAGS_bench_steps) * 1e3;
  const double global_bs =
      static_cast<double>(FLAGS_batch_size) * ddp_world_size;
  const double throughput = (global_bs * FLAGS_bench_steps) / elapsed_s;
  const double est_epoch_s = 50000.0 / throughput;

  if (rank.IsMainRank()) {
    size_t used_mb = 0;
    size_t reserved_mb = 0;
    if (!device.IsCPU()) {
      std::tie(used_mb, reserved_mb) = impl->GetMemPoolPeakMB(device);
    }
    LOG(ERROR) << std::format(
        "[BENCH] model={} device={} dtype={} conv_backend={} dp={} local_bs={} "
        "global_bs={} warmup={} steps={} | step_ms={:.3f} | "
        "throughput={:.1f} img/s | est_epoch_s={:.2f} | peak_used_mb={} | "
        "peak_reserved_mb={}",
        FLAGS_model, FLAGS_device, FLAGS_dtype, FLAGS_conv_backend,
        ddp_world_size, FLAGS_batch_size, static_cast<int>(global_bs),
        FLAGS_warmup_steps, FLAGS_bench_steps, step_ms, throughput, est_epoch_s,
        used_mb, reserved_mb);
  }
}

void RunDdpGradSyncVerify(const nn::parallel::Rank &rank, const Device &device,
                          const nn::parallel::ProcessGroup *dp_pg,
                          int ddp_world_size) {
  CHECK_GT(ddp_world_size, 1)
      << "--verify_ddp_grad_sync requires multi-GPU DDP (world_size > 1)";
  CHECK(dp_pg != nullptr);
  const int ddp_rank = dp_pg->GetGroupRank(rank.GlobalRank());

  // 1. Build DDP model and broadcast rank-0 initial weights & buffers in
  //    deterministic name order so all ranks start bit-identical.
  auto ddp_inner = vision::BuildCifarModel(
      FLAGS_model, 10, static_cast<float>(FLAGS_width_mult), FLAGS_seed);
  ddp_inner->To(device);
  ddp_inner->train();
  {
    std::vector<std::shared_ptr<Tensor>> params;
    for (const auto &[name, p] : ddp_inner->NamedParameters()) {
      params.push_back(p);
    }
    if (!params.empty()) {
      if (auto w = dp_pg->Broadcast(params, /*root_rank_in_group=*/0, false)) {
        w->Synchronize();
      }
    }
    std::vector<std::shared_ptr<Tensor>> bufs;
    for (const auto &[name, b] : ddp_inner->NamedBuffers()) {
      bufs.push_back(b);
    }
    if (!bufs.empty()) {
      if (auto w = dp_pg->Broadcast(bufs, /*root_rank_in_group=*/0, false)) {
        w->Synchronize();
      }
    }
  }
  auto ddp_model = std::make_shared<nn::parallel::DistributedDataParallel>(
      ddp_inner, rank, nn::parallel::DistributedDataParallelConfig{});

  // 2. Standalone unwrapped reference model with bit-identical initial weights
  //    and buffers to compute the exact independent multi-rank mean gradient
  //    without using collective communication.
  auto ref_model = vision::BuildCifarModel(
      FLAGS_model, 10, static_cast<float>(FLAGS_width_mult), FLAGS_seed);
  ref_model->To(device);
  ref_model->train();
  std::vector<std::shared_ptr<Tensor>> init_bufs_cpu;
  {
    auto rp = ref_model->NamedParameters();
    auto dp = ddp_inner->NamedParameters();
    CHECK_EQ(rp.size(), dp.size());
    for (size_t i = 0; i < rp.size(); ++i) {
      CHECK_EQ(rp[i].first, dp[i].first);
      rp[i].second->CopyFrom(*dp[i].second);
    }
    auto rb = ref_model->NamedBuffers();
    auto db = ddp_inner->NamedBuffers();
    CHECK_EQ(rb.size(), db.size());
    init_bufs_cpu.reserve(db.size());
    for (size_t i = 0; i < rb.size(); ++i) {
      CHECK_EQ(rb[i].first, db[i].first);
      rb[i].second->CopyFrom(*db[i].second);
      init_bufs_cpu.push_back(
          std::make_shared<Tensor>(db[i].second->To(Device())));
    }
  }

  auto make_verify_batch = [&](int sample_rank) {
    auto x_cpu = std::make_shared<Tensor>(std::vector<int64_t>{8, 3, 32, 32},
                                          DataType::kFLOAT32, Device());
    x_cpu->Uniform(
        -1.0f, 1.0f,
        std::mt19937(12345U + 997U * static_cast<uint32_t>(sample_rank)));
    auto y_cpu = std::make_shared<Tensor>(std::vector<int64_t>{8},
                                          DataType::kINT64, Device());
    auto *yp = static_cast<int64_t *>(y_cpu->DataPtr());
    for (int i = 0; i < 8; ++i) {
      yp[i] = (i + sample_rank * 3) % 10;
    }
    return std::make_pair(std::make_shared<Tensor>(x_cpu->To(device)),
                          std::make_shared<Tensor>(y_cpu->To(device)));
  };

  auto loss_fn = std::make_shared<nn::CrossEntropyLoss>();
  loss_fn->To(device);

  auto ref_params = ref_model->NamedParameters();
  auto ref_bufs = ref_model->NamedBuffers();
  std::vector<std::vector<double>> mean_ref_grads(ref_params.size());
  std::vector<std::vector<float>> local_unsynced_grads(ref_params.size());
  for (size_t i = 0; i < ref_params.size(); ++i) {
    mean_ref_grads[i].assign(ref_params[i].second->NumElements(), 0.0);
  }

  const double inv_world = 1.0 / static_cast<double>(ddp_world_size);
  for (int r = 0; r < ddp_world_size; ++r) {
    for (size_t i = 0; i < ref_bufs.size(); ++i) {
      ref_bufs[i].second->CopyFrom(init_bufs_cpu[i]->To(device));
    }
    for (auto &p : ref_model->Parameters()) {
      p->ZeroGrad();
    }
    auto [x_r, y_r] = make_verify_batch(r);
    auto ref_loss = loss_fn->Forward({(*ref_model)({x_r})[0], y_r})[0];
    ref_loss->Backward();
    for (size_t i = 0; i < ref_params.size(); ++i) {
      Tensor g_cpu = ref_params[i].second->grad()->To(Device());
      const float *g_ptr = static_cast<const float *>(g_cpu.DataPtr());
      const size_t numel = g_cpu.NumElements();
      for (size_t k = 0; k < numel; ++k) {
        mean_ref_grads[i][k] += static_cast<double>(g_ptr[k]) * inv_world;
      }
      if (r == ddp_rank) {
        local_unsynced_grads[i].assign(g_ptr, g_ptr + numel);
      }
    }
  }

  // 3. Run actual DDP forward + backward + grad sync on this rank's distinct
  //    batch.
  for (auto &p : ddp_inner->Parameters()) {
    p->ZeroGrad();
  }
  auto [x_local, y_local] = make_verify_batch(ddp_rank);
  auto ddp_loss = loss_fn->Forward({(*ddp_model)({x_local})[0], y_local})[0];
  ddp_loss->Backward();
  ddp_model->FinishGradSync();

  auto ddp_params = ddp_inner->NamedParameters();
  CHECK_EQ(ref_params.size(), ddp_params.size());

  constexpr float kGradSyncMaxErrThresh = 1e-5f;
  float max_abs_err = 0.0f;
  float unsynced_max_err = 0.0f;
  std::string worst_name;
  float worst_ref = 0.0f;
  float worst_ddp = 0.0f;
  for (size_t i = 0; i < ref_params.size(); ++i) {
    CHECK_EQ(ref_params[i].first, ddp_params[i].first);
    Tensor g_ddp = ddp_params[i].second->grad()->To(Device());
    const float *b = static_cast<const float *>(g_ddp.DataPtr());
    const size_t numel = g_ddp.NumElements();
    CHECK_EQ(numel, mean_ref_grads[i].size());
    for (size_t k = 0; k < numel; ++k) {
      const float ref_v = static_cast<float>(mean_ref_grads[i][k]);
      const float diff = std::fabs(ref_v - b[k]);
      if (diff > max_abs_err) {
        max_abs_err = diff;
        worst_name = ref_params[i].first;
        worst_ref = ref_v;
        worst_ddp = b[k];
      }
      const float unsynced_diff = std::fabs(ref_v - local_unsynced_grads[i][k]);
      if (unsynced_diff > unsynced_max_err) {
        unsynced_max_err = unsynced_diff;
      }
    }
  }
  LOG(ERROR) << std::format(
      "[DDP_GRAD_SYNC] rank={}/{} model={} synced_max_err={:.3e} "
      "(worst={} ref={:.6f} ddp={:.6f}, thresh<={:.1e}) | "
      "unsynced_bypass_max_err={:.3e} (must fail thresh)",
      ddp_rank, ddp_world_size, FLAGS_model, max_abs_err, worst_name, worst_ref,
      worst_ddp, kGradSyncMaxErrThresh, unsynced_max_err);
  // Negative check: distinct rank inputs must cause bypassing grad sync to
  // fail the synchronization threshold.
  CHECK_GT(unsynced_max_err, 1e-3f)
      << "Negative check failed: distinct-input local gradients did not "
         "diverge from multi-rank mean (unsynced bypass would go undetected)!";
  CHECK_LE(max_abs_err, kGradSyncMaxErrThresh)
      << "DDP gradient sync error exceeded 1e-5 threshold!";
}

std::pair<float, float> EvaluateModel(
    const std::shared_ptr<nn::Module> &model,
    const vision::Cifar10Dataset &test_dataset, const Device &device,
    DataType dtype, int batch_size,
    const std::shared_ptr<nn::CrossEntropyLoss> &loss_fn) {
  model->eval();
  autograd::NoGradGuard no_grad;

  const size_t total = test_dataset.Size();
  std::vector<size_t> all_indices(total);
  std::iota(all_indices.begin(), all_indices.end(), 0U);

  double loss_sum = 0.0;
  int64_t correct = 0;
  int64_t count = 0;

  for (size_t start = 0; start < total;
       start += static_cast<size_t>(batch_size)) {
    const size_t end = std::min(start + static_cast<size_t>(batch_size), total);
    std::vector<size_t> batch_idx(all_indices.begin() + start,
                                  all_indices.begin() + end);
    auto [img_cpu, lbl_cpu] = test_dataset.LoadBatch(batch_idx, nullptr);
    auto img_dev = std::make_shared<Tensor>(img_cpu->To(device));
    if (dtype != DataType::kFLOAT32) {
      img_dev = std::make_shared<Tensor>(img_dev->To(dtype));
    }
    auto lbl_dev = std::make_shared<Tensor>(lbl_cpu->To(device));

    auto logits = (*model)({img_dev})[0];
    if (logits->Dtype() != DataType::kFLOAT32) {
      logits = std::make_shared<Tensor>(logits->To(DataType::kFLOAT32));
    }
    auto loss = loss_fn->Forward({logits, lbl_dev})[0];
    const int64_t bs = static_cast<int64_t>(batch_idx.size());
    loss_sum +=
        static_cast<double>(ReadScalarFloat(loss)) * static_cast<double>(bs);

    Tensor logits_cpu = logits->To(Device());
    const float *logit_ptr = static_cast<const float *>(logits_cpu.DataPtr());
    const int64_t *lbl_ptr = static_cast<const int64_t *>(lbl_cpu->DataPtr());
    for (int64_t i = 0; i < bs; ++i) {
      const float *row = logit_ptr + i * 10;
      const int64_t pred = std::max_element(row, row + 10) - row;
      if (pred == lbl_ptr[i]) {
        ++correct;
      }
    }
    count += bs;
  }

  model->train();
  return {static_cast<float>(loss_sum / static_cast<double>(count)),
          static_cast<float>(correct) / static_cast<float>(count)};
}

void TrainWorker(const nn::parallel::Rank &rank) {
  nn::parallel::global::thread_global_rank = rank.GlobalRank();
  const int ddp_world_size = nn::parallel::global::GetDataParallelSize();
  int ddp_rank = 0;

  const auto device_type = Device::ParseType(FLAGS_device).value();
  Device device(device_type, 0);
  const nn::parallel::ProcessGroup *ddp_pg = nullptr;

  if (rank.IsParallel()) {
    CHECK(device_type != Device::DeviceType::kCPU)
        << "DDP requires CUDA accelerator backend";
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

  if (!FLAGS_align_ref_dir.empty()) {
    RunAlignmentMode(device);
    return;
  }
  if (FLAGS_verify_ddp_grad_sync) {
    RunDdpGradSyncVerify(rank, device, ddp_pg, ddp_world_size);
    return;
  }
  if (FLAGS_benchmark_only) {
    RunBenchmarkMode(rank, device, ddp_pg, ddp_world_size);
    return;
  }

  CHECK(!FLAGS_dataset.empty())
      << "--dataset is required for CIFAR-10 training";
  vision::Cifar10Dataset train_dataset(FLAGS_dataset, /*train=*/true,
                                       FLAGS_augment);
  vision::Cifar10Dataset test_dataset(FLAGS_dataset, /*train=*/false,
                                      /*augment=*/false);

  const DataType dtype = ParseVisionDtype(FLAGS_dtype);
  auto base_model = vision::BuildCifarModel(
      FLAGS_model, 10, static_cast<float>(FLAGS_width_mult), FLAGS_seed);
  base_model->To(device);
  base_model->train();

  std::shared_ptr<nn::Module> model = base_model;
  if (ddp_world_size > 1) {
    if (ddp_pg != nullptr) {
      auto params = base_model->Parameters();
      if (!params.empty()) {
        if (auto w =
                ddp_pg->Broadcast(params, /*root_rank_in_group=*/0, false)) {
          w->Synchronize();
        }
      }
      auto bufs = base_model->Buffers();
      if (!bufs.empty()) {
        if (auto w = ddp_pg->Broadcast(bufs, /*root_rank_in_group=*/0, false)) {
          w->Synchronize();
        }
      }
    }
    model = std::make_shared<nn::parallel::DistributedDataParallel>(
        base_model, rank, nn::parallel::DistributedDataParallelConfig{});
  }

  auto loss_fn = std::make_shared<nn::CrossEntropyLoss>();
  loss_fn->To(device);

  auto optimizer = std::make_shared<optimizers::SGD>(
      model->NamedParameters(), static_cast<float>(FLAGS_lr),
      static_cast<float>(FLAGS_momentum),
      static_cast<float>(FLAGS_weight_decay));

  CHECK_GT(FLAGS_batch_size, 0) << "--batch_size must be positive";
  const size_t per_rank_samples =
      (train_dataset.Size() + static_cast<size_t>(ddp_world_size) - 1) /
      static_cast<size_t>(ddp_world_size);
  const int64_t steps_per_epoch = static_cast<int64_t>(
      (per_rank_samples + static_cast<size_t>(FLAGS_batch_size) - 1) /
      static_cast<size_t>(FLAGS_batch_size));
  const int64_t total_steps =
      steps_per_epoch * static_cast<int64_t>(FLAGS_epochs);

  TrainingLRSchedulerConfig lr_cfg{
      .lr_decay_style = FLAGS_lr_decay_style,
      .lr = static_cast<float>(FLAGS_lr),
      .min_lr = static_cast<float>(FLAGS_min_lr),
      .lr_decay_iters = std::max<int64_t>(1, total_steps),
      .lr_warmup_iters = 0,
      .lr_warmup_init = 0.0f,
  };
  auto scheduler = CreateLRScheduler(optimizer, lr_cfg);

  std::mt19937 shuffle_rng(FLAGS_seed);
  std::mt19937 aug_rng(FLAGS_seed + 1000U * static_cast<uint32_t>(ddp_rank));
  int start_epoch = 0;
  int64_t global_step = 0;
  int64_t consumed_samples = 0;

  if (!FLAGS_load.empty()) {
    TrainerState loaded_state;
    Checkpoint::Load(FLAGS_load, *model, optimizer.get(), loaded_state,
                     scheduler.get());
    start_epoch = static_cast<int>(loaded_state.epoch);
    global_step = loaded_state.global_step;
    consumed_samples = loaded_state.consumed_train_samples;
    RestoreCheckpointRngStates(FLAGS_load, loaded_state.rng_state, ddp_rank,
                               ddp_world_size, &shuffle_rng, &aug_rng);
    if (rank.IsMainRank()) {
      LOG(ERROR) << std::format(
          "Resumed checkpoint from {} at epoch={}, global_step={}, lr={:.6f}",
          FLAGS_load, start_epoch, global_step, optimizer->learning_rate());
    }
  }

  auto *impl = core::GetDeviceGuardImpl(device.type());

  for (int epoch = start_epoch; epoch < FLAGS_epochs; ++epoch) {
    model->train();
    auto shard_indices =
        vision::BuildEpochShardIndices(train_dataset.Size(), /*shuffle=*/true,
                                       ddp_rank, ddp_world_size, &shuffle_rng);
    CHECK_EQ(shard_indices.size(), per_rank_samples);

    if (epoch == start_epoch && !FLAGS_log_shard_dir.empty()) {
      std::filesystem::create_directories(FLAGS_log_shard_dir);
      const auto log_path = std::filesystem::path(FLAGS_log_shard_dir) /
                            std::format("shard_rank_{}.txt", ddp_rank);
      std::ofstream ofs(log_path);
      for (size_t idx : shard_indices) {
        ofs << idx << "\n";
      }
    }

    const auto epoch_start = std::chrono::high_resolution_clock::now();
    double epoch_loss_sum = 0.0;
    int64_t epoch_batches = 0;

    for (size_t pos = 0; pos < shard_indices.size();
         pos += static_cast<size_t>(FLAGS_batch_size)) {
      const size_t end = std::min(pos + static_cast<size_t>(FLAGS_batch_size),
                                  shard_indices.size());
      std::vector<size_t> batch_idx(shard_indices.begin() + pos,
                                    shard_indices.begin() + end);

      const auto step_t0 = std::chrono::high_resolution_clock::now();
      auto [img_cpu, lbl_cpu] = train_dataset.LoadBatch(batch_idx, &aug_rng);
      auto img_dev = std::make_shared<Tensor>(img_cpu->To(device));
      if (dtype != DataType::kFLOAT32) {
        img_dev = std::make_shared<Tensor>(img_dev->To(dtype));
      }
      auto lbl_dev = std::make_shared<Tensor>(lbl_cpu->To(device));

      optimizer->ZeroGrad();
      auto outputs = (*model)({img_dev});
      auto logits = outputs[0];
      auto loss = loss_fn->Forward({logits, lbl_dev})[0];
      loss->Backward();
      if (auto ddp =
              std::dynamic_pointer_cast<nn::parallel::DistributedDataParallel>(
                  model)) {
        ddp->FinishGradSync();
      }
      optimizer->Step();
      if (scheduler != nullptr) {
        scheduler->Step();
      }

      float step_loss = ReadScalarFloat(loss);
      if (ddp_pg != nullptr) {
        auto lt = std::make_shared<Tensor>(&step_loss, std::vector<int64_t>{},
                                           DataType::kFLOAT32, device);
        nn::parallel::comm::AllReduce(
            lt, nn::parallel::comm::ReduceOpType::kAvg, ddp_pg, true)
            ->Synchronize();
        step_loss = ReadScalarFloat(lt);
      }
      epoch_loss_sum += static_cast<double>(step_loss);
      ++epoch_batches;
      ++global_step;
      consumed_samples +=
          static_cast<int64_t>(batch_idx.size()) * ddp_world_size;

      if (rank.IsMainRank() && FLAGS_log_interval > 0 &&
          (epoch_batches % FLAGS_log_interval == 0 || epoch_batches == 1)) {
        if (!device.IsCPU()) {
          impl->SynchronizeDevice(device);
        }
        const auto step_t1 = std::chrono::high_resolution_clock::now();
        const double step_ms =
            std::chrono::duration<double, std::milli>(step_t1 - step_t0)
                .count();
        LOG(INFO) << std::format(
            "epoch {:2d}/{} | step {:5d} ({}/{}) | lr {:.5f} | train_loss "
            "{:.4f} "
            "| step_ms {:.2f}",
            epoch + 1, FLAGS_epochs, global_step, epoch_batches,
            steps_per_epoch, optimizer->learning_rate(), step_loss, step_ms);
      }
    }

    CHECK_EQ(epoch_batches, steps_per_epoch);
    if (!device.IsCPU()) {
      impl->SynchronizeDevice(device);
    }
    const auto epoch_end = std::chrono::high_resolution_clock::now();
    const double epoch_ms =
        std::chrono::duration<double, std::milli>(epoch_end - epoch_start)
            .count();
    const double epoch_samples = static_cast<double>(
        per_rank_samples * static_cast<size_t>(ddp_world_size));
    const double throughput = epoch_samples / (epoch_ms / 1e3);
    const double avg_step_ms = epoch_ms / std::max<int64_t>(1, epoch_batches);

    if (ddp_pg != nullptr) {
      for (const auto &[buf_name, buf] : base_model->NamedBuffers()) {
        if (buf->Dtype() == DataType::kFLOAT32 ||
            buf->Dtype() == DataType::kBFLOAT16 ||
            buf->Dtype() == DataType::kFLOAT16) {
          if (auto w = ddp_pg->AllReduce(
                  buf, nn::parallel::comm::ReduceOpType::kAvg, false)) {
            w->Synchronize();
          }
        }
      }
    }

    if (rank.IsMainRank()) {
      const auto [test_loss, test_acc] = EvaluateModel(
          base_model, test_dataset, device, dtype, FLAGS_batch_size, loss_fn);
      size_t used_mb = 0;
      size_t reserved_mb = 0;
      if (!device.IsCPU()) {
        std::tie(used_mb, reserved_mb) = impl->GetMemPoolPeakMB(device);
      }
      LOG(ERROR) << std::format(
          "Epoch {:2d}/{} | step {:5d} | lr {:.5f} | train_loss {:.4f} | "
          "test_loss {:.4f} | test_acc {:.2f}% | throughput {:.1f} img/s | "
          "step_ms {:.2f} | epoch_s {:.2f} | peak_mem_mb {} (resv {})",
          epoch + 1, FLAGS_epochs, global_step, optimizer->learning_rate(),
          epoch_loss_sum / static_cast<double>(epoch_batches), test_loss,
          test_acc * 100.0f, throughput, avg_step_ms, epoch_ms / 1e3, used_mb,
          reserved_mb);
    }

    if (!FLAGS_save.empty()) {
      const bool should_save =
          (FLAGS_save_every_epoch > 0 &&
           (epoch + 1) % FLAGS_save_every_epoch == 0) ||
          (epoch + 1 == FLAGS_epochs) ||
          (FLAGS_stop_after_epoch > 0 && epoch + 1 == FLAGS_stop_after_epoch);
      if (should_save) {
        const auto ckpt_dir = std::filesystem::path(FLAGS_save) /
                              std::format("epoch_{:03d}", epoch + 1);
        TrainerState state;
        state.epoch = epoch + 1;
        state.global_step = global_step;
        state.consumed_train_samples = consumed_samples;
        state.rng_state = vision::SerializeRngState(shuffle_rng);
        state.ddp_size = ddp_world_size;
        Checkpoint::Save(ckpt_dir, *model, optimizer.get(), state,
                         scheduler.get());
        vision::SaveRankAugRngState(ckpt_dir, ddp_rank, aug_rng);
        if (ddp_pg != nullptr) {
          auto barrier = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                                  DataType::kFLOAT32, device);
          barrier->Fill(1.0f);
          nn::parallel::comm::AllReduce(
              barrier, nn::parallel::comm::ReduceOpType::kSum, ddp_pg, true)
              ->Synchronize();
        }
        if (rank.IsMainRank()) {
          LOG(ERROR) << "Saved checkpoint to " << ckpt_dir;
        }
      }
    }

    if (FLAGS_stop_after_epoch > 0 && epoch + 1 >= FLAGS_stop_after_epoch) {
      break;
    }
  }

#ifdef PROFILE_MODE
  if (rank.IsMainRank()) {
    Profiler::Instance().Report("cifar10.report",
                                Profiler::SortBy::kDeviceTimePercentage);
    Profiler::Instance().PrintRecords("cifar10.records.log");
  }
#endif
}

}  // namespace

int main(int argc, char *argv[]) {
  gflags::SetUsageMessage(
      "Train CIFAR-10 ResNet-18 or MobileNetV2 with InfiniTrain.\nUsage: " +
      std::string(argv[0]) + " --dataset=<cifar10_bin_dir> [options]");
  example::ParseModelFlags(&argc, &argv, "example/cifar10/");
  google::InitGoogleLogging(argv[0]);

  autograd::SetDefaultConv2dBackend(
      autograd::ParseConv2dBackend(FLAGS_conv_backend));

  nn::parallel::ModelParallelConfig mp_config;
  mp_config.tensor_model_parallel_size = 1;
  mp_config.pipeline_model_parallel_size = 1;
  mp_config.virtual_pipeline_model_parallel_size = 1;
  mp_config.sequence_parallel = false;
  mp_config.context_parallel.size = 1;
  mp_config.expert_tensor_parallel_size = 1;
  nn::parallel::global::InitAllEnv(FLAGS_nthread_per_process, mp_config);

  if (FLAGS_nthread_per_process > 1) {
    std::vector<std::thread> threads;
    for (int idx = 0; idx < FLAGS_nthread_per_process; ++idx) {
      nn::parallel::Rank rank(nn::parallel::global::GetGlobalProcRank(), idx,
                              nn::parallel::global::GetNprocPerNode(),
                              FLAGS_nthread_per_process);
      threads.emplace_back(TrainWorker, rank);
    }
    for (auto &t : threads) {
      t.join();
    }
  } else {
    nn::parallel::Rank rank(nn::parallel::global::GetGlobalProcRank(), 0,
                            nn::parallel::global::GetNprocPerNode(),
                            FLAGS_nthread_per_process);
    TrainWorker(rank);
  }

  gflags::ShutDownCommandLineFlags();
  google::ShutdownGoogleLogging();
  return 0;
}
