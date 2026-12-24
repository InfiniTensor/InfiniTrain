#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dataloader.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/nn/init.h"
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
#include "infini_train/include/tensor.h"

#include "example/cifar10/dataset.h"
#include "example/cifar10/mobilenetv2.h"
#include "example/cifar10/resnet18.h"
#include "example/common/cli.h"

DEFINE_string(arch, "resnet18", "Architecture: resnet18 or mobilenetv2");
DEFINE_string(dataset, "", "Path to the extracted cifar-10-batches-bin");
DEFINE_int32(batch_size, 8, "Mini-batch size per rank");
DEFINE_string(device, "cpu", "Training backend: cpu or cuda");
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
DEFINE_int32(nthread_per_process, 1,
             "Threads per process (>1 enables single-process multi-GPU DDP)");
DEFINE_string(ddp_tail_mode, "interleaved",
              "DDP tail-batch sharding mode: drop_last|contiguous|interleaved");
DEFINE_bool(broadcast_buffers, true,
            "Broadcast module buffers (e.g., BN stats) from rank 0 in DDP");
DEFINE_bool(ddp_grad_bucketing, true,
            "Enable gradient bucketing in DistributedDataParallel");
DEFINE_int32(ddp_first_bucket_kb, 0,
             "Optional DDP first bucket cap in KiB (0 = arch default)");
DEFINE_int32(ddp_normal_bucket_kb, 0,
             "Optional DDP normal bucket cap in KiB (0 = arch default)");
DEFINE_int32(grad_accum_steps, 1,
             "Number of micro-batches accumulated per optimizer step");
DEFINE_bool(log_all_ranks, false,
            "Emit step and evaluation metrics from every DDP rank");
DEFINE_string(dump_ddp_state, "",
              "Optional directory to dump per-rank final gradients, state, and "
              "visited sample indices");

namespace {
using infini_train::DataType;
using infini_train::Device;
using infini_train::DistributedTailMode;
using infini_train::Tensor;
using infini_train::example::cifar10::CifarMobileNetV2;
using infini_train::example::cifar10::CifarResNet18;
namespace nn = infini_train::nn;

std::mutex &LogMutex() {
  static std::mutex mutex;
  return mutex;
}

void EmitLine(const std::string &line) {
  std::lock_guard<std::mutex> lock(LogMutex());
  std::cout << line << '\n' << std::flush;
}

DistributedTailMode ParseTailMode(const std::string &mode) {
  if (mode == "drop_last") {
    return DistributedTailMode::kDropLast;
  }
  if (mode == "contiguous") {
    return DistributedTailMode::kContiguousShard;
  }
  if (mode == "interleaved") {
    return DistributedTailMode::kInterleavedTailSplit;
  }
  LOG(FATAL) << "Unsupported --ddp_tail_mode: " << mode
             << " (expected drop_last|contiguous|interleaved)";
}

std::string StripModulePrefix(const std::string &name) {
  constexpr char kPrefix[] = "module.";
  if (name.starts_with(kPrefix)) {
    return name.substr(sizeof(kPrefix) - 1);
  }
  return name;
}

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

void PrintEval(const char *label, const Metrics &metrics, int rank_id,
               bool include_rank) {
  const double test_loss = metrics.loss_sum / metrics.samples;
  const double test_accuracy = 100.0 * metrics.correct / metrics.samples;
  std::ostringstream oss;
  oss << std::setprecision(std::numeric_limits<float>::max_digits10) << label;
  if (include_rank) {
    oss << " rank=" << rank_id;
  }
  oss << " samples=" << metrics.samples << " test_loss=" << test_loss
      << " test_accuracy=" << test_accuracy << " eval_loss=" << test_loss
      << " eval_accuracy_pct=" << test_accuracy;
  EmitLine(oss.str());
}

void DumpGradsToFile(const std::filesystem::path &path,
                     const nn::Module &model) {
  std::unordered_map<std::string, std::shared_ptr<Tensor>> grads;
  for (const auto &[name, param] : model.NamedParameters()) {
    CHECK(param->grad() != nullptr)
        << "Missing gradient when dumping DDP state for " << name;
    grads.emplace(StripModulePrefix(name),
                  std::make_shared<Tensor>(param->grad()->To(Device())));
  }
  infini_train::Checkpoint::SaveStateDictFile(path, grads);
}

void DumpStateToFile(const std::filesystem::path &path,
                     const nn::Module &model) {
  std::unordered_map<std::string, std::shared_ptr<Tensor>> state;
  for (const auto &[name, tensor] : model.StateDict()) {
    state.emplace(StripModulePrefix(name),
                  std::make_shared<Tensor>(tensor->To(Device())));
  }
  infini_train::Checkpoint::SaveStateDictFile(path, state);
}

void DumpSamplesToFile(const std::filesystem::path &path,
                       const std::vector<size_t> &samples) {
  std::ofstream ofs(path);
  CHECK(ofs.is_open()) << "Failed to open sample dump file: " << path;
  for (size_t idx : samples) {
    ofs << idx << '\n';
  }
}

void Train(const nn::parallel::Rank &rank) {
  using namespace nn::parallel;

  global::thread_global_rank = rank.GlobalRank();
  const int ddp_world_size = global::GetDataParallelSize();
  const bool is_parallel = rank.IsParallel();
  const Device::DeviceType device_type = FLAGS_device == "cuda"
                                             ? Device::DeviceType::kCUDA
                                             : Device::DeviceType::kCPU;

  Device device = Device();
  const ProcessGroup *ddp_pg = nullptr;
  int ddp_rank = 0;

  if (is_parallel) {
    CHECK(device_type != Device::DeviceType::kCPU)
        << "Parallel training requires an accelerator backend (--device=cuda)";
    device = Device(device_type, global::GetDeviceIndex(rank.thread_rank()));
    auto *pg_factory = ProcessGroupFactory::Instance(device.type());
    if (ddp_world_size > 1) {
      ddp_pg = pg_factory->GetOrCreate(
          GetDataParallelProcessGroupName(rank.GlobalRank()),
          GetDataParallelGroupRanks(rank.GlobalRank()));
      ddp_rank = ddp_pg->GetGroupRank(rank.GlobalRank());
    }
  } else {
    device = FLAGS_device == "cuda" ? Device(Device::DeviceType::kCUDA, 0)
                                    : Device();
  }

  const bool is_rank0 = (rank.GlobalRank() == 0);
  const bool should_emit = is_rank0 || FLAGS_log_all_ranks;
  const bool tag_rank = is_parallel && FLAGS_log_all_ranks;
  const DistributedTailMode tail_mode = ParseTailMode(FLAGS_ddp_tail_mode);

  auto train = std::make_shared<infini_train::example::cifar10::Cifar10Dataset>(
      std::filesystem::path(FLAGS_dataset), true, FLAGS_seed, FLAGS_augment);
  auto test = std::make_shared<infini_train::example::cifar10::Cifar10Dataset>(
      std::filesystem::path(FLAGS_dataset), false, FLAGS_seed, false);

  std::unique_ptr<infini_train::DataLoader> train_loader;
  if (ddp_world_size > 1) {
    train_loader = std::make_unique<infini_train::DistributedDataLoader>(
        train, static_cast<size_t>(FLAGS_batch_size),
        static_cast<size_t>(ddp_rank), static_cast<size_t>(ddp_world_size),
        tail_mode);
  } else {
    train_loader = std::make_unique<infini_train::DataLoader>(
        train, static_cast<size_t>(FLAGS_batch_size));
  }
  const infini_train::DataLoader test_loader(
      test, static_cast<size_t>(FLAGS_batch_size));

  const int64_t grad_accum_steps = FLAGS_grad_accum_steps;
  const int64_t micro_batches_per_epoch =
      static_cast<int64_t>(train_loader->num_batches());
  const int64_t steps_per_epoch =
      grad_accum_steps == 1
          ? micro_batches_per_epoch
          : (micro_batches_per_epoch + grad_accum_steps - 1) / grad_accum_steps;
  const int eval_batch_limit = FLAGS_eval_batches == 0
                                   ? std::numeric_limits<int>::max()
                                   : FLAGS_eval_batches;

  const auto base_lr = static_cast<float>(FLAGS_lr);
  const auto momentum = static_cast<float>(FLAGS_momentum);
  const auto weight_decay = static_cast<float>(FLAGS_weight_decay);

  std::shared_ptr<nn::Module> base_model;
  if (FLAGS_arch == "resnet18") {
    base_model = std::make_shared<CifarResNet18>();
  } else {
    base_model = std::make_shared<CifarMobileNetV2>();
  }
  if (FLAGS_resume_checkpoint.empty()) {
    SeedWeights(base_model.get(), FLAGS_seed);
  }
  base_model->To(device);
  Sync(device);

  std::shared_ptr<nn::Module> model = base_model;
  std::shared_ptr<DistributedDataParallel> ddp_model = nullptr;
  if (ddp_world_size > 1) {
    DistributedDataParallelConfig ddp_config;
    // Default per-architecture bucket caps tuned for 2-GPU PCIe/SYS scaling:
    // ResNet-18 uses 1 MiB / 4 MiB for fine-grained backward-AllReduce overlap;
    // MobileNetV2 keeps the framework 1 MiB / 25 MiB default (2 buckets over
    // 9.2 MiB params) to minimize collective launch latency on fast steps.
    if (FLAGS_ddp_first_bucket_kb > 0) {
      ddp_config.first_bucket_cap_bytes =
          static_cast<size_t>(FLAGS_ddp_first_bucket_kb) * 1024ULL;
    } else if (FLAGS_arch == "resnet18") {
      ddp_config.first_bucket_cap_bytes = 1024ULL * 1024ULL;
    }
    if (FLAGS_ddp_normal_bucket_kb > 0) {
      ddp_config.normal_bucket_cap_bytes =
          static_cast<size_t>(FLAGS_ddp_normal_bucket_kb) * 1024ULL;
    } else if (FLAGS_arch == "resnet18") {
      ddp_config.normal_bucket_cap_bytes = 4ULL * 1024ULL * 1024ULL;
    }
    ddp_config.gradient_bucketing_enabled = FLAGS_ddp_grad_bucketing;
    ddp_config.broadcast_buffers = FLAGS_broadcast_buffers;
    ddp_model =
        std::make_shared<DistributedDataParallel>(base_model, rank, ddp_config);
    model = ddp_model;
  }

  auto optimizer = std::make_shared<infini_train::optimizers::SGD>(
      model->NamedParameters(), base_lr, momentum, weight_decay);

  const int64_t effective_schedule_steps =
      FLAGS_schedule_steps < 0
          ? (FLAGS_epochs > 0
                 ? static_cast<int64_t>(FLAGS_epochs) * steps_per_epoch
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
    end_step = static_cast<int64_t>(FLAGS_epochs) * steps_per_epoch;
  } else {
    CHECK_LE(step, std::numeric_limits<int64_t>::max() - FLAGS_train_steps);
    end_step = step + FLAGS_train_steps;
  }

  nn::CrossEntropyLoss loss_fn;
  loss_fn.To(device);

  if (is_rank0) {
    std::ostringstream hdr;
    hdr << std::setprecision(std::numeric_limits<float>::max_digits10)
        << "train_split=" << train->Size() << " test_split=" << test->Size()
        << " batch_size=" << FLAGS_batch_size
        << " ddp_world_size=" << ddp_world_size
        << " ddp_tail_mode=" << FLAGS_ddp_tail_mode
        << " broadcast_buffers=" << (FLAGS_broadcast_buffers ? "true" : "false")
        << " grad_accum_steps=" << grad_accum_steps
        << " augment=" << (FLAGS_augment ? "true" : "false")
        << " lr=" << FLAGS_lr << " momentum=" << FLAGS_momentum
        << " weight_decay=" << FLAGS_weight_decay
        << " schedule_steps=" << effective_schedule_steps
        << " seed=" << FLAGS_seed << " start_step=" << step
        << " target_step=" << end_step;
    EmitLine(hdr.str());
    EmitLine("device=" + FLAGS_device);
  }

  if (should_emit) {
    PrintEval(
        "before",
        Eval(model.get(), &loss_fn, test_loader, eval_batch_limit, device),
        rank.GlobalRank(), tag_rank);
  }

  const bool record_samples = !FLAGS_dump_ddp_state.empty();
  std::vector<size_t> visited_samples;
  if (record_samples) {
    std::filesystem::create_directories(FLAGS_dump_ddp_state);
  }

  using Clock = std::chrono::steady_clock;
  double total_train_seconds = 0.0;
  int64_t trained = 0;
  model->Train();

  while (step < end_step) {
    const int64_t epoch = step / steps_per_epoch;
    CHECK_LE(epoch, std::numeric_limits<uint32_t>::max());
    train->SetEpoch(static_cast<uint32_t>(epoch));
    const int64_t start_micro_batch =
        (step % steps_per_epoch) * grad_accum_steps;
    auto it = train_loader->begin();
    for (int64_t skip = 0;
         skip < start_micro_batch && it != train_loader->end(); ++skip) {
      ++it;  // No decoding or augmentation on skipped samples.
    }

    const auto epoch_begin = Clock::now();
    int64_t epoch_local_samples = 0;
    float last_loss = 0.0f;
    float last_lr = optimizer->learning_rate();

    while (it != train_loader->end() && step < end_step) {
      const float lr = optimizer->learning_rate();
      last_lr = lr;
      optimizer->ZeroGrad();

      uint64_t order_hash = 14695981039346656037ull;
      int64_t step_local_samples = 0;
      std::shared_ptr<Tensor> step_loss = nullptr;
      int micro_ran = 0;

      for (int64_t micro = 0;
           micro < grad_accum_steps && it != train_loader->end();
           ++micro, ++it) {
        const auto [range_begin, range_end] = it.SampleRange();
        const auto [batch, target] = train->LoadBatch(range_begin, range_end);
        const auto sample_count = batch->Dims()[0];
        CHECK_EQ(static_cast<size_t>(sample_count), range_end - range_begin);
        for (size_t idx = range_begin; idx < range_end; ++idx) {
          const size_t sample_id = train->SampleIndex(idx);
          order_hash = (order_hash ^ sample_id) * 1099511628211ull;
          if (record_samples) {
            visited_samples.push_back(sample_id);
          }
        }
        const auto x = ToDevice(batch, device);
        const auto labels = ToDevice(target, device);
        const auto logits = (*model)({x})[0];
        CHECK(logits->GetDevice() == device);
        auto loss = loss_fn({logits, labels})[0];
        if (grad_accum_steps > 1) {
          loss = loss / static_cast<float>(grad_accum_steps);
        }
        std::unique_ptr<nn::NoSyncGuard> no_sync_guard;
        if (ddp_world_size > 1 && micro + 1 < grad_accum_steps) {
          no_sync_guard = model->no_sync();
        }
        loss->Backward();
        step_loss = (step_loss == nullptr) ? loss : (step_loss + loss);
        step_local_samples += sample_count;
        ++micro_ran;
      }
      CHECK_GT(micro_ran, 0);

      if (ddp_world_size > 1) {
        FinalizeModelGrads({model});
      }

      const bool is_final_step = (step + 1 == end_step);
      if (record_samples && is_final_step) {
        Sync(device);
        const auto grad_path =
            std::filesystem::path(FLAGS_dump_ddp_state) /
            ("grads_rank_" + std::to_string(rank.GlobalRank()) + ".ckpt");
        DumpGradsToFile(grad_path, *model);
      }

      optimizer->Step();
      scheduler->Step();

      epoch_local_samples += step_local_samples;
      ++step;

      const bool is_epoch_end = (step % steps_per_epoch == 0);
      const bool should_log =
          (step % FLAGS_log_interval == 0) || is_epoch_end || is_final_step;
      if (should_log) {
        auto log_loss = step_loss;
        if (ddp_world_size > 1) {
          auto avg_loss = std::make_shared<Tensor>(log_loss->To(device));
          comm::AllReduce(avg_loss, comm::ReduceOpType::kAvg, ddp_pg);
          log_loss = avg_loss;
        }
        const auto host_loss = ToDevice(log_loss, Device());
        Sync(device);
        const float value = *static_cast<const float *>(host_loss->DataPtr());
        CHECK(std::isfinite(value)) << "Non-finite loss at step " << step;
        last_loss = value;
        if (should_emit) {
          std::ostringstream line;
          line << std::setprecision(std::numeric_limits<float>::max_digits10)
               << "step=" << step << " epoch=" << epoch;
          if (tag_rank) {
            line << " rank=" << rank.GlobalRank();
          }
          line << " sample_order_hash=" << order_hash << " lr=" << lr
               << " train_loss=" << value;
          EmitLine(line.str());
        }
      }
    }

    Sync(device);
    const double epoch_seconds =
        std::chrono::duration<double>(Clock::now() - epoch_begin).count();
    total_train_seconds += epoch_seconds;

    int64_t epoch_samples = epoch_local_samples;
    if (ddp_world_size > 1) {
      auto host_sample = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                                  DataType::kINT64, Device());
      *static_cast<int64_t *>(host_sample->DataPtr()) = epoch_local_samples;
      auto sample_tensor = std::make_shared<Tensor>(host_sample->To(device));
      comm::AllReduce(sample_tensor, comm::ReduceOpType::kSum, ddp_pg);
      const auto reduced = sample_tensor->To(Device());
      Sync(device);
      epoch_samples = *static_cast<const int64_t *>(reduced.DataPtr());
    }
    trained += epoch_samples;
    consumed_samples += epoch_samples;

    if (FLAGS_eval_each_epoch && (step % steps_per_epoch == 0)) {
      if (ddp_model != nullptr && FLAGS_broadcast_buffers) {
        ddp_model->BroadcastBuffers();
      }
      if (should_emit) {
        const double epoch_ips = epoch_samples / std::max(epoch_seconds, 1e-9);
        const auto eval_metrics =
            Eval(model.get(), &loss_fn, test_loader, eval_batch_limit, device);
        const double test_loss = eval_metrics.loss_sum / eval_metrics.samples;
        const double test_accuracy =
            100.0 * eval_metrics.correct / eval_metrics.samples;
        std::ostringstream line;
        line << std::setprecision(std::numeric_limits<float>::max_digits10)
             << "epoch_summary epoch=" << (epoch + 1) << " step=" << step;
        if (tag_rank) {
          line << " rank=" << rank.GlobalRank();
        }
        line << " lr=" << last_lr << " train_loss=" << last_loss
             << " test_loss=" << test_loss << " test_accuracy=" << test_accuracy
             << " images_per_second=" << epoch_ips
             << " peak_mem_mb=" << PeakMemMB(device);
        EmitLine(line.str());
      }
      model->Train();
    }
  }

  if (ddp_model != nullptr && FLAGS_broadcast_buffers) {
    ddp_model->BroadcastBuffers();
  }
  Sync(device);

  if (record_samples) {
    const auto state_path =
        std::filesystem::path(FLAGS_dump_ddp_state) /
        ("state_rank_" + std::to_string(rank.GlobalRank()) + ".ckpt");
    DumpStateToFile(state_path, *model);
    const auto sample_path =
        std::filesystem::path(FLAGS_dump_ddp_state) /
        ("samples_rank_" + std::to_string(rank.GlobalRank()) + ".txt");
    DumpSamplesToFile(sample_path, visited_samples);
  }

  if (is_rank0) {
    std::ostringstream summary;
    summary << std::setprecision(std::numeric_limits<float>::max_digits10)
            << "train_samples=" << trained
            << " train_seconds=" << total_train_seconds << " images_per_second="
            << (trained > 0 ? trained / std::max(total_train_seconds, 1e-9)
                            : 0.0)
            << " peak_mem_mb=" << PeakMemMB(device);
    EmitLine(summary.str());
  }

  if (!FLAGS_save_checkpoint.empty()) {
    infini_train::TrainerState trainer_state;
    trainer_state.global_step = step;
    trainer_state.consumed_train_samples = consumed_samples;
    trainer_state.ddp_size = ddp_world_size;
    trainer_state.epoch = step / steps_per_epoch;
    trainer_state.rng_seed = FLAGS_seed;
    infini_train::Checkpoint::Save(FLAGS_save_checkpoint, *model,
                                   optimizer.get(), trainer_state,
                                   scheduler.get());
    if (is_rank0) {
      EmitLine("checkpoint_saved_at_step=" + std::to_string(step));
    }
  }

  if (should_emit) {
    PrintEval(
        "after",
        Eval(model.get(), &loss_fn, test_loader, eval_batch_limit, device),
        rank.GlobalRank(), tag_rank);
  }
}
}  // namespace

int main(int argc, char **argv) {
  infini_train::example::ParseModelFlags(&argc, &argv,
                                         "example/cifar10/train_cpu.cc");
  google::InitGoogleLogging(argv[0]);

  CHECK(FLAGS_arch == "resnet18" || FLAGS_arch == "mobilenetv2");
  CHECK(FLAGS_device == "cpu" || FLAGS_device == "cuda");
#ifndef USE_CUDA
  CHECK_NE(FLAGS_device, "cuda") << "Build with USE_CUDA=ON first";
#endif
  CHECK(!FLAGS_dataset.empty()) << "Pass --dataset=cifar-10-batches-bin";
  CHECK_GT(FLAGS_batch_size, 0);
  CHECK_GE(FLAGS_epochs, 0);
  if (FLAGS_epochs == 0) {
    CHECK_GT(FLAGS_train_steps, 0);
  }
  CHECK_GE(FLAGS_eval_batches, 0);
  CHECK_GT(FLAGS_log_interval, 0);
  CHECK_GT(FLAGS_nthread_per_process, 0);
  CHECK_GT(FLAGS_grad_accum_steps, 0);
  CHECK(std::isfinite(FLAGS_lr) && FLAGS_lr > 0.0);
  (void)ParseTailMode(FLAGS_ddp_tail_mode);

  infini_train::nn::parallel::ModelParallelConfig model_parallel_config;
  infini_train::nn::parallel::global::InitAllEnv(FLAGS_nthread_per_process,
                                                 model_parallel_config);

  if (FLAGS_nthread_per_process > 1) {
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(FLAGS_nthread_per_process));
    for (int idx = 0; idx < FLAGS_nthread_per_process; ++idx) {
      infini_train::nn::parallel::Rank rank(
          infini_train::nn::parallel::global::GetGlobalProcRank(), idx,
          infini_train::nn::parallel::global::GetNprocPerNode(),
          FLAGS_nthread_per_process);
      threads.emplace_back(Train, rank);
    }
    for (auto &thread : threads) {
      thread.join();
    }
  } else {
    infini_train::nn::parallel::Rank rank(
        infini_train::nn::parallel::global::GetGlobalProcRank(), 0,
        infini_train::nn::parallel::global::GetNprocPerNode(),
        FLAGS_nthread_per_process);
    Train(rank);
  }

  gflags::ShutDownCommandLineFlags();
  google::ShutdownGoogleLogging();
  return 0;
}
