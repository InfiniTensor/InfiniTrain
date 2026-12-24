// CIFAR-10 training example for InfiniTrain.
//
//   ./cifar10 --model=resnet18 --data=cifar10_train.bin \
//             --test_data=cifar10_test.bin --epochs=20 --bs=128
//
// Multi-GPU data-parallel training (DDP):
//
//   ./cifar10 --model=resnet18 --data=cifar10_train.bin \
//             --test_data=cifar10_test.bin --nthread_per_process 2
//
// Each thread/process owns one device and consumes a disjoint shard of the
// dataset; gradients are all-reduced across data-parallel ranks before every
// optimizer step and BatchNorm running statistics are broadcast from rank 0 at
// the start of every forward, matching PyTorch's DistributedDataParallel.
//
// If --data is omitted, a deterministic synthetic dataset is used so the
// model + training loop can be smoke-tested without downloading CIFAR-10.
//
// Training follows the competition baseline: batch size 128, SGD with
// momentum 0.9 and weight decay 5e-4, cosine learning-rate decay from 0.1,
// random crop (pad 4) + horizontal flip, and the test set is evaluated after
// every epoch.
#include <stdint.h>

#include <algorithm>
#ifdef USE_CUDA
#include <array>
#endif
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#ifdef USE_CUDA
#include <cstring>
#endif
#include <deque>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#ifdef USE_CUDA
#include "infini_train/include/core/runtime/device_guard.h"
#endif
#include "infini_train/include/dataloader.h"
#include "infini_train/include/dataset.h"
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
#include "infini_train/include/tensor.h"

#include "example/cifar10/dataset.h"
#include "example/cifar10/models.h"

#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

using namespace infini_train;

DEFINE_string(data, "",
              "path to converted CIFAR-10 train binary (empty = synthetic)");
DEFINE_string(test_data, "", "path to converted CIFAR-10 test binary");
DEFINE_string(model, "resnet18", "resnet18 or mobilenetv2");
DEFINE_string(device, "cuda", "cpu or cuda");
DEFINE_string(amp, "none", "autocast mode: none, fp16, or bf16 (CUDA only)");
DEFINE_double(loss_scale, 128.0,
              "static loss scale for FP16 training; BF16 normally uses 1");
DEFINE_int32(bs, 128, "batch size (per data-parallel rank)");
DEFINE_int32(epochs, 20, "number of training epochs");
DEFINE_int32(
    steps, 0,
    "optional cap on total optimizer steps (0 = epochs * steps/epoch)");
DEFINE_double(lr, 0.1, "initial SGD learning rate");
DEFINE_double(momentum, 0.9, "SGD momentum");
DEFINE_double(weight_decay, 5e-4, "SGD weight decay");
DEFINE_int32(eval_every, 1, "evaluate the test set every N epochs");
DEFINE_string(save, "", "checkpoint directory to save after training");
DEFINE_string(resume, "", "checkpoint directory to resume from");
DEFINE_string(weights, "",
              "optional InfiniTrain state-dict .bin exported from PyTorch");
DEFINE_uint64(seed, 42, "augmentation RNG seed");
DEFINE_int32(log_every, 50, "log interval in steps");
// Distributed data-parallel training. nthread_per_process > 1 enables DDP on
// that many accelerator devices within one process; with a multi-process
// launcher (infini_run) the world size is nnodes * nproc_per_node *
// nthread_per_process.
DEFINE_int32(nthread_per_process, 1,
             "number of data-parallel threads/devices per process (>1 enables "
             "DDP)");
DEFINE_int32(zero_stage, 0,
             "ZeRO stage for DDP (0/1/2); 0 uses the classic reducer path");
DEFINE_int32(first_bucket_cap_mb, 1,
             "size cap for the first DDP gradient bucket (MiB)");
DEFINE_int32(bucket_cap_mb, 1, "size cap for later DDP gradient buckets (MiB)");

namespace {

// Validate mutually exclusive / dependent flags once, before any rank starts.
void ValidateFlags() {
  CHECK_GT(FLAGS_bs, 0);
  CHECK_GT(FLAGS_epochs, 0);
  CHECK_GE(FLAGS_nthread_per_process, 1);
  CHECK(FLAGS_resume.empty() || FLAGS_weights.empty())
      << "--resume and --weights cannot be used together";
  CHECK(FLAGS_amp == "none" || FLAGS_amp == "fp16" || FLAGS_amp == "bf16");
  CHECK(FLAGS_amp == "none" || FLAGS_device == "cuda")
      << "mixed-precision vision training currently requires CUDA";
  CHECK_GT(FLAGS_loss_scale, 0.0);
  CHECK_GE(FLAGS_zero_stage, 0);
  CHECK_LE(FLAGS_zero_stage, 2) << "ZeRO-3 is not supported yet.";
  CHECK_GT(FLAGS_first_bucket_cap_mb, 0);
  CHECK_GT(FLAGS_bucket_cap_mb, 0);
}

DataType AmpDtype() {
  if (FLAGS_amp == "fp16") return DataType::kFLOAT16;
  if (FLAGS_amp == "bf16") return DataType::kBFLOAT16;
  return DataType::kFLOAT32;
}

float LossScale() { return FLAGS_amp == "fp16" ? FLAGS_loss_scale : 1.0f; }

std::shared_ptr<nn::Module> MakeModel(const std::string &name,
                                      const Device &device) {
  if (name == "resnet18") {
    auto model = std::make_shared<nn::ResNet18>(10, device);
    nn::InitModelParameters(*model, /*zero_init_bn2=*/true);
    return model;
  }
  if (name == "mobilenetv2") {
    auto model = std::make_shared<nn::MobileNetV2>(10, device);
    nn::InitModelParameters(*model, /*zero_init_bn2=*/false);
    return model;
  }
  LOG(FATAL) << "Unknown model: " << name;
  return nullptr;
}

float ScalarValue(const std::shared_ptr<Tensor> &tensor) {
  auto cpu = tensor->To(Device());
  return static_cast<const float *>(cpu.DataPtr())[0];
}

int64_t UsedDeviceMemoryMb() {
#ifdef USE_CUDA
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
    return static_cast<int64_t>((total_bytes - free_bytes) >> 20);
  }
#endif
  return 0;
}

int64_t HostBatchCorrect(const float *p, const int64_t *labels, int64_t rows,
                         int64_t cols) {
  int64_t correct = 0;
  for (int64_t i = 0; i < rows; ++i) {
    int best = 0;
    for (int64_t c = 1; c < cols; ++c) {
      if (p[i * cols + c] > p[i * cols + best]) {
        best = static_cast<int>(c);
      }
    }
    correct += best == static_cast<int>(labels[i]);
  }
  return correct;
}

// Top-1 accuracy of a logits batch that is already on the host.
int64_t BatchCorrect(const Tensor &logits,
                     const std::shared_ptr<Tensor> &label) {
  return HostBatchCorrect(static_cast<const float *>(logits.DataPtr()),
                          static_cast<const int64_t *>(label->DataPtr()),
                          logits.Dims()[0], logits.Dims().back());
}

#ifdef USE_CUDA
// Per-step training metrics are copied asynchronously into pinned host buffers
// so the CPU can prepare the next batch while the GPU finishes the current
// step. Consuming a slot synchronizes only its recorded copy event.
struct AsyncMetricSlot {
  core::Event *done = nullptr;
  float *loss_host = nullptr;
  float *logits_host = nullptr;
  size_t logits_capacity = 0;
  std::vector<int64_t> labels;
  int64_t batch = 0;
  int64_t rows = 0;
  int64_t cols = 0;
  uint64_t seq = 0;
  bool busy = false;
};
#endif

struct EvalResult {
  double loss_sum = 0.0;
  int64_t correct = 0;
  int64_t samples = 0;
};

// Prepare training batches on a background thread while the accelerator runs
// the current step. DDP synchronizes the host at the end of backward to wait
// for gradient reduction, so synchronous host-side augmentation/allocation
// would otherwise leave the device idle before the next forward.
class BatchPrefetcher {
 public:
  using Batch = std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>;

  BatchPrefetcher(const DataLoader &loader, size_t skip_batches,
                  size_t capacity = 2)
      : loader_(&loader), skip_batches_(skip_batches), capacity_(capacity) {
    worker_ = std::thread([this] { Produce(); });
  }

  ~BatchPrefetcher() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) {
      worker_.join();
    }
  }

  BatchPrefetcher(const BatchPrefetcher &) = delete;
  BatchPrefetcher &operator=(const BatchPrefetcher &) = delete;

  bool Next(Batch *batch) {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [this] { return !queue_.empty() || done_; });
    if (queue_.empty()) {
      return false;
    }
    *batch = std::move(queue_.front());
    queue_.pop_front();
    cv_.notify_all();
    return true;
  }

 private:
  void Produce() {
    auto it = loader_->begin();
    auto end = loader_->end();
    for (size_t skipped = 0; skipped < skip_batches_ && it != end;
         ++skipped, ++it) {
    }
    for (; it != end; ++it) {
      Batch batch = *it;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this] { return stop_ || queue_.size() < capacity_; });
        if (stop_) {
          done_ = true;
          cv_.notify_all();
          return;
        }
        queue_.push_back(std::move(batch));
      }
      cv_.notify_all();
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      done_ = true;
    }
    cv_.notify_all();
  }

  const DataLoader *loader_ = nullptr;
  size_t skip_batches_ = 0;
  size_t capacity_ = 0;
  std::thread worker_;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<Batch> queue_;
  bool stop_ = false;
  bool done_ = false;
};

// Evaluate this rank's shard of the test set. Returns partial sums; the caller
// aggregates them across data-parallel ranks.
EvalResult Evaluate(nn::Module &model, nn::CrossEntropyLoss &loss_fn,
                    DataLoader &loader, const Device &device) {
  autograd::NoGradGuard no_grad;
  model.Eval();
  EvalResult result;
  for (const auto &[image, label] : loader) {
    const int64_t batch = image->Dims()[0];
    auto image_device = std::make_shared<Tensor>(image->To(device));
    auto label_device = std::make_shared<Tensor>(label->To(device));
    auto x = image_device->View({batch, 3, 32, 32});
    auto y = label_device->View({batch});
    std::shared_ptr<Tensor> logits;
    std::shared_ptr<Tensor> loss;
    if (FLAGS_amp == "none") {
      logits = model.Forward({x})[0];
      loss = loss_fn.Forward({logits, y})[0];
    } else {
      AutocastGuard autocast(device.type(), AmpDtype());
      logits = model.Forward({x})[0];
      loss = loss_fn.Forward({logits, y})[0];
    }
    result.loss_sum += static_cast<double>(ScalarValue(loss)) * batch;
    auto fp32_logits = logits->To(DataType::kFLOAT32).To(Device());
    result.correct += BatchCorrect(fp32_logits, label);
    result.samples += batch;
  }
  model.Train();
  return result;
}

// Sum three partial metrics (loss_sum, correct, samples) across the
// data-parallel group so every rank reports the same global test metrics.
EvalResult AggregateEval(EvalResult local, const nn::parallel::ProcessGroup *pg,
                         const Device &device) {
  if (pg == nullptr || pg->GetGroupSize() <= 1) {
    return local;
  }
  const float host[3] = {static_cast<float>(local.loss_sum),
                         static_cast<float>(local.correct),
                         static_cast<float>(local.samples)};
  // The process group is bound to the accelerator backend, so the reduction
  // tensor must live on the same device.
  auto totals = std::make_shared<Tensor>(host, std::vector<int64_t>{3},
                                         DataType::kFLOAT32, device);
  nn::parallel::comm::AllReduce(totals, nn::parallel::comm::ReduceOpType::kSum,
                                pg);
  const auto host_totals = totals->To(Device());
  const auto *data = static_cast<const float *>(host_totals.DataPtr());
  return EvalResult{static_cast<double>(data[0]), static_cast<int64_t>(data[1]),
                    static_cast<int64_t>(data[2])};
}

void Train(const nn::parallel::Rank &rank) {
  using namespace nn::parallel;

  ValidateFlags();
  // The checkpoint and DDP internals key off the thread-local global rank.
  global::thread_global_rank = rank.GlobalRank();

  const bool parallel = rank.IsParallel();
  const Device device =
      parallel ? Device(Device::DeviceType::kCUDA,
                        global::GetDeviceIndex(rank.thread_rank()))
               : (FLAGS_device == "cpu" ? Device()
                                        : Device(Device::DeviceType::kCUDA, 0));

  const int dp_world_size = global::GetDataParallelSize();
  const int dp_cp_world_size = dp_world_size * global::GetContextParallelSize();

  // Data-parallel group (DP with CP) used for gradient sync, buffer broadcast
  // and metric aggregation. Null for a single replica.
  const ProcessGroup *dp_cp_pg = nullptr;
  int dp_cp_rank = 0;
  if (parallel && dp_cp_world_size > 1) {
    auto *pg_factory = ProcessGroupFactory::Instance(device.type());
    dp_cp_pg = pg_factory->GetOrCreate(
        GetDataParallelWithContextProcessGroupName(rank.GlobalRank()),
        GetDataParallelWithContextGroupRanks(rank.GlobalRank()));
    dp_cp_rank = dp_cp_pg->GetGroupRank(rank.GlobalRank());
  }

  const bool synthetic = FLAGS_data.empty();
  std::shared_ptr<Dataset> train_dataset;
  std::shared_ptr<Dataset> test_dataset;
  if (synthetic) {
    // Each rank needs at least one global batch; size the synthetic set by the
    // global batch so every rank gets a non-empty shard.
    const int64_t steps = FLAGS_steps > 0 ? FLAGS_steps : 10;
    const int64_t global_batch =
        static_cast<int64_t>(FLAGS_bs) * std::max(dp_world_size, 1);
    train_dataset =
        std::make_shared<SyntheticCifarDataset>(global_batch * steps);
  } else {
    train_dataset = std::make_shared<Cifar10Dataset>(FLAGS_data, /*train=*/true,
                                                     FLAGS_seed);
    if (!FLAGS_test_data.empty()) {
      test_dataset = std::make_shared<Cifar10Dataset>(FLAGS_test_data,
                                                      /*train=*/false);
    }
  }
  // DistributedDataLoader shards the dataset across data-parallel ranks; with a
  // single rank it is equivalent to the plain DataLoader.
  DistributedDataLoader train_loader(train_dataset, FLAGS_bs, dp_cp_rank,
                                     std::max(dp_world_size, 1));
  std::unique_ptr<DataLoader> test_loader;
  if (test_dataset) {
    if (dp_world_size > 1) {
      test_loader = std::make_unique<DistributedDataLoader>(
          test_dataset, FLAGS_bs, dp_cp_rank, dp_world_size);
    } else {
      test_loader = std::make_unique<DataLoader>(test_dataset, FLAGS_bs);
    }
  }

  auto model = MakeModel(FLAGS_model, device);
  model->To(device);
  if (!FLAGS_weights.empty()) {
    model->LoadStateDict(Checkpoint::LoadStateDictFile(FLAGS_weights));
    LOG(INFO) << "Loaded model weights from " << FLAGS_weights;
  }
  model->Train();

  // Wrap with DDP after all device/dtype conversions so gradient hooks bind to
  // the final parameter tensors. No-op for a single replica.
  if (dp_cp_world_size > 1) {
    DistributedDataParallelConfig ddp_config;
    ddp_config.zero_stage = FLAGS_zero_stage;
    ddp_config.first_bucket_cap_mb =
        static_cast<size_t>(FLAGS_first_bucket_cap_mb);
    ddp_config.normal_bucket_cap_mb = static_cast<size_t>(FLAGS_bucket_cap_mb);
    model = std::make_shared<DistributedDataParallel>(model, rank, ddp_config);
  }

  auto loss_fn = nn::CrossEntropyLoss();
  loss_fn.To(device);
  auto optimizer = std::make_shared<optimizers::SGD>(
      model->Parameters(), FLAGS_lr, FLAGS_momentum, FLAGS_weight_decay);

  // Per-rank optimizer steps in one epoch: the dataset is split across
  // data-parallel ranks, so each rank consumes size / (bs * dp) batches.
  const int64_t denom =
      static_cast<int64_t>(FLAGS_bs) * std::max(dp_world_size, 1);
  const int64_t steps_per_epoch =
      static_cast<int64_t>(train_dataset->Size() / denom);
  const int64_t max_steps =
      FLAGS_steps > 0 ? FLAGS_steps : FLAGS_epochs * steps_per_epoch;

  // Cosine decay from the initial learning rate to zero over the whole run.
  auto scheduler = LRScheduler::Create<lr_schedulers::LambdaLR>(
      optimizer,
      [max_steps](int64_t step) {
        const float t = std::min(
            1.0f, static_cast<float>(step) /
                      static_cast<float>(std::max<int64_t>(max_steps, 1)));
        return 0.5f * (1.0f + std::cos(3.14159265358979323846f * t));
      },
      -1);

  TrainerState state;
  if (!FLAGS_resume.empty()) {
    Checkpoint::Load(FLAGS_resume, *model, optimizer.get(), state,
                     scheduler.get());
    LOG(INFO) << "Resumed from " << FLAGS_resume << " at step "
              << state.global_step << " rng_state=" << state.rng_state;
  } else {
    state.rng_state = FLAGS_seed;
  }
  if (auto *cifar = dynamic_cast<Cifar10Dataset *>(train_dataset.get())) {
    cifar->set_rng_state(state.rng_state);
  }

  int64_t global_step = state.global_step;
  int64_t epoch = steps_per_epoch > 0 ? global_step / steps_per_epoch : 0;
  int64_t skip_batches =
      steps_per_epoch > 0 ? global_step % steps_per_epoch : 0;
  int64_t peak_mem_mb = 0;
  const auto run_start = std::chrono::high_resolution_clock::now();

  for (; epoch < FLAGS_epochs; ++epoch) {
    if (auto *cifar = dynamic_cast<Cifar10Dataset *>(train_dataset.get())) {
      cifar->SetEpoch(static_cast<uint64_t>(epoch));
    }
    model->Train();
    const float epoch_lr = scheduler->learning_rate();
    const auto epoch_start = std::chrono::high_resolution_clock::now();
    double train_loss = 0.0;
    int64_t train_correct = 0;
    int64_t train_metric_seen = 0;
    int64_t train_seen = 0;
    int64_t epoch_steps = 0;

#ifdef USE_CUDA
    constexpr int kAsyncMetricSlots = 2;
    const bool async_metrics = device.type() == Device::DeviceType::kCUDA;
    std::array<AsyncMetricSlot, kAsyncMetricSlots> metric_slots;
    auto *metric_impl = core::GetDeviceGuardImpl(device.type());
    uint64_t next_metric_seq = 0;
    int next_metric_slot = 0;
    if (async_metrics) {
      core::DeviceGuard metric_guard(device);
      for (auto &slot : metric_slots) {
        metric_impl->EventCreateWithFlags(&slot.done,
                                          core::EventFlag::kDisableTiming);
        CHECK_EQ(
            cudaHostAlloc(&slot.loss_host, sizeof(float), cudaHostAllocDefault),
            cudaSuccess);
      }
    }
    auto consume_metric_slot = [&](AsyncMetricSlot &slot) {
      if (!slot.busy) {
        return;
      }
      const auto status = metric_impl->EventSynchronize(slot.done);
      CHECK(status == core::RuntimeStatus::kSuccess)
          << "async metric event wait failed";
      train_loss += static_cast<double>(*slot.loss_host) *
                    static_cast<double>(slot.batch);
      train_correct += HostBatchCorrect(slot.logits_host, slot.labels.data(),
                                        slot.rows, slot.cols);
      train_metric_seen += slot.batch;
      slot.busy = false;
    };
    auto drain_metric_slots = [&]() {
      while (true) {
        int oldest = -1;
        for (int i = 0; i < kAsyncMetricSlots; ++i) {
          if (metric_slots[i].busy &&
              (oldest < 0 || metric_slots[i].seq < metric_slots[oldest].seq)) {
            oldest = i;
          }
        }
        if (oldest < 0) {
          break;
        }
        consume_metric_slot(metric_slots[oldest]);
      }
    };
    auto enqueue_metric_slot = [&](const std::shared_ptr<Tensor> &loss_tensor,
                                   const std::shared_ptr<Tensor> &logits_tensor,
                                   const std::shared_ptr<Tensor> &label_tensor,
                                   int64_t batch) {
      auto &slot = metric_slots[next_metric_slot];
      next_metric_slot = (next_metric_slot + 1) % kAsyncMetricSlots;
      if (slot.busy) {
        consume_metric_slot(slot);
      }
      Tensor fp32_logits = logits_tensor->To(DataType::kFLOAT32);
      const int64_t rows = batch;
      const int64_t cols = fp32_logits.Dims().back();
      CHECK_EQ(static_cast<int64_t>(fp32_logits.NumElements()), rows * cols);
      const size_t bytes = fp32_logits.SizeInBytes();
      if (slot.logits_capacity < bytes) {
        if (slot.logits_host != nullptr) {
          CHECK_EQ(cudaFreeHost(slot.logits_host), cudaSuccess);
          slot.logits_host = nullptr;
          slot.logits_capacity = 0;
        }
        CHECK_EQ(cudaHostAlloc(&slot.logits_host, bytes, cudaHostAllocDefault),
                 cudaSuccess);
        slot.logits_capacity = bytes;
      }
      CHECK_EQ(static_cast<int>(label_tensor->Dtype()),
               static_cast<int>(DataType::kINT64));
      slot.labels.resize(static_cast<size_t>(rows));
      std::memcpy(slot.labels.data(), label_tensor->DataPtr(),
                  static_cast<size_t>(rows) * sizeof(int64_t));
      CHECK_EQ(static_cast<int>(loss_tensor->Dtype()),
               static_cast<int>(DataType::kFLOAT32));
      core::DeviceGuard metric_guard(device);
      auto *stream = metric_impl->GetStream(device);
      metric_impl->MemcpyAsync(slot.loss_host, loss_tensor->DataPtr(),
                               sizeof(float), core::MemcpyKind::kD2H, stream);
      metric_impl->MemcpyAsync(slot.logits_host, fp32_logits.DataPtr(), bytes,
                               core::MemcpyKind::kD2H, stream);
      metric_impl->EventRecord(slot.done, stream);
      slot.rows = rows;
      slot.cols = cols;
      slot.batch = batch;
      slot.seq = next_metric_seq++;
      slot.busy = true;
    };
#endif

    BatchPrefetcher prefetcher(train_loader, static_cast<size_t>(skip_batches));
    skip_batches = 0;
    BatchPrefetcher::Batch batch_pair;
    while (prefetcher.Next(&batch_pair)) {
      const auto &image = batch_pair.first;
      const auto &label = batch_pair.second;
      const int64_t batch = image->Dims()[0];
      auto image_device = std::make_shared<Tensor>(image->To(device));
      auto label_device = std::make_shared<Tensor>(label->To(device));
      auto x = image_device->View({batch, 3, 32, 32});
      auto y = label_device->View({batch});

      optimizer->ZeroGrad();
      std::shared_ptr<Tensor> logits;
      std::shared_ptr<Tensor> loss;
      if (FLAGS_amp == "none") {
        logits = model->Forward({x})[0];
        loss = loss_fn.Forward({logits, y})[0];
      } else {
        AutocastGuard autocast(device.type(), AmpDtype());
        logits = model->Forward({x})[0];
        loss = loss_fn.Forward({logits, y})[0];
      }
      (LossScale() == 1.0f ? loss : loss->Mul(LossScale()))->Backward();
      // Flush DDP gradient synchronization (bucketed reduce / deferred sync)
      // before the optimizer consumes the gradients. No-op without DDP.
      FinalizeModelGrads({model});
      if (LossScale() != 1.0f) {
        autograd::NoGradGuard no_grad;
        for (const auto &parameter : model->Parameters()) {
          if (auto grad = parameter->grad()) {
            parameter->set_grad(grad->Mul(1.0f / LossScale()));
          }
        }
      }
      const float used_lr = scheduler->learning_rate();
      optimizer->Step();
      scheduler->Step();

      train_seen += batch;
      ++global_step;
      ++epoch_steps;

      const bool collect_train_metrics = FLAGS_log_every <= 0 ||
                                         global_step % FLAGS_log_every == 0 ||
                                         global_step >= max_steps;
      if (collect_train_metrics) {
#ifdef USE_CUDA
        if (async_metrics) {
          enqueue_metric_slot(loss, logits, label, batch);
        } else
#endif
        {
          train_loss += static_cast<double>(ScalarValue(loss)) * batch;
          auto fp32_logits = logits->To(DataType::kFLOAT32).To(Device());
          train_correct += BatchCorrect(fp32_logits, label);
          train_metric_seen += batch;
        }
      }

      if (FLAGS_log_every > 0 && global_step % FLAGS_log_every == 0) {
#ifdef USE_CUDA
        if (async_metrics) {
          drain_metric_slots();
        }
#endif
        std::printf(
            "rank %d epoch %lld step %lld/%lld sampled_loss %.4f "
            "sampled_acc %.4f lr %.6f\n",
            rank.GlobalRank(), static_cast<long long>(epoch + 1),
            static_cast<long long>(global_step),
            static_cast<long long>(max_steps),
            train_loss / std::max<int64_t>(train_metric_seen, 1),
            static_cast<double>(train_correct) /
                std::max<int64_t>(train_metric_seen, 1),
            static_cast<double>(used_lr));
        std::fflush(stdout);
      }
      if (global_step >= max_steps) {
        break;
      }
    }

#ifdef USE_CUDA
    if (async_metrics) {
      drain_metric_slots();
      core::DeviceGuard metric_guard(device);
      for (auto &slot : metric_slots) {
        if (slot.done != nullptr) {
          metric_impl->EventDestroy(slot.done);
        }
        if (slot.logits_host != nullptr) {
          CHECK_EQ(cudaFreeHost(slot.logits_host), cudaSuccess);
        }
        if (slot.loss_host != nullptr) {
          CHECK_EQ(cudaFreeHost(slot.loss_host), cudaSuccess);
        }
      }
    }
#endif
    const auto epoch_end = std::chrono::high_resolution_clock::now();
    const double epoch_seconds =
        std::chrono::duration<double>(epoch_end - epoch_start).count();
    peak_mem_mb = std::max(peak_mem_mb, UsedDeviceMemoryMb());

    EvalResult eval;
    const bool do_eval =
        test_loader && (epoch + 1) % std::max(FLAGS_eval_every, 1) == 0;
    double eval_ms = 0.0;
    if (do_eval) {
      const auto eval_start = std::chrono::high_resolution_clock::now();
      eval = AggregateEval(Evaluate(*model, loss_fn, *test_loader, device),
                           dp_cp_pg, device);
      eval_ms = std::chrono::duration<double>(
                    std::chrono::high_resolution_clock::now() - eval_start)
                    .count() *
                1e3;
    }

    // Only the last rank prints to avoid duplicated logs; metrics are already
    // aggregated so every rank holds the same values.
    if (rank.IsLastRank()) {
      std::printf(
          "epoch %lld/%d sampled_train_loss %.4f sampled_train_acc %.4f",
          static_cast<long long>(epoch + 1), FLAGS_epochs,
          train_loss / std::max<int64_t>(train_metric_seen, 1),
          static_cast<double>(train_correct) /
              std::max<int64_t>(train_metric_seen, 1));
      if (do_eval) {
        std::printf(" test_loss %.4f test_acc %.4f",
                    eval.loss_sum / std::max<int64_t>(eval.samples, 1),
                    static_cast<double>(eval.correct) /
                        std::max<int64_t>(eval.samples, 1));
      }
      std::printf(
          " lr %.6f throughput %.1f img/s epoch_time %.2fs step_ms %.2f "
          "eval_ms %.1f peak_mem %lld MB\n",
          static_cast<double>(epoch_lr),
          train_seen / std::max(epoch_seconds, 1e-9), epoch_seconds,
          epoch_seconds * 1e3 / std::max<int64_t>(epoch_steps, 1), eval_ms,
          static_cast<long long>(peak_mem_mb));
      std::fflush(stdout);
    }

    state.global_step = global_step;
    state.consumed_train_samples += train_seen;
    if (auto *cifar = dynamic_cast<Cifar10Dataset *>(train_dataset.get())) {
      state.rng_state = cifar->rng_state();
    }
    // All ranks call Save collectively; the checkpoint writer (DP rank 0)
    // persists a rank subdir and rank 0 finalizes metadata.
    if (!FLAGS_save.empty()) {
      Checkpoint::Save(FLAGS_save, *model, optimizer.get(), state,
                       scheduler.get());
      if (rank.IsLastRank()) {
        std::printf("saved checkpoint to %s\n", FLAGS_save.c_str());
      }
    }
    if (global_step >= max_steps) {
      break;
    }
  }

  const auto run_end = std::chrono::high_resolution_clock::now();
  const double total_seconds =
      std::chrono::duration<double>(run_end - run_start).count();
  if (rank.IsLastRank()) {
    std::printf("final step %lld time %.2fs throughput %.1f img/s\n",
                static_cast<long long>(global_step), total_seconds,
                static_cast<double>(state.consumed_train_samples) /
                    std::max(total_seconds, 1e-9));
  }
}

}  // namespace

int main(int argc, char *argv[]) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging(argv[0]);

  nn::parallel::ModelParallelConfig parallel_config;
  nn::parallel::global::InitAllEnv(FLAGS_nthread_per_process, parallel_config);

  if (FLAGS_nthread_per_process > 1) {
    std::vector<std::thread> threads;
    threads.reserve(FLAGS_nthread_per_process);
    for (int idx = 0; idx < FLAGS_nthread_per_process; ++idx) {
      nn::parallel::Rank rank(nn::parallel::global::GetGlobalProcRank(), idx,
                              nn::parallel::global::GetNprocPerNode(),
                              FLAGS_nthread_per_process);
      threads.emplace_back(Train, rank);
    }
    for (auto &thread : threads) {
      thread.join();
    }
  } else {
    nn::parallel::Rank rank(nn::parallel::global::GetGlobalProcRank(), 0,
                            nn::parallel::global::GetNprocPerNode(),
                            FLAGS_nthread_per_process);
    Train(rank);
  }

  gflags::ShutDownCommandLineFlags();
  google::ShutdownGoogleLogging();
  return 0;
}
