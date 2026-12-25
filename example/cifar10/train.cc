// CIFAR-10 training with ResNet-18 on InfiniTrain.
// Usage: ./cifar10_train --data_dir /data/cifar10_data --epochs 20 --bs 128
// --lr 0.1 --device cpu
// DDP: ./build/infini_run --nnodes=1 --nproc_per_node=2 \
//   ./build/cifar10_train --device cuda --bs 128 \
//   --data_dir /data/cifar10_data
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "gflags/gflags.h"
#include "glog/flags.h"
#include "glog/logging.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/checkpoint/checkpoint_manager.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/transformer/transformer_config.h"
#include "infini_train/include/nn/parallel/comm.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel_config.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/rank.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/nn/parallel/utils.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/cosine_schedule.h"
#include "example/cifar10/resnet18.h"
#include "example/cifar10/rng_state.h"

DEFINE_string(data_dir, "/data/cifar10_data", "cifar10 data dir");
DEFINE_int32(bs, 128, "batch size");
DEFINE_int32(epochs, 20, "num epochs");
DEFINE_double(lr, 0.1, "initial learning rate");
DEFINE_string(device, "cpu", "device (cpu/cuda)");
DEFINE_int32(eval_every_epoch, 1, "eval frequency");
DEFINE_string(save, "", "checkpoint root dir (empty disables saving)");
DEFINE_string(resume, "", "checkpoint root dir to resume from");
DEFINE_int32(save_interval_steps, 0,
             "save every N global steps in addition to epoch boundaries");
DEFINE_int32(max_checkpoint_keep, 3, "max iteration dirs to keep");
DEFINE_int32(dump_grad_step, -1,
             "0-based global step to dump post-allreduce grads (DDP only)");
DEFINE_string(dump_grad_dir, "",
              "directory for grad dumps (DDP only, empty disables)");

using namespace infini_train;
namespace nn = infini_train::nn;

// CIFAR-10 normalization (standard constants)
static const float kMean[3] = {0.4914f, 0.4822f, 0.4465f};
static const float kStd[3] = {0.2470f, 0.2435f, 0.2616f};

// ---------------------------------------------------------------------------
// CIFAR-10 dataset: loads raw .bin into memory
// ---------------------------------------------------------------------------
struct CIFAR10Dataset {
  int N;  // num samples
  int C = 3, H = 32, W = 32;
  std::vector<float> images;  // NCHW float32 [0,255]
  std::vector<int64_t> labels;

  void load(const std::string &dir, bool train) {
    std::string ip = dir + "/" + (train ? "train" : "test") + "_images.bin";
    std::string lp = dir + "/" + (train ? "train" : "test") + "_labels.bin";
    std::ifstream fi(ip, std::ios::binary);
    CHECK(fi) << "cannot open " << ip;
    fi.seekg(0, std::ios::end);
    size_t sz = fi.tellg();
    fi.seekg(0, std::ios::beg);
    N = sz / (C * H * W * sizeof(float));
    images.resize(sz / sizeof(float));
    fi.read(reinterpret_cast<char *>(images.data()), sz);
    std::ifstream fl(lp, std::ios::binary);
    CHECK(fl) << "cannot open " << lp;
    fl.seekg(0, std::ios::end);
    size_t lsz = fl.tellg();
    fl.seekg(0, std::ios::beg);
    labels.resize(lsz / sizeof(int64_t));
    fl.read(reinterpret_cast<char *>(labels.data()), lsz);
    CHECK_EQ(labels.size(), N);
    LOG(INFO) << "loaded " << (train ? "train" : "test") << ": " << N
              << " samples";
  }

  // Build a batch tensor with augmentation (train) or plain normalize (eval)
  std::shared_ptr<Tensor> get_batch(const std::vector<int> &indices,
                                    bool augment, std::mt19937 &rng) {
    const int B = indices.size();
    auto tensor = std::make_shared<Tensor>(std::vector<int64_t>{B, C, H, W},
                                           DataType::kFLOAT32, Device());
    float *data = static_cast<float *>(tensor->DataPtr());
    std::uniform_real_distribution<float> flip(0.0f, 1.0f);
    for (int b = 0; b < B; ++b) {
      const int idx = indices[b];
      const float *src = &images[idx * C * H * W];
      // random crop with padding 4
      int ph = 0, pw = 0;
      if (augment) {
        ph = 4;
        pw = 4;
      }
      // padded buffer (H+2*ph, W+2*pw), init with reflection or zero
      int Hp = H + 2 * ph, Wp = W + 2 * pw;
      std::vector<float> pad(C * Hp * Wp, 0.0f);
      for (int c = 0; c < C; ++c)
        for (int h = 0; h < H; ++h)
          std::memcpy(&pad[(c * Hp + h + ph) * Wp + pw], &src[(c * H + h) * W],
                      W * sizeof(float));
      // random crop offset
      int oh = 0, ow = 0;
      if (augment) {
        std::uniform_int_distribution<int> d(0, 2 * ph);
        oh = d(rng);
        ow = d(rng);
      }
      // random horizontal flip
      bool do_flip = augment && (flip(rng) < 0.5f);
      for (int c = 0; c < C; ++c) {
        for (int h = 0; h < H; ++h) {
          for (int w = 0; w < W; ++w) {
            int sh = h + oh, sw = w + ow;
            float v = pad[(c * Hp + sh) * Wp + sw];
            if (do_flip) v = pad[(c * Hp + sh) * Wp + (Wp - 1 - sw)];
            // normalize
            v = (v / 255.0f - kMean[c]) / kStd[c];
            data[((b * C + c) * H + h) * W + w] = v;
          }
        }
      }
    }
    return tensor;
  }

  std::shared_ptr<Tensor> get_labels(const std::vector<int> &indices) {
    const int B = indices.size();
    auto tensor = std::make_shared<Tensor>(std::vector<int64_t>{B},
                                           DataType::kINT64, Device());
    int64_t *data = static_cast<int64_t *>(tensor->DataPtr());
    for (int b = 0; b < B; ++b) data[b] = labels[indices[b]];
    return tensor;
  }
};

// Minimal post-allreduce gradient export for DDP acceptance checks. Writes
// [uint32 name_len][name][uint64 numel][float32 data] for each parameter.
void DumpGrads(const std::string &dir, int global_rank,
               const std::shared_ptr<nn::Module> &model,
               const Device &cpu_device) {
  const auto path = std::filesystem::path(dir) /
                    ("grad_rank_" + std::to_string(global_rank) + ".bin");
  std::filesystem::create_directories(dir);
  std::ofstream ofs(path, std::ios::binary);
  CHECK(ofs.is_open()) << "Cannot open grad dump: " << path;
  uint32_t count = 0;
  for (const auto &[name, param] : model->NamedParameters()) {
    const auto grad = param->grad();
    CHECK(grad) << "Missing grad for " << name;
    CHECK(grad->Dtype() == DataType::kFLOAT32);
    auto grad_cpu = grad->To(cpu_device);
    const uint32_t name_len = static_cast<uint32_t>(name.size());
    const uint64_t numel = static_cast<uint64_t>(grad_cpu.NumElements());
    ofs.write(reinterpret_cast<const char *>(&name_len), sizeof(name_len));
    ofs.write(name.data(), name_len);
    ofs.write(reinterpret_cast<const char *>(&numel), sizeof(numel));
    ofs.write(static_cast<const char *>(grad_cpu.DataPtr()),
              numel * sizeof(float));
    ++count;
  }
  LOG(INFO) << "grad dump: " << path << " tensors=" << count;
}

// The cosine schedule now lives in cosine_schedule.h as a framework
// LambdaLR, whose StateDict() is saved into lr_scheduler.ckpt.

int main(int argc, char **argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  FLAGS_logtostderr = true;
  google::InitGoogleLogging(argv[0]);

  // GlobalEnv reads WORLD_SIZE/RANK/LOCAL_RANK/LOCAL_WORLD_SIZE injected by
  // infini_run; with no env vars this is exactly the old single-process
  // topology (world_size=1, rank=0). Checkpoint::Save consults
  // GetCoordOf(thread_global_rank) and SynchronizeCheckpointRanks().
  nn::parallel::global::InitAllEnv(1);
  nn::parallel::Rank rank(nn::parallel::global::GetGlobalProcRank(), 0,
                          nn::parallel::global::GetNprocPerNode(), 1);
  nn::parallel::global::thread_global_rank = rank.GlobalRank();
  const int world_size = nn::parallel::global::GetWorldSize();
  const int ddp_size = world_size;
  CHECK_GT(FLAGS_bs, 0);
  const int global_bs = FLAGS_bs * ddp_size;

  Device device =
      FLAGS_device == "cpu"
          ? Device()
          : Device(Device::DeviceType::kCUDA,
                   nn::parallel::global::GetDeviceIndex(rank.thread_rank()));
  CHECK(!rank.IsParallel() || !device.IsCPU())
      << "DDP requires --device cuda when WORLD_SIZE > 1";
  Device cpu_device = Device();
  LOG(INFO) << "device: " << FLAGS_device << ", bs=" << FLAGS_bs
            << " epochs=" << FLAGS_epochs << " lr=" << FLAGS_lr;

  // DDP's constructor calls the no-arg ProcessGroupFactory::Instance(), so
  // the backend must be registered before the model is wrapped.
  if (rank.IsParallel()) {
    nn::parallel::ProcessGroupFactory::Instance(device.type());
  }

  // Load data
  CIFAR10Dataset train_set, test_set;
  train_set.load(FLAGS_data_dir, true);
  test_set.load(FLAGS_data_dir, false);

  // Model. Every .To(device) must precede DDP wrapping, otherwise the newly
  // created parameter tensors lose the gradient hooks.
  auto model = std::make_shared<ResNet18>();
  model->To(device);
  model->Train();
  auto loss_fn = nn::CrossEntropyLoss();
  loss_fn.To(device);

  std::shared_ptr<nn::parallel::DistributedDataParallel> ddp = nullptr;
  if (rank.IsParallel()) {
    nn::parallel::DistributedDataParallelConfig ddp_config;
    ddp_config.zero_stage = 0;
    ddp = std::make_shared<nn::parallel::DistributedDataParallel>(model, rank,
                                                                  ddp_config);
    // No parameter broadcast needed: nn::init uses deterministic per-thread
    // generators seeded from rng::kGlobalRNGSeed (init.cc:51), so both ranks
    // build identical parameters/buffers; DDP's reducer averages gradients
    // from the first step and keeps replicas in sync.
  }
  // Train through DDP (installs reducer hooks), eval through the inner
  // module to avoid PrepareForBackward() re-binding under NoGradGuard.
  std::shared_ptr<nn::Module> train_model = model;
  std::shared_ptr<nn::Module> eval_model = model;
  std::shared_ptr<nn::Module> ckpt_model = model;
  if (ddp) {
    train_model = ddp;
    ckpt_model = ddp;
    eval_model = ddp->module();
  }
  auto optimizer = std::make_shared<optimizers::SGD>(
      model->NamedParameters(), FLAGS_lr, 0.9f,
      5e-4f);  // momentum=0.9, weight_decay=5e-4; named -> null-grad log shows
               // param names

  const int steps_per_epoch = (train_set.N + global_bs - 1) / global_bs;
  CHECK_GT(steps_per_epoch, 0);
  LOG(INFO) << "steps per epoch: " << steps_per_epoch;
  if (rank.IsParallel()) {
    LOG(INFO) << "DDP sharding: world_size=" << world_size
              << " ddp_size=" << ddp_size << " global_bs=" << global_bs
              << " steps_per_epoch=" << steps_per_epoch
              << " rank=" << rank.GlobalRank();
  }
  // Single process runs exactly N samples per epoch; a DDP rank pads its
  // FLAGS_bs-sized shard every step, hence steps_per_epoch * FLAGS_bs.
  const double samples_per_rank_per_epoch =
      rank.IsParallel() ? static_cast<double>(steps_per_epoch) * FLAGS_bs
                        : static_cast<double>(train_set.N);

  auto scheduler =
      cifar10::MakeCosineLRScheduler(optimizer, FLAGS_epochs, steps_per_epoch);

  std::mt19937 rng(42);

  // Checkpoint::Load overwrites `state`, and requires the optimizer and the
  // scheduler to exist before resume (checkpoint.cc:322-356).
  TrainerState state;
  nn::TransformerConfig placeholder_config;  // unused: validation is skipped
  const auto resume =
      ResumeFromCheckpoint({.resume_root = FLAGS_resume,
                            .rank = rank,
                            .model = ckpt_model,
                            .optimizer = optimizer,
                            .model_config = placeholder_config,
                            .state = state,
                            .lr_scheduler = scheduler,
                            .skip_model_config_validation = true});
  int64_t global_step = resume.global_step;
  size_t consumed_train_samples = resume.consumed_train_samples;
  const size_t batches_to_skip =
      DataLoaderBatchesToSkip(consumed_train_samples, FLAGS_bs, ddp_size);
  const int start_epoch = static_cast<int>(resume.epoch);
  const int start_step = static_cast<int>(batches_to_skip % steps_per_epoch);
  // A mid-epoch checkpoint restores the RNG already past this epoch's shuffle
  // draws; do not shuffle again on resume (PyTorch DataLoader sampler
  // semantics: save sampler state, restore it instead of reshuffling).
  const bool resume_mid_epoch = start_step > 0;

  std::vector<int> idx(train_set.N);
  if (!FLAGS_resume.empty()) {
    const auto resume_dir = cifar10::ResolveCheckpointDirectory(FLAGS_resume);
    // Read the trainer-side payload after Checkpoint::Load (i.e. after
    // ResumeFromCheckpoint). The latest pointer is published only after these
    // files exist, so a missing/invalid file is an explicit resume failure.
    CHECK(cifar10::LoadRNGState(resume_dir, &rng))
        << "Cannot resume from " << resume_dir
        << ": rng_state.json missing or invalid; refusing to continue with "
           "the initial RNG (seed 42), which breaks the loss curve";
    CHECK(cifar10::LoadShuffleIndices(resume_dir, &idx))
        << "Cannot resume from " << resume_dir
        << ": idx.bin missing or invalid; cannot restore the sample order";
    CHECK_EQ(idx.size(), static_cast<size_t>(train_set.N))
        << "Restored shuffle indices size does not match the training set "
           "size: "
        << resume_dir;
    CHECK_EQ(static_cast<int64_t>(start_epoch) * steps_per_epoch + start_step,
             global_step)
        << "Checkpoint epoch/global_step/consumed_train_samples disagree";
    LOG(INFO) << "resume: epoch=" << start_epoch << " step=" << start_step
              << " global_step=" << global_step
              << " batches_to_skip=" << batches_to_skip;
  }

  // Saves at epoch boundaries or every save_interval_steps global steps.
  // TrainerState::epoch counts fully trained epochs and becomes start_epoch on
  // resume; deriving it from global_step keeps it consistent with
  // DataLoaderBatchesToSkip / start_step, including a mid-epoch save on the
  // last step of an epoch.
  auto save_at = [&]() {
    if (FLAGS_save.empty()) {
      return;
    }
    const int64_t completed_epochs = global_step / steps_per_epoch;
    SaveCheckpoint(
        {.save_dir = FLAGS_save,
         .global_step = global_step,
         .consumed_train_samples = consumed_train_samples,
         .ddp_size = ddp_size,
         .checkpoint_root_dir = FLAGS_save,
         .max_checkpoint_keep =
             static_cast<size_t>(std::max(0, FLAGS_max_checkpoint_keep)),
         .rank = rank,
         .model = *ckpt_model,
         .optimizer = optimizer.get(),
         .lr_scheduler = scheduler.get(),
         .epoch = completed_epochs,
         .skip_vocab_validation = true,
         // Atomic publication: write all payload before publishing the latest
         // pointer; the hook runs inside SaveCheckpoint just before that swap.
         .pre_commit = [&](const std::filesystem::path &iteration_dir) {
           cifar10::SaveRNGState(iteration_dir, rng);
           cifar10::SaveShuffleIndices(iteration_dir, idx);
         }});
  };

  for (int epoch = start_epoch; epoch < FLAGS_epochs; ++epoch) {
    // One shuffle per started epoch reproduces the uninterrupted order. On a
    // mid-epoch resume keep the restored idx.bin and RNG stream untouched.
    if (!resume_mid_epoch || epoch != start_epoch) {
      idx.resize(train_set.N);
      std::iota(idx.begin(), idx.end(), 0);
      std::shuffle(idx.begin(), idx.end(), rng);
    }

    float total_loss = 0.0f;
    int correct = 0;
    auto t0 = std::chrono::high_resolution_clock::now();

    for (int step = (epoch == start_epoch ? start_step : 0);
         step < steps_per_epoch; ++step) {
      // Rank r owns the contiguous slice
      // [step * global_bs + r * FLAGS_bs, +FLAGS_bs) of the shared
      // shuffled order; p % N wraps the tail so every rank always receives
      // exactly FLAGS_bs samples (CE mean equivalence between ranks).
      const int rank_offset =
          rank.IsParallel() ? rank.GlobalRank() * FLAGS_bs : 0;
      const int64_t base = static_cast<int64_t>(step) * global_bs + rank_offset;
      int bs = FLAGS_bs;
      if (!rank.IsParallel()) {
        bs = std::min(FLAGS_bs, train_set.N - step * FLAGS_bs);
      }
      std::vector<int> batch_idx(bs);
      for (int i = 0; i < bs; ++i) {
        batch_idx[i] = idx[static_cast<size_t>((base + i) % train_set.N)];
      }
      if (rank.IsParallel() && step == 0) {
        LOG(INFO) << "[ddp-shard] epoch=" << epoch << " step=0"
                  << " rank=" << rank.GlobalRank() << " base=" << base
                  << " bs=" << bs << " first=" << batch_idx.front()
                  << " last=" << batch_idx.back();
      }
      auto input = train_set.get_batch(batch_idx, true, rng);
      auto label = train_set.get_labels(batch_idx);
      auto input_dev = std::make_shared<Tensor>(input->To(device));
      auto label_dev = std::make_shared<Tensor>(label->To(device));

      optimizer->ZeroGrad();
      auto out = train_model->Forward({input_dev});
      auto loss = loss_fn.Forward({out[0], label_dev});
      loss[0]->Backward();
      if (rank.IsParallel()) {
        nn::parallel::FinalizeModelGrads({ddp});
        if (!FLAGS_dump_grad_dir.empty() &&
            global_step == FLAGS_dump_grad_step) {
          DumpGrads(FLAGS_dump_grad_dir, rank.GlobalRank(), model, cpu_device);
        }
      }

      // One-shot per-epoch diagnostic (no per-step log spam): confirm the
      // backward really populated a grad for every optimizer parameter.
      if (step == 0) {
        const auto named_params = optimizer->NamedParameters();
        int params_with_grad = 0;
        for (const auto &named_param : named_params) {
          if (named_param.second->grad()) {
            ++params_with_grad;
          }
        }
        LOG(INFO) << "[grad-check] epoch " << epoch
                  << " step 0: params with grad=" << params_with_grad << "/"
                  << named_params.size();
      }

      optimizer->Step();
      ++global_step;
      // Logical global batch (D6): the last CIFAR-10 batch may be padded,
      // and DataLoaderBatchesToSkip requires divisibility by global_bs.
      consumed_train_samples += global_bs;
      // Closed-form step for the step just completed (same position as the
      // old inline cosine_lr(epoch, step, ...)); lr applies to the next step.
      scheduler->Step(static_cast<int64_t>(global_step - 1));

      auto loss_cpu = loss[0]->To(cpu_device);
      float loss_val = static_cast<float *>(loss_cpu.DataPtr())[0];
      total_loss += loss_val * bs;

      // train accuracy (copy output to CPU for reading)
      auto out_cpu = out[0]->To(cpu_device);
      const float *logits = static_cast<const float *>(out_cpu.DataPtr());
      for (int b = 0; b < bs; ++b) {
        int pred = 0;
        for (int c = 1; c < 10; ++c)
          if (logits[b * 10 + c] > logits[b * 10 + pred]) pred = c;
        if (pred == train_set.labels[batch_idx[b]]) correct++;
      }

      // The framework LambdaLR owns the cosine lr; StateDict() is persisted
      // in lr_scheduler.ckpt by SaveCheckpoint.
      float lr = optimizer->learning_rate();

      if (step % 50 == 0) {
        LOG(INFO) << "epoch " << epoch << "/" << FLAGS_epochs << " step "
                  << step << "/" << steps_per_epoch << " loss=" << loss_val
                  << " lr=" << lr;
      }

      if (FLAGS_save_interval_steps > 0 &&
          global_step % FLAGS_save_interval_steps == 0) {
        save_at();
      }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();

    double epoch_loss = total_loss / samples_per_rank_per_epoch;
    double epoch_acc = 100.0 * correct / samples_per_rank_per_epoch;
    if (rank.IsParallel()) {
      // One collective per epoch so the printed metrics are global averages
      // (same meaning as the single-process numbers).
      float metrics[2] = {static_cast<float>(epoch_loss),
                          static_cast<float>(epoch_acc)};
      auto metrics_tensor = std::make_shared<Tensor>(
          metrics, std::vector<int64_t>{2}, DataType::kFLOAT32, device);
      nn::parallel::comm::AllReduce(metrics_tensor,
                                    nn::parallel::comm::ReduceOpType::kAvg);
      auto metrics_cpu = metrics_tensor->To(cpu_device);
      const auto *values = static_cast<const float *>(metrics_cpu.DataPtr());
      epoch_loss = values[0];
      epoch_acc = values[1];
    }

    LOG(INFO) << "=== epoch " << epoch << " done ==="
              << " train_loss=" << epoch_loss << " train_acc=" << epoch_acc
              << "%"
              << " time=" << sec << "s";

    // Evaluation
    if ((epoch + 1) % FLAGS_eval_every_epoch == 0 ||
        epoch == FLAGS_epochs - 1) {
      // Evaluation must not build an autograd graph. With grad enabled,
      // Function::Apply wires every leaf parameter to its AccumulateGrad node
      // and increments its dependency counter (function.cc:271-275). Those
      // counters are only drained by a Backward, which eval never runs; the
      // accumulator also survives via the strong-ref cycle
      // Tensor::grad_accumulator_ <-> AccumulateGrad::tensor_. On the next
      // epoch BackwardPartial never reaches its firing condition, so
      // AccumulateGrad::Backward never sets param->grad() -> null grads
      // forever.
      autograd::NoGradGuard no_grad;
      eval_model->Eval();
      int test_correct = 0;
      for (int step = 0; step < (test_set.N + FLAGS_bs - 1) / FLAGS_bs;
           ++step) {
        int bs = std::min(FLAGS_bs, test_set.N - step * FLAGS_bs);
        std::vector<int> batch_idx(bs);
        std::iota(batch_idx.begin(), batch_idx.end(), step * FLAGS_bs);
        auto input = test_set.get_batch(batch_idx, false, rng);
        auto input_dev = std::make_shared<Tensor>(input->To(device));
        auto out = eval_model->Forward({input_dev});
        auto out_cpu = out[0]->To(cpu_device);
        const float *logits = static_cast<const float *>(out_cpu.DataPtr());
        for (int b = 0; b < bs; ++b) {
          int pred = 0;
          for (int c = 1; c < 10; ++c)
            if (logits[b * 10 + c] > logits[b * 10 + pred]) pred = c;
          if (pred == test_set.labels[step * FLAGS_bs + b]) test_correct++;
        }
      }
      LOG(INFO) << "=== test accuracy: " << 100.0 * test_correct / test_set.N
                << "% ===";
      eval_model->Train();
    }

    // Epoch-boundary checkpoint: all state (model + BN buffers + SGD momentum
    // + TrainerState::epoch + lr_scheduler + RNG + idx) is written together
    // before the latest pointer moves.
    save_at();
  }
  return 0;
}
