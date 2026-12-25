#include <stddef.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <compare>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel_config.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/rank.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/data.h"
#include "example/cifar10/models.h"

DEFINE_string(dataset, "", "Directory containing the CIFAR-10 binary batches");
DEFINE_string(spec, "example/cifar10/models.csv",
              "Shared CIFAR architecture spec");
DEFINE_string(model, "resnet18", "resnet18 or mobilenet_v2");
DEFINE_string(device, "cpu", "cpu or cuda");
DEFINE_string(weights, "", "Initial InfiniTrain StateDict .bin");
DEFINE_string(resume, "", "Complete step checkpoint directory to restore");
DEFINE_string(
    output, "",
    "New run directory for checkpoints, logs and optional diagnostics");
DEFINE_int32(epochs, 20, "Total scheduled training epochs");
DEFINE_int32(batch_size, 128, "Global batch size across all ranks");
DEFINE_uint64(seed, 42, "Shuffle, augmentation and initialization seed");
DEFINE_double(lr, 0.1, "Initial learning rate for per-step cosine decay");
DEFINE_bool(augment, true, "Zero pad by four, crop and randomly flip");
DEFINE_int32(limit_train, 0,
             "Use only the first N training records (0 uses all)");
DEFINE_int32(limit_test, 0, "Use only the first N test records (0 uses all)");
DEFINE_int32(save_every, 0,
             "Additional checkpoint interval in optimizer steps; always save "
             "at epoch end if output is set");
DEFINE_int32(log_every, 25, "Training progress interval in steps");
DEFINE_int64(stop_after_step, 0,
             "Exit and checkpoint after this global optimizer step");
DEFINE_bool(sample_log, false, "Log per-rank training sample indices to disk");
DEFINE_bool(dump_gradients, false,
            "Write first post-allreduce gradient StateDict per rank");
DEFINE_bool(replicate_batch, false,
            "Diagnostic: replay rank zero's local slice on each rank");
DEFINE_bool(freeze_bn, false,
            "Use eval batch normalization during gradient diagnostics");
DEFINE_bool(
    audit_resume, false,
    "Trace each rank's steps and export states at reload and early stop");
DEFINE_int32(benchmark_steps, 0,
             "Measure this many resident training steps and exit");
DEFINE_int32(warmup_steps, 20, "Untimed resident benchmark steps");

namespace {
using namespace infini_train;
namespace parallel = nn::parallel;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using TP = std::shared_ptr<Tensor>;
using State = std::unordered_map<std::string, TP>;
using Reduce = parallel::comm::ReduceOpType;
double Seconds(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

std::vector<float> ReduceValues(const parallel::ProcessGroup *pg, Device device,
                                const std::vector<float> &values, Reduce op) {
  if (!pg) return values;
  auto t = std::make_shared<Tensor>(
      values.data(), std::vector<int64_t>{static_cast<int64_t>(values.size())},
      DataType::kFLOAT32, device);
  pg->AllReduce(t, op);
  auto host = t->To(Device());
  const auto *data = static_cast<const float *>(host.DataPtr());
  return {data, data + values.size()};
}

std::vector<TP> OrderedBuffers(const std::shared_ptr<nn::Module> &model) {
  std::vector<std::pair<std::string, TP>> buffers;
  for (const auto &[key, tensor] : model->StateDict()) {
    if (!tensor->requires_grad()) buffers.emplace_back(key, tensor);
  }
  std::sort(buffers.begin(), buffers.end(),
            [](const auto &a, const auto &b) { return a.first < b.first; });
  std::vector<TP> ordered;
  for (const auto &[key, tensor] : buffers) ordered.push_back(tensor);
  return ordered;
}

size_t Limit(size_t size, int limit) {
  return limit ? std::min(size, static_cast<size_t>(limit)) : size;
}

void Run() {
  if (FLAGS_dataset.empty() || FLAGS_epochs < 1 || FLAGS_batch_size < 1 ||
      FLAGS_lr <= 0 || FLAGS_limit_train < 0 || FLAGS_limit_test < 0 ||
      FLAGS_log_every < 1 || FLAGS_save_every < 0 ||
      FLAGS_stop_after_step < 0 || FLAGS_benchmark_steps < 0 ||
      FLAGS_warmup_steps < 0 ||
      (FLAGS_device != "cpu" && FLAGS_device != "cuda") ||
      (!FLAGS_weights.empty() && !FLAGS_resume.empty()))
    throw std::invalid_argument("Invalid CIFAR run options. See --help.");
  if ((FLAGS_dump_gradients || FLAGS_sample_log || FLAGS_audit_resume ||
       FLAGS_save_every > 0 || FLAGS_stop_after_step > 0) &&
      FLAGS_output.empty())
    throw std::invalid_argument(
        "Saving diagnostics or stopping early requires --output");
  parallel::global::InitAllEnv(1);
  const parallel::Rank rank(parallel::global::GetGlobalProcRank(), 0,
                            parallel::global::GetNprocPerNode(), 1);
  const int r = rank.GlobalRank(), world = parallel::global::GetWorldSize();
  parallel::global::thread_global_rank = r;
  if (world > 1 && FLAGS_device != "cuda")
    throw std::invalid_argument("DDP requires CUDA/NCCL");
  Device device = FLAGS_device == "cpu"
                      ? Device()
                      : Device(Device::DeviceType::kCUDA,
                               parallel::global::GetDeviceIndex(0));
  core::DeviceGuard guard(device);
  const parallel::ProcessGroup *pg =
      world > 1 ? parallel::ProcessGroupFactory::Instance(device.type())
                      ->GetDefaultProcessGroup()
                : nullptr;
  const auto root = fs::path(FLAGS_output);
  if (!root.empty()) fs::create_directories(root);
  cifar10::BinaryDataset train(FLAGS_dataset, true), test(FLAGS_dataset, false);
  const size_t n = Limit(train.Size(), FLAGS_limit_train),
               nt = Limit(test.Size(), FLAGS_limit_test);
  if (n % world || nt % world || FLAGS_batch_size % world)
    throw std::invalid_argument(
        "Global batch and split sizes must divide evenly over ranks");
  auto model = cifar10::MakeModel(FLAGS_model, FLAGS_spec, FLAGS_seed);
  if (!FLAGS_weights.empty())
    model->LoadStateDict(Checkpoint::LoadStateDictFile(FLAGS_weights));
  model->To(device);
  auto optimizer = std::make_shared<optimizers::SGD>(model->NamedParameters(),
                                                     FLAGS_lr, 0.9f, 5e-4f);
  auto steps_per_epoch =
      static_cast<int64_t>((n + FLAGS_batch_size - 1) / FLAGS_batch_size);
  auto scheduler = CreateLRScheduler(
      optimizer, {.lr_decay_style = "cosine",
                  .lr = static_cast<float>(FLAGS_lr),
                  .lr_decay_iters = steps_per_epoch * FLAGS_epochs});
  auto criterion = std::make_shared<nn::CrossEntropyLoss>();
  const std::string replay =
      "splitmix64-v1/" + FLAGS_model + "/" + std::to_string(FLAGS_seed) + "/" +
      std::to_string(n) + "/" + std::to_string(FLAGS_batch_size) + "/" +
      std::to_string(world) + "/" + std::to_string(FLAGS_augment) + "/" +
      std::to_string(FLAGS_epochs) + "/" + std::to_string(FLAGS_lr) + "/" +
      std::to_string(FLAGS_freeze_bn) + "/" +
      std::to_string(FLAGS_replicate_batch);
  TrainerState state;
  state.ddp_size = world;
  state.sample_cursor = 0;
  state.rng_state = replay;
  const auto audit_tensors = [&](const std::string &stage) {
    const auto suffix = "-rank-" + std::to_string(r) + ".bin";
    Checkpoint::SaveStateDictFile(root / (stage + suffix), model->StateDict());
    Checkpoint::SaveStateDictFile(root / (stage + "-optimizer" + suffix),
                                  optimizer->StateDict());
  };
  if (!FLAGS_resume.empty()) {
    if (!fs::is_regular_file(fs::path(FLAGS_resume) / "complete"))
      throw std::runtime_error("Incomplete CIFAR checkpoint");
    Checkpoint::Load(FLAGS_resume, *model, optimizer.get(), state,
                     scheduler.get());
    if (FLAGS_audit_resume) audit_tensors("reloaded");
    if (state.rng_state != replay || state.sample_cursor < 0 ||
        static_cast<size_t>(state.sample_cursor) * world > n ||
        state.epoch < 0 || state.epoch > FLAGS_epochs)
      throw std::invalid_argument("Checkpoint and run configuration disagree");
  }
  std::shared_ptr<parallel::DistributedDataParallel> ddp;
  std::shared_ptr<nn::Module> training = model;
  if (pg) {
    ddp = std::make_shared<parallel::DistributedDataParallel>(
        model, rank, parallel::DistributedDataParallelConfig{});
    training = ddp;
  }
  const auto buffers = OrderedBuffers(model);
  auto broadcast_buffers = [&] {
    if (pg && !buffers.empty()) pg->Broadcast(buffers, 0);
  };
  if (FLAGS_benchmark_steps) {
    const auto order = cifar10::EpochOrder(n, FLAGS_seed, 0, false);
    if (n < static_cast<size_t>(FLAGS_batch_size))
      throw std::invalid_argument("Benchmark requires one full global batch");
    const auto ids = cifar10::RankBatch(order, 0, FLAGS_batch_size, r, world);
    auto [image, label] = train.Batch(ids, FLAGS_seed, 0, false);
    auto input = std::make_shared<Tensor>(image->To(device));
    auto target = std::make_shared<Tensor>(label->To(device));
    auto *runtime = core::GetDeviceGuardImpl(device.type());
    auto sync = [&] {
      if (FLAGS_device == "cuda") runtime->SynchronizeDevice(device);
    };
    auto step = [&] {
      optimizer->ZeroGrad(true);
      broadcast_buffers();
      auto logits = (*training)({input})[0];
      (*criterion)({logits, target})[0]->Backward();
      if (ddp) ddp->FinishGradSync();
      optimizer->Step();
    };
    for (int i = 0; i < FLAGS_warmup_steps; ++i) step();
    sync();
    if (FLAGS_device == "cuda") runtime->ResetMemPoolHighWatermarks(device);
    std::vector<float> times;
    for (int i = 0; i < FLAGS_benchmark_steps; ++i) {
      auto start = Clock::now();
      step();
      sync();
      times.push_back(Seconds(start));
    }
    times = ReduceValues(pg, device, times, Reduce::kMax);
    float peak =
        FLAGS_device == "cuda" ? runtime->GetMemPoolPeakMB(device).first : 0;
    peak = ReduceValues(pg, device, {peak}, Reduce::kMax)[0];
    if (r == 0) {
      double total = 0;
      for (float t : times) total += t;
      std::sort(times.begin(), times.end());
      size_t p95 = (times.size() * 95 + 99) / 100 - 1;
      auto middle =
          (times[(times.size() - 1) / 2] + times[times.size() / 2]) / 2;
      std::cout << "{\"scope\":\"resident_training_step\",\"model\":\""
                << FLAGS_model << "\",\"device\":\"" << FLAGS_device
                << "\",\"global_batch\":" << FLAGS_batch_size
                << ",\"world\":" << world << ",\"steps\":" << times.size()
                << ",\"warmup\":" << FLAGS_warmup_steps
                << ",\"median_ms\":" << 1000 * middle
                << ",\"p95_ms\":" << 1000 * times[p95] << ",\"samples_per_s\":"
                << FLAGS_batch_size * times.size() / total
                << ",\"peak_gpu_used_mib\":"
                << (FLAGS_device == "cuda" ? std::to_string(peak) : "null")
                << "}" << std::endl;
    }
    return;
  }
  std::ofstream indices;
  std::ofstream audit_steps;
  if (FLAGS_audit_resume) {
    audit_steps.open(root / ("steps-rank-" + std::to_string(r) + ".tsv"));
    if (!audit_steps) throw std::runtime_error("Cannot open rank step audit");
    audit_steps << std::setprecision(std::numeric_limits<float>::max_digits10);
  }
  if (FLAGS_sample_log) {
    indices.open(root / ("samples-rank-" + std::to_string(r) + ".tsv"),
                 std::ios::app);
    if (!indices) throw std::runtime_error("Cannot open sample log");
  }
  auto progress_file = [r](const fs::path &folder) {
    return folder / ("epoch-progress-rank-" + std::to_string(r) + ".txt");
  };
  auto save = [&](double loss_sum, double elapsed, int steps) {
    if (root.empty()) return;
    broadcast_buffers();
    auto dst = root / ("step-" + std::to_string(state.global_step));
    if (fs::exists(dst / "complete"))
      throw std::runtime_error("Refusing to overwrite completed checkpoint " +
                               dst.string());
    if (state.sample_cursor > 0) {
      fs::create_directories(dst);
      std::ofstream progress(progress_file(dst));
      progress << std::setprecision(std::numeric_limits<double>::max_digits10)
               << loss_sum << ' ' << elapsed << ' ' << steps << '\n';
      progress.close();
      if (!progress) throw std::runtime_error("Cannot save epoch metrics");
    }
    Checkpoint::Save(dst, *model, optimizer.get(), state, scheduler.get());
    if (r == 0) {
      std::ofstream marker(dst / "complete");
      if (!(marker << state.global_step << '\n'))
        throw std::runtime_error("Cannot publish checkpoint marker");
    }
  };
  if (FLAGS_stop_after_step && state.global_step >= FLAGS_stop_after_step)
    return;
  bool dumped = false;
  for (int epoch = state.epoch; epoch < FLAGS_epochs; ++epoch) {
    auto order = cifar10::EpochOrder(n, FLAGS_seed, epoch, true);
    model->Train(!FLAGS_freeze_bn);
    double train_loss = 0;
    size_t seen = state.sample_cursor;
    double prior_seconds = 0;
    auto begin = Clock::now();
    auto steps = 0;
    if (seen) {
      std::ifstream progress(progress_file(FLAGS_resume));
      if (!(progress >> train_loss >> prior_seconds >> steps) || steps < 1 ||
          prior_seconds < 0)
        throw std::runtime_error("Missing or invalid checkpoint epoch metrics");
    }
    for (size_t pos = state.sample_cursor * world; pos < n;
         pos += FLAGS_batch_size) {
      auto ids = cifar10::RankBatch(order, pos, FLAGS_batch_size, r, world);
      if (FLAGS_replicate_batch)
        std::copy_n(order.begin() + pos, ids.size(), ids.begin());
      if (FLAGS_sample_log)
        for (auto id : ids)
          indices << epoch << '\t' << state.global_step << '\t' << id << '\n';
      auto [x, y] = train.Batch(ids, FLAGS_seed, epoch, FLAGS_augment);
      auto input = std::make_shared<Tensor>(x->To(device));
      auto target = std::make_shared<Tensor>(y->To(device));
      optimizer->ZeroGrad(true);
      broadcast_buffers();
      auto logits = (*training)({input})[0];
      auto loss = (*criterion)({logits, target})[0];
      loss->Backward();
      if (ddp) ddp->FinishGradSync();
      if (FLAGS_dump_gradients && !dumped) {
        State grads;
        for (const auto &[name, p] : model->NamedParameters())
          grads.emplace(name, p->grad());
        Checkpoint::SaveStateDictFile(
            root / ("gradient-rank-" + std::to_string(r) + ".bin"), grads);
        dumped = true;
      }
      const float lr = optimizer->learning_rate();
      optimizer->Step();
      scheduler->Step();
      auto host_loss = loss->To(Device());
      const float current_loss = *static_cast<float *>(host_loss.DataPtr());
      train_loss += current_loss * ids.size();
      seen += ids.size();
      ++steps;
      ++state.global_step;
      state.consumed_train_samples += ids.size() * world;
      state.sample_cursor += ids.size();
      if (r == 0 &&
          (state.global_step == 1 || state.global_step % FLAGS_log_every == 0))
        std::cout << std::setprecision(9) << "epoch=" << epoch + 1
                  << " step=" << state.global_step << " lr=" << lr
                  << " local_train_loss=" << current_loss << std::endl;
      const bool stop = FLAGS_stop_after_step > 0 &&
                        state.global_step >= FLAGS_stop_after_step;
      if (FLAGS_audit_resume) {
        audit_steps << state.global_step << '\t' << lr << '\t' << current_loss
                    << '\n';
        if (!audit_steps)
          throw std::runtime_error("Cannot write rank step audit");
        if (stop) audit_tensors("stopped");
      }
      if (pos + FLAGS_batch_size < n &&
          (stop ||
           (FLAGS_save_every && state.global_step % FLAGS_save_every == 0)))
        save(train_loss, prior_seconds + Seconds(begin), steps);
      if (stop && pos + FLAGS_batch_size < n) return;
    }
    auto *runtime = core::GetDeviceGuardImpl(device.type());
    if (FLAGS_device == "cuda") runtime->SynchronizeDevice(device);
    auto seconds = ReduceValues(
        pg, device, {static_cast<float>(prior_seconds + Seconds(begin))},
        Reduce::kMax)[0];
    model->Eval();
    broadcast_buffers();
    auto eval_order = cifar10::EpochOrder(nt, FLAGS_seed, epoch, false);
    double eval_loss = 0;
    size_t correct = 0;
    {
      autograd::NoGradGuard no_grad;
      for (size_t pos = 0; pos < nt; pos += FLAGS_batch_size) {
        auto ids =
            cifar10::RankBatch(eval_order, pos, FLAGS_batch_size, r, world);
        auto [x, y] = test.Batch(ids, FLAGS_seed, epoch, false);
        auto input = std::make_shared<Tensor>(x->To(device)),
             target = std::make_shared<Tensor>(y->To(device));
        auto logits = (*model)({input})[0];
        auto loss = (*criterion)({logits, target})[0]->To(Device());
        eval_loss += *static_cast<float *>(loss.DataPtr()) * ids.size();
        auto cpu = logits->To(Device());
        const auto *label = static_cast<const int64_t *>(y->DataPtr());
        auto *out = static_cast<float *>(cpu.DataPtr());
        for (size_t i = 0; i < ids.size(); ++i, out += 10)
          correct += std::max_element(out, out + 10) - out == label[i];
      }
    }
    auto sums = ReduceValues(
        pg, device,
        {static_cast<float>(train_loss), static_cast<float>(seen),
         static_cast<float>(eval_loss), static_cast<float>(correct)},
        Reduce::kSum);
    if (!std::isfinite(sums[0]) || !std::isfinite(sums[2]))
      throw std::runtime_error(
          "CIFAR training or evaluation loss is non-finite");
    auto peak =
        FLAGS_device == "cuda"
            ? static_cast<float>(runtime->GetMemPoolPeakMB(device).first)
            : 0.f;
    peak = ReduceValues(pg, device, {peak}, Reduce::kMax)[0];
    std::ostringstream summary;
    summary << std::setprecision(8) << "{\"model\":\"" << FLAGS_model
            << "\",\"device\":\"" << FLAGS_device
            << "\",\"epoch\":" << epoch + 1 << ",\"step\":" << state.global_step
            << ",\"lr\":" << optimizer->learning_rate()
            << ",\"train_loss\":" << sums[0] / sums[1]
            << ",\"test_loss\":" << sums[2] / nt
            << ",\"test_accuracy\":" << sums[3] / nt
            << ",\"test_samples\":" << nt
            << ",\"measured_train_samples\":" << sums[1]
            << ",\"training_seconds\":" << seconds
            << ",\"mean_step_ms\":" << seconds * 1000 / steps
            << ",\"samples_per_s\":" << sums[1] / seconds
            << ",\"peak_gpu_used_mib\":"
            << (FLAGS_device == "cuda" ? std::to_string(peak) : "null") << "}";
    if (r == 0) {
      std::cout << summary.str() << std::endl;
      if (!root.empty()) {
        std::ofstream log(root / "epochs.jsonl", std::ios::app);
        if (!(log << summary.str() << '\n'))
          throw std::runtime_error("Cannot write epoch metrics");
      }
    }
    state.epoch = epoch + 1;
    state.sample_cursor = 0;
    save(0, 0, 0);
    if (FLAGS_stop_after_step && state.global_step >= FLAGS_stop_after_step)
      return;
  }
}
}  // namespace

int main(int argc, char **argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging(argv[0]);
  try {
    Run();
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
  return 0;
}
