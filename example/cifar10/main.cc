#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/common/nvtx.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#ifdef USE_CUDA
#include <map>

#include <cuda_runtime.h>

#include "infini_train/include/autocast.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#endif

#include "example/cifar10/dataset.h"
#include "example/cifar10/local_group.h"
#include "example/cifar10/model.h"
#include "example/cifar10/operator_probe.h"

namespace infini_train {
class HookHandle;
}

DEFINE_string(
    mode, "train",
    "train, eval, init, batch, probe, operator, benchmark, or shards");
DEFINE_string(device, "cpu",
              "cpu or cuda; visible GPUs are assigned by local rank");
DEFINE_string(model, "resnet18", "resnet18 or mobilenetv2");
DEFINE_string(data, "data/cifar-10-batches-bin",
              "directory containing CIFAR-10 .bin files");
DEFINE_int32(batch, 128,
             "global training batch or per-rank probe/benchmark batch");
DEFINE_int32(epochs, 20, "total epochs and cosine schedule length");
DEFINE_int32(train_limit, 0, "first N train records; 0 uses all 50000");
DEFINE_int32(test_limit, 0, "first N test records; 0 uses all 10000");
DEFINE_string(split, "train", "batch export split: train or test");
DEFINE_int32(epoch_index, 0, "zero-based epoch for reproducible batch export");
DEFINE_bool(augment, true, "training crop with padding four and random flip");
DEFINE_uint32(seed, 42,
              "initialization, epoch shuffle and sample augmentation");
DEFINE_double(lr, 0.1, "initial learning rate");
DEFINE_double(momentum, 0.9, "SGD momentum");
DEFINE_double(weight_decay, 0.0005, "SGD weight decay");
DEFINE_string(checkpoint, "", "atomic output checkpoint at epoch or stop");
DEFINE_int32(save_every, 0, "also checkpoint every N training steps");
DEFINE_string(resume, "", "training checkpoint to restore");
DEFINE_string(weights, "", "model-only initial state dictionary");
DEFINE_int32(stop_after, 0,
             "stop at this absolute global step; 0 completes training");
DEFINE_string(indices, "", "prefix of per-rank sample-index CSV files");
DEFINE_int32(world, 1, "one or two local processes");
DEFINE_string(input, "",
              "probe or benchmark batch in InfiniTrain state-dict format");
DEFINE_bool(rank_outputs, false,
            "in probe mode also export the state of rank one");
DEFINE_string(
    trace, "",
    "optional per-module activations from the first training probe step");
DEFINE_string(output, "", "output state dictionary for init or probe");
DEFINE_int32(steps, 5, "probe or measured benchmark steps");
DEFINE_int32(warmup, 2, "benchmark warmup steps");
DEFINE_int32(side, 32, "synthetic benchmark input height and width");
DEFINE_bool(
    cuda_graph, true,
    "capture full training step into CUDA Graph with overlapped CPU prep");
DEFINE_string(amp, "fp32", "mixed precision mode on CUDA: fp32, bf16, or fp16");
DEFINE_double(
    loss_scale, 0.0,
    "static loss scale for fp16 AMP (0=auto: 1024 for fp16, 1 for bf16/fp32)");
namespace {
using namespace infini_train;
using namespace cifar10;
using T = std::shared_ptr<Tensor>;
using Model = std::shared_ptr<nn::Module>;
using State = std::unordered_map<std::string, T>;
using Clock = std::chrono::steady_clock;
using Shape = std::vector<int64_t>;
#ifdef USE_CUDA
DataType AmpDtype() {
  if (FLAGS_amp == "fp32") return DataType::kFLOAT32;
  if (FLAGS_amp == "bf16") return DataType::kBFLOAT16;
  if (FLAGS_amp == "fp16") return DataType::kFLOAT16;
  throw std::runtime_error("unknown --amp mode: " + FLAGS_amp);
}
bool UseAmp(const Device &device) {
  return device.IsCUDA() && AmpDtype() != DataType::kFLOAT32;
}
float EffectiveLossScale(const Device &device) {
  if (!UseAmp(device)) return 1.0f;
  if (FLAGS_loss_scale > 0.0) return static_cast<float>(FLAGS_loss_scale);
  return AmpDtype() == DataType::kFLOAT16 ? 128.0f : 1.0f;
}
#endif
double Seconds(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}
double PeakRssMiB() {
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0)
    throw std::runtime_error("getrusage failed");
#ifdef __APPLE__
  return double(usage.ru_maxrss) / (1024 * 1024);
#else
  return double(usage.ru_maxrss) / 1024;
#endif
}
float ScalarValue(const T &t) {
  auto host = t->To(Device());
  return *static_cast<const float *>(host.DataPtr());
}
void Require(bool ok, const std::string &what) {
  if (!ok) throw std::invalid_argument(what);
}

template <class V>
T VectorTensor(const std::vector<V> &v, DataType dtype) {
  auto t = std::make_shared<Tensor>(Shape{int64_t(v.size())}, dtype);
  std::memcpy(t->DataPtr(), v.data(), t->SizeInBytes());
  return t;
}
template <class V>
std::vector<V> ReadVector(const State &s, const std::string &key, size_t n,
                          DataType dtype) {
  auto t = s.at(key);
  Require(t->Dims() == Shape{int64_t(n)} && t->Dtype() == dtype,
          "checkpoint field " + key);
  const auto *a = static_cast<const V *>(t->DataPtr());
  return {a, a + n};
}
void Write(const std::filesystem::path &file, const State &state) {
  Require(!file.empty(), "an output path is required");
  if (file.has_parent_path())
    std::filesystem::create_directories(file.parent_path());
  auto tmp = file;
  tmp += ".tmp." + std::to_string(getpid());
  Checkpoint::SaveStateDictFile(tmp, state);
  std::filesystem::rename(tmp, file);
}
struct Training {
  int epoch = 0, next = 0;
  int64_t step = 0;
  double loss_sum = 0, train_seconds = 0;
};
std::vector<int64_t> Recipe(int train_size, int world) {
  return {1,
          FLAGS_model == "resnet18" ? 18 : 2,
          FLAGS_seed,
          FLAGS_epochs,
          FLAGS_batch,
          train_size,
          FLAGS_augment,
          world};
}
std::vector<float> Hyperparameters() {
  return {float(FLAGS_lr), float(FLAGS_momentum), float(FLAGS_weight_decay)};
}
void Save(const Model &model, const Optimizer &opt, const LRScheduler &sched,
          const Training &t, int size, int world) {
  State s = model->StateDict();
  s.merge(opt.StateDict());
  s["trainer.recipe"] = VectorTensor(Recipe(size, world), DataType::kINT64);
  s["trainer.hyper"] = VectorTensor(Hyperparameters(), DataType::kFLOAT32);
  s["trainer.cursor"] = VectorTensor<int64_t>(
      {t.epoch, t.next, t.step, sched.last_step()}, DataType::kINT64);
  s["trainer.metrics"] =
      VectorTensor<double>({t.loss_sum, t.train_seconds}, DataType::kFLOAT64);
  Write(FLAGS_checkpoint, s);
}
void LoadModel(const Model &model, const State &all) {
  auto state = model->StateDict();
  for (auto &[name, t] : state) t = all.at(name);
  model->LoadStateDict(state);
}
Training Restore(const Model &model, Optimizer &opt, LRScheduler &sched,
                 int size, int world) {
  State s = Checkpoint::LoadStateDictFile(FLAGS_resume);
  auto recipe = Recipe(size, world);
  Require(ReadVector<int64_t>(s, "trainer.recipe", recipe.size(),
                              DataType::kINT64) == recipe &&
              ReadVector<float>(s, "trainer.hyper", 3, DataType::kFLOAT32) ==
                  Hyperparameters(),
          "resume requires the saved model, seed, global batch, split, "
          "augmentation, SGD, schedule and world size");
  LoadModel(model, s);
  opt.LoadStateDict(s);
  auto cursor = ReadVector<int64_t>(s, "trainer.cursor", 4, DataType::kINT64);
  auto stats = ReadVector<double>(s, "trainer.metrics", 2, DataType::kFLOAT64);
  Require(cursor[0] >= 0 && cursor[0] <= FLAGS_epochs && cursor[1] >= 0 &&
              cursor[1] < size && cursor[2] >= 0 && cursor[3] == cursor[0],
          "invalid training cursor");
  sched.Step(cursor[3]);
  return {int(cursor[0]), int(cursor[1]), cursor[2], stats[0], stats[1]};
}
std::shared_ptr<optimizers::SGD> MakeOptimizer(const Model &model) {
  return std::make_shared<optimizers::SGD>(model->NamedParameters(), FLAGS_lr,
                                           FLAGS_momentum, FLAGS_weight_decay);
}
T OnDevice(const T &t, Device d) {
  return t->GetDevice() == d ? t : std::make_shared<Tensor>(t->To(d));
}
void Evaluate(const Model &model, const CifarDataset &test, int epoch,
              Device device) {
  auto start = Clock::now();
  autograd::NoGradGuard guard;
  model->Eval();
  int correct = 0;
  double loss = 0;
  nn::CrossEntropyLoss ce;
  for (int pos = 0; pos < test.Size(); pos += FLAGS_batch) {
    std::vector<int> ids(std::min<int>(FLAGS_batch, test.Size() - pos));
    std::iota(ids.begin(), ids.end(), pos);
    auto [x, y] = test.GetBatch(ids, false, 0, 0);
    auto pred = (*model)({OnDevice(x, device)})[0];
    loss +=
        ScalarValue(ce.Forward({pred, OnDevice(y, device)})[0]) * ids.size();
    auto host_pred = OnDevice(pred, Device());
    const auto *p = static_cast<const float *>(host_pred->DataPtr());
    const auto *labels = static_cast<const int64_t *>(y->DataPtr());
    for (size_t i = 0; i < ids.size(); ++i, p += 10)
      correct += std::max_element(p, p + 10) - p == labels[i];
  }
  std::cout << "{\"event\":\"eval\",\"epoch\":" << epoch
            << ",\"samples\":" << test.Size()
            << ",\"loss\":" << loss / test.Size()
            << ",\"accuracy\":" << double(correct) / test.Size()
            << ",\"seconds\":" << Seconds(start) << "}" << std::endl;
  model->Train();
}
std::ofstream IndexFile(int rank, int64_t resume_step = 0) {
  if (FLAGS_indices.empty()) return {};
  std::filesystem::path path =
      FLAGS_indices + ".rank" + std::to_string(rank) + ".csv";
  if (path.has_parent_path())
    std::filesystem::create_directories(path.parent_path());
  if (resume_step > 0 && std::filesystem::exists(path)) {
    std::ifstream previous(path);
    std::string row;
    Require(bool(std::getline(previous, row)) && row == "epoch,step,index",
            "invalid index log");
    auto temp = path;
    temp += ".tmp." + std::to_string(getpid());
    std::ofstream kept(temp);
    kept << row << '\n';
    while (std::getline(previous, row)) {
      auto comma = row.find(',');
      Require(comma != std::string::npos, "invalid sample index row");
      if (std::stoll(row.substr(comma + 1)) >= resume_step) break;
      kept << row << '\n';
    }
    kept.close();
    Require(bool(kept), "failed to preserve sample index log");
    previous.close();
    std::filesystem::rename(temp, path);
    return std::ofstream(path, std::ios::app);
  }
  std::ofstream out(path);
  if (!out) throw std::runtime_error("open index log " + path.string());
  out << "epoch,step,index\n";
  return out;
}
void LogIndices(std::ofstream &out, int epoch, int64_t step,
                const std::vector<int> &ids) {
  if (out.is_open()) {
    for (int i : ids) out << epoch << ',' << step << ',' << i << '\n';
    out.flush();
    Require(bool(out), "failed to write sample indices");
  }
}
void AuditShards(const LocalGroup &group) {
  Require(!FLAGS_indices.empty(), "shards needs --indices");
  int size = FLAGS_train_limit ? FLAGS_train_limit : 50000;
  auto order = EpochOrder(size, FLAGS_seed, 0);
  auto out = IndexFile(group.Rank());
  for (int i = 0; i < size; i += FLAGS_batch)
    LogIndices(out, 0, i / FLAGS_batch,
               Shard(order, i, std::min(i + FLAGS_batch, size), group.Rank(),
                     group.World()));
}

#ifdef USE_CUDA
cudaStream_t GetDeviceCudaStream(Device device) {
  return static_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

template <typename V>
struct PinnedHostBuf {
  V *ptr = nullptr;
  PinnedHostBuf() = default;
  explicit PinnedHostBuf(size_t count) {
    CUDA_CHECK(
        cudaMallocHost(reinterpret_cast<void **>(&ptr), count * sizeof(V)));
  }
  ~PinnedHostBuf() {
    if (ptr) cudaFreeHost(ptr);
  }
  PinnedHostBuf(const PinnedHostBuf &) = delete;
  PinnedHostBuf &operator=(const PinnedHostBuf &) = delete;
};

struct CudaEventRAII {
  cudaEvent_t ev = nullptr;
  CudaEventRAII() {
    CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
  }
  ~CudaEventRAII() {
    if (ev) cudaEventDestroy(ev);
  }
  CudaEventRAII(const CudaEventRAII &) = delete;
  CudaEventRAII &operator=(const CudaEventRAII &) = delete;
};

struct CapturedGraphStep {
  T dev_x;
  T dev_y;
  T dev_loss_scale;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  CapturedGraphStep() = default;
  ~CapturedGraphStep() {
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
  }
  CapturedGraphStep(const CapturedGraphStep &) = delete;
  CapturedGraphStep &operator=(const CapturedGraphStep &) = delete;
  CapturedGraphStep(CapturedGraphStep &&o) noexcept
      : dev_x(std::move(o.dev_x)),
        dev_y(std::move(o.dev_y)),
        dev_loss_scale(std::move(o.dev_loss_scale)),
        graph(o.graph),
        exec(o.exec) {
    o.graph = nullptr;
    o.exec = nullptr;
  }
};

// Allocate all persistent parameter gradients as 256-byte aligned views of ONE
// contiguous flat device buffer so 2-GPU DDP executes 1 single ncclAllReduce!
T AllocateFlatGrads(const std::vector<T> &params, Device device) {
  constexpr size_t kAlignFloats = 64;  // 256 bytes
  size_t total_floats = 0;
  std::vector<size_t> byte_offsets;
  byte_offsets.reserve(params.size());
  for (const auto &p : params) {
    CHECK(p->Dtype() == DataType::kFLOAT32);
    byte_offsets.push_back(total_floats * sizeof(float));
    size_t n = p->NumElements();
    total_floats += ((n + kAlignFloats - 1) / kAlignFloats) * kAlignFloats;
  }
  auto flat = std::make_shared<Tensor>(
      Shape{static_cast<int64_t>(total_floats)}, DataType::kFLOAT32, device);
  flat->Fill(0.f);
  for (size_t i = 0; i < params.size(); ++i) {
    auto view =
        std::make_shared<Tensor>(*flat, byte_offsets[i], params[i]->Dims());
    params[i]->set_grad(view);
  }
  return flat;
}

CapturedGraphStep CaptureStep(const Model &model,
                              const std::shared_ptr<optimizers::SGD> &opt,
                              const std::vector<T> &params, const T &flat_grad,
                              const T &dev_lr, const T &dev_loss, int local_bs,
                              int total_bs, int side,
                              const CifarDataset *sample_source,
                              LocalGroup &group, cudaStream_t stream) {
  const Device device = group.GetDevice();
  auto clone_state = [&](const State &src) {
    State copy;
    for (const auto &[k, t] : src) {
      auto c = std::make_shared<Tensor>(t->Dims(), t->Dtype(), t->GetDevice());
      c->CopyFrom(t);
      copy.emplace(k, std::move(c));
    }
    return copy;
  };
  auto restore_state = [&](const State &dst, const State &saved) {
    for (const auto &[k, t] : dst) t->CopyFrom(saved.at(k));
  };

  auto model_snap = clone_state(model->StateDict());
  auto opt_snap = clone_state(opt->StateDict());
  CUDA_CHECK(cudaStreamSynchronize(stream));

  group.PrepareReduceOp(local_bs, total_bs);

  CapturedGraphStep cs;
  cs.dev_x = std::make_shared<Tensor>(Shape{local_bs, 3, side, side},
                                      DataType::kFLOAT32, device);
  cs.dev_y =
      std::make_shared<Tensor>(Shape{local_bs}, DataType::kINT64, device);
  if (sample_source && side == 32 &&
      static_cast<size_t>(local_bs) <= sample_source->Size()) {
    std::vector<int> ids(local_bs);
    std::iota(ids.begin(), ids.end(), 0);
    auto [hx, hy] = sample_source->GetBatch(ids, false, 0, 0);
    cs.dev_x->CopyFrom(hx);
    cs.dev_y->CopyFrom(hy);
  } else {
    cs.dev_x->Fill(0.f);
    cs.dev_y->Fill(int64_t{0});
  }
  dev_lr->Fill(opt->learning_rate());

  nn::CrossEntropyLoss ce;
  const bool use_amp = UseAmp(device);
  const DataType amp_dtype = AmpDtype();
  const float loss_scale = EffectiveLossScale(device);
  if (loss_scale != 1.0f) {
    cs.dev_loss_scale =
        std::make_shared<Tensor>(Shape{}, DataType::kFLOAT32, device);
    cs.dev_loss_scale->Fill(loss_scale);
  }
  auto run_step = [&]() {
    group.BroadcastBuffers(*model);
    for (const auto &p : params) p->MarkGradOverwriteOnNextAccum();
    T logits, loss;
    if (use_amp) {
      AutocastGuard guard(device.type(), amp_dtype);
      logits = (*model)({cs.dev_x})[0];
      loss = ce.Forward({logits, cs.dev_y})[0];
    } else {
      logits = (*model)({cs.dev_x})[0];
      loss = ce.Forward({logits, cs.dev_y})[0];
    }
    dev_loss->CopyFrom(loss);
    if (loss_scale != 1.0f) {
      loss->Backward(cs.dev_loss_scale);
    } else {
      loss->Backward();
    }
    if (group.World() > 1) {
      group.ReduceFlatBuffer(flat_grad->DataPtr(), flat_grad->NumElements(),
                             local_bs, total_bs);
    }
    if (loss_scale != 1.0f) {
      Dispatcher::Instance().Call<void>({device.type(), "ScaleBufferInplace"},
                                        flat_grad, 1.0f / loss_scale);
    }
    opt->StepWithDeviceLR(dev_lr);
  };
  // 1) Eager warmup step initializes cuDNN v9 plans, cuBLAS, NCCL, fused SGD
  //    metadata, and CUDA stream memory pool outside capture.
  run_step();
  CUDA_CHECK(cudaStreamSynchronize(stream));

  // 2) Restore exact pre-warmup weights, BN buffers, and SGD velocity.
  restore_state(model->StateDict(), model_snap);
  restore_state(opt->StateDict(), opt_snap);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  if (group.World() > 1) group.Sum(0);

  // 3) Capture full step ONCE. Every intermediate activation & autograd node
  //    destructs (cudaFreeAsync) inside capture.
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  run_step();
  CUDA_CHECK(cudaStreamEndCapture(stream, &cs.graph));
  CUDA_CHECK(cudaGraphInstantiate(&cs.exec, cs.graph, nullptr, nullptr, 0));
  if (group.World() > 1) group.Sum(0);
  return cs;
}

void TrainWithCudaGraph(const Model &model, LocalGroup &group) {
  const Device device = group.GetDevice();
  cudaStream_t stream = GetDeviceCudaStream(device);
  CifarDataset train(FLAGS_data, true, FLAGS_train_limit),
      test(FLAGS_data, false, FLAGS_test_limit);
  auto opt = MakeOptimizer(model);
  auto sched = CreateLRScheduler(opt, {.lr_decay_style = "cosine",
                                       .lr = float(FLAGS_lr),
                                       .lr_decay_iters = FLAGS_epochs});
  Training t;
  if (!FLAGS_resume.empty())
    t = Restore(model, *opt, *sched, train.Size(), group.World());
  if (FLAGS_stop_after && t.step >= FLAGS_stop_after) return;

  auto parameters = model->Parameters();
  auto flat_grad = AllocateFlatGrads(parameters, device);
  auto dev_lr = std::make_shared<Tensor>(Shape{1}, DataType::kFLOAT32, device);
  auto dev_loss = std::make_shared<Tensor>(Shape{}, DataType::kFLOAT32, device);
  dev_loss->Fill(0.f);

  // Pre-capture once per unique (local_bs, total_bs) where every rank has >=1
  // sample (covers full batch 128 -> 64/rank and tail batch 80 -> 40/rank).
  std::map<std::pair<int, int>, CapturedGraphStep> graphs;
  auto local_for = [&](int total) {
    return (total - group.Rank() + group.World() - 1) / group.World();
  };
  auto maybe_precapture = [&](int total) {
    if (total < group.World()) return;
    int local = local_for(total);
    auto key = std::make_pair(local, total);
    if (!graphs.contains(key)) {
      graphs.emplace(
          key, CaptureStep(model, opt, parameters, flat_grad, dev_lr, dev_loss,
                           local, total, 32, &train, group, stream));
    }
  };
  const int full_total = std::min<int>(FLAGS_batch, train.Size());
  const int tail_total = static_cast<int>(train.Size() % FLAGS_batch);
  maybe_precapture(full_total);
  if (tail_total > 0 && tail_total != full_total) maybe_precapture(tail_total);

  const int max_local = std::max(1, local_for(full_total));
  PinnedHostBuf<float> host_x[2] = {
      PinnedHostBuf<float>(size_t(max_local) * 3 * 32 * 32),
      PinnedHostBuf<float>(size_t(max_local) * 3 * 32 * 32)};
  PinnedHostBuf<int64_t> host_y[2] = {PinnedHostBuf<int64_t>(max_local),
                                      PinnedHostBuf<int64_t>(max_local)};
  PinnedHostBuf<float> host_lr[2] = {PinnedHostBuf<float>(1),
                                     PinnedHostBuf<float>(1)};
  PinnedHostBuf<float> host_loss[2] = {PinnedHostBuf<float>(1),
                                       PinnedHostBuf<float>(1)};
  CudaEventRAII ev_loss[2];

  nn::CrossEntropyLoss ce;
  auto index_file = IndexFile(group.Rank(), t.step);

  while (t.epoch < FLAGS_epochs) {
    auto order = EpochOrder(train.Size(), FLAGS_seed, t.epoch);
    auto prev_done_time = Clock::now();

    int cur_slot = 0;
    int cur_end = std::min<int>(t.next + FLAGS_batch, train.Size());
    int cur_total = cur_end - t.next;
    auto cur_ids = Shard(order, t.next, cur_end, group.Rank(), group.World());
    if (!cur_ids.empty()) {
      train.GetBatchInto(cur_ids, FLAGS_augment, FLAGS_seed, t.epoch,
                         host_x[cur_slot].ptr, host_y[cur_slot].ptr);
    }
    *host_lr[cur_slot].ptr = opt->learning_rate();

    bool has_pending = false;
    int pending_slot = 0;
    int pending_local = 0;
    int pending_total = 0;
    int64_t pending_step_num = 0;
    int pending_epoch_num = 0;
    float pending_lr = 0.f;

    auto emit_step = [&](int slot, int epoch_num, int64_t step_num, int local_n,
                         int total_n, float lr_val) {
      double local_loss =
          local_n ? static_cast<double>(*host_loss[slot].ptr) * local_n : 0.0;
      double sum_loss = group.Sum(local_loss);
      auto now = Clock::now();
      double elapsed =
          std::chrono::duration<double>(now - prev_done_time).count();
      prev_done_time = now;
      t.loss_sum += sum_loss;
      t.train_seconds += elapsed;
      if (group.Rank() == 0) {
        std::cout << "{\"event\":\"step\",\"epoch\":" << epoch_num
                  << ",\"step\":" << step_num << ",\"samples\":" << total_n
                  << ",\"lr\":" << lr_val << ",\"loss\":" << sum_loss / total_n
                  << ",\"seconds\":" << elapsed
                  << ",\"images_s\":" << total_n / elapsed << "}" << std::endl;
      }
    };

    while (t.next < static_cast<int>(train.Size())) {
      const int end = cur_end;
      const int total_n = cur_total;
      const int local_n = static_cast<int>(cur_ids.size());
      const int64_t this_step = t.step + 1;
      const bool last = (end == static_cast<int>(train.Size()));
      const bool stop = (FLAGS_stop_after && this_step >= FLAGS_stop_after);
      const bool need_ckpt =
          (!FLAGS_checkpoint.empty() &&
           (last || stop ||
            (FLAGS_save_every && this_step % FLAGS_save_every == 0)));
      const auto key = std::make_pair(local_n, total_n);
      const bool use_graph = graphs.contains(key);
      const int next_total =
          last ? 0 : std::min<int>(end + FLAGS_batch, train.Size()) - end;
      const bool next_is_graph =
          !last &&
          graphs.contains(std::make_pair(local_for(next_total), next_total));
      const bool need_flush =
          last || stop || need_ckpt || !use_graph || !next_is_graph;

      LogIndices(index_file, t.epoch, t.step, cur_ids);

      if (use_graph) {
        auto &cs = graphs.at(key);
        {
          INFINI_TRACE_RANGE(("step/" + std::to_string(this_step) + "/rank/" +
                              std::to_string(group.Rank()))
                                 .c_str());

          // Step start: ONLY D2H (previous loss) and H2D (input/labels/lr)
          // outside the captured CUDA Graph.
          {
            INFINI_TRACE_RANGE("phase/Input");
            if (has_pending) {
              CUDA_CHECK(cudaMemcpyAsync(host_loss[pending_slot].ptr,
                                         dev_loss->DataPtr(), sizeof(float),
                                         cudaMemcpyDeviceToHost, stream));
              CUDA_CHECK(cudaEventRecord(ev_loss[pending_slot].ev, stream));
            }
            CUDA_CHECK(
                cudaMemcpyAsync(cs.dev_x->DataPtr(), host_x[cur_slot].ptr,
                                size_t(local_n) * 3 * 32 * 32 * sizeof(float),
                                cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(cs.dev_y->DataPtr(),
                                       host_y[cur_slot].ptr,
                                       size_t(local_n) * sizeof(int64_t),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dev_lr->DataPtr(), host_lr[cur_slot].ptr,
                                       sizeof(float), cudaMemcpyHostToDevice,
                                       stream));
          }

          // Full-graph replay: Broadcast + Forward + Loss + Backward +
          // 1-call Flat AllReduce + Fused Multi-Tensor SGD.
          {
            INFINI_TRACE_RANGE("phase/GraphReplay");
            CUDA_CHECK(cudaGraphLaunch(cs.exec, stream));
          }

          // Overlapped CPU work while GPU executes the captured CUDA Graph.
          {
            INFINI_TRACE_RANGE("phase/CPU_Overlap");
            if (has_pending) {
              CUDA_CHECK(cudaEventSynchronize(ev_loss[pending_slot].ev));
              emit_step(pending_slot, pending_epoch_num, pending_step_num,
                        pending_local, pending_total, pending_lr);
              has_pending = false;
            }

            t.next = end;
            ++t.step;

            if (!need_flush) {
              has_pending = true;
              pending_slot = cur_slot;
              pending_local = local_n;
              pending_total = total_n;
              pending_step_num = this_step;
              pending_epoch_num = t.epoch + 1;
              pending_lr = *host_lr[cur_slot].ptr;

              const int next_slot = 1 - cur_slot;
              cur_end = std::min<int>(t.next + FLAGS_batch, train.Size());
              cur_total = cur_end - t.next;
              cur_ids =
                  Shard(order, t.next, cur_end, group.Rank(), group.World());
              if (!cur_ids.empty()) {
                train.GetBatchInto(cur_ids, FLAGS_augment, FLAGS_seed, t.epoch,
                                   host_x[next_slot].ptr,
                                   host_y[next_slot].ptr);
              }
              *host_lr[next_slot].ptr = opt->learning_rate();
              cur_slot = next_slot;
            } else {
              CUDA_CHECK(cudaMemcpyAsync(host_loss[cur_slot].ptr,
                                         dev_loss->DataPtr(), sizeof(float),
                                         cudaMemcpyDeviceToHost, stream));
              CUDA_CHECK(cudaStreamSynchronize(stream));
              emit_step(cur_slot, t.epoch + 1, this_step, local_n, total_n,
                        *host_lr[cur_slot].ptr);
            }
          }
        }
      } else {
        // Rare uneven corner batch where total < world (e.g. 1-sample tail on
        // 2 ranks): flush any pending graph step and run eagerly.
        if (has_pending) {
          CUDA_CHECK(cudaMemcpyAsync(host_loss[pending_slot].ptr,
                                     dev_loss->DataPtr(), sizeof(float),
                                     cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));
          emit_step(pending_slot, pending_epoch_num, pending_step_num,
                    pending_local, pending_total, pending_lr);
          has_pending = false;
        }
        group.BroadcastBuffers(*model);
        flat_grad->Fill(0.f);
        *host_loss[cur_slot].ptr = 0.f;
        if (local_n > 0) {
          for (const auto &p : parameters) p->MarkGradOverwriteOnNextAccum();
          auto [hx, hy] =
              train.GetBatch(cur_ids, FLAGS_augment, FLAGS_seed, t.epoch);
          auto logits = (*model)({OnDevice(hx, device)})[0];
          auto loss = ce.Forward({logits, OnDevice(hy, device)})[0];
          *host_loss[cur_slot].ptr = ScalarValue(loss);
          loss->Backward();
        }
        if (group.World() > 1) {
          group.ReduceFlatBuffer(flat_grad->DataPtr(), flat_grad->NumElements(),
                                 local_n, total_n);
        }
        dev_lr->Fill(opt->learning_rate());
        opt->StepWithDeviceLR(dev_lr);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        t.next = end;
        ++t.step;
        emit_step(cur_slot, t.epoch + 1, this_step, local_n, total_n,
                  opt->learning_rate());
      }

      if (last) {
        if (group.Rank() == 0) {
          std::cout << "{\"event\":\"epoch\",\"epoch\":" << t.epoch + 1
                    << ",\"samples\":" << train.Size()
                    << ",\"train_loss\":" << t.loss_sum / train.Size()
                    << ",\"train_seconds\":" << t.train_seconds
                    << ",\"images_s\":" << train.Size() / t.train_seconds
                    << ",\"peak_device_mib\":" << group.PeakDeviceMiB() << "}"
                    << std::endl;
          Evaluate(model, test, t.epoch + 1, device);
        }
        ++t.epoch;
        t.next = 0;
        t.loss_sum = 0;
        t.train_seconds = 0;
        sched->Step();
        if (group.World() > 1) group.Sum(0);
      }
      if (group.Rank() == 0 && need_ckpt)
        Save(model, *opt, *sched, t, train.Size(), group.World());
      if (stop) return;
      if (last) break;
      if (need_flush) {
        cur_slot = 0;
        cur_end = std::min<int>(t.next + FLAGS_batch, train.Size());
        cur_total = cur_end - t.next;
        cur_ids = Shard(order, t.next, cur_end, group.Rank(), group.World());
        if (!cur_ids.empty()) {
          train.GetBatchInto(cur_ids, FLAGS_augment, FLAGS_seed, t.epoch,
                             host_x[cur_slot].ptr, host_y[cur_slot].ptr);
        }
        *host_lr[cur_slot].ptr = opt->learning_rate();
        prev_done_time = Clock::now();
      }
    }
  }
}
#endif

void Train(const Model &model, LocalGroup &group) {
#ifdef USE_CUDA
  if (group.GetDevice().IsCUDA() && FLAGS_cuda_graph) {
    TrainWithCudaGraph(model, group);
    return;
  }
#endif
  CifarDataset train(FLAGS_data, true, FLAGS_train_limit),
      test(FLAGS_data, false, FLAGS_test_limit);
  auto opt = MakeOptimizer(model);
  auto sched = CreateLRScheduler(opt, {.lr_decay_style = "cosine",
                                       .lr = float(FLAGS_lr),
                                       .lr_decay_iters = FLAGS_epochs});
  Training t;
  if (!FLAGS_resume.empty())
    t = Restore(model, *opt, *sched, train.Size(), group.World());
  if (FLAGS_stop_after && t.step >= FLAGS_stop_after) return;
  auto parameters = model->Parameters();
  nn::CrossEntropyLoss ce;
  auto index_file = IndexFile(group.Rank(), t.step);
  while (t.epoch < FLAGS_epochs) {
    auto order = EpochOrder(train.Size(), FLAGS_seed, t.epoch);
    while (t.next < train.Size()) {
      auto start = Clock::now();
      INFINI_TRACE_RANGE(("step/" + std::to_string(t.step + 1) + "/rank/" +
                          std::to_string(group.Rank()))
                             .c_str());
      int end = std::min<int>(t.next + FLAGS_batch, train.Size()),
          count = end - t.next;
      auto ids = Shard(order, t.next, end, group.Rank(), group.World());
      LogIndices(index_file, t.epoch, t.step, ids);
      {
        INFINI_TRACE_RANGE("phase/Broadcast buffers");
        group.BroadcastBuffers(*model);
      }
      {
        INFINI_TRACE_RANGE("phase/Zero gradients");
        opt->ZeroGrad();
      }
      double local_loss = 0;
      if (!ids.empty()) {
        Batch batch;
        {
          INFINI_TRACE_RANGE("phase/Input");
          batch = train.GetBatch(ids, FLAGS_augment, FLAGS_seed, t.epoch);
          batch.first = OnDevice(batch.first, group.GetDevice());
          batch.second = OnDevice(batch.second, group.GetDevice());
        }
        T logits, loss;
        {
          INFINI_TRACE_RANGE("phase/Forward");
          logits = (*model)({batch.first})[0];
        }
        {
          INFINI_TRACE_RANGE("phase/Loss");
          loss = ce.Forward({logits, batch.second})[0];
          local_loss = ScalarValue(loss) * ids.size();
        }
        {
          INFINI_TRACE_RANGE("phase/Backward");
          loss->Backward();
        }
      }
      {
        INFINI_TRACE_RANGE("phase/AllReduce");
        group.ReduceGradients(parameters, ids.size(), count);
      }
      {
        INFINI_TRACE_RANGE("phase/SGD");
        opt->Step();
      }
      double sum;
      {
        INFINI_TRACE_RANGE("phase/Synchronize");
        group.Synchronize();
        sum = group.Sum(local_loss);
      }
      t.next = end;
      ++t.step;
      t.loss_sum += sum;
      double elapsed = Seconds(start);
      t.train_seconds += elapsed;
      if (group.Rank() == 0)
        std::cout << "{\"event\":\"step\",\"epoch\":" << t.epoch + 1
                  << ",\"step\":" << t.step << ",\"samples\":" << count
                  << ",\"lr\":" << opt->learning_rate()
                  << ",\"loss\":" << sum / count << ",\"seconds\":" << elapsed
                  << ",\"images_s\":" << count / elapsed << "}" << std::endl;
      bool last = t.next == train.Size(),
           stop = FLAGS_stop_after && t.step >= FLAGS_stop_after;
      if (last) {
        if (group.Rank() == 0) {
          std::cout << "{\"event\":\"epoch\",\"epoch\":" << t.epoch + 1
                    << ",\"samples\":" << train.Size()
                    << ",\"train_loss\":" << t.loss_sum / train.Size()
                    << ",\"train_seconds\":" << t.train_seconds
                    << ",\"images_s\":" << train.Size() / t.train_seconds
                    << ",\"peak_device_mib\":" << group.PeakDeviceMiB() << "}"
                    << std::endl;
          Evaluate(model, test, t.epoch + 1, group.GetDevice());
        }
        ++t.epoch;
        t.next = 0;
        t.loss_sum = 0;
        t.train_seconds = 0;
        sched->Step();
      }
      if (group.Rank() == 0 && !FLAGS_checkpoint.empty() &&
          (last || stop ||
           (FLAGS_save_every && t.step % FLAGS_save_every == 0)))
        Save(model, *opt, *sched, t, train.Size(), group.World());
      if (stop) return;
      if (last) break;
    }
  }
}
Batch Fixture(int rank) {
  if (!FLAGS_input.empty()) {
    auto path = FLAGS_input;
    if (auto token = path.find("{rank}"); token != std::string::npos)
      path.replace(token, 6, std::to_string(rank));
    auto data = Checkpoint::LoadStateDictFile(path);
    auto x = data.at("x"), y = data.at("y");
    Require(x->Dims() == Shape{FLAGS_batch, 3, FLAGS_side, FLAGS_side} &&
                y->Dims() == Shape{FLAGS_batch} &&
                x->Dtype() == DataType::kFLOAT32 &&
                y->Dtype() == DataType::kINT64,
            "probe fixture shape or dtype mismatch");
    auto *labels = static_cast<const int64_t *>(y->DataPtr());
    for (int i = 0; i < FLAGS_batch; ++i)
      Require(labels[i] >= 0 && labels[i] < 10, "fixture label outside [0,10)");
    return {x, y};
  }
  auto x = std::make_shared<Tensor>(
      Shape{FLAGS_batch, 3, FLAGS_side, FLAGS_side}, DataType::kFLOAT32);
  auto y = std::make_shared<Tensor>(Shape{FLAGS_batch}, DataType::kINT64);
  std::mt19937 rng(FLAGS_seed);
  std::normal_distribution<float> normal;
  auto *data = static_cast<float *>(x->DataPtr());
  for (size_t i = 0, n = x->NumElements(); i < n; ++i) data[i] = normal(rng);
  for (int i = 0; i < FLAGS_batch; ++i)
    static_cast<int64_t *>(y->DataPtr())[i] = i % 10;
  return {x, y};
}
void ProbeOrBenchmark(const Model &model, LocalGroup &group) {
  auto [x, y] = Fixture(group.Rank());
  x = OnDevice(x, group.GetDevice());
  y = OnDevice(y, group.GetDevice());
  group.Synchronize();
  auto opt = MakeOptimizer(model);
  auto params = model->Parameters();
  bool probe = FLAGS_mode == "probe";
  int warmup = probe ? 0 : FLAGS_warmup;
  double measured = 0;
  Clock::time_point measurement_start;
  nn::CrossEntropyLoss ce;

#ifdef USE_CUDA
  if (!probe && group.GetDevice().IsCUDA() && FLAGS_cuda_graph) {
    const Device device = group.GetDevice();
    cudaStream_t stream = GetDeviceCudaStream(device);
    auto flat_grad = AllocateFlatGrads(params, device);
    const int global_batch = FLAGS_batch * group.World();
    group.PrepareReduceOp(FLAGS_batch, global_batch);
    auto dev_lr =
        std::make_shared<Tensor>(Shape{1}, DataType::kFLOAT32, device);
    dev_lr->Fill(opt->learning_rate());
    auto dev_loss =
        std::make_shared<Tensor>(Shape{}, DataType::kFLOAT32, device);
    dev_loss->Fill(0.f);
    const int eager_warm = std::max(1, warmup);
    const bool use_amp = UseAmp(device);
    const DataType amp_dtype = AmpDtype();
    const float loss_scale = EffectiveLossScale(device);
    T dev_loss_scale;
    if (loss_scale != 1.0f) {
      dev_loss_scale =
          std::make_shared<Tensor>(Shape{}, DataType::kFLOAT32, device);
      dev_loss_scale->Fill(loss_scale);
    }
    auto run_bench_step = [&]() {
      group.BroadcastBuffers(*model);
      for (const auto &p : params) p->MarkGradOverwriteOnNextAccum();
      T logits, loss;
      if (use_amp) {
        AutocastGuard guard(device.type(), amp_dtype);
        logits = (*model)({x})[0];
        loss = ce.Forward({logits, y})[0];
      } else {
        logits = (*model)({x})[0];
        loss = ce.Forward({logits, y})[0];
      }
      dev_loss->CopyFrom(loss);
      if (loss_scale != 1.0f) {
        loss->Backward(dev_loss_scale);
      } else {
        loss->Backward();
      }
      if (group.World() > 1) {
        group.ReduceFlatBuffer(flat_grad->DataPtr(), flat_grad->NumElements(),
                               FLAGS_batch, global_batch);
      }
      if (loss_scale != 1.0f) {
        Dispatcher::Instance().Call<void>({device.type(), "ScaleBufferInplace"},
                                          flat_grad, 1.0f / loss_scale);
      }
      opt->StepWithDeviceLR(dev_lr);
    };
    for (int i = 0; i < eager_warm; ++i) {
      run_bench_step();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (group.World() > 1) group.Sum(0);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    run_bench_step();
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (group.World() > 1) group.Sum(0);
    measurement_start = Clock::now();
    for (int i = 0; i < FLAGS_steps; ++i) {
      CUDA_CHECK(cudaGraphLaunch(exec, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (group.World() > 1) group.Sum(0);
    measured = Seconds(measurement_start);
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    if (group.Rank() == 0) {
      std::cout
          << "{\"event\":\"benchmark\",\"backend\":\"infinitrain\",\"model\":\""
          << FLAGS_model << "\",\"world\":" << group.World()
          << ",\"batch\":" << global_batch << ",\"warmup\":" << warmup
          << ",\"steps\":" << FLAGS_steps
          << ",\"ms_step\":" << measured * 1000 / FLAGS_steps
          << ",\"images_s\":" << double(global_batch) * FLAGS_steps / measured
          << ",\"device\":\"" << FLAGS_device << "\",\"amp\":\"" << FLAGS_amp
          << "\",\"cuda_graph\":true"
          << ",\"rank0_peak_device_mib\":" << group.PeakDeviceMiB()
          << ",\"rank0_peak_rss_mib\":" << PeakRssMiB() << "}" << std::endl;
    }
    return;
  }
#endif

  State activations;
  bool capture = probe && !FLAGS_trace.empty() && !group.Rank();
  std::vector<std::shared_ptr<HookHandle>> handles;
  if (capture)
    for (auto &[name, module] : model->NamedModules()) {
      if (name.empty() || module->modules().size() > 1) continue;
      handles.push_back(module->RegisterForwardPostHook(
          [&, name](nn::Module *, const auto &, const auto &outputs) {
            if (capture) activations.emplace(name, outputs.at(0)->Detach());
          }));
    }
  for (int i = 0; i < warmup + FLAGS_steps; ++i) {
    if (!probe && i == warmup) {
      group.Synchronize();
      if (group.World() > 1) group.Sum(0);
      measurement_start = Clock::now();
    }
    group.BroadcastBuffers(*model);
    opt->ZeroGrad();
    auto logits = (*model)({x})[0];
    auto loss = ce.Forward({logits, y})[0];
    loss->Backward();
    group.ReduceGradients(params, FLAGS_batch, FLAGS_batch * group.World());
    opt->Step();
    if (!probe || (group.Rank() != 0 && !FLAGS_rank_outputs)) continue;
    if (!group.Rank())
      std::cout << "{\"event\":\"probe\",\"step\":" << i + 1
                << ",\"loss\":" << ScalarValue(loss) << "}" << std::endl;
    if (i == 0) {
      if (capture) {
        capture = false;
        Write(FLAGS_trace, activations);
        activations.clear();
      }
      State s = model->StateDict();
      s["probe.logits"] = logits;
      s["probe.loss"] = loss;
      for (auto &[name, p] : model->NamedParameters())
        s["grad." + name] = p->grad();
      autograd::NoGradGuard guard;
      model->Eval();
      s["probe.eval"] = (*model)({x})[0];
      model->Train();
      Write(group.Rank() == 0 ? FLAGS_output : FLAGS_output + ".rank1", s);
    }
  }
  if (!probe) {
    group.Synchronize();
    if (group.World() > 1) group.Sum(0);
    measured = Seconds(measurement_start);
  }
  if (!probe && group.Rank() == 0) {
    int global = FLAGS_batch * group.World();
    std::cout
        << "{\"event\":\"benchmark\",\"backend\":\"infinitrain\",\"model\":\""
        << FLAGS_model << "\",\"world\":" << group.World()
        << ",\"batch\":" << global << ",\"warmup\":" << warmup
        << ",\"steps\":" << FLAGS_steps
        << ",\"ms_step\":" << measured * 1000 / FLAGS_steps
        << ",\"images_s\":" << double(global) * FLAGS_steps / measured
        << ",\"device\":\"" << FLAGS_device
        << "\",\"rank0_peak_device_mib\":" << group.PeakDeviceMiB()
        << ",\"rank0_peak_rss_mib\":" << PeakRssMiB() << "}" << std::endl;
  }
}
void Run(LocalGroup &group) {
  if (FLAGS_mode == "batch") {
    if (group.Rank()) return;
    Require(FLAGS_split == "train" || FLAGS_split == "test",
            "unknown dataset split");
    bool train = FLAGS_split == "train";
    CifarDataset data(FLAGS_data, train,
                      train ? FLAGS_train_limit : FLAGS_test_limit);
    auto ids = EpochOrder(data.Size(), FLAGS_seed, FLAGS_epoch_index);
    if (!train) std::iota(ids.begin(), ids.end(), 0);
    ids.resize(std::min<size_t>(ids.size(), FLAGS_batch));
    auto [x, y] = data.GetBatch(ids, train && FLAGS_augment, FLAGS_seed,
                                FLAGS_epoch_index);
    Write(
        FLAGS_output,
        {{"x", x},
         {"y", y},
         {"indices", VectorTensor(std::vector<int64_t>(ids.begin(), ids.end()),
                                  DataType::kINT64)}});
    return;
  }
  if (FLAGS_mode == "operator") {
    if (!group.Rank())
      ProbeOperator(FLAGS_input, FLAGS_output, group.GetDevice());
    return;
  }
  if (FLAGS_mode == "shards") {
    AuditShards(group);
    return;
  }
  auto model = MakeModel(FLAGS_model, FLAGS_seed);
  if (group.GetDevice().IsCUDA()) model->To(group.GetDevice());
  if (!FLAGS_weights.empty())
    LoadModel(model, Checkpoint::LoadStateDictFile(FLAGS_weights));
  if (FLAGS_mode == "init") {
    if (!group.Rank()) Write(FLAGS_output, model->StateDict());
  } else if (FLAGS_mode == "train")
    Train(model, group);
  else if (FLAGS_mode == "eval") {
    if (group.Rank()) return;
    Require(!FLAGS_weights.empty() || !FLAGS_resume.empty(),
            "eval requires --resume or --weights");
    int epoch = 0;
    if (!FLAGS_resume.empty()) {
      auto s = Checkpoint::LoadStateDictFile(FLAGS_resume);
      LoadModel(model, s);
      epoch = ReadVector<int64_t>(s, "trainer.cursor", 4, DataType::kINT64)[0];
    }
    Evaluate(model, CifarDataset(FLAGS_data, false, FLAGS_test_limit), epoch,
             group.GetDevice());
  } else if (FLAGS_mode == "probe" || FLAGS_mode == "benchmark")
    ProbeOrBenchmark(model, group);
  else
    throw std::invalid_argument("unrecognized --mode");
}
}  // namespace
int main(int argc, char **argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging(argv[0]);
  std::cout << std::setprecision(10);
  try {
    Require(argc == 1 && FLAGS_batch > 0 && FLAGS_epochs > 0 &&
                FLAGS_steps > 0 && FLAGS_warmup >= 0 && FLAGS_side > 0 &&
                FLAGS_lr > 0 && FLAGS_stop_after >= 0 &&
                FLAGS_save_every >= 0 && FLAGS_train_limit >= 0 &&
                FLAGS_train_limit <= 50000 && FLAGS_test_limit >= 0 &&
                FLAGS_test_limit <= 10000,
            "invalid training arguments");
    Require(FLAGS_resume.empty() || FLAGS_weights.empty(),
            "choose one of --weights and --resume");
    Require(FLAGS_device == "cpu" || FLAGS_device == "cuda",
            "device must be cpu or cuda");
#ifndef USE_CUDA
    Require(FLAGS_device == "cpu", "this build has CUDA disabled");
#endif
    LocalGroup group(FLAGS_world, FLAGS_device == "cuda"
                                      ? Device::DeviceType::kCUDA
                                      : Device::DeviceType::kCPU);
    int result = 0;
    try {
      Run(group);
    } catch (const std::exception &e) {
      std::cerr << "rank " << group.Rank() << ": " << e.what() << std::endl;
      result = 1;
    }
    return group.Finish(result);
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
