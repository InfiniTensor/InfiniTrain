#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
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
#include <optional>

#include <cuda_runtime.h>

#include "infini_train/include/autocast.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/modules/vision.h"

#include "example/cifar10/graph_ddp.h"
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
DEFINE_string(cuda_tuning, "",
              "load per-rank CUDA AMP algorithm choices for a fresh run");
DEFINE_string(weights, "", "model-only initial state dictionary");
DEFINE_int32(stop_after, 0,
             "stop at this absolute global step; 0 completes training");
DEFINE_string(indices, "", "prefix of per-rank sample-index CSV files");
DEFINE_int32(world, 1, "one or two local processes");
DEFINE_uint32(ddp_bucket_mib, 4,
              "CUDA graph DDP bucket target in MiB, 0 disables overlap");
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
    "static loss scale for CUDA AMP (0=auto: 128 for fp16, 1 for bf16/fp32)");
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
// Eager and captured steps must use the same autocast and loss scaling.
// The scalar stays alive for all replays, including a separate tail graph.
struct StepPrecision {
  float scale = 1.f;
  T upstream;
  explicit StepPrecision([[maybe_unused]] const Device &device) {
#ifdef USE_CUDA
    scale = EffectiveLossScale(device);
    if (scale != 1.f) {
      upstream = std::make_shared<Tensor>(Shape{}, DataType::kFLOAT32, device);
      upstream->Fill(scale);
    }
#endif
  }
  std::pair<T, T> Forward(const Model &model, nn::CrossEntropyLoss &ce,
                          const T &x, const T &labels) const {
#ifdef USE_CUDA
    std::optional<AutocastGuard> guard;
    std::optional<nn::ConvWeightCastGuard> filters;
    if (UseAmp(x->GetDevice())) {
      guard.emplace(x->GetDevice().type(), AmpDtype());
      filters.emplace(model->Parameters());
    }
#endif
    T logits;
    {
      INFINI_TRACE_RANGE("phase/Forward");
      logits = (*model)({x})[0];
    }
    INFINI_TRACE_RANGE("phase/Loss");
    return {logits, ce.Forward({logits, labels})[0]};
  }

  // Probes export unscaled FP32 gradients. The captured path folds this
  // operation into the SGD update, without a launch per parameter.
  void Unscale([[maybe_unused]] const std::vector<T> &params) const {
#ifdef USE_CUDA
    if (!upstream) return;
    for (const auto &p : params) {
      if (auto grad = p->grad()) {
        CHECK(grad->Dtype() == DataType::kFLOAT32);
        Dispatcher::Instance().Call<void>(
            {p->GetDevice().type(), "ScaleBufferInplace"}, grad, 1.f / scale);
      }
    }
#endif
  }
};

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

// Keep both ranks on the same collective path after a rank-zero-only
// operation. Propagate a failed save or evaluation before starting a new step.
template <class F>
void OnRankZero(const LocalGroup &group, F work) {
  std::exception_ptr error;
  if (group.Rank() == 0) {
    try {
      work();
    } catch (...) {
      error = std::current_exception();
    }
  }
  const bool failed = group.Sum(error ? 1.0 : 0.0) != 0.0;
  if (error) std::rethrow_exception(error);
  Require(!failed, "rank zero failed during evaluation or checkpointing");
}

bool FiniteHostTensor(const T &t) {
  CHECK(t->GetDevice().IsCPU());
  if (t->Dtype() == DataType::kFLOAT32) {
    const auto *p = static_cast<const float *>(t->DataPtr());
    return std::all_of(p, p + t->NumElements(),
                       [](float v) { return std::isfinite(v); });
  }
  if (t->Dtype() == DataType::kFLOAT64) {
    const auto *p = static_cast<const double *>(t->DataPtr());
    return std::all_of(p, p + t->NumElements(),
                       [](double v) { return std::isfinite(v); });
  }
  return !IsFloatingPointDType(t->Dtype());
}

double CheckedLoss(const LocalGroup &group, double local_loss, int64_t step) {
  const double sum = group.Sum(local_loss);
  if (!std::isfinite(sum))
    throw std::runtime_error("non-finite loss or SGD update at step " +
                             std::to_string(step));
  return sum;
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
// The original checkpoint recipe predates AMP. Keep it readable and store the
// actual numerical settings separately (automatic and explicit scales agree).
std::vector<float> PrecisionSettings([[maybe_unused]] const Device &device) {
#ifdef USE_CUDA
  return {float(FLAGS_amp == "fp16"), float(FLAGS_amp == "bf16"),
          EffectiveLossScale(device)};
#else
  return {0, 0, 1};
#endif
}
void Save(const Model &model, const Optimizer &opt, const LRScheduler &sched,
          const Training &t, int size, const LocalGroup &group) {
  State s;
#ifdef USE_CUDA
  // Both ranks enter here. Their local shapes and kernel selections may
  // differ. Keep independent hints but commit one atomic rank-zero file.
  const Dispatcher::KeyT key{Device::DeviceType::kCUDA, "ExportVisionTuning"};
  if (UseAmp(group.GetDevice()) && Dispatcher::Instance().HasKernel(key)) {
    auto data = Dispatcher::Instance().Call<std::vector<int64_t>, int>(
        key, group.GetDevice().index());
    if (group.Rank() == 0)
      s["trainer.cuda_tuning"] = VectorTensor(data, DataType::kINT64);
    if (group.World() > 1) {
      auto peer = group.GatherPeerTuning(std::move(data));
      if (group.Rank() == 0)
        s["trainer.cuda_tuning.rank1"] = VectorTensor(peer, DataType::kINT64);
    }
  }
#endif
  OnRankZero(group, [&] {
    s.merge(model->StateDict());
    s.merge(opt.StateDict());
    s["trainer.recipe"] =
        VectorTensor(Recipe(size, group.World()), DataType::kINT64);
    s["trainer.precision"] =
        VectorTensor(PrecisionSettings(group.GetDevice()), DataType::kFLOAT32);
    s["trainer.hyper"] = VectorTensor(Hyperparameters(), DataType::kFLOAT32);
    s["trainer.cursor"] = VectorTensor<int64_t>(
        {t.epoch, t.next, t.step, sched.last_step()}, DataType::kINT64);
    s["trainer.metrics"] =
        VectorTensor<double>({t.loss_sum, t.train_seconds}, DataType::kFLOAT64);
    // Materialize just once. Validate exactly the bytes passed to the writer
    // before it can replace the previous good checkpoint.
    for (auto &[name, tensor] : s) {
      if (!tensor->GetDevice().IsCPU())
        tensor = std::make_shared<Tensor>(tensor->To(Device()));
      if (!FiniteHostTensor(tensor))
        throw std::runtime_error("non-finite checkpoint field " + name);
    }
    Write(FLAGS_checkpoint, s);
  });
}
void LoadModel(const Model &model, const State &all) {
  auto state = model->StateDict();
  for (auto &[name, t] : state) {
    const auto &src = all.at(name);
    Require(src->Dims() == t->Dims() && src->Dtype() == t->Dtype() &&
                FiniteHostTensor(src),
            "invalid model field " + name);
    t = src;
  }
  model->LoadStateDict(state);
}
#ifdef USE_CUDA
bool ImportTuning(const State &s, const LocalGroup &group) {
  const Dispatcher::KeyT key{Device::DeviceType::kCUDA, "ImportVisionTuning"};
  const std::string field =
      group.Rank() == 0 ? "trainer.cuda_tuning" : "trainer.cuda_tuning.rank1";
  if (!UseAmp(group.GetDevice()) || !s.contains(field) ||
      !Dispatcher::Instance().HasKernel(key))
    return false;
  // A malformed hint may affect just one rank. Treat it as a local cache
  // miss on resume. Explicit imports synchronously check both results.
  const auto &hint = s.at(field);
  if (hint->Dtype() != DataType::kINT64 || hint->Dims().size() != 1 ||
      hint->NumElements() == 0)
    return false;
  auto data =
      ReadVector<int64_t>(s, field, hint->NumElements(), DataType::kINT64);
  return Dispatcher::Instance().Call<bool>(key, group.GetDevice().index(),
                                           std::move(data));
}
void LoadTuning(const LocalGroup &group) {
  auto s = Checkpoint::LoadStateDictFile(FLAGS_cuda_tuning);
  auto recipe = ReadVector<int64_t>(s, "trainer.recipe", 8, DataType::kINT64);
  auto current = Recipe(0, group.World());
  if (FLAGS_mode != "train") current[4] *= group.World();
  // Seed, epochs and augmentation can vary. Keep the geometry and dtype.
  Require(
      recipe[0] == current[0] && recipe[1] == current[1] &&
          recipe[4] == current[4] && recipe[7] == current[7] &&
          ReadVector<float>(s, "trainer.precision", 3, DataType::kFLOAT32) ==
              PrecisionSettings(group.GetDevice()),
      "CUDA tuning requires the saved model, batch, world, precision and loss "
      "scale");
  const bool imported = ImportTuning(s, group);
  Require(group.Sum(imported ? 0.0 : 1.0) == 0.0,
          "incompatible CUDA tuning file");
}
#endif
Training Restore(const Model &model, Optimizer &opt, LRScheduler &sched,
                 int size, const LocalGroup &group) {
  State s = Checkpoint::LoadStateDictFile(FLAGS_resume);
  auto recipe = Recipe(size, group.World());
  Require(ReadVector<int64_t>(s, "trainer.recipe", recipe.size(),
                              DataType::kINT64) == recipe &&
              ReadVector<float>(s, "trainer.hyper", 3, DataType::kFLOAT32) ==
                  Hyperparameters(),
          "resume requires the saved model, seed, global batch, split, "
          "augmentation, SGD, schedule and world size");
  const auto saved_precision =
      s.contains("trainer.precision")
          ? ReadVector<float>(s, "trainer.precision", 3, DataType::kFLOAT32)
          : std::vector<float>{0.f, 0.f, 1.f};
  Require(saved_precision == PrecisionSettings(group.GetDevice()),
          "resume requires the saved AMP mode and loss scale");
#ifdef USE_CUDA
  // Cross-device and legacy checkpoints may require retuning.
  ImportTuning(s, group);
#endif
  LoadModel(model, s);
  for (const auto &[name, t] : opt.StateDict()) {
    const auto &src = s.at(name);
    Require(src->Dims() == t->Dims() && src->Dtype() == t->Dtype() &&
                FiniteHostTensor(src),
            "invalid optimizer field " + name);
  }
  opt.LoadStateDict(s);
  auto cursor = ReadVector<int64_t>(s, "trainer.cursor", 4, DataType::kINT64);
  auto stats = ReadVector<double>(s, "trainer.metrics", 2, DataType::kFLOAT64);
  Require(std::isfinite(stats[0]) && std::isfinite(stats[1]) && stats[1] >= 0,
          "invalid training metrics");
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
struct Evaluation {
  double loss = 0;
  int correct = 0;
  void Add(float batch_loss, const float *logits, const int64_t *labels,
           size_t size) {
    Require(std::isfinite(batch_loss) &&
                std::all_of(logits, logits + size * 10,
                            [](float v) { return std::isfinite(v); }),
            "non-finite evaluation loss or logits");
    loss += double(batch_loss) * size;
    for (size_t i = 0; i < size; ++i, logits += 10)
      correct += std::max_element(logits, logits + 10) - logits == labels[i];
  }
};
struct EvalGraph;
#ifdef USE_CUDA
int EvaluateFullBatches(const Model &model, const CifarDataset &test,
                        Device device, Evaluation &result, EvalGraph *cache);
#endif

void Evaluate(const Model &model, const CifarDataset &test, int epoch,
              Device device, [[maybe_unused]] EvalGraph *cache = nullptr) {
  auto start = Clock::now();
  autograd::NoGradGuard guard;
  model->Eval();
  Evaluation result;
  int pos = 0;
#ifdef USE_CUDA
  if (device.IsCUDA() && FLAGS_cuda_graph && test.Size() / FLAGS_batch >= 4)
    pos = EvaluateFullBatches(model, test, device, result, cache);
#endif
  nn::CrossEntropyLoss ce;
  for (; pos < test.Size(); pos += FLAGS_batch) {
    std::vector<int> ids(std::min<int>(FLAGS_batch, test.Size() - pos));
    std::iota(ids.begin(), ids.end(), pos);
    auto [x, y] = test.GetBatch(ids, false, 0, 0);
    auto pred = (*model)({OnDevice(x, device)})[0];
    auto loss = ce.Forward({pred, OnDevice(y, device)})[0];
    auto host_pred = OnDevice(pred, Device());
    result.Add(ScalarValue(loss),
               static_cast<const float *>(host_pred->DataPtr()),
               static_cast<const int64_t *>(y->DataPtr()), ids.size());
  }
  std::cout << "{\"event\":\"eval\",\"epoch\":" << epoch
            << ",\"samples\":" << test.Size()
            << ",\"loss\":" << result.loss / test.Size()
            << ",\"accuracy\":" << double(result.correct) / test.Size()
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

// The same graph input is live through backward, so a copy stream
// prefetches into one private device buffer. Order reuse after the D2D
// read, and keep the next host transfer off the compute stream.
class ImageUpload {
 public:
  ImageUpload(Device device, int capacity, cudaStream_t compute)
      : staging_(Shape{capacity, 3, 32, 32}, DataType::kFLOAT32, device),
        compute_(compute) {
    CUDA_CHECK(cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventRecord(consumed_.ev, compute_));
  }
  ~ImageUpload() { cudaStreamDestroy(copy_); }
  ImageUpload(const ImageUpload &) = delete;
  ImageUpload &operator=(const ImageUpload &) = delete;

  void Copy(const T &dst, const float *src) {
    const size_t bytes = dst->SizeInBytes();
    CHECK_LE(bytes, staging_.SizeInBytes());
    CUDA_CHECK(cudaStreamWaitEvent(copy_, consumed_.ev, 0));
    CUDA_CHECK(cudaMemcpyAsync(staging_.DataPtr(), src, bytes,
                               cudaMemcpyHostToDevice, copy_));
    CUDA_CHECK(cudaEventRecord(ready_.ev, copy_));
    CUDA_CHECK(cudaStreamWaitEvent(compute_, ready_.ev, 0));
    CUDA_CHECK(cudaMemcpyAsync(dst->DataPtr(), staging_.DataPtr(), bytes,
                               cudaMemcpyDeviceToDevice, compute_));
    CUDA_CHECK(cudaEventRecord(consumed_.ev, compute_));
  }

 private:
  Tensor staging_;
  cudaStream_t compute_ = nullptr, copy_ = nullptr;
  CudaEventRAII consumed_, ready_;
};

// CUDA graphs use separate storage. The graph and default pool peaks need
// not coincide, so report the two measurements separately.
double GraphPeakMiB(Device device, cudaGraphMemAttributeType attribute) {
  uint64_t bytes = 0;
  CUDA_CHECK(cudaDeviceGetGraphMemAttribute(device.index(), attribute, &bytes));
  return static_cast<double>(bytes) / (1024 * 1024);
}

struct CapturedGraphStep {
  T dev_x;
  T dev_y;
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
        graph(o.graph),
        exec(o.exec) {
    o.graph = nullptr;
    o.exec = nullptr;
  }
};

// This cache belongs to one training run. The optimizer and BatchNorm
// update their storage in place, so replays observe each epoch's new state.
struct EvalGraph {
  CapturedGraphStep step;
  T logits, loss;
};

// Evaluation always reads the current FP32 master weights and running
// statistics. Capture the full-batch shape only. The eager path handles the
// tail, and metrics are accumulated on the host in dataset order.
int EvaluateFullBatches(const Model &model, const CifarDataset &test,
                        Device device, Evaluation &result, EvalGraph *cache) {
  const int batch = FLAGS_batch, batches = test.Size() / batch;
  struct Slot {
    PinnedHostBuf<float> pixels, logits, loss;
    PinnedHostBuf<int64_t> labels;
    CudaEventRAII ready;
    explicit Slot(int n)
        : pixels(size_t(n) * 3 * 32 * 32), logits(n * 10), loss(1), labels(n) {}
  };
  Slot slots[2] = {Slot(batch), Slot(batch)};
  cudaStream_t stream = GetDeviceCudaStream(device);
  ImageUpload upload(device, batch, stream);
  EvalGraph once;
  auto &[step, logits, loss] = cache ? *cache : once;
  if (!step.dev_x) {
    step.dev_x = std::make_shared<Tensor>(Shape{batch, 3, 32, 32},
                                          DataType::kFLOAT32, device);
    step.dev_y =
        std::make_shared<Tensor>(Shape{batch}, DataType::kINT64, device);
    logits =
        std::make_shared<Tensor>(Shape{batch, 10}, DataType::kFLOAT32, device);
    loss = std::make_shared<Tensor>(Shape{}, DataType::kFLOAT32, device);
  }
  nn::CrossEntropyLoss ce;
  auto predict = [&]() {
    auto y = (*model)({step.dev_x})[0];
    logits->CopyFrom(y);
    loss->CopyFrom(ce.Forward({y, step.dev_y})[0]);
  };
  std::vector<int> ids(batch);
  for (int i = 0; i < batches + 2; ++i) {
    auto &s = slots[i % 2];
    if (i >= 2) {
      CUDA_CHECK(cudaEventSynchronize(s.ready.ev));
      result.Add(*s.loss.ptr, s.logits.ptr, s.labels.ptr, batch);
    }
    if (i >= batches) continue;
    std::iota(ids.begin(), ids.end(), i * batch);
    test.GetBatchInto(ids, false, 0, 0, s.pixels.ptr, s.labels.ptr);
    upload.Copy(step.dev_x, s.pixels.ptr);
    CUDA_CHECK(cudaMemcpyAsync(step.dev_y->DataPtr(), s.labels.ptr,
                               batch * sizeof(int64_t), cudaMemcpyHostToDevice,
                               stream));
    if (!step.exec) {
      // Run the first batch eagerly to initialize plans before capture.
      predict();
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CUDA_CHECK(
          cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      predict();
      CUDA_CHECK(cudaStreamEndCapture(stream, &step.graph));
      CUDA_CHECK(
          cudaGraphInstantiate(&step.exec, step.graph, nullptr, nullptr, 0));
    } else {
      CUDA_CHECK(cudaGraphLaunch(step.exec, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(s.logits.ptr, logits->DataPtr(),
                               batch * 10 * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(s.loss.ptr, loss->DataPtr(), sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaEventRecord(s.ready.ev, stream));
  }
  return batches * batch;
}

CapturedGraphStep CaptureStep(const Model &model,
                              const std::shared_ptr<optimizers::SGD> &opt,
                              GraphDDP &ddp, const T &dev_lr, const T &dev_loss,
                              int local_bs, int total_bs, int side,
                              const CifarDataset *sample_source,
                              const StepPrecision &precision, LocalGroup &group,
                              cudaStream_t stream) {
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
  auto run_step = [&]() {
    ddp.Broadcast();
    auto loss = precision.Forward(model, ce, cs.dev_x, cs.dev_y).second;
    dev_loss->CopyFrom(loss);
    ddp.Backward(loss, precision.upstream, local_bs, total_bs);
    opt->StepWithDeviceLR(dev_lr, 1.0f / precision.scale, dev_loss);
    if (group.World() == 1) opt->ZeroGrad(true);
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
    t = Restore(model, *opt, *sched, train.Size(), group);
  if (FLAGS_stop_after && t.step >= FLAGS_stop_after) return;

  GraphDDP ddp(model, group, static_cast<size_t>(FLAGS_ddp_bucket_mib) << 20);
  auto dev_lr = std::make_shared<Tensor>(Shape{1}, DataType::kFLOAT32, device);
  auto dev_loss = std::make_shared<Tensor>(Shape{}, DataType::kFLOAT32, device);
  dev_loss->Fill(0.f);

  // Pre-capture once per unique (local_bs, total_bs) where every rank has >=1
  // sample (covers full batch 128 -> 64/rank and tail batch 80 -> 40/rank).
  const StepPrecision precision(device);
  std::map<std::pair<int, int>, CapturedGraphStep> graphs;
  EvalGraph eval_graph;
  auto local_for = [&](int total) {
    return (total - group.Rank() + group.World() - 1) / group.World();
  };
  auto maybe_precapture = [&](int total) {
    if (total < group.World()) return;
    int local = local_for(total);
    auto key = std::make_pair(local, total);
    if (!graphs.contains(key)) {
      graphs.emplace(
          key, CaptureStep(model, opt, ddp, dev_lr, dev_loss, local, total, 32,
                           &train, precision, group, stream));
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
  ImageUpload upload(device, max_local, stream);
  PinnedHostBuf<float> host_loss[2] = {PinnedHostBuf<float>(1),
                                       PinnedHostBuf<float>(1)};
  CudaEventRAII ev_loss[2];

  nn::CrossEntropyLoss ce;
  auto index_file = IndexFile(group.Rank(), t.step);

  while (t.epoch < FLAGS_epochs) {
    auto order = EpochOrder(train.Size(), FLAGS_seed, t.epoch);
    auto prev_done_time = Clock::now();
    // The cosine learning rate is constant throughout the epoch.
    const float epoch_lr = opt->learning_rate();
    dev_lr->Fill(epoch_lr);

    int cur_slot = 0;
    int cur_end = std::min<int>(t.next + FLAGS_batch, train.Size());
    int cur_total = cur_end - t.next;
    auto cur_ids = Shard(order, t.next, cur_end, group.Rank(), group.World());
    if (!cur_ids.empty()) {
      train.GetBatchInto(cur_ids, FLAGS_augment, FLAGS_seed, t.epoch,
                         host_x[cur_slot].ptr, host_y[cur_slot].ptr);
    }

    bool has_pending = false;
    int pending_slot = 0;
    int pending_local = 0;
    int pending_total = 0;
    int64_t pending_step_num = 0;
    int pending_epoch_num = 0;
    float pending_lr = 0.f;

    auto emit_step = [&](int slot, int epoch_num, int64_t step_num, int local_n,
                         int total_n, float lr_val) {
      double local_loss = static_cast<double>(*host_loss[slot].ptr) * local_n;
      double sum_loss = CheckedLoss(group, local_loss, step_num);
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
            upload.Copy(cs.dev_x, host_x[cur_slot].ptr);
            CUDA_CHECK(cudaMemcpyAsync(cs.dev_y->DataPtr(),
                                       host_y[cur_slot].ptr,
                                       size_t(local_n) * sizeof(int64_t),
                                       cudaMemcpyHostToDevice, stream));
          }

          // The graph joins any bucketed reductions before fused SGD.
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
              pending_lr = epoch_lr;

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
              cur_slot = next_slot;
            } else {
              CUDA_CHECK(cudaMemcpyAsync(host_loss[cur_slot].ptr,
                                         dev_loss->DataPtr(), sizeof(float),
                                         cudaMemcpyDeviceToHost, stream));
              CUDA_CHECK(cudaStreamSynchronize(stream));
              emit_step(cur_slot, t.epoch + 1, this_step, local_n, total_n,
                        epoch_lr);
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
        ddp.Broadcast();
        dev_loss->Fill(0.f);
        T loss;
        if (local_n > 0) {
          auto [hx, hy] =
              train.GetBatch(cur_ids, FLAGS_augment, FLAGS_seed, t.epoch);
          loss = precision
                     .Forward(model, ce, OnDevice(hx, device),
                              OnDevice(hy, device))
                     .second;
          dev_loss->CopyFrom(loss);
        }
        ddp.Backward(loss, precision.upstream, local_n, total_n);
        dev_lr->Fill(opt->learning_rate());
        opt->StepWithDeviceLR(dev_lr, 1.f / precision.scale, dev_loss);
        *host_loss[cur_slot].ptr = ScalarValue(dev_loss);
        t.next = end;
        ++t.step;
        emit_step(cur_slot, t.epoch + 1, this_step, local_n, total_n,
                  opt->learning_rate());
      }

      if (last) {
        OnRankZero(group, [&] {
          std::cout << "{\"event\":\"epoch\",\"epoch\":" << t.epoch + 1
                    << ",\"model\":\"" << FLAGS_model << "\",\"amp\":\""
                    << FLAGS_amp << "\",\"loss_scale\":" << precision.scale
                    << ",\"samples\":" << train.Size()
                    << ",\"train_loss\":" << t.loss_sum / train.Size()
                    << ",\"train_seconds\":" << t.train_seconds
                    << ",\"images_s\":" << train.Size() / t.train_seconds
                    << ",\"peak_device_mib\":" << group.PeakDeviceMiB()
                    << ",\"graph_peak_mib\":"
                    << GraphPeakMiB(device, cudaGraphMemAttrUsedMemHigh)
                    << ",\"graph_reserved_peak_mib\":"
                    << GraphPeakMiB(device, cudaGraphMemAttrReservedMemHigh)
                    << "}" << std::endl;
          Evaluate(model, test, t.epoch + 1, device, &eval_graph);
        });
        ++t.epoch;
        t.next = 0;
        t.loss_sum = 0;
        t.train_seconds = 0;
        sched->Step();
      }
      if (need_ckpt) Save(model, *opt, *sched, t, train.Size(), group);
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
    t = Restore(model, *opt, *sched, train.Size(), group);
  if (FLAGS_stop_after && t.step >= FLAGS_stop_after) return;
  auto parameters = model->Parameters();
  const StepPrecision precision(group.GetDevice());
  T status;
  if (group.GetDevice().IsCUDA())
    status = std::make_shared<Tensor>(Shape{}, DataType::kFLOAT32,
                                      group.GetDevice());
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
        auto loss =
            precision.Forward(model, ce, batch.first, batch.second).second;
        if (status)
          status->CopyFrom(loss);
        else
          local_loss = ScalarValue(loss) * ids.size();
        INFINI_TRACE_RANGE("phase/Backward");
        loss->Backward(precision.upstream);
      }
      {
        INFINI_TRACE_RANGE("phase/AllReduce");
        group.ReduceGradients(parameters, ids.size(), count);
      }
      {
        INFINI_TRACE_RANGE("phase/SGD");
        precision.Unscale(parameters);
        if (status) {
          if (ids.empty()) status->Fill(0.f);
          opt->StepWithDeviceLR(nullptr, 1.f, status);
          local_loss = static_cast<double>(ScalarValue(status)) * ids.size();
        } else {
          opt->Step();
          if (!std::all_of(parameters.begin(), parameters.end(),
                           FiniteHostTensor))
            local_loss = std::numeric_limits<double>::quiet_NaN();
        }
      }
      double sum;
      {
        INFINI_TRACE_RANGE("phase/Synchronize");
        group.Synchronize();
        sum = CheckedLoss(group, local_loss, t.step + 1);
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
        OnRankZero(group, [&] {
          std::cout << "{\"event\":\"epoch\",\"epoch\":" << t.epoch + 1
                    << ",\"model\":\"" << FLAGS_model << "\",\"amp\":\""
                    << FLAGS_amp << "\",\"loss_scale\":" << precision.scale
                    << ",\"samples\":" << train.Size()
                    << ",\"train_loss\":" << t.loss_sum / train.Size()
                    << ",\"train_seconds\":" << t.train_seconds
                    << ",\"images_s\":" << train.Size() / t.train_seconds
                    << ",\"peak_device_mib\":" << group.PeakDeviceMiB() << "}"
                    << std::endl;
          Evaluate(model, test, t.epoch + 1, group.GetDevice());
        });
        ++t.epoch;
        t.next = 0;
        t.loss_sum = 0;
        t.train_seconds = 0;
        sched->Step();
      }
      if (!FLAGS_checkpoint.empty() &&
          (last || stop ||
           (FLAGS_save_every && t.step % FLAGS_save_every == 0)))
        Save(model, *opt, *sched, t, train.Size(), group);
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
  const StepPrecision precision(group.GetDevice());
  bool probe = FLAGS_mode == "probe";
  int warmup = probe ? 0 : FLAGS_warmup;
  double measured = 0;
  Clock::time_point measurement_start;
  nn::CrossEntropyLoss ce;

#ifdef USE_CUDA
  if (!probe && group.GetDevice().IsCUDA() && FLAGS_cuda_graph) {
    const Device device = group.GetDevice();
    cudaStream_t stream = GetDeviceCudaStream(device);
    GraphDDP ddp(model, group, static_cast<size_t>(FLAGS_ddp_bucket_mib) << 20);
    const int global_batch = FLAGS_batch * group.World();
    group.PrepareReduceOp(FLAGS_batch, global_batch);
    auto dev_lr =
        std::make_shared<Tensor>(Shape{1}, DataType::kFLOAT32, device);
    dev_lr->Fill(opt->learning_rate());
    auto dev_loss =
        std::make_shared<Tensor>(Shape{}, DataType::kFLOAT32, device);
    dev_loss->Fill(0.f);
    const int eager_warm = std::max(1, warmup);
    auto run_bench_step = [&]() {
      ddp.Broadcast();
      auto loss = precision.Forward(model, ce, x, y).second;
      dev_loss->CopyFrom(loss);
      ddp.Backward(loss, precision.upstream, FLAGS_batch, global_batch);
      opt->StepWithDeviceLR(dev_lr, 1.0f / precision.scale, dev_loss);
      if (group.World() == 1) opt->ZeroGrad(true);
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
    const float last_loss = ScalarValue(dev_loss);
    CHECK(std::isfinite(last_loss)) << "Non-finite benchmark loss";
    if (group.Rank() == 0) {
      std::cout
          << "{\"event\":\"benchmark\",\"backend\":\"infinitrain\",\"model\":\""
          << FLAGS_model << "\",\"world\":" << group.World()
          << ",\"batch\":" << global_batch << ",\"warmup\":" << warmup
          << ",\"steps\":" << FLAGS_steps
          << ",\"ms_step\":" << measured * 1000 / FLAGS_steps
          << ",\"images_s\":" << double(global_batch) * FLAGS_steps / measured
          << ",\"loss_scale\":" << precision.scale << ",\"device\":\""
          << FLAGS_device << "\",\"amp\":\"" << FLAGS_amp
          << "\",\"cuda_graph\":true,\"last_loss\":" << last_loss
          << ",\"rank0_graph_peak_mib\":"
          << GraphPeakMiB(device, cudaGraphMemAttrUsedMemHigh)
          << ",\"rank0_graph_reserved_peak_mib\":"
          << GraphPeakMiB(device, cudaGraphMemAttrReservedMemHigh)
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
            if (!capture) return;
            auto value = outputs.at(0)->Detach();
#ifdef USE_CUDA
            // Trace files use logical NCHW order and portable FP32 values,
            // independent of how a backend stores mixed-precision activations.
            if (value->is_nhwc()) {
              value = Dispatcher::Instance().Call<T>(
                  {value->GetDevice().type(), "NchwFloat"}, value);
            } else if (value->Dtype() != DataType::kFLOAT32) {
              value = std::make_shared<Tensor>(value->To(DataType::kFLOAT32));
            }
#endif
            activations.emplace(name, std::move(value));
          }));
    }
  T final_loss;
  for (int i = 0; i < warmup + FLAGS_steps; ++i) {
    if (!probe && i == warmup) {
      group.Synchronize();
      if (group.World() > 1) group.Sum(0);
      measurement_start = Clock::now();
    }
    group.BroadcastBuffers(*model);
    opt->ZeroGrad();
    auto [logits, loss] = precision.Forward(model, ce, x, y);
    loss->Backward(precision.upstream);
    group.ReduceGradients(params, FLAGS_batch, FLAGS_batch * group.World());
    precision.Unscale(params);
    opt->Step();
    if (!probe && i + 1 == warmup + FLAGS_steps) final_loss = loss->Detach();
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
      s["probe.logits"] =
          logits->Dtype() == DataType::kFLOAT32
              ? logits
              : std::make_shared<Tensor>(logits->To(DataType::kFLOAT32));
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
    float last_loss = ScalarValue(final_loss);
    CHECK(std::isfinite(last_loss)) << "Non-finite benchmark loss";
    std::cout
        << "{\"event\":\"benchmark\",\"backend\":\"infinitrain\",\"model\":\""
        << FLAGS_model << "\",\"world\":" << group.World()
        << ",\"batch\":" << global << ",\"warmup\":" << warmup
        << ",\"steps\":" << FLAGS_steps
        << ",\"ms_step\":" << measured * 1000 / FLAGS_steps
        << ",\"images_s\":" << double(global) * FLAGS_steps / measured
        << ",\"loss_scale\":" << precision.scale << ",\"device\":\""
        << FLAGS_device << "\",\"amp\":\"" << FLAGS_amp
        << "\",\"cuda_graph\":false,\"last_loss\":" << last_loss
        << ",\"rank0_peak_device_mib\":" << group.PeakDeviceMiB()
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
#ifdef USE_CUDA
  if (!FLAGS_cuda_tuning.empty()) LoadTuning(group);
#endif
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
                std::isfinite(float(FLAGS_lr)) && float(FLAGS_lr) > 0 &&
                std::isfinite(float(FLAGS_momentum)) && FLAGS_momentum >= 0 &&
                std::isfinite(float(FLAGS_weight_decay)) &&
                FLAGS_weight_decay >= 0 && FLAGS_stop_after >= 0 &&
                FLAGS_save_every >= 0 && FLAGS_train_limit >= 0 &&
                FLAGS_train_limit <= 50000 && FLAGS_test_limit >= 0 &&
                FLAGS_test_limit <= 10000,
            "invalid training arguments");
    Require(
        FLAGS_amp == "fp32" || (FLAGS_device == "cuda" &&
                                (FLAGS_amp == "bf16" || FLAGS_amp == "fp16")),
        "choose fp32, or bf16/fp16 on CUDA");
    Require(std::isfinite(static_cast<float>(FLAGS_loss_scale)) &&
                FLAGS_loss_scale >= 0 &&
                (FLAGS_loss_scale == 0 ||
                 std::isfinite(1.f / static_cast<float>(FLAGS_loss_scale))),
            "loss scale must be zero (auto) or a finite positive float");
    Require(FLAGS_resume.empty() || FLAGS_weights.empty(),
            "choose one of --weights and --resume");
    Require(FLAGS_cuda_tuning.empty() ||
                (FLAGS_device == "cuda" && FLAGS_amp != "fp32" &&
                 FLAGS_resume.empty() &&
                 (FLAGS_mode == "train" || FLAGS_mode == "benchmark" ||
                  FLAGS_mode == "probe")),
            "--cuda_tuning requires a fresh AMP train, benchmark or "
            "probe");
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
