#include <stdint.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/conv.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/checkpoint/constants.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dataloader.h"
#include "infini_train/include/dataset.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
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
#include "example/cifar10/itbin_io.h"
#include "example/cifar10/mobilenet_v2.h"
#include "example/cifar10/resnet.h"
#include "example/common/cli.h"

DEFINE_string(
    mode, "train",
    "Execution mode: train|eval|align|verify_ckpt|verify_checkpoint_exact|"
    "ddp_verify_grad|ddp_verify_shards|bench|benchmark");
DEFINE_bool(benchmark, false,
            "Run synthetic throughput benchmark (shortcut for "
            "--mode=benchmark)");
DEFINE_bool(verify_checkpoint_exact, false,
            "Run element-exact checkpoint save/resume check (shortcut for "
            "--mode=verify_ckpt)");
DEFINE_bool(ddp_verify_grad, false,
            "Run 2-GPU DDP AllReduce gradient verification (shortcut for "
            "--mode=ddp_verify_grad)");
DEFINE_string(model, "resnet18", "Vision model: resnet18|mobilenetv2");
DEFINE_string(
    model_weights, "",
    "FP32 model.ckpt or compatible weight file for eval or a new training run");
DEFINE_string(data_dir, "", "Path to CIFAR-10 binary dataset directory");
DEFINE_string(dataset, "", "Alias for --data_dir");
DEFINE_int32(batch_size, 128, "Per-rank mini-batch size");
DEFINE_int32(bs, 0, "Alias for --batch_size (overrides when > 0)");
DEFINE_int32(epochs, 20, "Number of training epochs");
DEFINE_int32(epoch, 0, "Alias for --epochs (overrides when > 0)");
DEFINE_double(lr, 0.1, "Initial SGD learning rate");
DEFINE_double(min_lr, 0.0, "Minimum learning rate for CosineAnnealingLR");
DEFINE_double(momentum, 0.9, "SGD momentum factor");
DEFINE_double(dampening, 0.0, "SGD dampening factor");
DEFINE_double(weight_decay, 5e-4, "SGD L2 weight decay");
DEFINE_bool(nesterov, false, "Enable Nesterov momentum in SGD");
DEFINE_bool(cosine_per_step, false,
            "Step CosineAnnealingLR every batch (T_max = total_steps) instead "
            "of once per epoch (T_max = epochs)");
DEFINE_string(lr_step_mode, "",
              "Optional scheduler stepping granularity override: epoch|step");
DEFINE_bool(augment, true,
            "Enable RandomCrop(32, pad=4) + RandomHorizontalFlip(0.5)");
DEFINE_bool(no_augment, false,
            "Disable training data augmentation (alias for --augment=false)");
DEFINE_uint64(seed, 42, "Base deterministic RNG seed");
#ifdef USE_CUDA
DEFINE_string(device, "cuda", "Target device: cuda|cpu");
#else
DEFINE_string(device, "cpu", "Target device: cuda|cpu");
#endif
DEFINE_string(dtype, "float32",
              "Training compute precision: float32|bfloat16|float16");
DEFINE_string(conv_backend, "auto", "Conv2d backend: auto|custom|cudnn|im2col");
DEFINE_int32(nthread_per_process, 1, "Worker threads per process");
DEFINE_int32(log_every, 50, "Log training metrics every N steps");
DEFINE_string(save_dir, "", "Directory to save checkpoints");
DEFINE_string(ckpt_dir, "", "Alias for --save_dir / verify_ckpt output dir");
DEFINE_int32(save_every, 0,
             "Save checkpoint every N global steps (0 = only epoch end when "
             "save_dir is set)");
DEFINE_string(resume_from, "", "Checkpoint directory to resume training from");
DEFINE_bool(ddp_verify_shards, true,
            "Verify and log non-overlapping DDP dataset shard indices");
DEFINE_bool(
    trace_step1_only, false,
    "Only align step1 and dump pre-activation inputs for gradient diagnostics");
DEFINE_string(align_kind, "auto", "Alignment mode target: auto|ops|models");
DEFINE_string(goldens_dir, "",
              "Input directory of PyTorch .itbin/.bin goldens");
DEFINE_string(weights_dir, "",
              "Alias for --goldens_dir (PyTorch golden root directory)");
DEFINE_string(actuals_dir, "", "Output directory for InfiniTrain .itbin dumps");
DEFINE_string(actual_dir, "",
              "Alias for --actuals_dir (InfiniTrain output root directory)");
DEFINE_string(align_out_dir, "", "Alias for --actuals_dir");
DEFINE_int32(warmup_iters, 5, "Warmup steps for --benchmark");
DEFINE_int32(bench_iters, 20, "Timed steps for --benchmark");
DEFINE_string(bench_batch_sizes, "",
              "Optional comma-separated batch sizes for benchmark sweep "
              "(e.g. 32,64,128,256 or 'sweep')");
DEFINE_double(loss_scale, -1.0,
              "Static AMP loss scale (-1 = auto: 1024 for float16, 1 for "
              "float32/bfloat16)");
DEFINE_string(profile_report, "",
              "Optional output prefix for Profiler operator breakdown "
              "(writes <prefix>.rank<N>) when built with PROFILE_MODE");
DEFINE_int32(bench_resolution, 32,
             "Spatial resolution H=W for --mode=benchmark");
DEFINE_double(width_mult, 1.0, "Width multiplier for MobileNetV2 (> 0)");

namespace {

using namespace infini_train;
namespace cifar10 = infini_train::cifar10;

constexpr int kNumClasses = 10;

Tensor ToCpuSync(const std::shared_ptr<Tensor> &tensor) {
  CHECK_NOTNULL(tensor);
  Device src_dev = tensor->GetDevice();
  Tensor cpu = tensor->To(Device());
  if (src_dev.type() != Device::DeviceType::kCPU) {
    core::DeviceGuard guard(src_dev);
    auto *impl = core::GetDeviceGuardImpl(src_dev.type());
    impl->SynchronizeStream(impl->GetStream(src_dev));
  }
  return cpu;
}

void SyncDevice(Device device) {
  if (device.type() != Device::DeviceType::kCPU) {
    core::DeviceGuard guard(device);
    auto *impl = core::GetDeviceGuardImpl(device.type());
    impl->SynchronizeDevice(device);
  }
}

double GetPeakGpuMemMB(Device device) {
  if (device.type() == Device::DeviceType::kCPU) {
    return 0.0;
  }
  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto [used_peak_mb, reserved_peak_mb] = impl->GetMemPoolPeakMB(device);
  return static_cast<double>(std::max(used_peak_mb, reserved_peak_mb));
}

ConvBackend ParseConvBackend(const std::string &name) {
  if (name == "auto") {
    return ConvBackend::kAuto;
  }
  if (name == "custom") {
    return ConvBackend::kCustom;
  }
  if (name == "cudnn") {
    return ConvBackend::kCudnn;
  }
  if (name == "im2col") {
    return ConvBackend::kIm2ColGemm;
  }
  LOG(FATAL) << "Unsupported --conv_backend=" << name
             << " (expected auto|custom|cudnn|im2col)";
  return ConvBackend::kAuto;
}

DataType ParseComputeDtype(const std::string &name) {
  if (name == "float32" || name == "fp32") {
    return DataType::kFLOAT32;
  }
  if (name == "bfloat16" || name == "bf16") {
    return DataType::kBFLOAT16;
  }
  if (name == "float16" || name == "fp16") {
    return DataType::kFLOAT16;
  }
  LOG(FATAL) << "Unsupported --dtype=" << name
             << " (expected float32|bfloat16|float16)";
  return DataType::kFLOAT32;
}

#ifdef PROFILE_MODE
struct ScopedPauseProfiler {
  ScopedPauseProfiler() { ++g_profiling_depth; }
  ~ScopedPauseProfiler() { --g_profiling_depth; }
  ScopedPauseProfiler(const ScopedPauseProfiler &) = delete;
  ScopedPauseProfiler &operator=(const ScopedPauseProfiler &) = delete;
};
#endif

float ResolveLossScale(DataType compute_dtype) {
  if (FLAGS_loss_scale == -1.0) {
    return (compute_dtype == DataType::kFLOAT16) ? 1024.0f : 1.0f;
  }
  constexpr double kMinScale =
      static_cast<double>(std::numeric_limits<float>::min()) * 2.0;
  constexpr double kMaxScale =
      static_cast<double>(std::numeric_limits<float>::max()) * 0.5;
  CHECK(std::isfinite(FLAGS_loss_scale) && FLAGS_loss_scale >= kMinScale &&
        FLAGS_loss_scale <= kMaxScale)
      << "--loss_scale must be -1 (auto) or a finite positive float32 value in "
         "range, got "
      << FLAGS_loss_scale;
  const double inv_d = 1.0 / FLAGS_loss_scale;
  CHECK(std::isfinite(inv_d) && inv_d >= kMinScale && inv_d <= kMaxScale)
      << "1/--loss_scale overflows or underflows float32, got loss_scale="
      << FLAGS_loss_scale;
  const float scale = static_cast<float>(FLAGS_loss_scale);
  const float inv_scale = 1.0f / scale;
  CHECK(std::isfinite(scale) && scale > 0.0f && std::isfinite(inv_scale) &&
        inv_scale > 0.0f)
      << "--loss_scale=" << FLAGS_loss_scale
      << " overflows or underflows float32";
  return scale;
}

void UnscaleGradsInPlace(const std::shared_ptr<nn::Module> &model,
                         float inv_scale) {
  autograd::NoGradGuard no_grad;
  for (const auto &p : model->Parameters()) {
    if (p != nullptr && p->grad() != nullptr) {
      p->grad()->CopyFrom(p->grad()->Mul(inv_scale));
    }
  }
}

bool ResolveCosinePerStep() {
  if (FLAGS_lr_step_mode == "step" || FLAGS_lr_step_mode == "batch") {
    return true;
  }
  if (FLAGS_lr_step_mode == "epoch") {
    return false;
  }
  CHECK(FLAGS_lr_step_mode.empty())
      << "Unsupported --lr_step_mode=" << FLAGS_lr_step_mode
      << " (expected epoch|step)";
  return FLAGS_cosine_per_step;
}

bool ResolveAugmentEnabled() { return FLAGS_augment && !FLAGS_no_augment; }

std::filesystem::path ResolveGoldensInputFlag() {
  if (!FLAGS_weights_dir.empty()) {
    return FLAGS_weights_dir;
  }
  return FLAGS_goldens_dir;
}

std::filesystem::path ResolveActualsOutputFlag() {
  if (!FLAGS_actual_dir.empty()) {
    return FLAGS_actual_dir;
  }
  if (!FLAGS_align_out_dir.empty()) {
    return FLAGS_align_out_dir;
  }
  return FLAGS_actuals_dir;
}

double ResolveWidthMult() {
  CHECK(std::isfinite(FLAGS_width_mult) && FLAGS_width_mult > 0.0 &&
        FLAGS_width_mult <= 16.0)
      << "--width_mult must be finite and in (0, 16], got " << FLAGS_width_mult;
  return FLAGS_width_mult;
}

std::shared_ptr<nn::Module> BuildVisionModel(
    const std::string &model_name, Device device,
    std::optional<double> width_mult_override = std::nullopt) {
  const double wm = width_mult_override.has_value() ? *width_mult_override
                                                    : ResolveWidthMult();
  CHECK(std::isfinite(wm) && wm > 0.0 && wm <= 16.0)
      << "width_mult must be finite and in (0, 16], got " << wm;
  if (model_name == "resnet18") {
    return std::make_shared<cifar10::ResNet18>(kNumClasses, 3, 64, 1e-5f, 0.1f,
                                               device);
  }
  if (model_name == "mobilenetv2" || model_name == "mobilenet_v2") {
    return std::make_shared<cifar10::MobileNetV2>(kNumClasses, wm, 1, 1, 1e-5f,
                                                  0.1f, device);
  }
  LOG(FATAL) << "Unsupported --model=" << model_name
             << " (expected resnet18|mobilenetv2)";
  return nullptr;
}

bool HasCifar10BinaryFiles(const std::filesystem::path &root_dir) {
  if (std::filesystem::exists(root_dir / "data_batch_1.bin")) {
    return true;
  }
  if (std::filesystem::exists(root_dir / "cifar-10-batches-bin" /
                              "data_batch_1.bin")) {
    return true;
  }
  if (std::filesystem::exists(root_dir / "cifar-10-binary" /
                              "cifar-10-batches-bin" / "data_batch_1.bin")) {
    return true;
  }
  return false;
}

std::filesystem::path ResolveDatasetPath() {
  if (!FLAGS_data_dir.empty()) {
    return FLAGS_data_dir;
  }
  if (!FLAGS_dataset.empty()) {
    return FLAGS_dataset;
  }
  const std::vector<std::filesystem::path> candidates = {
      "data/cifar10",
      "../InfiniTrain/data/cifar10",
      "example/cifar10/data",
      "cifar-10-batches-bin",
      "/content/data/cifar-10-batches-bin",
      "/content/data",
  };
  for (const auto &cand : candidates) {
    if (std::filesystem::exists(cand)) {
      return cand;
    }
  }
  return "data/cifar10";
}

// Minimal JSON field readers for manifest.json metadata in --mode=align.
std::string ReadFileText(const std::filesystem::path &path) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    return "";
  }
  return std::string((std::istreambuf_iterator<char>(ifs)),
                     std::istreambuf_iterator<char>());
}

std::string ExtractMetadataBlock(const std::string &manifest_json) {
  auto pos = manifest_json.find("\"metadata\"");
  if (pos == std::string::npos) {
    return manifest_json;
  }
  auto open_brace = manifest_json.find('{', pos + 10);
  if (open_brace == std::string::npos) {
    return manifest_json;
  }
  int depth = 1;
  size_t cur = open_brace + 1;
  while (cur < manifest_json.size() && depth > 0) {
    if (manifest_json[cur] == '{') {
      ++depth;
    } else if (manifest_json[cur] == '}') {
      --depth;
    }
    ++cur;
  }
  return manifest_json.substr(open_brace, cur - open_brace);
}

std::string JsonGetString(const std::string &json, const std::string &key) {
  const std::string token = "\"" + key + "\"";
  auto pos = json.find(token);
  if (pos == std::string::npos) {
    return "";
  }
  auto colon = json.find(':', pos + token.size());
  if (colon == std::string::npos) {
    return "";
  }
  auto q1 = json.find('"', colon + 1);
  if (q1 == std::string::npos) {
    return "";
  }
  auto q2 = json.find('"', q1 + 1);
  if (q2 == std::string::npos) {
    return "";
  }
  return json.substr(q1 + 1, q2 - q1 - 1);
}

double JsonGetDouble(const std::string &json, const std::string &key,
                     double fallback) {
  const std::string token = "\"" + key + "\"";
  auto pos = json.find(token);
  if (pos == std::string::npos) {
    return fallback;
  }
  auto colon = json.find(':', pos + token.size());
  if (colon == std::string::npos) {
    return fallback;
  }
  size_t start = colon + 1;
  while (start < json.size() &&
         (json[start] == ' ' || json[start] == '\n' || json[start] == '\t')) {
    ++start;
  }
  size_t end = start;
  while (end < json.size() && json[end] != ',' && json[end] != '}' &&
         json[end] != '\n') {
    ++end;
  }
  std::stringstream ss(json.substr(start, end - start));
  double val = fallback;
  ss >> val;
  return ss.fail() ? fallback : val;
}

std::optional<double> JsonGetOptionalDouble(const std::string &json,
                                            const std::string &key) {
  const std::string token = "\"" + key + "\"";
  size_t search_pos = 0;
  size_t colon = std::string::npos;
  while (true) {
    const auto pos = json.find(token, search_pos);
    if (pos == std::string::npos) {
      return std::nullopt;
    }
    search_pos = pos + token.size();
    size_t back = pos;
    while (back > 0 && (json[back - 1] == ' ' || json[back - 1] == '\n' ||
                        json[back - 1] == '\t' || json[back - 1] == '\r')) {
      --back;
    }
    if (back == 0 || (json[back - 1] != '{' && json[back - 1] != ',')) {
      continue;
    }
    size_t fwd = pos + token.size();
    while (fwd < json.size() && (json[fwd] == ' ' || json[fwd] == '\n' ||
                                 json[fwd] == '\t' || json[fwd] == '\r')) {
      ++fwd;
    }
    if (fwd < json.size() && json[fwd] == ':') {
      colon = fwd;
      break;
    }
  }
  size_t start = colon + 1;
  while (start < json.size() && (json[start] == ' ' || json[start] == '\n' ||
                                 json[start] == '\t' || json[start] == '\r')) {
    ++start;
  }
  size_t end = start;
  while (end < json.size() && json[end] != ',' && json[end] != '}' &&
         json[end] != '\n' && json[end] != '\r') {
    ++end;
  }
  size_t delim = end;
  while (delim < json.size() && (json[delim] == ' ' || json[delim] == '\n' ||
                                 json[delim] == '\t' || json[delim] == '\r')) {
    ++delim;
  }
  CHECK(delim < json.size() && (json[delim] == ',' || json[delim] == '}'))
      << "Missing ',' or '}' delimiter after JSON key " << key;
  std::string raw = json.substr(start, end - start);
  while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t')) {
    raw.pop_back();
  }
  CHECK(!raw.empty()) << "Empty JSON value for key " << key;
  // Validate strict RFC-8259 number syntax:
  //   -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?
  size_t idx = 0;
  if (raw[idx] == '-') {
    ++idx;
    CHECK_LT(idx, raw.size()) << "Malformed JSON number for key " << key;
  }
  if (raw[idx] == '0') {
    ++idx;
  } else {
    CHECK(raw[idx] >= '1' && raw[idx] <= '9')
        << "Malformed JSON number for key " << key << ": '" << raw << "'";
    while (idx < raw.size() && raw[idx] >= '0' && raw[idx] <= '9') {
      ++idx;
    }
  }
  if (idx < raw.size() && raw[idx] == '.') {
    ++idx;
    CHECK(idx < raw.size() && raw[idx] >= '0' && raw[idx] <= '9')
        << "Malformed JSON number for key " << key << ": '" << raw << "'";
    while (idx < raw.size() && raw[idx] >= '0' && raw[idx] <= '9') {
      ++idx;
    }
  }
  if (idx < raw.size() && (raw[idx] == 'e' || raw[idx] == 'E')) {
    ++idx;
    if (idx < raw.size() && (raw[idx] == '+' || raw[idx] == '-')) {
      ++idx;
    }
    CHECK(idx < raw.size() && raw[idx] >= '0' && raw[idx] <= '9')
        << "Malformed JSON number for key " << key << ": '" << raw << "'";
    while (idx < raw.size() && raw[idx] >= '0' && raw[idx] <= '9') {
      ++idx;
    }
  }
  CHECK_EQ(idx, raw.size())
      << "Malformed JSON number for key " << key << ": '" << raw << "'";
  std::stringstream ss(raw);
  double val = 0.0;
  ss >> val;
  CHECK(!ss.fail()) << "Failed to parse JSON number for key " << key << ": '"
                    << raw << "'";
  return val;
}

bool JsonGetBool(const std::string &json, const std::string &key,
                 bool fallback) {
  const std::string token = "\"" + key + "\"";
  auto pos = json.find(token);
  if (pos == std::string::npos) {
    return fallback;
  }
  auto colon = json.find(':', pos + token.size());
  if (colon == std::string::npos) {
    return fallback;
  }
  size_t start = colon + 1;
  while (start < json.size() &&
         (json[start] == ' ' || json[start] == '\n' || json[start] == '\t')) {
    ++start;
  }
  if (json.compare(start, 4, "true") == 0) {
    return true;
  }
  if (json.compare(start, 5, "false") == 0) {
    return false;
  }
  return fallback;
}

std::vector<int64_t> JsonGetIntArray(const std::string &json,
                                     const std::string &key,
                                     const std::vector<int64_t> &fallback) {
  const std::string token = "\"" + key + "\"";
  auto pos = json.find(token);
  if (pos == std::string::npos) {
    return fallback;
  }
  auto open_arr = json.find('[', pos + token.size());
  auto close_arr = json.find(']', open_arr);
  if (open_arr == std::string::npos || close_arr == std::string::npos) {
    return fallback;
  }
  std::string body = json.substr(open_arr + 1, close_arr - open_arr - 1);
  for (char &c : body) {
    if (c == ',') {
      c = ' ';
    }
  }
  std::stringstream ss(body);
  std::vector<int64_t> values;
  int64_t v = 0;
  while (ss >> v) {
    values.push_back(v);
  }
  return values.empty() ? fallback : values;
}

std::pair<int64_t, int64_t> ToPair2(const std::vector<int64_t> &v) {
  CHECK_GE(v.size(), 2u);
  return {v[0], v[1]};
}

std::shared_ptr<Tensor> CloneTensor(const std::shared_ptr<Tensor> &src,
                                    bool requires_grad = false) {
  auto dst = std::make_shared<Tensor>(src->Dims(), src->Dtype(),
                                      src->GetDevice(), requires_grad);
  dst->CopyFrom(src);
  return dst;
}

std::shared_ptr<Tensor> MakeScalarFloatTensor(float value) {
  auto t = std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32,
                                    Device());
  *static_cast<float *>(t->DataPtr()) = value;
  return t;
}

std::shared_ptr<Tensor> MakeDeviceScalarFloatTensor(float value,
                                                    Device device) {
  auto cpu = MakeScalarFloatTensor(value);
  return std::make_shared<Tensor>(cpu->To(device));
}

void AllReduceSumSync(const nn::parallel::ProcessGroup *pg,
                      const std::shared_ptr<Tensor> &tensor) {
  if (pg == nullptr) {
    return;
  }
  auto work = pg->AllReduce(tensor, nn::parallel::comm::ReduceOpType::kSum,
                            /*async_op=*/true);
  if (work != nullptr) {
    work->Synchronize();
  }
}

void RunSingleOpCase(const std::filesystem::path &case_dir,
                     const std::filesystem::path &out_dir, Device device) {
  const std::string manifest = ReadFileText(case_dir / "manifest.json");
  const std::string meta = ExtractMetadataBlock(manifest);
  const std::string op = JsonGetString(meta, "op");
  auto inputs = cifar10::LoadItbinBundle(case_dir, device);
  std::unordered_map<std::string, std::shared_ptr<Tensor>> outputs;

  if (op == "Conv2d") {
    auto x = CloneTensor(inputs.at("input"), true);
    auto w = CloneTensor(inputs.at("weight"), true);
    std::shared_ptr<Tensor> b = nullptr;
    if (inputs.contains("bias")) {
      b = CloneTensor(inputs.at("bias"), true);
    }
    auto stride = ToPair2(JsonGetIntArray(meta, "stride", {1, 1}));
    auto padding = ToPair2(JsonGetIntArray(meta, "padding", {0, 0}));
    auto dilation = ToPair2(JsonGetIntArray(meta, "dilation", {1, 1}));
    auto groups = static_cast<int64_t>(JsonGetDouble(meta, "groups", 1.0));
    auto y = nn::function::Conv2d(x, w, b, stride, padding, dilation, groups);
    y->Backward(inputs.at("grad_output"));
    outputs["output"] = y->Detach();
    outputs["grad_input"] = x->grad();
    outputs["grad_weight"] = w->grad();
    if (b != nullptr && b->grad() != nullptr) {
      outputs["grad_bias"] = b->grad();
    }
  } else if (op == "BatchNorm2d") {
    auto x = CloneTensor(inputs.at("input"), true);
    auto w = CloneTensor(inputs.at("weight"), true);
    auto b = CloneTensor(inputs.at("bias"), true);
    auto rm = CloneTensor(inputs.at("running_mean_in"), false);
    auto rv = CloneTensor(inputs.at("running_var_in"), false);
    bool training = JsonGetBool(meta, "training", true);
    auto momentum = static_cast<float>(JsonGetDouble(meta, "momentum", 0.1));
    auto eps = static_cast<float>(JsonGetDouble(meta, "eps", 1e-5));
    auto y =
        nn::function::BatchNorm2d(x, rm, rv, w, b, training, momentum, eps);
    y->Backward(inputs.at("grad_output"));
    outputs["output"] = y->Detach();
    outputs["running_mean_out"] = rm;
    outputs["running_var_out"] = rv;
    outputs["grad_input"] = x->grad();
    outputs["grad_weight"] = w->grad();
    outputs["grad_bias"] = b->grad();
  } else if (op == "ReLU") {
    auto x = CloneTensor(inputs.at("input"), true);
    auto y = nn::function::ReLU(x);
    y->Backward(inputs.at("grad_output"));
    outputs["output"] = y->Detach();
    outputs["grad_input"] = x->grad();
  } else if (op == "ReLU6") {
    auto x = CloneTensor(inputs.at("input"), true);
    auto y = nn::function::ReLU6(x);
    y->Backward(inputs.at("grad_output"));
    outputs["output"] = y->Detach();
    outputs["grad_input"] = x->grad();
  } else if (op == "MaxPool2d") {
    auto x = CloneTensor(inputs.at("input"), true);
    auto kernel_vec = JsonGetIntArray(meta, "kernel_size", {2, 2});
    auto stride_vec = JsonGetIntArray(meta, "stride", kernel_vec);
    auto pad_vec = JsonGetIntArray(meta, "padding", {0, 0});
    auto y =
        nn::function::MaxPool2d(x, ToPair2(kernel_vec), ToPair2(stride_vec),
                                ToPair2(pad_vec), {1, 1}, false);
    y->Backward(inputs.at("grad_output"));
    outputs["output"] = y->Detach();
    outputs["grad_input"] = x->grad();
  } else if (op == "AdaptiveAvgPool2d") {
    auto x = CloneTensor(inputs.at("input"), true);
    auto out_sz = ToPair2(JsonGetIntArray(meta, "output_size", {1, 1}));
    auto y = nn::function::AdaptiveAvgPool2d(x, out_sz);
    y->Backward(inputs.at("grad_output"));
    outputs["output"] = y->Detach();
    outputs["grad_input"] = x->grad();
  } else if (op == "Flatten") {
    auto x = CloneTensor(inputs.at("input"), true);
    auto start_dim =
        static_cast<int64_t>(JsonGetDouble(meta, "start_dim", 1.0));
    auto end_dim = static_cast<int64_t>(JsonGetDouble(meta, "end_dim", -1.0));
    auto y = nn::function::Flatten(x, start_dim, end_dim);
    y->Backward(inputs.at("grad_output"));
    outputs["output"] = y->Detach();
    outputs["grad_input"] = x->grad();
  } else if (op == "Add") {
    auto a = CloneTensor(inputs.at("input_a"), true);
    auto b = CloneTensor(inputs.at("input_b"), true);
    auto y = nn::function::Add(a, b);
    y->Backward(inputs.at("grad_output"));
    outputs["output"] = y->Detach();
    outputs["grad_input_a"] = a->grad();
    outputs["grad_input_b"] = b->grad();
  } else {
    LOG(WARNING) << "Skipping unrecognized op bundle " << case_dir << " (op='"
                 << op << "')";
    return;
  }

  cifar10::SaveItbinBundle(out_dir, outputs);
  LOG(INFO) << "[ALIGN-OP] Materialized " << case_dir.filename().string()
            << " -> " << out_dir;
}

void LoadModelFromGoldenBundle(
    nn::Module *model,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>> &bundle) {
  std::unordered_map<std::string, std::shared_ptr<Tensor>> state_dict;
  for (const auto &[key, tensor] : bundle) {
    if (key.starts_with("param.")) {
      state_dict.emplace(key.substr(6), tensor);
    } else if (key.starts_with("buffer.")) {
      const std::string buf_name = key.substr(7);
      if (!buf_name.ends_with("num_batches_tracked")) {
        state_dict.emplace(buf_name, tensor);
      }
    }
  }
  model->LoadStateDict(state_dict);
}

void CollectModelParamsAndBuffers(
    const nn::Module &model,
    std::unordered_map<std::string, std::shared_ptr<Tensor>> *out) {
  for (const auto &[name, param] : model.NamedParameters()) {
    (*out)["param." + name] = param->Detach();
  }
  for (const auto &[name, buf] : model.NamedBuffers()) {
    if (!name.ends_with("num_batches_tracked")) {
      (*out)["buffer." + name] = buf->Detach();
    }
  }
}

void RunModelGoldenDir(const std::string &model_name,
                       const std::filesystem::path &model_goldens_dir,
                       const std::filesystem::path &model_actuals_dir,
                       Device device) {
  const auto init_dir = model_goldens_dir / "init";
  CHECK(std::filesystem::is_directory(init_dir))
      << "Missing init/ bundle in " << model_goldens_dir;
  const auto init_bundle = cifar10::LoadItbinBundle(init_dir, Device());
  const std::string init_meta =
      ExtractMetadataBlock(ReadFileText(init_dir / "manifest.json"));
  const auto default_lr =
      static_cast<float>(JsonGetDouble(init_meta, "lr", 0.1));
  const auto default_mom =
      static_cast<float>(JsonGetDouble(init_meta, "momentum", 0.9));
  const auto default_wd =
      static_cast<float>(JsonGetDouble(init_meta, "weight_decay", 5e-4));
  const auto default_tmax =
      static_cast<int64_t>(JsonGetDouble(init_meta, "cosine_t_max", 20.0));
  const auto default_eta_min =
      static_cast<float>(JsonGetDouble(init_meta, "cosine_eta_min", 0.0));
  const bool default_sched_every_batch =
      JsonGetBool(init_meta, "scheduler_step_every_batch", true);

  nn::CrossEntropyLoss loss_fn;
  loss_fn.To(device);

  auto run_single_step_case =
      [&](const std::filesystem::path &case_dir,
          const std::filesystem::path &out_dir,
          const std::unordered_map<std::string, std::shared_ptr<Tensor>>
              &start_bundle,
          bool train_mode) {
        const std::string case_meta =
            ExtractMetadataBlock(ReadFileText(case_dir / "manifest.json"));
        const auto case_lr =
            static_cast<float>(JsonGetDouble(case_meta, "lr", default_lr));
        const auto case_mom = static_cast<float>(
            JsonGetDouble(case_meta, "momentum", default_mom));
        const auto case_wd = static_cast<float>(
            JsonGetDouble(case_meta, "weight_decay", default_wd));

        const auto opt_case_wm = JsonGetOptionalDouble(case_meta, "width_mult");
        if (opt_case_wm.has_value()) {
          CHECK(std::isfinite(*opt_case_wm) && *opt_case_wm > 0.0 &&
                *opt_case_wm <= 16.0)
              << "Invalid width_mult in case metadata: " << *opt_case_wm;
        }
        const double case_wm = opt_case_wm.value_or(1.0);
        auto model = BuildVisionModel(model_name, device, case_wm);
        LoadModelFromGoldenBundle(model.get(), start_bundle);
        model->Train(train_mode);

        if (FLAGS_trace_step1_only) {
          const auto trace_dir = out_dir / "preactivation";
          std::filesystem::create_directories(trace_dir);
          for (const auto &[name, child] : model->NamedModules()) {
            if (child->type() == nn::ReLU::kType ||
                child->type() == nn::ReLU6::kType) {
              child->RegisterForwardPreHook(
                  [path = trace_dir / (name + ".bin")](nn::Module *,
                                                       const auto &inputs) {
                    cifar10::SaveItbinTensor(path, inputs.at(0));
                  });
            }
          }
        }

        auto ref_bundle = cifar10::LoadItbinBundle(case_dir, device);
        optimizers::SGD opt(model->NamedParameters(), case_lr, case_mom, 0.0f,
                            case_wd, false);
        opt.ZeroGrad();
        auto logits = (*model)({ref_bundle.at("input")})[0];
        auto loss = loss_fn({logits, ref_bundle.at("labels")})[0];
        loss->Backward();

        std::unordered_map<std::string, std::shared_ptr<Tensor>> actual;
        actual["logits"] = logits->Detach();
        actual["loss"] = loss->Detach();
        for (const auto &[name, param] : model->NamedParameters()) {
          if (param->grad() != nullptr) {
            actual["grad." + name] = param->grad()->Detach();
          }
        }
        opt.Step();
        CollectModelParamsAndBuffers(*model, &actual);
        cifar10::SaveItbinBundle(out_dir, actual);
        LOG(INFO) << "[ALIGN-MODEL] Materialized " << model_name << "/"
                  << case_dir.filename().string();
      };

  bool ran_case = false;
  if (std::filesystem::is_directory(model_goldens_dir / "step1")) {
    ran_case = true;
    run_single_step_case(model_goldens_dir / "step1",
                         model_actuals_dir / "step1", init_bundle, true);
  }

  if (FLAGS_trace_step1_only) {
    CHECK(ran_case) << "Missing step1/ bundle in " << model_goldens_dir;
    return;
  }

  std::vector<std::filesystem::path> all_subdirs;
  for (const auto &entry :
       std::filesystem::directory_iterator(model_goldens_dir)) {
    if (entry.is_directory()) {
      all_subdirs.push_back(entry.path());
    }
  }
  std::sort(all_subdirs.begin(), all_subdirs.end());

  std::unordered_map<std::string, std::shared_ptr<Tensor>> post_steps_bundle;
  for (const auto &sub_path : all_subdirs) {
    const std::string sub_name = sub_path.filename().string();
    if (!sub_name.starts_with("steps")) {
      continue;
    }
    const std::string meta =
        ExtractMetadataBlock(ReadFileText(sub_path / "manifest.json"));
    const int num_steps =
        static_cast<int>(JsonGetDouble(meta, "num_steps", 10.0));
    CHECK_GT(num_steps, 0);
    ran_case = true;
    const auto steps_lr =
        static_cast<float>(JsonGetDouble(meta, "lr", default_lr));
    const auto steps_mom =
        static_cast<float>(JsonGetDouble(meta, "momentum", default_mom));
    const auto steps_wd =
        static_cast<float>(JsonGetDouble(meta, "weight_decay", default_wd));
    const auto steps_tmax = static_cast<int64_t>(
        JsonGetDouble(meta, "cosine_t_max", static_cast<double>(default_tmax)));
    const auto steps_eta_min = static_cast<float>(
        JsonGetDouble(meta, "cosine_eta_min", default_eta_min));
    const bool sched_every_batch = JsonGetBool(
        meta, "scheduler_step_every_batch", default_sched_every_batch);

    const auto opt_steps_wm = JsonGetOptionalDouble(meta, "width_mult");
    if (opt_steps_wm.has_value()) {
      CHECK(std::isfinite(*opt_steps_wm) && *opt_steps_wm > 0.0 &&
            *opt_steps_wm <= 16.0)
          << "Invalid width_mult in steps10 metadata: " << *opt_steps_wm;
    }
    const double steps_wm = opt_steps_wm.value_or(1.0);
    auto model = BuildVisionModel(model_name, device, steps_wm);
    LoadModelFromGoldenBundle(model.get(), init_bundle);
    model->Train(true);
    auto opt = std::make_shared<optimizers::SGD>(
        model->NamedParameters(), steps_lr, steps_mom, 0.0f, steps_wd, false);
    auto sched = LRScheduler::Create<lr_schedulers::CosineAnnealingLR>(
        opt, steps_tmax, steps_eta_min);

    auto ref_bundle = cifar10::LoadItbinBundle(sub_path, device);
    std::unordered_map<std::string, std::shared_ptr<Tensor>> actual;
    std::vector<float> losses;
    std::vector<float> lrs;
    std::shared_ptr<Tensor> last_logits = nullptr;
    std::shared_ptr<Tensor> last_loss = nullptr;

    for (int s = 0; s < num_steps; ++s) {
      lrs.push_back(opt->learning_rate());
      opt->ZeroGrad();
      const std::string prefix = std::format("step_{:02d}", s);
      auto bx = ref_bundle.at(prefix + ".input");
      auto by = ref_bundle.at(prefix + ".labels");
      auto logits = (*model)({bx})[0];
      auto loss = loss_fn({logits, by})[0];
      loss->Backward();

      Tensor loss_cpu = ToCpuSync(loss);
      losses.push_back(*static_cast<const float *>(loss_cpu.DataPtr()));
      actual[prefix + ".loss"] = loss->Detach();
      last_logits = logits->Detach();
      last_loss = loss->Detach();

      if (s == num_steps - 1) {
        for (const auto &[name, param] : model->NamedParameters()) {
          if (param->grad() != nullptr) {
            actual["grad." + name] = param->grad()->Detach();
          }
        }
      }
      opt->Step();
      if (sched_every_batch) {
        sched->Step();
      }
    }

    actual["loss_curve"] = std::make_shared<Tensor>(
        losses.data(),
        std::vector<int64_t>{static_cast<int64_t>(losses.size())},
        DataType::kFLOAT32, Device());
    actual["lr_curve"] = std::make_shared<Tensor>(
        lrs.data(), std::vector<int64_t>{static_cast<int64_t>(lrs.size())},
        DataType::kFLOAT32, Device());
    if (last_logits != nullptr && last_loss != nullptr) {
      actual["logits"] = last_logits;
      actual["loss"] = last_loss;
    }
    CollectModelParamsAndBuffers(*model, &actual);
    cifar10::SaveItbinBundle(model_actuals_dir / sub_name, actual);
    post_steps_bundle = cifar10::LoadItbinBundle(sub_path, Device());
    LOG(INFO) << "[ALIGN-MODEL] Materialized " << model_name << "/" << sub_name;
  }

  for (const auto &sub_path : all_subdirs) {
    const std::string sub_name = sub_path.filename().string();
    if (!sub_name.starts_with("matrix_")) {
      continue;
    }
    const std::string meta =
        ExtractMetadataBlock(ReadFileText(sub_path / "manifest.json"));
    const bool train_mode = JsonGetBool(meta, "train_mode", true);
    const auto &base_bundle = (!train_mode && !post_steps_bundle.empty())
                                  ? post_steps_bundle
                                  : init_bundle;
    ran_case = true;
    run_single_step_case(sub_path, model_actuals_dir / sub_name, base_bundle,
                         train_mode);
  }

  if (std::filesystem::is_directory(model_goldens_dir / "matrix")) {
    std::vector<std::filesystem::path> nested_matrix;
    for (const auto &entry :
         std::filesystem::directory_iterator(model_goldens_dir / "matrix")) {
      if (entry.is_directory()) {
        nested_matrix.push_back(entry.path());
      }
    }
    std::sort(nested_matrix.begin(), nested_matrix.end());
    for (const auto &mcase : nested_matrix) {
      const std::string meta =
          ExtractMetadataBlock(ReadFileText(mcase / "manifest.json"));
      const bool train_mode = JsonGetBool(meta, "train_mode", true);
      const auto &base_bundle = (!train_mode && !post_steps_bundle.empty())
                                    ? post_steps_bundle
                                    : init_bundle;
      ran_case = true;
      run_single_step_case(mcase,
                           model_actuals_dir / "matrix" / mcase.filename(),
                           base_bundle, train_mode);
    }
  }
  CHECK(ran_case) << "No model test cases in " << model_goldens_dir;
}

void RunOpsGoldenDir(const std::filesystem::path &ops_goldens_dir,
                     const std::filesystem::path &ops_actuals_dir,
                     Device device) {
  if (std::filesystem::exists(ops_goldens_dir / "manifest.json")) {
    RunSingleOpCase(ops_goldens_dir, ops_actuals_dir, device);
    return;
  }
  std::vector<std::filesystem::path> subdirs;
  for (const auto &entry :
       std::filesystem::directory_iterator(ops_goldens_dir)) {
    if (entry.is_directory()) {
      subdirs.push_back(entry.path());
    }
  }
  CHECK(!subdirs.empty()) << "No operator cases in " << ops_goldens_dir;
  std::sort(subdirs.begin(), subdirs.end());
  for (const auto &sub : subdirs) {
    RunSingleOpCase(sub, ops_actuals_dir / sub.filename(), device);
  }
}

void RunModelsGoldenRoot(const std::filesystem::path &models_goldens_dir,
                         const std::filesystem::path &models_actuals_dir,
                         Device device) {
  if (std::filesystem::is_directory(models_goldens_dir / "init")) {
    RunModelGoldenDir(FLAGS_model, models_goldens_dir, models_actuals_dir,
                      device);
    return;
  }
  const std::vector<std::string> model_names = {"resnet18", "mobilenetv2"};
  bool found_model = false;
  for (const auto &m : model_names) {
    if (std::filesystem::is_directory(models_goldens_dir / m / "init")) {
      found_model = true;
      RunModelGoldenDir(m, models_goldens_dir / m, models_actuals_dir / m,
                        device);
    }
  }
  CHECK(found_model) << "No model bundles in " << models_goldens_dir;
}

int RunAlignMode(Device device) {
  CHECK(FLAGS_align_kind == "auto" || FLAGS_align_kind == "ops" ||
        FLAGS_align_kind == "models")
      << "Unknown --align_kind=" << FLAGS_align_kind;
  SetConvBackend(ParseConvBackend(FLAGS_conv_backend));
  std::filesystem::path goldens = ResolveGoldensInputFlag();
  if (goldens.empty()) {
    const std::vector<std::filesystem::path> candidates = {
        "example/cifar10/weights/goldens",
        "goldens/ops",
        "../goldens/ops",
        "example/cifar10/weights/goldens_ops",
        "goldens/models",
        "example/cifar10/weights/goldens_models",
    };
    for (const auto &c : candidates) {
      if (std::filesystem::exists(c)) {
        goldens = c;
        break;
      }
    }
  }
  std::filesystem::path actuals = ResolveActualsOutputFlag();
  if (actuals.empty()) {
    actuals = "actuals/ops";
  }
  CHECK(!goldens.empty() && std::filesystem::exists(goldens))
      << "Golden directory not found: " << goldens;

  const bool has_ops_subdir = std::filesystem::is_directory(goldens / "ops");
  const bool has_models_subdir =
      std::filesystem::is_directory(goldens / "models");
  if (FLAGS_align_kind == "auto" && (has_ops_subdir || has_models_subdir)) {
    if (has_ops_subdir) {
      RunOpsGoldenDir(goldens / "ops", actuals / "ops", device);
    }
    if (has_models_subdir) {
      RunModelsGoldenRoot(goldens / "models", actuals / "models", device);
    }
    return 0;
  }

  bool is_ops = (FLAGS_align_kind == "ops");
  if (FLAGS_align_kind == "auto") {
    is_ops = std::filesystem::exists(goldens / "cases_index.json");
    if (!is_ops && !std::filesystem::exists(goldens / "init") &&
        !std::filesystem::exists(goldens / "resnet18" / "init") &&
        !std::filesystem::exists(goldens / "mobilenetv2" / "init")) {
      is_ops = true;
    }
  }

  if (is_ops) {
    RunOpsGoldenDir(goldens, actuals, device);
  } else {
    RunModelsGoldenRoot(goldens, actuals, device);
  }
  return 0;
}

struct TensorDiffStats {
  float max_abs = 0.0f;
  double rel_l2 = 0.0;
};

TensorDiffStats ComputeTensorDiffStats(const std::shared_ptr<Tensor> &actual,
                                       const std::shared_ptr<Tensor> &ref) {
  Tensor a_cpu = ToCpuSync(actual);
  Tensor b_cpu = ToCpuSync(ref);
  CHECK(a_cpu.Dims() == b_cpu.Dims());
  CHECK_EQ(static_cast<int>(a_cpu.Dtype()), static_cast<int>(b_cpu.Dtype()));
  const auto *pa = static_cast<const float *>(a_cpu.DataPtr());
  const auto *pb = static_cast<const float *>(b_cpu.DataPtr());
  float max_diff = 0.0f;
  double diff_sq = 0.0;
  double ref_sq = 0.0;
  for (size_t i = 0; i < a_cpu.NumElements(); ++i) {
    const float d = std::fabs(pa[i] - pb[i]);
    max_diff = std::max(max_diff, d);
    const double dd = static_cast<double>(pa[i]) - static_cast<double>(pb[i]);
    diff_sq += dd * dd;
    ref_sq += static_cast<double>(pb[i]) * static_cast<double>(pb[i]);
  }
  const double rel_l2 = std::sqrt(diff_sq) / (std::sqrt(ref_sq) + 1e-12);
  return {max_diff, rel_l2};
}

float MaxAbsTensorDiff(const std::shared_ptr<Tensor> &a,
                       const std::shared_ptr<Tensor> &b) {
  return ComputeTensorDiffStats(a, b).max_abs;
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
MakeDeterministicBatch(std::mt19937 *rng, int64_t batch_size, Device device,
                       int64_t resolution = 32) {
  CHECK_GT(batch_size, 0);
  CHECK_GT(resolution, 0);
  CHECK_LE(resolution, 16384);
  const uint64_t max_bytes =
      static_cast<uint64_t>(std::numeric_limits<size_t>::max());
  const uint64_t pixels_u64 = 3ULL * static_cast<uint64_t>(resolution) *
                              static_cast<uint64_t>(resolution);
  const uint64_t bytes_per_img = pixels_u64 * sizeof(float);
  CHECK_LE(static_cast<uint64_t>(batch_size), max_bytes / bytes_per_img)
      << "Synthetic batch byte size overflows size_t";
  const size_t total_elems =
      static_cast<size_t>(batch_size) * static_cast<size_t>(pixels_u64);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  std::uniform_int_distribution<int64_t> label_dist(0, kNumClasses - 1);

  std::vector<float> img_data(total_elems);
  for (float &v : img_data) {
    v = norm(*rng);
  }
  auto x_cpu = std::make_shared<Tensor>(
      img_data.data(),
      std::vector<int64_t>{batch_size, 3, resolution, resolution},
      DataType::kFLOAT32, Device());

  auto y_cpu = std::make_shared<Tensor>(std::vector<int64_t>{batch_size},
                                        DataType::kINT64, Device());
  auto *y_ptr = static_cast<int64_t *>(y_cpu->DataPtr());
  for (int64_t i = 0; i < batch_size; ++i) {
    y_ptr[i] = label_dist(*rng);
  }

  return {std::make_shared<Tensor>(x_cpu->To(device)),
          std::make_shared<Tensor>(y_cpu->To(device))};
}

int RunVerifyCkptMode(Device device) {
  SetConvBackend(ParseConvBackend(FLAGS_conv_backend));
  std::filesystem::path out_dir =
      !FLAGS_ckpt_dir.empty() ? FLAGS_ckpt_dir : FLAGS_save_dir;
  if (out_dir.empty()) {
    out_dir = ResolveActualsOutputFlag();
  }
  if (out_dir.empty()) {
    out_dir = "actuals/ckpt";
  }
  const auto ckpt_store = out_dir / "saved_checkpoint";
  std::filesystem::create_directories(out_dir);
  CHECK(std::filesystem::is_empty(out_dir))
      << "Checkpoint verification requires a new or empty directory: "
      << out_dir;

  constexpr int kStepsBeforeSave = 2;
  constexpr int kStepsAfterResume = 2;
  constexpr int kTotalSteps = kStepsBeforeSave + kStepsAfterResume;
  constexpr int64_t kVerifyBatchSize = 4;

  const auto data_path = ResolveDatasetPath();
  const bool use_real_dataset = HasCifar10BinaryFiles(data_path);

  nn::CrossEntropyLoss loss_fn;
  loss_fn.To(device);

  // 1. Uninterrupted N + M steps
  nn::init::ManualSeed(FLAGS_seed);
  std::mt19937 rng_uninterrupted(static_cast<uint32_t>(FLAGS_seed + 101));
  std::shared_ptr<cifar10::CIFAR10Dataset> ds_a;
  std::unique_ptr<DistributedDataLoader> loader_a;
  if (use_real_dataset) {
    ds_a = std::make_shared<cifar10::CIFAR10Dataset>(data_path, /*train=*/true,
                                                     /*augment=*/true,
                                                     FLAGS_seed + 101);
    loader_a = std::make_unique<DistributedDataLoader>(
        ds_a, kVerifyBatchSize, /*ddp_rank=*/0, /*ddp_world_size=*/1,
        /*shuffle=*/true, FLAGS_seed, /*drop_last=*/false);
    loader_a->SetEpoch(0);
  }

  auto model_a = BuildVisionModel(FLAGS_model, device);
  model_a->Train(true);
  auto opt_a = std::make_shared<optimizers::SGD>(
      model_a->NamedParameters(), static_cast<float>(FLAGS_lr),
      static_cast<float>(FLAGS_momentum), static_cast<float>(FLAGS_dampening),
      static_cast<float>(FLAGS_weight_decay), FLAGS_nesterov);
  auto sched_a = LRScheduler::Create<lr_schedulers::CosineAnnealingLR>(
      opt_a, 20, static_cast<float>(FLAGS_min_lr));

  std::vector<float> losses_a;
  std::vector<float> lrs_a;
  std::shared_ptr<Tensor> last_logits_a = nullptr;
  std::shared_ptr<Tensor> last_loss_a = nullptr;

  std::optional<DataLoaderIterator> iter_a;
  if (use_real_dataset) {
    iter_a.emplace(loader_a->begin());
  }
  for (int step = 0; step < kTotalSteps; ++step) {
    lrs_a.push_back(opt_a->learning_rate());
    std::shared_ptr<Tensor> bx;
    std::shared_ptr<Tensor> by;
    if (use_real_dataset) {
      auto [img_cpu, lbl_cpu] = **iter_a;
      ++(*iter_a);
      bx = std::make_shared<Tensor>(img_cpu->To(device));
      by = std::make_shared<Tensor>(lbl_cpu->To(device));
    } else {
      std::tie(bx, by) =
          MakeDeterministicBatch(&rng_uninterrupted, kVerifyBatchSize, device);
    }
    opt_a->ZeroGrad();
    auto logits = (*model_a)({bx})[0];
    auto loss = loss_fn({logits, by})[0];
    loss->Backward();
    Tensor loss_cpu = ToCpuSync(loss);
    losses_a.push_back(*static_cast<const float *>(loss_cpu.DataPtr()));
    last_logits_a = logits->Detach();
    last_loss_a = loss->Detach();
    opt_a->Step();
    sched_a->Step();
  }

  std::unordered_map<std::string, std::shared_ptr<Tensor>> bundle_a;
  CollectModelParamsAndBuffers(*model_a, &bundle_a);
  for (const auto &[k, v] : opt_a->StateDict()) {
    bundle_a["opt." + k] = v->Detach();
  }
  bundle_a["loss_curve"] = std::make_shared<Tensor>(
      losses_a.data(),
      std::vector<int64_t>{static_cast<int64_t>(losses_a.size())},
      DataType::kFLOAT32, Device());
  bundle_a["lr_curve"] = std::make_shared<Tensor>(
      lrs_a.data(), std::vector<int64_t>{static_cast<int64_t>(lrs_a.size())},
      DataType::kFLOAT32, Device());
  bundle_a["logits"] = last_logits_a;
  bundle_a["loss"] = last_loss_a;
  cifar10::SaveItbinBundle(out_dir / "uninterrupted", bundle_a);

  // 2. N steps -> Save -> Cold Load into fresh instances -> M steps
  nn::init::ManualSeed(FLAGS_seed);
  std::mt19937 rng_before_save(static_cast<uint32_t>(FLAGS_seed + 101));
  std::shared_ptr<cifar10::CIFAR10Dataset> ds_b1;
  std::unique_ptr<DistributedDataLoader> loader_b1;
  if (use_real_dataset) {
    ds_b1 = std::make_shared<cifar10::CIFAR10Dataset>(data_path, /*train=*/true,
                                                      /*augment=*/true,
                                                      FLAGS_seed + 101);
    loader_b1 = std::make_unique<DistributedDataLoader>(
        ds_b1, kVerifyBatchSize, /*ddp_rank=*/0, /*ddp_world_size=*/1,
        /*shuffle=*/true, FLAGS_seed, /*drop_last=*/false);
    loader_b1->SetEpoch(0);
  }

  auto model_b1 = BuildVisionModel(FLAGS_model, device);
  model_b1->Train(true);
  auto opt_b1 = std::make_shared<optimizers::SGD>(
      model_b1->NamedParameters(), static_cast<float>(FLAGS_lr),
      static_cast<float>(FLAGS_momentum), static_cast<float>(FLAGS_dampening),
      static_cast<float>(FLAGS_weight_decay), FLAGS_nesterov);
  auto sched_b1 = LRScheduler::Create<lr_schedulers::CosineAnnealingLR>(
      opt_b1, 20, static_cast<float>(FLAGS_min_lr));

  std::vector<float> losses_b;
  std::vector<float> lrs_b;
  std::optional<DataLoaderIterator> iter_b1;
  if (use_real_dataset) {
    iter_b1.emplace(loader_b1->begin());
  }
  for (int step = 0; step < kStepsBeforeSave; ++step) {
    lrs_b.push_back(opt_b1->learning_rate());
    std::shared_ptr<Tensor> bx;
    std::shared_ptr<Tensor> by;
    if (use_real_dataset) {
      auto [img_cpu, lbl_cpu] = **iter_b1;
      ++(*iter_b1);
      bx = std::make_shared<Tensor>(img_cpu->To(device));
      by = std::make_shared<Tensor>(lbl_cpu->To(device));
    } else {
      std::tie(bx, by) =
          MakeDeterministicBatch(&rng_before_save, kVerifyBatchSize, device);
    }
    opt_b1->ZeroGrad();
    auto logits = (*model_b1)({bx})[0];
    auto loss = loss_fn({logits, by})[0];
    loss->Backward();
    Tensor loss_cpu = ToCpuSync(loss);
    losses_b.push_back(*static_cast<const float *>(loss_cpu.DataPtr()));
    opt_b1->Step();
    sched_b1->Step();
  }

  TrainerState save_state{
      .global_step = kStepsBeforeSave,
      .consumed_train_samples = kStepsBeforeSave * kVerifyBatchSize,
      .epoch = 0,
      .step_in_epoch = kStepsBeforeSave,
      .base_seed = FLAGS_seed,
  };
  Checkpoint::Save(ckpt_store, *model_b1, opt_b1.get(), save_state,
                   sched_b1.get());
  std::ostringstream rng_oss;
  rng_oss << rng_before_save;
  Checkpoint::CheckpointRngState saved_rng{
      .cpu_rng_state = nn::init::GetGeneratorState(),
      .dataloader_rng_state =
          use_real_dataset ? std::to_string(save_state.epoch) : rng_oss.str(),
      .dataset_aug_rng_state =
          use_real_dataset ? ds_b1->GetRngState() : rng_oss.str(),
      .extra_rng_bytes = {},
  };
  Checkpoint::SaveRngState(ckpt_store, 0, saved_rng);

  std::unordered_map<std::string, std::shared_ptr<Tensor>> pre_save_snapshot;
  CollectModelParamsAndBuffers(*model_b1, &pre_save_snapshot);
  for (const auto &[k, v] : opt_b1->StateDict()) {
    pre_save_snapshot["opt." + k] = v->Detach();
  }

  // Construct fresh model/optimizer/scheduler with a different seed
  nn::init::ManualSeed(FLAGS_seed + 9999);
  auto model_b2 = BuildVisionModel(FLAGS_model, device);
  model_b2->Train(true);
  auto opt_b2 = std::make_shared<optimizers::SGD>(
      model_b2->NamedParameters(), static_cast<float>(FLAGS_lr),
      static_cast<float>(FLAGS_momentum), static_cast<float>(FLAGS_dampening),
      static_cast<float>(FLAGS_weight_decay), FLAGS_nesterov);
  auto sched_b2 = LRScheduler::Create<lr_schedulers::CosineAnnealingLR>(
      opt_b2, 20, static_cast<float>(FLAGS_min_lr));

  TrainerState loaded_state;
  Checkpoint::Load(ckpt_store, *model_b2, opt_b2.get(), loaded_state,
                   sched_b2.get());
  CHECK_EQ(loaded_state.global_step, save_state.global_step);
  CHECK_EQ(loaded_state.consumed_train_samples,
           save_state.consumed_train_samples);
  CHECK_EQ(loaded_state.epoch, save_state.epoch);
  CHECK_EQ(loaded_state.step_in_epoch, save_state.step_in_epoch);
  CHECK_EQ(loaded_state.base_seed, save_state.base_seed);
  CHECK_EQ(sched_b2->last_step(), sched_b1->last_step());
  CHECK_EQ(opt_b2->learning_rate(), opt_b1->learning_rate());

  std::unordered_map<std::string, std::shared_ptr<Tensor>> post_load_snapshot;
  CollectModelParamsAndBuffers(*model_b2, &post_load_snapshot);
  for (const auto &[k, v] : opt_b2->StateDict()) {
    post_load_snapshot["opt." + k] = v->Detach();
  }
  float reload_diff = 0.0f;
  for (const auto &[key, tensor_pre] : pre_save_snapshot) {
    CHECK(post_load_snapshot.contains(key)) << "Missing post-load key: " << key;
    reload_diff = std::max(
        reload_diff, MaxAbsTensorDiff(tensor_pre, post_load_snapshot[key]));
  }

  Checkpoint::CheckpointRngState loaded_rng;
  CHECK(Checkpoint::LoadRngState(ckpt_store, 0, &loaded_rng));
  nn::init::SetGeneratorState(loaded_rng.cpu_rng_state);

  std::mt19937 rng_resumed;
  std::shared_ptr<cifar10::CIFAR10Dataset> ds_b2;
  std::unique_ptr<DistributedDataLoader> loader_b2;
  if (use_real_dataset) {
    ds_b2 = std::make_shared<cifar10::CIFAR10Dataset>(
        data_path, /*train=*/true, /*augment=*/true, FLAGS_seed + 9999);
    ds_b2->SetRngState(loaded_rng.dataset_aug_rng_state);
    loader_b2 = std::make_unique<DistributedDataLoader>(
        ds_b2, kVerifyBatchSize, /*ddp_rank=*/0, /*ddp_world_size=*/1,
        /*shuffle=*/true, loaded_state.base_seed, /*drop_last=*/false);
    loader_b2->SetEpoch(loaded_state.epoch);
    loader_b2->SetStartBatchIndex(
        static_cast<size_t>(loaded_state.step_in_epoch));
  } else {
    std::istringstream rng_iss(loaded_rng.dataloader_rng_state);
    rng_iss >> rng_resumed;
  }

  std::shared_ptr<Tensor> last_logits_b = nullptr;
  std::shared_ptr<Tensor> last_loss_b = nullptr;
  std::optional<DataLoaderIterator> iter_b2;
  if (use_real_dataset) {
    iter_b2.emplace(loader_b2->begin());
  }
  for (int step = kStepsBeforeSave; step < kTotalSteps; ++step) {
    lrs_b.push_back(opt_b2->learning_rate());
    std::shared_ptr<Tensor> bx;
    std::shared_ptr<Tensor> by;
    if (use_real_dataset) {
      auto [img_cpu, lbl_cpu] = **iter_b2;
      ++(*iter_b2);
      bx = std::make_shared<Tensor>(img_cpu->To(device));
      by = std::make_shared<Tensor>(lbl_cpu->To(device));
    } else {
      std::tie(bx, by) =
          MakeDeterministicBatch(&rng_resumed, kVerifyBatchSize, device);
    }
    opt_b2->ZeroGrad();
    auto logits = (*model_b2)({bx})[0];
    auto loss = loss_fn({logits, by})[0];
    loss->Backward();
    Tensor loss_cpu = ToCpuSync(loss);
    losses_b.push_back(*static_cast<const float *>(loss_cpu.DataPtr()));
    last_logits_b = logits->Detach();
    last_loss_b = loss->Detach();
    opt_b2->Step();
    sched_b2->Step();
  }

  std::unordered_map<std::string, std::shared_ptr<Tensor>> bundle_b;
  CollectModelParamsAndBuffers(*model_b2, &bundle_b);
  for (const auto &[k, v] : opt_b2->StateDict()) {
    bundle_b["opt." + k] = v->Detach();
  }
  bundle_b["loss_curve"] = std::make_shared<Tensor>(
      losses_b.data(),
      std::vector<int64_t>{static_cast<int64_t>(losses_b.size())},
      DataType::kFLOAT32, Device());
  bundle_b["lr_curve"] = std::make_shared<Tensor>(
      lrs_b.data(), std::vector<int64_t>{static_cast<int64_t>(lrs_b.size())},
      DataType::kFLOAT32, Device());
  bundle_b["logits"] = last_logits_b;
  bundle_b["loss"] = last_loss_b;
  cifar10::SaveItbinBundle(out_dir / "resumed", bundle_b);

  float worst_diff = reload_diff;
  for (const auto &[key, tensor_a] : bundle_a) {
    CHECK(bundle_b.contains(key)) << "Missing resumed key: " << key;
    worst_diff =
        std::max(worst_diff, MaxAbsTensorDiff(tensor_a, bundle_b[key]));
  }
  LOG(ERROR) << std::format(
      "[VERIFY_CKPT] model={} data={} steps={}+{} reload_diff={:.6e} "
      "max_abs_diff={:.6e} status={}",
      FLAGS_model, use_real_dataset ? "cifar10" : "synthetic", kStepsBeforeSave,
      kStepsAfterResume, reload_diff, worst_diff,
      worst_diff == 0.0f ? "PASS" : "FAIL");
  return worst_diff == 0.0f ? 0 : 1;
}

std::vector<int64_t> ParseBenchBatchSizes() {
  if (FLAGS_bench_batch_sizes.empty()) {
    const int64_t bs = FLAGS_bs > 0 ? static_cast<int64_t>(FLAGS_bs)
                                    : static_cast<int64_t>(FLAGS_batch_size);
    CHECK_GT(bs, 0) << "Batch size must be positive";
    return {bs};
  }
  if (FLAGS_bench_batch_sizes == "sweep" || FLAGS_bench_batch_sizes == "all") {
    return {32, 64, 128, 256};
  }
  std::string body = FLAGS_bench_batch_sizes;
  for (char &c : body) {
    if (c == ',') {
      c = ' ';
    }
  }
  std::stringstream ss(body);
  std::vector<int64_t> result;
  int64_t v = 0;
  while (ss >> v) {
    CHECK_GT(v, 0) << "Invalid batch size in --bench_batch_sizes";
    result.push_back(v);
  }
  CHECK(!result.empty())
      << "No valid batch sizes parsed from --bench_batch_sizes";
  return result;
}

void BenchmarkWorker(const nn::parallel::Rank &rank) {
  nn::parallel::global::thread_global_rank = rank.GlobalRank();
  CHECK_GT(FLAGS_bench_iters, 0);
  CHECK_GE(FLAGS_warmup_iters, 0);
  CHECK_GT(FLAGS_bench_resolution, 0);
  SetConvBackend(ParseConvBackend(FLAGS_conv_backend));

  const auto device_type = Device::ParseType(FLAGS_device).value();
  Device device;
  if (rank.IsParallel()) {
    CHECK(device_type != Device::DeviceType::kCPU)
        << "DDP requires CUDA backend";
    device = Device(device_type,
                    nn::parallel::global::GetDeviceIndex(rank.thread_rank()));
    nn::parallel::ProcessGroupFactory::Instance(device.type());
  } else {
    device = device_type == Device::DeviceType::kCPU ? Device()
                                                     : Device(device_type, 0);
  }
  std::optional<core::DeviceGuard> dev_guard;
  if (device.type() != Device::DeviceType::kCPU) {
    dev_guard.emplace(device);
  }

  const int ddp_world_size = nn::parallel::global::GetDataParallelSize();
  const bool use_ddp = rank.IsParallel() && ddp_world_size > 1;
  int ddp_rank = 0;
  const nn::parallel::ProcessGroup *ddp_pg = nullptr;
  if (use_ddp) {
    ddp_pg =
        nn::parallel::ProcessGroupFactory::Instance(device.type())
            ->GetOrCreate(
                nn::parallel::GetDataParallelProcessGroupName(
                    rank.GlobalRank()),
                nn::parallel::GetDataParallelGroupRanks(rank.GlobalRank()));
    ddp_rank = ddp_pg->GetGroupRank(rank.GlobalRank());
  }

  const DataType compute_dtype = ParseComputeDtype(FLAGS_dtype);
  const float loss_scale = ResolveLossScale(compute_dtype);
  const auto loss_scale_tensor =
      (loss_scale != 1.0f) ? MakeDeviceScalarFloatTensor(loss_scale, device)
                           : nullptr;
  const auto batch_sizes = ParseBenchBatchSizes();
  std::shared_ptr<Tensor> barrier_dev;
  if (use_ddp) {
    float one = 1.0f;
    auto barrier_cpu = std::make_shared<Tensor>(&one, std::vector<int64_t>{1},
                                                DataType::kFLOAT32, Device());
    barrier_dev = std::make_shared<Tensor>(barrier_cpu->To(device));
    SyncDevice(device);
  }

  static std::mutex init_mutex;
  for (int64_t batch_size : batch_sizes) {
    std::shared_ptr<nn::Module> raw_model;
    std::shared_ptr<nn::Module> bench_model;
    std::optional<optimizers::SGD> optimizer;
    nn::CrossEntropyLoss loss_fn;
    std::shared_ptr<Tensor> bx;
    std::shared_ptr<Tensor> by;
    {
#ifdef PROFILE_MODE
      ScopedPauseProfiler pause;
#endif
      {
        std::lock_guard<std::mutex> lock(init_mutex);
        nn::init::ManualSeed(FLAGS_seed);
        raw_model = BuildVisionModel(FLAGS_model, device);
      }
      raw_model->Train(true);
      bench_model = raw_model;
      if (use_ddp) {
        nn::parallel::DistributedDataParallelConfig ddp_cfg;
        ddp_cfg.broadcast_buffers = true;
        ddp_cfg.average_in_collective = false;
        bench_model = std::make_shared<nn::parallel::DistributedDataParallel>(
            raw_model, rank, ddp_cfg);
      }
      optimizer.emplace(bench_model->NamedParameters(),
                        static_cast<float>(FLAGS_lr),
                        static_cast<float>(FLAGS_momentum),
                        static_cast<float>(FLAGS_dampening),
                        static_cast<float>(FLAGS_weight_decay), FLAGS_nesterov);
      loss_fn.To(device);

      std::mt19937 rng(static_cast<uint32_t>(
          FLAGS_seed + static_cast<uint64_t>(ddp_rank) * 1009ULL));
      std::tie(bx, by) = MakeDeterministicBatch(&rng, batch_size, device,
                                                FLAGS_bench_resolution);
    }

    auto step_once = [&]() {
      optimizer->ZeroGrad();
      std::shared_ptr<Tensor> loss;
      if (compute_dtype != DataType::kFLOAT32) {
        AutocastGuard autocast_guard(device.type(), compute_dtype);
        auto logits = (*bench_model)({bx})[0];
        loss = loss_fn({logits, by})[0];
      } else {
        auto logits = (*bench_model)({bx})[0];
        loss = loss_fn({logits, by})[0];
      }
      if (loss_scale != 1.0f) {
        loss->Backward(loss_scale_tensor);
      } else {
        loss->Backward();
      }
      if (use_ddp) {
        nn::parallel::FinalizeModelGrads({bench_model});
      }
      if (loss_scale != 1.0f) {
        UnscaleGradsInPlace(bench_model, 1.0f / loss_scale);
      }
      optimizer->Step();
    };

    {
#ifdef PROFILE_MODE
      ScopedPauseProfiler pause;
#endif
      for (int i = 0; i < FLAGS_warmup_iters; ++i) {
        step_once();
      }
      SyncDevice(device);
#ifdef PROFILE_MODE
      if (!rank.IsParallel() || rank.thread_rank() == 0) {
        Profiler::Instance().SetTag(std::format(
            "{}_bs{}_res{}", FLAGS_model, batch_size, FLAGS_bench_resolution));
      }
#endif
      if (use_ddp) {
        AllReduceSumSync(ddp_pg, barrier_dev);
        SyncDevice(device);
      }
    }

    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < FLAGS_bench_iters; ++i) {
      step_once();
    }
    SyncDevice(device);
    if (use_ddp) {
#ifdef PROFILE_MODE
      ScopedPauseProfiler pause;
#endif
      AllReduceSumSync(ddp_pg, barrier_dev);
      SyncDevice(device);
    }
    const auto end = std::chrono::steady_clock::now();

    {
#ifdef PROFILE_MODE
      ScopedPauseProfiler pause;
#endif
      const double elapsed_sec =
          std::chrono::duration<double>(end - start).count();
      const double avg_ms = (elapsed_sec * 1000.0) / FLAGS_bench_iters;
      const int64_t global_batch_size =
          use_ddp ? batch_size * ddp_world_size : batch_size;
      const double img_per_sec =
          (static_cast<double>(global_batch_size) * FLAGS_bench_iters) /
          elapsed_sec;
      const double peak_mem_mb = GetPeakGpuMemMB(device);

      if (!use_ddp) {
        LOG(ERROR) << std::format(
            "[BENCHMARK] model={} width_mult={} conv_backend={} "
            "cudnn_available={} dtype={} batch_size={} resolution={} "
            "step_latency_ms={:.3f} throughput={:.1f} img/s "
            "peak_gpu_mem_mb={:.1f}",
            FLAGS_model, ResolveWidthMult(), FLAGS_conv_backend,
            IsCudnnAvailable(), FLAGS_dtype, batch_size, FLAGS_bench_resolution,
            avg_ms, img_per_sec, peak_mem_mb);
      } else if (rank.GlobalRank() == 0) {
        LOG(ERROR) << std::format(
            "[BENCHMARK] model={} width_mult={} conv_backend={} "
            "cudnn_available={} dtype={} batch_size={} resolution={} "
            "step_latency_ms={:.3f} throughput={:.1f} img/s "
            "peak_gpu_mem_mb={:.1f} world_size={} global_batch_size={}",
            FLAGS_model, ResolveWidthMult(), FLAGS_conv_backend,
            IsCudnnAvailable(), FLAGS_dtype, batch_size, FLAGS_bench_resolution,
            avg_ms, img_per_sec, peak_mem_mb, ddp_world_size,
            global_batch_size);
      }
    }
  }
}

std::pair<double, double> EvaluateTestSet(nn::Module *eval_model,
                                          DataLoader *test_loader,
                                          nn::CrossEntropyLoss *loss_fn,
                                          Device device) {
  const bool prev_training = eval_model->IsTraining();
  eval_model->Eval();
  autograd::NoGradGuard no_grad;

  double total_loss_weighted = 0.0;
  int64_t total_correct = 0;
  int64_t total_samples = 0;

  for (const auto &[img_cpu, lbl_cpu] : *test_loader) {
    auto img = std::make_shared<Tensor>(img_cpu->To(device));
    auto lbl = std::make_shared<Tensor>(lbl_cpu->To(device));

    auto logits = (*eval_model)({img})[0];
    auto loss = (*loss_fn)({logits, lbl})[0];

    Tensor logits_cpu = ToCpuSync(logits);
    Tensor loss_cpu = ToCpuSync(loss);

    const int64_t bsz = logits_cpu.Dims()[0];
    const float batch_loss = *static_cast<const float *>(loss_cpu.DataPtr());
    total_loss_weighted += static_cast<double>(batch_loss) * bsz;

    const auto *logits_ptr = static_cast<const float *>(logits_cpu.DataPtr());
    const auto *labels_ptr = static_cast<const int64_t *>(lbl_cpu->DataPtr());
    for (int64_t i = 0; i < bsz; ++i) {
      const float *row = logits_ptr + i * kNumClasses;
      const int64_t pred = std::max_element(row, row + kNumClasses) - row;
      if (pred == labels_ptr[i]) {
        ++total_correct;
      }
    }
    total_samples += bsz;
  }

  eval_model->Train(prev_training);
  const double avg_loss =
      total_samples > 0 ? total_loss_weighted / total_samples : 0.0;
  const double accuracy =
      total_samples > 0 ? static_cast<double>(total_correct) / total_samples
                        : 0.0;
  return {avg_loss, accuracy};
}

void RunEvalMode(Device device) {
  CHECK(!FLAGS_model_weights.empty()) << "--mode=eval requires --model_weights";
  CHECK(FLAGS_resume_from.empty()) << "Use a model file for evaluation";
  CHECK(ParseComputeDtype(FLAGS_dtype) == DataType::kFLOAT32);
  const int per_rank = FLAGS_bs > 0 ? FLAGS_bs : FLAGS_batch_size;
  CHECK_GT(per_rank, 0);
  SetConvBackend(ParseConvBackend(FLAGS_conv_backend));
  auto model = BuildVisionModel(FLAGS_model, device);
  model->LoadStateDict(Checkpoint::LoadStateDictFile(FLAGS_model_weights));
  auto data = std::make_shared<cifar10::CIFAR10Dataset>(
      ResolveDatasetPath(), /*train=*/false, /*augment=*/false, FLAGS_seed);
  DataLoader loader(data, static_cast<size_t>(per_rank), /*shuffle=*/false,
                    FLAGS_seed);
  nn::CrossEntropyLoss loss_fn;
  loss_fn.To(device);
  const auto [loss, accuracy] =
      EvaluateTestSet(model.get(), &loader, &loss_fn, device);
  LOG(ERROR) << std::format(
      "[EVAL] model={} samples={} test_loss={:.9f} test_accuracy={:.6f}",
      FLAGS_model, data->Size(), loss, accuracy);
}

std::string FormatIndexSlice(const std::vector<size_t> &indices, size_t start,
                             size_t end) {
  std::ostringstream oss;
  oss << "[";
  for (size_t i = start; i < end; ++i) {
    if (i > start) {
      oss << ",";
    }
    oss << indices[i];
  }
  oss << "]";
  return oss.str();
}

void VerifyAndLogDdpShards(const std::shared_ptr<Dataset> &train_dataset,
                           const DataLoader &train_loader, size_t batch_size,
                           int ddp_rank, int ddp_world_size, int64_t epoch,
                           const nn::parallel::ProcessGroup *ddp_pg = nullptr,
                           Device device = Device()) {
  const auto &indices = train_loader.GetSampleIndices();
  const size_t dataset_size = train_dataset->Size();
  const size_t first_end = std::min<size_t>(10, indices.size());
  const size_t last_start = indices.size() > 10 ? indices.size() - 10 : 0;
  LOG(ERROR) << std::format(
      "[DDP-SHARD] epoch={} rank={}/{} shard_samples={} dataset_size={} "
      "first_10={} last_10={}",
      epoch, ddp_rank, ddp_world_size, indices.size(), dataset_size,
      FormatIndexSlice(indices, 0, first_end),
      FormatIndexSlice(indices, last_start, indices.size()));

  if (ddp_world_size <= 1) {
    return;
  }

  // 1. Deterministic full-world bitmask check across all r in [0, W)
  std::vector<uint32_t> counts(dataset_size, 0);
  size_t total_assigned = 0;
  for (int r = 0; r < ddp_world_size; ++r) {
    DistributedDataLoader rank_loader(
        train_dataset, batch_size, static_cast<size_t>(r),
        static_cast<size_t>(ddp_world_size), /*shuffle=*/true, FLAGS_seed,
        /*drop_last=*/false);
    rank_loader.SetEpoch(epoch);
    const auto &r_indices = rank_loader.GetSampleIndices();
    if (r == ddp_rank) {
      CHECK(r_indices == indices)
          << "Local DistributedDataLoader indices mismatch expected rank shard";
    }
    total_assigned += r_indices.size();
    for (size_t idx : r_indices) {
      CHECK_LT(idx, dataset_size);
      counts[idx] += 1;
    }
  }

  // 2. Live cross-rank AllReduce verification when running on CUDA DDP
  if (ddp_pg != nullptr && device.type() != Device::DeviceType::kCPU) {
    std::vector<float> local_mask(dataset_size, 0.0f);
    for (size_t idx : indices) {
      local_mask[idx] += 1.0f;
    }
    auto mask_cpu = std::make_shared<Tensor>(
        local_mask.data(),
        std::vector<int64_t>{static_cast<int64_t>(dataset_size)},
        DataType::kFLOAT32, Device());
    auto mask_dev = std::make_shared<Tensor>(mask_cpu->To(device));
    AllReduceSumSync(ddp_pg, mask_dev);
    Tensor reduced_cpu = ToCpuSync(mask_dev);
    const auto *pm = static_cast<const float *>(reduced_cpu.DataPtr());
    for (size_t i = 0; i < dataset_size; ++i) {
      CHECK_EQ(static_cast<uint32_t>(std::llround(pm[i])), counts[i])
          << "Live cross-rank DDP shard mask mismatch at sample " << i;
    }
  }

  size_t intersection_count = 0;
  size_t union_count = 0;
  for (uint32_t c : counts) {
    if (c > 0) {
      ++union_count;
    }
    if (c > 1) {
      ++intersection_count;
    }
  }
  // The loader discards the whole partial global batch if ranks cannot
  // split it evenly, even with drop_last disabled.
  const size_t ranks = static_cast<size_t>(ddp_world_size);
  const size_t expected_usable =
      dataset_size % ranks == 0
          ? dataset_size
          : dataset_size - dataset_size % (batch_size * ranks);
  CHECK_EQ(intersection_count, 0u)
      << "DDP dataset shards overlap across ranks!";
  CHECK_EQ(union_count, expected_usable)
      << "DDP dataset shards failed 100% divisible coverage check!";
  if (ddp_rank == 0) {
    LOG(ERROR) << std::format(
        "[DDP-SHARD-VERIFIED] epoch={} ranks={} total_assigned={} "
        "intersection_count={} unique_union={} expected_usable={} "
        "disjoint=true",
        epoch, ddp_world_size, total_assigned, intersection_count, union_count,
        expected_usable);
  }
}

void DdpVerifyShardsWorker(const nn::parallel::Rank &rank) {
  nn::parallel::global::thread_global_rank = rank.GlobalRank();
  const auto device_type = Device::ParseType(FLAGS_device).value();
  Device device;
  const nn::parallel::ProcessGroup *ddp_pg = nullptr;
  const int ddp_world_size = nn::parallel::global::GetDataParallelSize();
  int ddp_rank = 0;
  if (rank.IsParallel() && ddp_world_size > 1 &&
      device_type != Device::DeviceType::kCPU) {
    device = Device(device_type,
                    nn::parallel::global::GetDeviceIndex(rank.thread_rank()));
    ddp_pg =
        nn::parallel::ProcessGroupFactory::Instance(device.type())
            ->GetOrCreate(
                nn::parallel::GetDataParallelProcessGroupName(
                    rank.GlobalRank()),
                nn::parallel::GetDataParallelGroupRanks(rank.GlobalRank()));
    ddp_rank = ddp_pg->GetGroupRank(rank.GlobalRank());
  } else {
    ddp_rank = rank.GlobalRank();
  }

  const int per_rank = FLAGS_bs > 0 ? FLAGS_bs : FLAGS_batch_size;
  CHECK_GT(per_rank, 0);
  const size_t batch_size = static_cast<size_t>(per_rank);
  const auto data_path = ResolveDatasetPath();
  auto train_dataset = std::make_shared<cifar10::CIFAR10Dataset>(
      data_path, /*train=*/true, /*augment=*/false, FLAGS_seed);
  DistributedDataLoader train_loader(train_dataset, batch_size, ddp_rank,
                                     std::max(1, ddp_world_size),
                                     /*shuffle=*/true, FLAGS_seed,
                                     /*drop_last=*/false);
  train_loader.SetEpoch(0);
  VerifyAndLogDdpShards(train_dataset, train_loader, batch_size, ddp_rank,
                        std::max(1, ddp_world_size), 0, ddp_pg, device);
}

void TrainWorker(const nn::parallel::Rank &rank) {
  nn::parallel::global::thread_global_rank = rank.GlobalRank();
  SetConvBackend(ParseConvBackend(FLAGS_conv_backend));

  const auto device_type = Device::ParseType(FLAGS_device).value();
  Device device;
  if (rank.IsParallel()) {
    CHECK(device_type != Device::DeviceType::kCPU)
        << "DDP requires CUDA backend";
    device = Device(device_type,
                    nn::parallel::global::GetDeviceIndex(rank.thread_rank()));
    nn::parallel::ProcessGroupFactory::Instance(device.type());
  } else {
    device = device_type == Device::DeviceType::kCPU ? Device()
                                                     : Device(device_type, 0);
  }

  const int ddp_world_size = nn::parallel::global::GetDataParallelSize();
  int ddp_rank = 0;
  const nn::parallel::ProcessGroup *ddp_pg = nullptr;
  if (rank.IsParallel() && ddp_world_size > 1) {
    ddp_pg =
        nn::parallel::ProcessGroupFactory::Instance(device.type())
            ->GetOrCreate(
                nn::parallel::GetDataParallelProcessGroupName(
                    rank.GlobalRank()),
                nn::parallel::GetDataParallelGroupRanks(rank.GlobalRank()));
    ddp_rank = ddp_pg->GetGroupRank(rank.GlobalRank());
  }

  const int64_t batch_size = FLAGS_bs > 0
                                 ? static_cast<int64_t>(FLAGS_bs)
                                 : static_cast<int64_t>(FLAGS_batch_size);
  const int64_t num_epochs = FLAGS_epoch > 0
                                 ? static_cast<int64_t>(FLAGS_epoch)
                                 : static_cast<int64_t>(FLAGS_epochs);
  CHECK_GT(batch_size, 0);
  CHECK_GT(num_epochs, 0);
  const DataType compute_dtype = ParseComputeDtype(FLAGS_dtype);
  const float loss_scale = ResolveLossScale(compute_dtype);
  const auto loss_scale_tensor =
      (loss_scale != 1.0f) ? MakeDeviceScalarFloatTensor(loss_scale, device)
                           : nullptr;
  const bool cosine_per_step = ResolveCosinePerStep();
  const bool augment_enabled = ResolveAugmentEnabled();

  static std::mutex init_mutex;
  std::shared_ptr<nn::Module> raw_model;
  {
    std::lock_guard<std::mutex> lock(init_mutex);
    nn::init::ManualSeed(FLAGS_seed);
    raw_model = BuildVisionModel(FLAGS_model, device);
  }
  if (!FLAGS_model_weights.empty()) {
    CHECK(FLAGS_resume_from.empty())
        << "Choose either --model_weights or --resume_from";
    raw_model->LoadStateDict(
        Checkpoint::LoadStateDictFile(FLAGS_model_weights));
  }
  raw_model->Train(true);

  std::shared_ptr<nn::Module> train_model = raw_model;
  if (rank.IsParallel() && ddp_world_size > 1) {
    nn::parallel::DistributedDataParallelConfig ddp_cfg;
    ddp_cfg.broadcast_buffers = true;
    ddp_cfg.average_in_collective = false;
    train_model = std::make_shared<nn::parallel::DistributedDataParallel>(
        raw_model, rank, ddp_cfg);
  }

  const auto data_path = ResolveDatasetPath();
  auto train_dataset = std::make_shared<cifar10::CIFAR10Dataset>(
      data_path, /*train=*/true, augment_enabled,
      FLAGS_seed + static_cast<uint64_t>(ddp_rank) * 1009ULL);
  auto test_dataset = std::make_shared<cifar10::CIFAR10Dataset>(
      data_path, /*train=*/false, /*augment=*/false, FLAGS_seed);

  DistributedDataLoader train_loader(train_dataset, batch_size, ddp_rank,
                                     ddp_world_size, /*shuffle=*/true,
                                     FLAGS_seed, /*drop_last=*/false);
  DataLoader test_loader(test_dataset, 256, /*shuffle=*/false, FLAGS_seed);

  const auto steps_per_epoch = static_cast<int64_t>(train_loader.NumBatches());
  const int64_t cosine_t_max =
      cosine_per_step ? std::max<int64_t>(1, num_epochs * steps_per_epoch)
                      : std::max<int64_t>(1, num_epochs);

  auto optimizer = std::make_shared<optimizers::SGD>(
      train_model->NamedParameters(), static_cast<float>(FLAGS_lr),
      static_cast<float>(FLAGS_momentum), static_cast<float>(FLAGS_dampening),
      static_cast<float>(FLAGS_weight_decay), FLAGS_nesterov);
  auto scheduler = LRScheduler::Create<lr_schedulers::CosineAnnealingLR>(
      optimizer, cosine_t_max, static_cast<float>(FLAGS_min_lr));

  nn::CrossEntropyLoss loss_fn;
  loss_fn.To(device);

  int64_t start_epoch = 0;
  int64_t resume_step_in_epoch = 0;
  int64_t global_step = 0;
  int64_t consumed_samples = 0;

  if (!FLAGS_resume_from.empty()) {
    // Generic Load can reshard weights, but the sample cursor and each
    // rank's augmentation RNG only apply to the original data partition.
    const auto saved =
        Checkpoint::LoadTrainerState(std::filesystem::path(FLAGS_resume_from) /
                                     checkpoint::kTrainerStateFilename);
    CHECK_EQ(saved.ddp_size, ddp_world_size)
        << "Resume requires the original data parallel size";
    CHECK_EQ(saved.base_seed, FLAGS_seed)
        << "Resume requires the original --seed for the sample order";
    TrainerState loaded_state;
    Checkpoint::Load(FLAGS_resume_from, *train_model, optimizer.get(),
                     loaded_state, scheduler.get());
    start_epoch = loaded_state.epoch;
    CHECK_GE(start_epoch, 0);
    resume_step_in_epoch = loaded_state.step_in_epoch;
    CHECK_GE(resume_step_in_epoch, 0);
    CHECK_LE(resume_step_in_epoch, steps_per_epoch);
    // A periodic checkpoint precedes the end-of-epoch scheduler update.
    // Apply it exactly once without emitting an empty training epoch.
    if (steps_per_epoch > 0 && resume_step_in_epoch == steps_per_epoch) {
      if (!cosine_per_step) {
        scheduler->Step();
      }
      ++start_epoch;
      resume_step_in_epoch = 0;
    }
    global_step = loaded_state.global_step;
    consumed_samples = loaded_state.consumed_train_samples;

    Checkpoint::CheckpointRngState rng_state;
    CHECK(Checkpoint::LoadRngState(FLAGS_resume_from, rank.GlobalRank(),
                                   &rng_state))
        << "Missing or invalid RNG state in " << FLAGS_resume_from;
    nn::init::SetGeneratorState(rng_state.cpu_rng_state);
    train_dataset->SetRngState(rng_state.dataset_aug_rng_state);
    if (rank.GlobalRank() == 0) {
      LOG(ERROR) << std::format(
          "[RESUME] Loaded checkpoint from {} at epoch={} step_in_epoch={} "
          "global_step={} lr={:.6e}",
          FLAGS_resume_from, start_epoch, resume_step_in_epoch, global_step,
          optimizer->learning_rate());
    }
  }

  const std::filesystem::path save_root =
      !FLAGS_save_dir.empty() ? FLAGS_save_dir : FLAGS_ckpt_dir;

  auto save_checkpoint = [&](const std::filesystem::path &ckpt_path,
                             int64_t cur_epoch, int64_t cur_step_in_epoch) {
    TrainerState state{
        .global_step = global_step,
        .consumed_train_samples = consumed_samples,
        .epoch = cur_epoch,
        .step_in_epoch = cur_step_in_epoch,
        .base_seed = FLAGS_seed,
        .ddp_size = ddp_world_size,
    };
    Checkpoint::Save(ckpt_path, *train_model, optimizer.get(), state,
                     scheduler.get());
    Checkpoint::CheckpointRngState rng_state{
        .cpu_rng_state = nn::init::GetGeneratorState(),
        .dataloader_rng_state = std::to_string(cur_epoch),
        .dataset_aug_rng_state = train_dataset->GetRngState(),
        .extra_rng_bytes = {},
    };
    Checkpoint::SaveRngState(ckpt_path, rank.GlobalRank(), rng_state);
  };

  for (int64_t epoch = start_epoch; epoch < num_epochs; ++epoch) {
    train_loader.SetEpoch(epoch);
    if (epoch == start_epoch && !FLAGS_resume_from.empty() &&
        resume_step_in_epoch > 0) {
      train_loader.SetStartBatchIndex(
          static_cast<size_t>(resume_step_in_epoch));
    } else {
      train_loader.SetStartBatchIndex(0);
    }

    if (FLAGS_ddp_verify_shards && epoch == start_epoch) {
      VerifyAndLogDdpShards(train_dataset, train_loader,
                            static_cast<size_t>(batch_size), ddp_rank,
                            ddp_world_size, epoch, ddp_pg, device);
    }

    train_model->Train(true);
    const float epoch_start_lr = optimizer->learning_rate();
    double local_loss_weighted_sum = 0.0;
    int64_t local_epoch_samples = 0;
    int64_t epoch_images = 0;
    int64_t step_in_epoch = (epoch == start_epoch) ? resume_step_in_epoch : 0;

    SyncDevice(device);
    const auto epoch_start = std::chrono::high_resolution_clock::now();

    for (const auto &[img_cpu, lbl_cpu] : train_loader) {
      const float step_lr = optimizer->learning_rate();
      auto img = std::make_shared<Tensor>(img_cpu->To(device));
      auto lbl = std::make_shared<Tensor>(lbl_cpu->To(device));

      optimizer->ZeroGrad();
      std::shared_ptr<Tensor> loss;
      if (compute_dtype != DataType::kFLOAT32) {
        AutocastGuard autocast_guard(device.type(), compute_dtype);
        auto logits = (*train_model)({img})[0];
        loss = loss_fn({logits, lbl})[0];
      } else {
        auto logits = (*train_model)({img})[0];
        loss = loss_fn({logits, lbl})[0];
      }
      if (loss_scale != 1.0f) {
        loss->Backward(loss_scale_tensor);
      } else {
        loss->Backward();
      }
      nn::parallel::FinalizeModelGrads({train_model});
      if (loss_scale != 1.0f) {
        UnscaleGradsInPlace(train_model, 1.0f / loss_scale);
      }

      Tensor loss_cpu = ToCpuSync(loss);
      const float cur_loss = *static_cast<const float *>(loss_cpu.DataPtr());

      optimizer->Step();
      if (cosine_per_step) {
        scheduler->Step();
      }

      const int64_t local_bs = img_cpu->Dims()[0];
      local_loss_weighted_sum += static_cast<double>(cur_loss) * local_bs;
      local_epoch_samples += local_bs;
      epoch_images += local_bs * ddp_world_size;
      step_in_epoch += 1;
      global_step += 1;
      consumed_samples += local_bs * ddp_world_size;

      if (FLAGS_log_every > 0 && global_step % FLAGS_log_every == 0) {
        float logged_step_loss = cur_loss;
        if (ddp_world_size > 1 && ddp_pg != nullptr) {
          float pair[2] = {cur_loss * static_cast<float>(local_bs),
                           static_cast<float>(local_bs)};
          auto pair_cpu = std::make_shared<Tensor>(
              pair, std::vector<int64_t>{2}, DataType::kFLOAT32, Device());
          auto pair_dev = std::make_shared<Tensor>(pair_cpu->To(device));
          AllReduceSumSync(ddp_pg, pair_dev);
          Tensor reduced = ToCpuSync(pair_dev);
          const auto *pr = static_cast<const float *>(reduced.DataPtr());
          if (pr[1] > 0.0f) {
            logged_step_loss = pr[0] / pr[1];
          }
        }
        if (rank.GlobalRank() == 0) {
          const auto now = std::chrono::high_resolution_clock::now();
          const double sec = std::max(
              1e-9, std::chrono::duration<double>(now - epoch_start).count());
          const double throughput = static_cast<double>(epoch_images) / sec;
          LOG(ERROR) << std::format(
              "[STEP] epoch={} step={} lr={:.6e} train_loss={:.6f} "
              "throughput={:.1f} img/s peak_gpu_mem_mb={:.1f}",
              epoch + 1, global_step, step_lr, logged_step_loss, throughput,
              GetPeakGpuMemMB(device));
        }
      }

      if (!save_root.empty() && FLAGS_save_every > 0 &&
          global_step % FLAGS_save_every == 0) {
        save_checkpoint(save_root / std::format("step_{:06d}", global_step),
                        epoch, step_in_epoch);
      }
    }

    if (!cosine_per_step) {
      scheduler->Step();
    }

    SyncDevice(device);
    const auto epoch_end = std::chrono::high_resolution_clock::now();
    const double epoch_sec = std::max(
        1e-9, std::chrono::duration<double>(epoch_end - epoch_start).count());
    const double throughput = static_cast<double>(epoch_images) / epoch_sec;

    double global_loss_weighted = local_loss_weighted_sum;
    double global_samples = static_cast<double>(local_epoch_samples);
    if (ddp_world_size > 1 && ddp_pg != nullptr) {
      float pair[2] = {static_cast<float>(local_loss_weighted_sum),
                       static_cast<float>(local_epoch_samples)};
      auto pair_cpu = std::make_shared<Tensor>(pair, std::vector<int64_t>{2},
                                               DataType::kFLOAT32, Device());
      auto pair_dev = std::make_shared<Tensor>(pair_cpu->To(device));
      AllReduceSumSync(ddp_pg, pair_dev);
      Tensor reduced = ToCpuSync(pair_dev);
      const auto *pr = static_cast<const float *>(reduced.DataPtr());
      global_loss_weighted = static_cast<double>(pr[0]);
      global_samples = static_cast<double>(pr[1]);
    }
    const double train_loss =
        global_samples > 0.0 ? global_loss_weighted / global_samples : 0.0;
    const float logged_epoch_lr =
        cosine_per_step ? optimizer->learning_rate() : epoch_start_lr;

    if (rank.GlobalRank() == 0) {
      const auto [test_loss, test_acc] =
          EvaluateTestSet(raw_model.get(), &test_loader, &loss_fn, device);
      const double peak_mem_mb = GetPeakGpuMemMB(device);
      LOG(ERROR) << std::format(
          "[EPOCH] epoch={}/{} step={} lr={:.6e} train_loss={:.6f} "
          "test_loss={:.6f} test_accuracy={:.4f} ({:.2f}%) "
          "throughput={:.1f} img/s peak_gpu_mem_mb={:.1f} epoch_time_s={:.2f}",
          epoch + 1, num_epochs, global_step, logged_epoch_lr, train_loss,
          test_loss, test_acc, test_acc * 100.0, throughput, peak_mem_mb,
          epoch_sec);
    }

    if (!save_root.empty() && FLAGS_save_every == 0 &&
        epoch + 1 == num_epochs) {
      save_checkpoint(save_root / "final", epoch + 1, 0);
    }
    resume_step_in_epoch = 0;
  }
}

std::mutex g_ddp_grad_mutex;
std::unordered_map<std::string, std::shared_ptr<Tensor>> g_ddp_eval_init_sd;
std::unordered_map<std::string, std::shared_ptr<Tensor>> g_ddp_train_init_sd;
std::unordered_map<std::string, std::shared_ptr<Tensor>> g_ddp_rank0_eval_grads;
std::unordered_map<std::string, std::shared_ptr<Tensor>>
    g_ddp_rank0_train_grads;
int g_ddp_golden_exit_code = 0;

std::unordered_map<std::string, std::shared_ptr<Tensor>> SnapshotStateDictCpu(
    const nn::Module &module) {
  std::unordered_map<std::string, std::shared_ptr<Tensor>> out;
  for (const auto &[k, v] : module.StateDict()) {
    out.emplace(k, std::make_shared<Tensor>(ToCpuSync(v)));
  }
  return out;
}

int CompareAndDumpDdpVsSingleGpuOnGolden(
    const std::string &model_name,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>> &init_bundle,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>>
        &ddp_ref_bundle,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>> &ddp_actual,
    const std::filesystem::path &out_ddp_dir, Device dev0) {
  nn::CrossEntropyLoss loss_fn;
  loss_fn.To(dev0);

  auto m0 = BuildVisionModel(model_name, dev0);
  LoadModelFromGoldenBundle(m0.get(), init_bundle);
  m0->Train(true);
  auto m1 = BuildVisionModel(model_name, dev0);
  LoadModelFromGoldenBundle(m1.get(), init_bundle);
  m1->Train(true);

  auto x0 =
      std::make_shared<Tensor>(ddp_ref_bundle.at("rank0_input")->To(dev0));
  auto y0 =
      std::make_shared<Tensor>(ddp_ref_bundle.at("rank0_labels")->To(dev0));
  auto x1 =
      std::make_shared<Tensor>(ddp_ref_bundle.at("rank1_input")->To(dev0));
  auto y1 =
      std::make_shared<Tensor>(ddp_ref_bundle.at("rank1_labels")->To(dev0));

  auto l0 = loss_fn({(*m0)({x0})[0], y0})[0];
  auto l1 = loss_fn({(*m1)({x1})[0], y1})[0];
  l0->Backward();
  l1->Backward();
  SyncDevice(dev0);

  const float l0_val = *static_cast<const float *>(ToCpuSync(l0).DataPtr());
  const float l1_val = *static_cast<const float *>(ToCpuSync(l1).DataPtr());
  std::unordered_map<std::string, std::shared_ptr<Tensor>> single_ref;
  single_ref["avg_loss"] = MakeScalarFloatTensor(0.5f * (l0_val + l1_val));

  float max_vs_single =
      MaxAbsTensorDiff(single_ref.at("avg_loss"), ddp_actual.at("avg_loss"));
  float pt_loss_diff = MaxAbsTensorDiff(ddp_ref_bundle.at("avg_loss"),
                                        ddp_actual.at("avg_loss"));
  float max_vs_pt = pt_loss_diff;
  double max_rel_l2_vs_pt = 0.0;

  const auto np0 = m0->NamedParameters();
  const auto np1 = m1->NamedParameters();
  for (size_t i = 0; i < np0.size(); ++i) {
    Tensor g0 = ToCpuSync(np0[i].second->grad());
    Tensor g1 = ToCpuSync(np1[i].second->grad());
    auto avg =
        std::make_shared<Tensor>(g0.Dims(), DataType::kFLOAT32, Device());
    const auto *p0 = static_cast<const float *>(g0.DataPtr());
    const auto *p1 = static_cast<const float *>(g1.DataPtr());
    auto *pa = static_cast<float *>(avg->DataPtr());
    for (size_t k = 0; k < g0.NumElements(); ++k) {
      pa[k] = 0.5f * (p0[k] + p1[k]);
    }
    const std::string key = "grad." + np0[i].first;
    single_ref[key] = avg;
    max_vs_single =
        std::max(max_vs_single, MaxAbsTensorDiff(avg, ddp_actual.at(key)));
    if (ddp_ref_bundle.contains(key)) {
      const auto pt_st =
          ComputeTensorDiffStats(ddp_actual.at(key), ddp_ref_bundle.at(key));
      max_vs_pt = std::max(max_vs_pt, pt_st.max_abs);
      max_rel_l2_vs_pt = std::max(max_rel_l2_vs_pt, pt_st.rel_l2);
    }
  }

  if (!out_ddp_dir.empty()) {
    cifar10::SaveItbinBundle(out_ddp_dir, ddp_actual);
    cifar10::SaveItbinBundle(out_ddp_dir.parent_path() / "single_gpu_ref",
                             single_ref);
  }

  const bool passed = (max_vs_single <= 1e-5f) && (pt_loss_diff <= 1e-5f) &&
                      (max_rel_l2_vs_pt <= 1e-3);
  LOG(ERROR) << std::format(
      "[DDP_VERIFY_GRAD] model={} vs_single_gpu_max_abs={:.6e} "
      "vs_pytorch_loss_abs={:.6e} vs_pytorch_grad_max_abs={:.6e} "
      "vs_pytorch_grad_rel_l2={:.6e} status={}",
      model_name, max_vs_single, pt_loss_diff, max_vs_pt, max_rel_l2_vs_pt,
      passed ? "PASS" : "FAIL");
  return passed ? 0 : 1;
}

std::unordered_map<std::string, std::shared_ptr<Tensor>> SnapshotGradsCpu(
    const nn::Module &module) {
  std::unordered_map<std::string, std::shared_ptr<Tensor>> result;
  for (const auto &[name, p] : module.NamedParameters()) {
    CHECK_NOTNULL(p->grad());
    result["grad." + name] = std::make_shared<Tensor>(ToCpuSync(p->grad()));
  }
  return result;
}

void DdpVerifyGradWorker(const nn::parallel::Rank &rank) {
  nn::parallel::global::thread_global_rank = rank.GlobalRank();
  SetConvBackend(ParseConvBackend(FLAGS_conv_backend));

  const auto device_type = Device::ParseType(FLAGS_device).value();
  CHECK(device_type != Device::DeviceType::kCPU)
      << "--mode=ddp_verify_grad requires CUDA backend";
  Device device(device_type,
                nn::parallel::global::GetDeviceIndex(rank.thread_rank()));
  auto *pg_factory = nn::parallel::ProcessGroupFactory::Instance(device.type());
  const auto *ddp_pg = pg_factory->GetOrCreate(
      nn::parallel::GetDataParallelProcessGroupName(rank.GlobalRank()),
      nn::parallel::GetDataParallelGroupRanks(rank.GlobalRank()));
  const int ddp_rank = ddp_pg->GetGroupRank(rank.GlobalRank());
  CHECK_EQ(nn::parallel::global::GetDataParallelSize(), 2)
      << "--mode=ddp_verify_grad expects DP world_size == 2";

  const std::filesystem::path goldens = ResolveGoldensInputFlag();
  const std::filesystem::path out_root = ResolveActualsOutputFlag();
  if (!goldens.empty()) {
    struct GoldenTarget {
      std::string model_name;
      std::filesystem::path init_dir;
      std::filesystem::path ddp_ref_dir;
      std::filesystem::path actual_ddp_dir;
    };
    std::vector<GoldenTarget> targets;
    if (std::filesystem::is_directory(goldens / "init") &&
        std::filesystem::is_directory(goldens / "ddp_ref")) {
      targets.push_back(
          {FLAGS_model, goldens / "init", goldens / "ddp_ref", out_root});
    } else {
      const auto models_root = std::filesystem::is_directory(goldens / "models")
                                   ? (goldens / "models")
                                   : goldens;
      const std::vector<std::string> models = {"resnet18", "mobilenetv2"};
      for (const auto &m : models) {
        if (std::filesystem::is_directory(models_root / m / "init") &&
            std::filesystem::is_directory(models_root / m / "ddp_ref")) {
          const auto act_dir = out_root.empty() ? std::filesystem::path()
                                                : (out_root / m / "ddp_ref");
          targets.push_back({m, models_root / m / "init",
                             models_root / m / "ddp_ref", act_dir});
        }
      }
    }
    CHECK(!targets.empty())
        << "No init/ + ddp_ref/ bundles found under " << goldens;

    nn::CrossEntropyLoss loss_fn;
    loss_fn.To(device);

    for (const auto &t : targets) {
      const auto init_bundle = cifar10::LoadItbinBundle(t.init_dir, Device());
      const auto ddp_ref = cifar10::LoadItbinBundle(t.ddp_ref_dir, Device());

      auto raw_train = BuildVisionModel(t.model_name, device);
      LoadModelFromGoldenBundle(raw_train.get(), init_bundle);
      raw_train->Train(true);

      nn::parallel::DistributedDataParallelConfig ddp_cfg;
      ddp_cfg.broadcast_buffers = true;
      ddp_cfg.average_in_collective = false;
      auto ddp_train = std::make_shared<nn::parallel::DistributedDataParallel>(
          raw_train, rank, ddp_cfg);
      ddp_train->Train(true);
      for (auto &p : ddp_train->Parameters()) {
        p->ZeroGrad();
      }

      const std::string in_key = ddp_rank == 0 ? "rank0_input" : "rank1_input";
      const std::string lbl_key =
          ddp_rank == 0 ? "rank0_labels" : "rank1_labels";
      auto shard_x = std::make_shared<Tensor>(ddp_ref.at(in_key)->To(device));
      auto shard_y = std::make_shared<Tensor>(ddp_ref.at(lbl_key)->To(device));

      auto logits = (*ddp_train)({shard_x})[0];
      auto loss = loss_fn({logits, shard_y})[0];
      loss->Backward();
      nn::parallel::FinalizeModelGrads({ddp_train});

      const float local_loss =
          *static_cast<const float *>(ToCpuSync(loss).DataPtr());
      float half_loss = 0.5f * local_loss;
      auto loss_cpu = std::make_shared<Tensor>(
          &half_loss, std::vector<int64_t>{1}, DataType::kFLOAT32, Device());
      auto loss_dev = std::make_shared<Tensor>(loss_cpu->To(device));
      AllReduceSumSync(ddp_pg, loss_dev);
      const float avg_loss =
          *static_cast<const float *>(ToCpuSync(loss_dev).DataPtr());
      SyncDevice(device);

      if (ddp_rank == 0) {
        std::unordered_map<std::string, std::shared_ptr<Tensor>> actual;
        actual["avg_loss"] = MakeScalarFloatTensor(avg_loss);
        for (const auto &[name, p] : raw_train->NamedParameters()) {
          if (p->grad() != nullptr) {
            actual["grad." + name] =
                std::make_shared<Tensor>(ToCpuSync(p->grad()));
          }
        }
        const int rc = CompareAndDumpDdpVsSingleGpuOnGolden(
            t.model_name, init_bundle, ddp_ref, actual, t.actual_ddp_dir,
            device);
        std::lock_guard<std::mutex> lock(g_ddp_grad_mutex);
        if (rc != 0) {
          g_ddp_golden_exit_code = rc;
        }
      }
    }
    return;
  }

  constexpr int64_t kPerRankBs = 4;
  constexpr int64_t kFullBs = 2 * kPerRankBs;

  std::mt19937 data_rng(static_cast<uint32_t>(FLAGS_seed + 777));
  auto [full_x_cpu, full_y_cpu] =
      MakeDeterministicBatch(&data_rng, kFullBs, Device());
  auto shard_x_cpu =
      full_x_cpu->Slice(0, ddp_rank * kPerRankBs, (ddp_rank + 1) * kPerRankBs);
  auto shard_y_cpu =
      full_y_cpu->Slice(0, ddp_rank * kPerRankBs, (ddp_rank + 1) * kPerRankBs);
  auto shard_x = std::make_shared<Tensor>(shard_x_cpu->To(device));
  auto shard_y = std::make_shared<Tensor>(shard_y_cpu->To(device));

  nn::CrossEntropyLoss loss_fn;
  loss_fn.To(device);

  nn::parallel::DistributedDataParallelConfig ddp_cfg;
  ddp_cfg.broadcast_buffers = true;
  ddp_cfg.average_in_collective = false;

  // 1. Eval-mode full-batch equivalence (serialize init across local threads)
  std::shared_ptr<nn::Module> raw_eval;
  {
    std::lock_guard<std::mutex> lock(g_ddp_grad_mutex);
    nn::init::ManualSeed(FLAGS_seed + static_cast<uint64_t>(ddp_rank) * 500ULL);
    raw_eval = BuildVisionModel(FLAGS_model, device);
  }
  raw_eval->Eval();
  auto ddp_eval = std::make_shared<nn::parallel::DistributedDataParallel>(
      raw_eval, rank, ddp_cfg);
  ddp_eval->Eval();
  if (ddp_rank == 0) {
    std::lock_guard<std::mutex> lock(g_ddp_grad_mutex);
    g_ddp_eval_init_sd = SnapshotStateDictCpu(*raw_eval);
  }
  for (auto &p : ddp_eval->Parameters()) {
    p->ZeroGrad();
  }
  auto logits_eval = (*ddp_eval)({shard_x})[0];
  auto loss_eval = loss_fn({logits_eval, shard_y})[0];
  loss_eval->Backward();
  nn::parallel::FinalizeModelGrads({ddp_eval});
  SyncDevice(device);

  if (ddp_rank == 0) {
    std::lock_guard<std::mutex> lock(g_ddp_grad_mutex);
    g_ddp_rank0_eval_grads = SnapshotGradsCpu(*raw_eval);
  } else if (!out_root.empty()) {
    cifar10::SaveItbinBundle(out_root / "actual_eval_rank1",
                             SnapshotGradsCpu(*raw_eval));
  }

  // 2. Train-mode local-BN AllReduce equivalence
  std::shared_ptr<nn::Module> raw_train;
  {
    std::lock_guard<std::mutex> lock(g_ddp_grad_mutex);
    nn::init::ManualSeed(FLAGS_seed + static_cast<uint64_t>(ddp_rank) * 500ULL);
    raw_train = BuildVisionModel(FLAGS_model, device);
  }
  raw_train->Train(true);
  auto ddp_train = std::make_shared<nn::parallel::DistributedDataParallel>(
      raw_train, rank, ddp_cfg);
  ddp_train->Train(true);
  if (ddp_rank == 0) {
    std::lock_guard<std::mutex> lock(g_ddp_grad_mutex);
    g_ddp_train_init_sd = SnapshotStateDictCpu(*raw_train);
  }
  for (auto &p : ddp_train->Parameters()) {
    p->ZeroGrad();
  }
  auto logits_train = (*ddp_train)({shard_x})[0];
  auto loss_train = loss_fn({logits_train, shard_y})[0];
  loss_train->Backward();
  nn::parallel::FinalizeModelGrads({ddp_train});

  const float local_train_loss =
      *static_cast<const float *>(ToCpuSync(loss_train).DataPtr());
  float half_train_loss = 0.5f * local_train_loss;
  auto loss_cpu = std::make_shared<Tensor>(
      &half_train_loss, std::vector<int64_t>{1}, DataType::kFLOAT32, Device());
  auto loss_dev = std::make_shared<Tensor>(loss_cpu->To(device));
  AllReduceSumSync(ddp_pg, loss_dev);
  const float avg_train_loss =
      *static_cast<const float *>(ToCpuSync(loss_dev).DataPtr());
  SyncDevice(device);

  if (ddp_rank == 0) {
    std::lock_guard<std::mutex> lock(g_ddp_grad_mutex);
    g_ddp_rank0_train_grads = SnapshotGradsCpu(*raw_train);
    g_ddp_rank0_train_grads["avg_loss"] = MakeScalarFloatTensor(avg_train_loss);
  } else if (!out_root.empty()) {
    auto grads = SnapshotGradsCpu(*raw_train);
    grads["avg_loss"] = MakeScalarFloatTensor(avg_train_loss);
    cifar10::SaveItbinBundle(out_root / "actual_rank1", grads);
  }
}

void ClearDdpVerifyGlobals() {
  std::lock_guard<std::mutex> lock(g_ddp_grad_mutex);
  g_ddp_eval_init_sd.clear();
  g_ddp_train_init_sd.clear();
  g_ddp_rank0_eval_grads.clear();
  g_ddp_rank0_train_grads.clear();
}

int RunDdpVerifyGradSingleGpuCompare() {
  if (!ResolveGoldensInputFlag().empty()) {
    ClearDdpVerifyGlobals();
    return g_ddp_golden_exit_code;
  }

  Device dev0(Device::DeviceType::kCUDA, 0);
  nn::CrossEntropyLoss loss_fn;
  loss_fn.To(dev0);

  constexpr int64_t kPerRankBs = 4;
  constexpr int64_t kFullBs = 2 * kPerRankBs;
  std::mt19937 data_rng(static_cast<uint32_t>(FLAGS_seed + 777));
  auto [full_x_cpu, full_y_cpu] =
      MakeDeterministicBatch(&data_rng, kFullBs, Device());

  // 1. Single-GPU Eval full-batch reference from exact post-broadcast snapshot
  auto single_eval = BuildVisionModel(FLAGS_model, dev0);
  single_eval->LoadStateDict(g_ddp_eval_init_sd);
  single_eval->Eval();
  for (auto &p : single_eval->Parameters()) {
    p->ZeroGrad();
  }
  auto eval_loss = loss_fn(
      {(*single_eval)({std::make_shared<Tensor>(full_x_cpu->To(dev0))})[0],
       std::make_shared<Tensor>(full_y_cpu->To(dev0))})[0];
  eval_loss->Backward();
  SyncDevice(dev0);

  const auto ref_eval_grads = SnapshotGradsCpu(*single_eval);
  float max_eval_diff = 0.0f;
  for (const auto &[key, ref_cpu] : ref_eval_grads) {
    max_eval_diff =
        std::max(max_eval_diff,
                 MaxAbsTensorDiff(ref_cpu, g_ddp_rank0_eval_grads.at(key)));
  }

  // 2. Single-GPU Train 2-microbatch local-BN average reference
  auto m0 = BuildVisionModel(FLAGS_model, dev0);
  m0->LoadStateDict(g_ddp_train_init_sd);
  m0->Train(true);
  auto m1 = BuildVisionModel(FLAGS_model, dev0);
  m1->LoadStateDict(g_ddp_train_init_sd);
  m1->Train(true);

  auto x0_cpu = full_x_cpu->Slice(0, 0, kPerRankBs);
  auto y0_cpu = full_y_cpu->Slice(0, 0, kPerRankBs);
  auto x1_cpu = full_x_cpu->Slice(0, kPerRankBs, kFullBs);
  auto y1_cpu = full_y_cpu->Slice(0, kPerRankBs, kFullBs);
  auto x0 = std::make_shared<Tensor>(x0_cpu->To(dev0));
  auto y0 = std::make_shared<Tensor>(y0_cpu->To(dev0));
  auto x1 = std::make_shared<Tensor>(x1_cpu->To(dev0));
  auto y1 = std::make_shared<Tensor>(y1_cpu->To(dev0));
  SyncDevice(dev0);

  auto l0 = loss_fn({(*m0)({x0})[0], y0})[0];
  auto l1 = loss_fn({(*m1)({x1})[0], y1})[0];
  l0->Backward();
  l1->Backward();
  SyncDevice(dev0);

  const float l0_val = *static_cast<const float *>(ToCpuSync(l0).DataPtr());
  const float l1_val = *static_cast<const float *>(ToCpuSync(l1).DataPtr());

  std::unordered_map<std::string, std::shared_ptr<Tensor>> ref_train_grads;
  ref_train_grads["avg_loss"] = MakeScalarFloatTensor(0.5f * (l0_val + l1_val));
  float max_train_diff = MaxAbsTensorDiff(
      ref_train_grads.at("avg_loss"), g_ddp_rank0_train_grads.at("avg_loss"));
  const auto np0 = m0->NamedParameters();
  const auto np1 = m1->NamedParameters();
  for (size_t i = 0; i < np0.size(); ++i) {
    Tensor g0 = ToCpuSync(np0[i].second->grad());
    Tensor g1 = ToCpuSync(np1[i].second->grad());
    auto avg =
        std::make_shared<Tensor>(g0.Dims(), DataType::kFLOAT32, Device());
    const auto *p0 = static_cast<const float *>(g0.DataPtr());
    const auto *p1 = static_cast<const float *>(g1.DataPtr());
    auto *pa = static_cast<float *>(avg->DataPtr());
    for (size_t k = 0; k < g0.NumElements(); ++k) {
      pa[k] = 0.5f * (p0[k] + p1[k]);
    }
    const std::string key = "grad." + np0[i].first;
    ref_train_grads[key] = avg;
    max_train_diff = std::max(
        max_train_diff, MaxAbsTensorDiff(avg, g_ddp_rank0_train_grads.at(key)));
  }

  std::filesystem::path out_dir = ResolveActualsOutputFlag();
  if (!out_dir.empty()) {
    cifar10::SaveItbinBundle(out_dir / "ref_eval", ref_eval_grads);
    cifar10::SaveItbinBundle(out_dir / "actual_eval", g_ddp_rank0_eval_grads);
    cifar10::SaveItbinBundle(out_dir / "ref", ref_train_grads);
    cifar10::SaveItbinBundle(out_dir / "actual", g_ddp_rank0_train_grads);
  }

  const bool passed = (max_eval_diff <= 1e-5f) && (max_train_diff <= 1e-5f);
  LOG(ERROR) << std::format(
      "[DDP_VERIFY_GRAD] model={} eval_max_abs={:.6e} train_max_abs={:.6e} "
      "tol=1.000000e-05 status={}",
      FLAGS_model, max_eval_diff, max_train_diff, passed ? "PASS" : "FAIL");
  ClearDdpVerifyGlobals();
  return passed ? 0 : 1;
}

std::string ResolveEffectiveMode() {
  if (FLAGS_benchmark || FLAGS_mode == "bench") {
    return "benchmark";
  }
  if (FLAGS_verify_checkpoint_exact ||
      FLAGS_mode == "verify_checkpoint_exact") {
    return "verify_ckpt";
  }
  if (FLAGS_ddp_verify_grad) {
    return "ddp_verify_grad";
  }
  return FLAGS_mode;
}

void LaunchWorkers(int nthreads,
                   void (*worker_fn)(const nn::parallel::Rank &)) {
  if (nthreads > 1) {
    std::vector<std::thread> threads;
    for (int idx = 0; idx < nthreads; ++idx) {
      nn::parallel::Rank rank(nn::parallel::global::GetGlobalProcRank(), idx,
                              nn::parallel::global::GetNprocPerNode(),
                              nthreads);
      threads.emplace_back(worker_fn, rank);
    }
    for (auto &t : threads) {
      t.join();
    }
  } else {
    nn::parallel::Rank rank(nn::parallel::global::GetGlobalProcRank(), 0,
                            nn::parallel::global::GetNprocPerNode(), nthreads);
    worker_fn(rank);
  }
}

}  // namespace

int main(int argc, char *argv[]) {
  gflags::SetUsageMessage(
      "InfiniTrain CIFAR-10 Vision Training, Alignment, Checkpoint & DDP "
      "Suite.\n");
  example::ParseModelFlags(&argc, &argv, "example/cifar10/");
  google::InitGoogleLogging(argv[0]);

  const std::string effective_mode = ResolveEffectiveMode();
  const auto set_env_if_unset = [](const char *name, const char *val) {
    const char *cur = std::getenv(name);
    if (cur == nullptr || cur[0] == '\0') {
#ifdef _WIN32
      CHECK_EQ(_putenv_s(name, val), 0);
#else
      CHECK_EQ(setenv(name, val, 1), 0);
#endif
    }
  };
  if (effective_mode == "align" || effective_mode == "verify_ckpt" ||
      effective_mode == "ddp_verify_grad") {
    set_env_if_unset("INFINITRAIN_DETERMINISTIC", "1");
  }
  if (effective_mode == "ddp_verify_grad") {
    // Pin batch-size-invariant direct GEMM cuDNN algorithms so N=8 single-GPU
    // eval reference and N=4 per-rank DDP do not diverge across Winograd vs
    // implicit GEMM heuristic selection on Blackwell cuDNN 9.17.
    set_env_if_unset("INFINITRAIN_CUDNN_FWD_ALGO", "1");
    set_env_if_unset("INFINITRAIN_CUDNN_BWD_DATA_ALGO", "1");
    set_env_if_unset("INFINITRAIN_CUDNN_BWD_FILTER_ALGO", "1");
  }

  const bool launches_workers = effective_mode == "train" ||
                                effective_mode == "benchmark" ||
                                effective_mode == "ddp_verify_grad" ||
                                effective_mode == "ddp_verify_shards";
  int nthreads = FLAGS_nthread_per_process;
  if (!launches_workers) {
    // Isolate single-device modes (align, eval, verify_ckpt) from CLI thread
    // counts and inherited distributed topology variables so helpers like
    // Checkpoint::Save -> SynchronizeCheckpointRanks always see world_size=1.
    nthreads = 1;
#ifdef _WIN32
    CHECK_EQ(_putenv_s("WORLD_SIZE", "1"), 0);
    CHECK_EQ(_putenv_s("LOCAL_WORLD_SIZE", "1"), 0);
    CHECK_EQ(_putenv_s("RANK", "0"), 0);
    CHECK_EQ(_putenv_s("LOCAL_RANK", "0"), 0);
#else
    CHECK_EQ(setenv("WORLD_SIZE", "1", 1), 0);
    CHECK_EQ(setenv("LOCAL_WORLD_SIZE", "1", 1), 0);
    CHECK_EQ(setenv("RANK", "0", 1), 0);
    CHECK_EQ(setenv("LOCAL_RANK", "0", 1), 0);
#endif
  } else {
    const char *world_size_env = std::getenv("WORLD_SIZE");
    const int env_world_size = world_size_env ? std::atoi(world_size_env) : 1;
    if ((effective_mode == "ddp_verify_grad" ||
         effective_mode == "ddp_verify_shards") &&
        nthreads == 1 && env_world_size <= 1) {
      nthreads = 2;
    }
  }

  nn::parallel::ModelParallelConfig mp_cfg;
  nn::parallel::global::InitAllEnv(nthreads, mp_cfg);

  const auto device_type = Device::ParseType(FLAGS_device).value();
  if (launches_workers && device_type != Device::DeviceType::kCPU &&
      (nthreads > 1 || nn::parallel::global::GetDataParallelSize() > 1)) {
    nn::parallel::ProcessGroupFactory::Instance(device_type);
  }
  Device single_device = device_type == Device::DeviceType::kCPU
                             ? Device()
                             : Device(device_type, 0);

  int exit_code = 0;
  if (effective_mode == "align") {
    exit_code = RunAlignMode(single_device);
  } else if (effective_mode == "verify_ckpt") {
    exit_code = RunVerifyCkptMode(single_device);
  } else if (effective_mode == "eval") {
    RunEvalMode(single_device);
  } else if (effective_mode == "benchmark") {
#ifdef PROFILE_MODE
    Profiler::Instance().Reset();
#endif
    LaunchWorkers(nthreads, BenchmarkWorker);
#ifdef PROFILE_MODE
    if (!FLAGS_profile_report.empty()) {
      Profiler::Instance().Report(FLAGS_profile_report,
                                  Profiler::SortBy::kDeviceTimePercentage);
    }
#endif
  } else if (effective_mode == "ddp_verify_shards") {
    LaunchWorkers(nthreads, DdpVerifyShardsWorker);
  } else if (effective_mode == "ddp_verify_grad") {
    LaunchWorkers(nthreads, DdpVerifyGradWorker);
    if (nn::parallel::global::GetGlobalProcRank() == 0) {
      exit_code = RunDdpVerifyGradSingleGpuCompare();
    }
    ClearDdpVerifyGlobals();
  } else if (effective_mode == "train") {
    LaunchWorkers(nthreads, TrainWorker);
  } else {
    LOG(FATAL) << "Unsupported --mode=" << effective_mode;
  }

  gflags::ShutDownCommandLineFlags();
  google::ShutdownGoogleLogging();
  return exit_code;
}
