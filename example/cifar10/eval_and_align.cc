#include "example/cifar10/eval_and_align.h"

#ifdef __linux__
#include <sys/resource.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/common/hook.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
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
#include "example/cifar10/grad_scaler.h"
#include "example/cifar10/net.h"
#include "example/cifar10/vision_dataloader.h"

namespace infini_train::vision {

namespace {

std::shared_ptr<Tensor> SliceBatchOnHost(const std::shared_ptr<Tensor> &src,
                                         int64_t start_row, int64_t num_rows) {
  CHECK(src->GetDevice().IsCPU()) << "SliceBatchOnHost expects CPU tensor";
  const auto &dims = src->Dims();
  CHECK(!dims.empty());
  CHECK_GE(start_row, 0);
  CHECK_GT(num_rows, 0);
  CHECK_LE(start_row + num_rows, dims[0]);

  std::vector<int64_t> out_dims = dims;
  out_dims[0] = num_rows;
  auto dst = std::make_shared<Tensor>(out_dims, src->Dtype(), Device());
  const size_t row_bytes = src->SizeInBytes() / static_cast<size_t>(dims[0]);
  const uint8_t *src_bytes = static_cast<const uint8_t *>(src->DataPtr()) +
                             static_cast<size_t>(start_row) * row_bytes;
  std::memcpy(dst->DataPtr(), src_bytes,
              static_cast<size_t>(num_rows) * row_bytes);
  return dst;
}

}  // namespace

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

bool IsSupportedVisionDtype(Device device, DataType compute_dtype) {
  if (device.IsCPU()) {
    return compute_dtype == DataType::kFLOAT32;
  }
  return compute_dtype == DataType::kFLOAT32 ||
         compute_dtype == DataType::kBFLOAT16 ||
         compute_dtype == DataType::kFLOAT16;
}

void ValidateVisionDeviceAndDtype(Device device, DataType compute_dtype) {
  CHECK(IsSupportedVisionDtype(device, compute_dtype))
      << "Unsupported dtype '" << kDataTypeToDesc.at(compute_dtype)
      << "' for vision backend '" << device.ToString()
      << "': CPU vision kernels currently support float32 only; "
         "use --dtype=float32 on CPU or --device=cuda for bfloat16/float16.";
}

float ReadScalarFloat(const std::shared_ptr<Tensor> &tensor, Device device) {
  Tensor cpu = tensor->To(Device());
  core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
  return static_cast<const float *>(cpu.DataPtr())[0];
}

void AppendJsonLine(const std::filesystem::path &path,
                    const std::string &json_line) {
  if (path.empty()) {
    return;
  }
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path());
  }
  std::ofstream ofs(path, std::ios::app);
  CHECK(ofs.is_open()) << "Failed to open metrics jsonl file: " << path;
  ofs << json_line << "\n";
}

std::shared_ptr<Tensor> CloneToHost(const std::shared_ptr<Tensor> &src,
                                    Device device) {
  auto *impl = core::GetDeviceGuardImpl(device.type());
  if (src->GetDevice().IsCPU()) {
    auto copy = std::make_shared<Tensor>(src->Dims(), src->Dtype(), Device());
    if (src->SizeInBytes() > 0) {
      std::memcpy(copy->DataPtr(), src->DataPtr(), src->SizeInBytes());
    }
    return copy;
  }
  auto host = std::make_shared<Tensor>(src->To(Device()));
  impl->SynchronizeDevice(device);
  return host;
}

void BroadcastInitialModelFromRank0(
    const std::shared_ptr<nn::Module> &raw_model, int ddp_rank,
    const nn::parallel::ProcessGroup *ddp_pg, Device device) {
  for (const auto &[name, param] : raw_model->NamedParameters()) {
    (void)name;
    if (ddp_rank != 0) {
      param->Fill(0.0f);
    }
    nn::parallel::comm::AllReduce(param, nn::parallel::comm::ReduceOpType::kSum,
                                  ddp_pg);
  }
  for (const auto &[name, buf] : raw_model->NamedBuffers()) {
    (void)name;
    if (!IsFloatingPointDType(buf->Dtype())) {
      continue;
    }
    if (ddp_rank != 0) {
      buf->Fill(0.0f);
    }
    nn::parallel::comm::AllReduce(buf, nn::parallel::comm::ReduceOpType::kSum,
                                  ddp_pg);
  }
  core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
}

void AccumulatePooledVarianceContribution(const float *local_mean,
                                          const float *global_mean,
                                          const float *local_var,
                                          float *var_contrib,
                                          size_t num_channels) {
  for (size_t i = 0; i < num_channels; ++i) {
    const double local_mu = static_cast<double>(local_mean[i]);
    const double global_mu = static_cast<double>(global_mean[i]);
    const double diff = local_mu - global_mu;
    const double pooled_term = static_cast<double>(local_var[i]) + diff * diff;
    var_contrib[i] = static_cast<float>(std::max(0.0, pooled_term));
  }
}

void SynchronizeModelBuffers(const std::shared_ptr<nn::Module> &model,
                             int ddp_world_size,
                             const nn::parallel::ProcessGroup *ddp_pg,
                             Device device) {
  if (ddp_world_size <= 1 || ddp_pg == nullptr) {
    return;
  }

  constexpr std::string_view kMeanSuffix = "running_mean";
  constexpr std::string_view kVarSuffix = "running_var";

  const auto named_buffers = model->NamedBuffers();
  std::unordered_map<std::string, std::shared_ptr<Tensor>> by_name;
  by_name.reserve(named_buffers.size());
  for (const auto &[name, buf] : named_buffers) {
    by_name.emplace(name, buf);
  }

  struct BnStatPair {
    std::shared_ptr<Tensor> mean;
    std::shared_ptr<Tensor> var;
    size_t offset = 0;
    size_t numel = 0;
  };
  std::vector<BnStatPair> bn_pairs;
  std::unordered_set<std::string> paired_names;
  size_t total_channels = 0;

  for (const auto &[name, buf] : named_buffers) {
    if (!name.ends_with(kMeanSuffix) || buf->Dtype() != DataType::kFLOAT32) {
      continue;
    }
    if (name.size() > kMeanSuffix.size() &&
        name[name.size() - kMeanSuffix.size() - 1] != '.') {
      continue;
    }
    const std::string var_name =
        name.substr(0, name.size() - kMeanSuffix.size()) +
        std::string(kVarSuffix);
    const auto it = by_name.find(var_name);
    if (it == by_name.end() || it->second->Dtype() != DataType::kFLOAT32 ||
        it->second->Dims() != buf->Dims()) {
      continue;
    }
    const size_t numel = buf->NumElements();
    bn_pairs.push_back(BnStatPair{buf, it->second, total_channels, numel});
    paired_names.insert(name);
    paired_names.insert(var_name);
    total_channels += numel;
  }

  auto *impl = core::GetDeviceGuardImpl(device.type());

  if (total_channels > 0) {
    // Pass 1: gather local running_mean / running_var onto host, then AllReduce
    // packed running_mean across ranks to obtain global_mean = mean_r(mu_r).
    std::vector<Tensor> local_mean_host;
    std::vector<Tensor> local_var_host;
    local_mean_host.reserve(bn_pairs.size());
    local_var_host.reserve(bn_pairs.size());
    for (const auto &pair : bn_pairs) {
      local_mean_host.push_back(pair.mean->To(Device()));
      local_var_host.push_back(pair.var->To(Device()));
    }
    impl->SynchronizeDevice(device);

    std::vector<float> packed_local_mean(total_channels, 0.0f);
    std::vector<float> packed_local_var(total_channels, 0.0f);
    for (size_t i = 0; i < bn_pairs.size(); ++i) {
      const auto &pair = bn_pairs[i];
      if (pair.numel == 0) {
        continue;
      }
      std::memcpy(packed_local_mean.data() + pair.offset,
                  local_mean_host[i].DataPtr(), pair.numel * sizeof(float));
      std::memcpy(packed_local_var.data() + pair.offset,
                  local_var_host[i].DataPtr(), pair.numel * sizeof(float));
    }

    auto packed_mean_dev = std::make_shared<Tensor>(
        packed_local_mean.data(),
        std::vector<int64_t>{static_cast<int64_t>(total_channels)},
        DataType::kFLOAT32, device);
    nn::parallel::comm::AllReduce(
        packed_mean_dev, nn::parallel::comm::ReduceOpType::kAvg, ddp_pg);
    Tensor global_mean_host = packed_mean_dev->To(Device());
    impl->SynchronizeDevice(device);

    // Pass 2: compute per-rank variance contributions
    // var_r + (mu_r - global_mean)^2 and AllReduce(kAvg) for pooled variance.
    const float *global_mean_ptr =
        static_cast<const float *>(global_mean_host.DataPtr());
    std::vector<float> packed_var_contrib(total_channels, 0.0f);
    AccumulatePooledVarianceContribution(
        packed_local_mean.data(), global_mean_ptr, packed_local_var.data(),
        packed_var_contrib.data(), total_channels);

    auto packed_var_dev = std::make_shared<Tensor>(
        packed_var_contrib.data(),
        std::vector<int64_t>{static_cast<int64_t>(total_channels)},
        DataType::kFLOAT32, device);
    nn::parallel::comm::AllReduce(
        packed_var_dev, nn::parallel::comm::ReduceOpType::kAvg, ddp_pg);

    // Copy pooled means and variances back to each layer's device buffers.
    for (const auto &pair : bn_pairs) {
      if (pair.numel == 0) {
        continue;
      }
      const size_t offset_bytes = pair.offset * sizeof(float);
      Tensor mean_view(*packed_mean_dev, offset_bytes, pair.mean->Dims());
      pair.mean->CopyFrom(mean_view);
      Tensor var_view(*packed_var_dev, offset_bytes, pair.var->Dims());
      pair.var->CopyFrom(var_view);
    }
    impl->SynchronizeDevice(device);
  }

  for (const auto &[name, buf] : named_buffers) {
    if (paired_names.contains(name) || !IsFloatingPointDType(buf->Dtype())) {
      continue;
    }
    nn::parallel::comm::AllReduce(buf, nn::parallel::comm::ReduceOpType::kAvg,
                                  ddp_pg);
  }
  impl->SynchronizeDevice(device);
}

EvalMetrics Evaluate(const std::shared_ptr<nn::Module> &model,
                     const std::shared_ptr<nn::Module> &loss_fn,
                     VisionDataLoader &loader, Device device,
                     DataType compute_dtype, int ddp_world_size,
                     const nn::parallel::ProcessGroup *ddp_pg) {
  ValidateVisionDeviceAndDtype(device, compute_dtype);
  model->Eval();
  autograd::NoGradGuard no_grad;
  loader.Reset();

  auto stats_dev = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                            DataType::kFLOAT32, device);
  stats_dev->Fill(0.0f);
  auto stats_kernel = Dispatcher::Instance().GetKernel(
      {device.type(), "AccumulateClassificationStats"});

  int64_t total = 0;

  while (loader.HasNext()) {
    auto batch = loader.NextBatch();
    auto x_dev = std::make_shared<Tensor>(batch.images->To(device));
    auto y_dev = std::make_shared<Tensor>(batch.labels->To(device));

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

    {
      core::DeviceGuard guard(device);
      stats_kernel.Call<void>(logits, y_dev, loss, stats_dev);
    }
    total += static_cast<int64_t>(batch.batch_size);
  }

  Tensor stats_cpu = stats_dev->To(Device());
  core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
  const float *local_stats = static_cast<const float *>(stats_cpu.DataPtr());
  double loss_sum = static_cast<double>(local_stats[0]);
  int64_t correct = static_cast<int64_t>(std::llround(local_stats[1]));

  if (ddp_world_size > 1 && ddp_pg != nullptr) {
    float stats[3] = {static_cast<float>(loss_sum), static_cast<float>(correct),
                      static_cast<float>(total)};
    auto stats_tensor = std::make_shared<Tensor>(stats, std::vector<int64_t>{3},
                                                 DataType::kFLOAT32, device);
    nn::parallel::comm::AllReduce(
        stats_tensor, nn::parallel::comm::ReduceOpType::kSum, ddp_pg);
    Tensor reduced_cpu = stats_tensor->To(Device());
    core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    const float *ptr = static_cast<const float *>(reduced_cpu.DataPtr());
    loss_sum = static_cast<double>(ptr[0]);
    correct = static_cast<int64_t>(std::llround(ptr[1]));
    total = static_cast<int64_t>(std::llround(ptr[2]));
  }

  model->Train();
  EvalMetrics metrics;
  metrics.total_samples = total;
  if (total > 0) {
    metrics.loss = loss_sum / static_cast<double>(total);
    metrics.accuracy =
        static_cast<double>(correct) / static_cast<double>(total);
  }
  return metrics;
}

void RunAlignMode(const Cifar10Config &cfg, Device device) {
  CHECK(!cfg.align_ref_dir.empty()) << "--align_ref_dir is required";
  CHECK(!cfg.align_out_dir.empty()) << "--align_out_dir is required";

  const std::filesystem::path ref_dir(cfg.align_ref_dir);
  const std::filesystem::path out_dir(cfg.align_out_dir);
  std::filesystem::create_directories(out_dir);

  auto model =
      CreateVisionModel(cfg.model, Cifar10Dataset::kNumClasses, device);
  const auto init_sd =
      Checkpoint::LoadStateDictFile(ref_dir / "init_weights.bin");
  model->LoadStateDict(init_sd);

  const auto inputs_sd = Checkpoint::LoadStateDictFile(ref_dir / "inputs.bin");
  CHECK(inputs_sd.contains("step_0.input") &&
        inputs_sd.contains("step_0.target"))
      << "inputs.bin missing step_0.input or step_0.target";

  std::unordered_map<std::string, std::shared_ptr<Tensor>> actual_step0;

  // 1. Eval-mode forward on step 0 input.
  {
    model->Eval();
    autograd::NoGradGuard no_grad;
    auto x0 =
        std::make_shared<Tensor>(inputs_sd.at("step_0.input")->To(device));
    auto eval_logits = (*model)({x0})[0];
    actual_step0["eval_logits"] = CloneToHost(eval_logits, device);
  }

  // 2. Train-mode multi-step SGD trace matching export_pytorch_ref.py.
  model->Train();
  nn::CrossEntropyLoss loss_fn;
  loss_fn.To(device);
  optimizers::SGD optimizer(
      model->NamedParameters(), static_cast<float>(cfg.lr),
      static_cast<float>(cfg.momentum), static_cast<float>(cfg.weight_decay));

  // A fused BN emits the activation output. Residual ReLUs run separately.
  std::vector<std::shared_ptr<HookHandle>> trace_hooks;
  if (cfg.trace_activations || cfg.trace_bn_inputs) {
    for (const auto &[name, module] : model->NamedModules()) {
      const bool bn = module->type() == nn::BatchNorm2d::kType;
      const bool save_input = bn && cfg.trace_bn_inputs;
      const bool save_output =
          cfg.trace_activations && (bn || module->type() == nn::ReLU::kType ||
                                    module->type() == nn::ReLU6::kType);
      if (!save_input && !save_output) {
        continue;
      }
      trace_hooks.push_back(module->RegisterForwardPostHook(
          [name, device, save_input, save_output, &actual_step0](
              nn::Module *, const auto &inputs, const auto &outputs) {
            if (save_input) {
              CHECK(actual_step0
                        .emplace("bn_input." + name,
                                 CloneToHost(inputs.at(0), device))
                        .second);
            }
            if (save_output) {
              CHECK(actual_step0
                        .emplace("trace." + name,
                                 CloneToHost(outputs.at(0), device))
                        .second);
            }
          }));
    }
  }

  std::vector<float> step_losses;
  for (int step = 0; step < cfg.align_steps; ++step) {
    const std::string x_key = "step_" + std::to_string(step) + ".input";
    const std::string y_key = "step_" + std::to_string(step) + ".target";
    if (!inputs_sd.contains(x_key) || !inputs_sd.contains(y_key)) {
      break;
    }

    auto x = std::make_shared<Tensor>(inputs_sd.at(x_key)->To(device));
    auto y = std::make_shared<Tensor>(inputs_sd.at(y_key)->To(device));

    optimizer.ZeroGrad();
    auto logits = (*model)({x})[0];
    for (const auto &hook : trace_hooks) {
      hook->Remove();
    }
    trace_hooks.clear();
    auto loss = loss_fn({logits, y})[0];
    loss->Backward();

    const float loss_val = ReadScalarFloat(loss, device);
    step_losses.push_back(loss_val);

    if (step == 0) {
      actual_step0["train_logits"] = CloneToHost(logits, device);
      actual_step0["loss"] = CloneToHost(loss, device);
      for (const auto &[name, param] : model->NamedParameters()) {
        if (param->grad() != nullptr) {
          actual_step0["grad." + name] = CloneToHost(param->grad(), device);
        }
      }
    }

    optimizer.Step();

    if (step == 0) {
      for (const auto &[name, param] : model->NamedParameters()) {
        actual_step0["step1_param." + name] = CloneToHost(param, device);
      }
      for (const auto &[name, buf] : model->NamedBuffers()) {
        if (name.ends_with("running_mean") || name.ends_with("running_var") ||
            name.ends_with("num_batches_tracked")) {
          actual_step0["step1_bn." + name] = CloneToHost(buf, device);
        }
      }
    }
  }

  Checkpoint::SaveStateDictFile(out_dir / "actual_step0.bin", actual_step0);

  std::ofstream meta(out_dir / "actual_meta.json");
  CHECK(meta.is_open()) << "Failed to open actual_meta.json";
  meta << "{\n";
  meta << "  \"model\": \"" << cfg.model << "\",\n";
  meta << "  \"device\": \"" << cfg.device << "\",\n";
  meta << "  \"step_losses\": [";
  for (size_t i = 0; i < step_losses.size(); ++i) {
    meta << std::format("{:.9g}", step_losses[i])
         << (i + 1 < step_losses.size() ? ", " : "");
  }
  meta << "]\n}\n";
  LOG(ERROR) << "Alignment trace exported to " << out_dir << " ("
             << step_losses.size() << " steps, step0_loss="
             << (step_losses.empty() ? 0.0f : step_losses[0]) << ")";
}

void RunAlignOpsMode(const Cifar10Config &cfg, Device device) {
  CHECK(!cfg.align_ref_dir.empty()) << "--align_ref_dir is required";
  CHECK(!cfg.align_out_dir.empty()) << "--align_out_dir is required";

  const std::filesystem::path ref_dir(cfg.align_ref_dir);
  const std::filesystem::path out_dir(cfg.align_out_dir);
  std::filesystem::create_directories(out_dir);
  auto *impl = core::GetDeviceGuardImpl(device.type());

  struct ConvSpec {
    const char *name;
    int64_t out_c;
    int64_t k;
    int64_t s;
    int64_t p;
    int64_t g;
    bool bias;
    bool optional;
  };
  const std::vector<ConvSpec> conv_specs = {
      {"conv2d_std_s1_p1_bias", 8, 3, 1, 1, 1, true, false},
      {"conv2d_s2_p1_nobias", 16, 3, 2, 1, 1, false, false},
      {"conv2d_pointwise_1x1", 32, 1, 1, 0, 1, true, false},
      {"conv2d_depthwise_3x3_s2", 16, 3, 2, 1, 16, false, false},
      {"conv2d_grouped_g4", 12, 3, 1, 1, 4, true, false},
      {"conv2d_winograd_3x3_s1_p1", 16, 3, 1, 1, 1, true, true},
      {"conv2d_depthwise_3x3_s1", 24, 3, 1, 1, 24, false, true},
      {"conv2d_vit_patch_embed_k4_s4", 64, 4, 4, 0, 1, true, true},
  };

  for (const auto &spec : conv_specs) {
    const auto case_path = ref_dir / (std::string("op_") + spec.name + ".bin");
    if (spec.optional && !std::filesystem::exists(case_path)) {
      continue;
    }
    const auto sd = Checkpoint::LoadStateDictFile(case_path);
    auto x =
        std::make_shared<Tensor>(sd.at("input")->To(device))->RequiresGrad();
    auto dy = std::make_shared<Tensor>(sd.at("grad_output")->To(device));

    nn::Conv2d conv(x->Dims()[1], spec.out_c, spec.k, spec.s, spec.p, spec.g,
                    spec.bias, device);
    (*conv.mutable_parameter("weight"))->CopyFrom(*sd.at("weight"));
    if (spec.bias) {
      (*conv.mutable_parameter("bias"))->CopyFrom(*sd.at("bias"));
    }

    auto out = conv({x})[0];
    out->Backward(dy);
    impl->SynchronizeDevice(device);

    std::unordered_map<std::string, std::shared_ptr<Tensor>> res;
    res["output"] = std::make_shared<Tensor>(out->To(Device()));
    res["grad_input"] = std::make_shared<Tensor>(x->grad()->To(Device()));
    res["grad_weight"] = std::make_shared<Tensor>(
        conv.parameter("weight")->grad()->To(Device()));
    if (spec.bias) {
      res["grad_bias"] = std::make_shared<Tensor>(
          conv.parameter("bias")->grad()->To(Device()));
    }
    impl->SynchronizeDevice(device);
    Checkpoint::SaveStateDictFile(
        out_dir / (std::string("actual_op_") + spec.name + ".bin"), res);
  }

  for (const bool is_train : {true, false}) {
    const std::string name =
        is_train ? "batchnorm2d_train" : "batchnorm2d_eval";
    const auto sd =
        Checkpoint::LoadStateDictFile(ref_dir / ("op_" + name + ".bin"));
    auto x =
        std::make_shared<Tensor>(sd.at("input")->To(device))->RequiresGrad();
    auto dy = std::make_shared<Tensor>(sd.at("grad_output")->To(device));

    nn::BatchNorm2d bn(x->Dims()[1], 1e-5f, 0.1f, /*affine=*/true,
                       /*track_running_stats=*/true, device);
    (*bn.mutable_parameter("weight"))->CopyFrom(*sd.at("weight"));
    (*bn.mutable_parameter("bias"))->CopyFrom(*sd.at("bias"));
    (*bn.mutable_buffer("running_mean"))->CopyFrom(*sd.at("running_mean_in"));
    (*bn.mutable_buffer("running_var"))->CopyFrom(*sd.at("running_var_in"));
    bn.Train(is_train);

    auto out = bn({x})[0];
    out->Backward(dy);
    impl->SynchronizeDevice(device);

    std::unordered_map<std::string, std::shared_ptr<Tensor>> res;
    res["output"] = std::make_shared<Tensor>(out->To(Device()));
    res["grad_input"] = std::make_shared<Tensor>(x->grad()->To(Device()));
    res["grad_weight"] =
        std::make_shared<Tensor>(bn.parameter("weight")->grad()->To(Device()));
    res["grad_bias"] =
        std::make_shared<Tensor>(bn.parameter("bias")->grad()->To(Device()));
    res["running_mean_out"] =
        std::make_shared<Tensor>(bn.buffer("running_mean")->To(Device()));
    res["running_var_out"] =
        std::make_shared<Tensor>(bn.buffer("running_var")->To(Device()));
    impl->SynchronizeDevice(device);
    Checkpoint::SaveStateDictFile(out_dir / ("actual_op_" + name + ".bin"),
                                  res);
  }

  {
    const auto sd =
        Checkpoint::LoadStateDictFile(ref_dir / "op_maxpool2d_k3_s2_p1.bin");
    auto x =
        std::make_shared<Tensor>(sd.at("input")->To(device))->RequiresGrad();
    auto dy = std::make_shared<Tensor>(sd.at("grad_output")->To(device));
    nn::MaxPool2d pool(3, 2, 1);
    auto out = pool({x})[0];
    out->Backward(dy);
    impl->SynchronizeDevice(device);
    std::unordered_map<std::string, std::shared_ptr<Tensor>> res{
        {"output", std::make_shared<Tensor>(out->To(Device()))},
        {"grad_input", std::make_shared<Tensor>(x->grad()->To(Device()))},
    };
    impl->SynchronizeDevice(device);
    Checkpoint::SaveStateDictFile(out_dir / "actual_op_maxpool2d_k3_s2_p1.bin",
                                  res);
  }

  {
    const auto sd = Checkpoint::LoadStateDictFile(
        ref_dir / "op_adaptive_avg_pool2d_gap.bin");
    auto x =
        std::make_shared<Tensor>(sd.at("input")->To(device))->RequiresGrad();
    auto dy = std::make_shared<Tensor>(sd.at("grad_output")->To(device));
    nn::AdaptiveAvgPool2d pool(1, 1);
    auto out = pool({x})[0];
    out->Backward(dy);
    impl->SynchronizeDevice(device);
    std::unordered_map<std::string, std::shared_ptr<Tensor>> res{
        {"output", std::make_shared<Tensor>(out->To(Device()))},
        {"grad_input", std::make_shared<Tensor>(x->grad()->To(Device()))},
    };
    impl->SynchronizeDevice(device);
    Checkpoint::SaveStateDictFile(
        out_dir / "actual_op_adaptive_avg_pool2d_gap.bin", res);
  }

  for (const std::string op : {"relu", "relu6"}) {
    const auto sd =
        Checkpoint::LoadStateDictFile(ref_dir / ("op_" + op + ".bin"));
    auto x =
        std::make_shared<Tensor>(sd.at("input")->To(device))->RequiresGrad();
    auto dy = std::make_shared<Tensor>(sd.at("grad_output")->To(device));
    std::shared_ptr<Tensor> out;
    if (op == "relu") {
      nn::ReLU act;
      out = act({x})[0];
    } else {
      nn::ReLU6 act;
      out = act({x})[0];
    }
    out->Backward(dy);
    impl->SynchronizeDevice(device);
    std::unordered_map<std::string, std::shared_ptr<Tensor>> res{
        {"output", std::make_shared<Tensor>(out->To(Device()))},
        {"grad_input", std::make_shared<Tensor>(x->grad()->To(Device()))},
    };
    impl->SynchronizeDevice(device);
    Checkpoint::SaveStateDictFile(out_dir / ("actual_op_" + op + ".bin"), res);
  }

  LOG(ERROR) << "Standalone operator alignment outputs exported to " << out_dir;
}

void RunVerifyDdpGradMode(const Cifar10Config &cfg,
                          const nn::parallel::Rank &rank, Device device,
                          int ddp_rank, int ddp_world_size) {
  CHECK(!cfg.align_ref_dir.empty()) << "--align_ref_dir is required";
  CHECK(!cfg.align_out_dir.empty()) << "--align_out_dir is required";

  const std::filesystem::path ref_dir(cfg.align_ref_dir);
  const std::filesystem::path out_dir(cfg.align_out_dir);
  std::filesystem::create_directories(out_dir);

  const auto init_sd =
      Checkpoint::LoadStateDictFile(ref_dir / "init_weights.bin");
  const auto inputs_sd = Checkpoint::LoadStateDictFile(ref_dir / "inputs.bin");
  auto x_host = inputs_sd.at("step_0.input");
  auto y_host = inputs_sd.at("step_0.target");

  if (ddp_world_size > 1 && cfg.verify_ddp_split_batch) {
    const int64_t full_bs = x_host->Dims()[0];
    CHECK_EQ(full_bs % ddp_world_size, 0)
        << "verify_ddp_grad: step_0 batch_size (" << full_bs
        << ") must be divisible by ddp_world_size (" << ddp_world_size << ")";
    const int64_t local_bs = full_bs / ddp_world_size;
    x_host = SliceBatchOnHost(x_host, ddp_rank * local_bs, local_bs);
    y_host = SliceBatchOnHost(y_host, ddp_rank * local_bs, local_bs);
  }

  auto x = std::make_shared<Tensor>(x_host->To(device));
  auto y = std::make_shared<Tensor>(y_host->To(device));

  nn::CrossEntropyLoss loss_fn;
  loss_fn.To(device);

  // 1. Export pure single-GPU local gradients on this rank's micro-batch
  //    (before DDP hook/AllReduce) to prove AllReduce computes the exact mean
  //    of distinct per-rank gradients.
  if (ddp_world_size > 1) {
    auto local_model =
        CreateVisionModel(cfg.model, Cifar10Dataset::kNumClasses, device);
    local_model->LoadStateDict(init_sd);
    local_model->Train();
    auto local_logits = (*local_model)({x})[0];
    auto local_loss = loss_fn({local_logits, y})[0];
    local_loss->Backward();

    std::unordered_map<std::string, std::shared_ptr<Tensor>> local_grads;
    for (const auto &[name, param] : local_model->NamedParameters()) {
      CHECK(param->grad() != nullptr) << "Missing local gradient for " << name;
      local_grads["grad." + name] =
          std::make_shared<Tensor>(param->grad()->To(Device()));
    }
    core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    Checkpoint::SaveStateDictFile(
        out_dir / std::format("ddp_rank_{}_local_grads.bin", ddp_rank),
        local_grads);
  }

  // 2. Run DDP forward/backward + AllReduce and export synchronized gradients.
  auto raw_model =
      CreateVisionModel(cfg.model, Cifar10Dataset::kNumClasses, device);
  raw_model->LoadStateDict(init_sd);

  std::shared_ptr<nn::Module> model = raw_model;
  if (ddp_world_size > 1) {
    nn::parallel::DistributedDataParallelConfig ddp_config;
    ddp_config.zero_stage = 0;
    model = std::make_shared<nn::parallel::DistributedDataParallel>(
        raw_model, rank, ddp_config);
  }

  model->Train();
  auto logits = (*model)({x})[0];
  auto loss = loss_fn({logits, y})[0];
  loss->Backward();
  if (ddp_world_size > 1) {
    nn::parallel::FinalizeModelGrads({model});
  }

  std::unordered_map<std::string, std::shared_ptr<Tensor>> grads;
  for (const auto &[name, param] : raw_model->NamedParameters()) {
    CHECK(param->grad() != nullptr) << "Missing gradient for " << name;
    grads["grad." + name] =
        std::make_shared<Tensor>(param->grad()->To(Device()));
  }
  core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
  const auto out_file =
      out_dir / std::format("ddp_rank_{}_grads.bin", ddp_rank);
  Checkpoint::SaveStateDictFile(out_file, grads);
  LOG(ERROR) << "Rank " << ddp_rank << "/" << ddp_world_size
             << " wrote synchronized gradients to " << out_file;
}

void RunBenchMode(const Cifar10Config &cfg, const nn::parallel::Rank &rank,
                  Device device, DataType compute_dtype, int ddp_rank,
                  int ddp_world_size,
                  const nn::parallel::ProcessGroup *ddp_pg) {
  ValidateVisionDeviceAndDtype(device, compute_dtype);
  CHECK_GT(cfg.batch_size, 0)
      << "--batch_size must be > 0, got " << cfg.batch_size;
  CHECK_GT(cfg.image_size, 0)
      << "--image_size must be > 0, got " << cfg.image_size;
  CHECK_GE(cfg.warmup_steps, 0)
      << "--warmup_steps must be >= 0, got " << cfg.warmup_steps;
  CHECK_GT(cfg.bench_steps, 0)
      << "--bench_steps must be > 0, got " << cfg.bench_steps;
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto raw_model =
      CreateVisionModel(cfg.model, Cifar10Dataset::kNumClasses, device);
  const std::filesystem::path bench_ref(cfg.bench_ref_dir);
  if (!bench_ref.empty()) {
    CHECK_EQ(ddp_world_size, 1) << "Shared benchmark inputs require one rank";
    raw_model->LoadStateDict(
        Checkpoint::LoadStateDictFile(bench_ref / "init_weights.bin"));
  }
  if (ddp_world_size > 1) {
    BroadcastInitialModelFromRank0(raw_model, ddp_rank, ddp_pg, device);
  }
  std::shared_ptr<nn::Module> model = raw_model;
  if (ddp_world_size > 1) {
    nn::parallel::DistributedDataParallelConfig ddp_config;
    ddp_config.zero_stage = 0;
    model = std::make_shared<nn::parallel::DistributedDataParallel>(
        raw_model, rank, ddp_config);
  }

  auto optimizer = std::make_shared<optimizers::SGD>(
      model->NamedParameters(), static_cast<float>(cfg.lr),
      static_cast<float>(cfg.momentum), static_cast<float>(cfg.weight_decay));
  GradScaler scaler(compute_dtype == DataType::kFLOAT16 && cfg.grad_scaler,
                    static_cast<float>(cfg.grad_scaler_init_scale),
                    /*growth_factor=*/2.0f,
                    /*backoff_factor=*/0.5f, cfg.grad_scaler_growth_interval);
  nn::CrossEntropyLoss loss_fn;
  loss_fn.To(device);

  auto x_host = std::make_shared<Tensor>(
      std::vector<int64_t>{cfg.batch_size, 3, cfg.image_size, cfg.image_size},
      DataType::kFLOAT32, Device());
  auto y_host = std::make_shared<Tensor>(std::vector<int64_t>{cfg.batch_size},
                                         DataType::kINT64, Device());
  const std::string input_mode =
      cfg.bench_input_mode.empty() ? "constant" : cfg.bench_input_mode;
  if (!bench_ref.empty()) {
    const auto inputs = Checkpoint::LoadStateDictFile(bench_ref / "inputs.bin");
    CHECK(inputs.contains("step_0.input") && inputs.contains("step_0.target"));
    const auto &images = inputs.at("step_0.input");
    const auto &labels = inputs.at("step_0.target");
    CHECK(images->Dims() == x_host->Dims() &&
          images->Dtype() == DataType::kFLOAT32);
    CHECK(labels->Dims() == y_host->Dims() &&
          labels->Dtype() == DataType::kINT64);
    const auto *targets = static_cast<const int64_t *>(labels->DataPtr());
    for (int32_t i = 0; i < cfg.batch_size; ++i) {
      CHECK_GE(targets[i], 0);
      CHECK_LT(targets[i], Cifar10Dataset::kNumClasses);
    }
    x_host = images;
    y_host = labels;
  } else if (input_mode == "random") {
    std::mt19937 gen(static_cast<uint32_t>(cfg.seed + 1000));
    std::normal_distribution<float> x_dist(0.0f, 1.0f);
    std::uniform_int_distribution<int64_t> y_dist(
        0, Cifar10Dataset::kNumClasses - 1);
    float *x_ptr = static_cast<float *>(x_host->DataPtr());
    const size_t x_numel = x_host->NumElements();
    for (size_t i = 0; i < x_numel; ++i) {
      x_ptr[i] = x_dist(gen);
    }
    int64_t *y_ptr = static_cast<int64_t *>(y_host->DataPtr());
    for (int32_t i = 0; i < cfg.batch_size; ++i) {
      y_ptr[i] = y_dist(gen);
    }
  } else {
    x_host->Fill(0.25f);
    y_host->Fill(static_cast<int64_t>(1));
  }
  auto x = std::make_shared<Tensor>(x_host->To(device));
  auto y = std::make_shared<Tensor>(y_host->To(device));

  std::shared_ptr<Tensor> last_loss;
  auto run_step = [&]() {
    optimizer->ZeroGrad();
    std::shared_ptr<Tensor> loss;
    {
      std::optional<AutocastGuard> autocast_guard;
      if (compute_dtype != DataType::kFLOAT32) {
        autocast_guard.emplace(device.type(), compute_dtype);
      }
      auto logits = (*model)({x})[0];
      loss = loss_fn({logits, y})[0];
    }
    last_loss = loss;
    scaler.ScaleAndBackward(loss);
    if (ddp_world_size > 1) {
      nn::parallel::FinalizeModelGrads({model});
    }
    scaler.UnscaleAndStep(*optimizer, device, ddp_world_size, ddp_pg);
  };

  for (int i = 0; i < cfg.warmup_steps; ++i) {
    run_step();
  }
  impl->SynchronizeDevice(device);
  impl->ResetMemPoolHighWatermarks(device);
  const int64_t skipped_before = scaler.skipped_steps();

  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < cfg.bench_steps; ++i) {
#ifdef PROFILE_MODE
    Profiler::Instance().SetTag("BenchStep_" + std::to_string(i));
#endif
    run_step();
  }
  impl->SynchronizeDevice(device);
  const auto end = std::chrono::steady_clock::now();

  const int64_t skipped_steps = scaler.skipped_steps() - skipped_before;
  const int64_t updated_steps =
      static_cast<int64_t>(cfg.bench_steps) - skipped_steps;
  const float last_loss_val =
      last_loss != nullptr ? ReadScalarFloat(last_loss, device) : 0.0f;
  const bool finite_ok = std::isfinite(last_loss_val);
  const char *tf32_env = std::getenv("INFINI_ALLOW_TF32");
  const bool allow_tf32 =
      !device.IsCPU() && tf32_env != nullptr &&
      (std::strcmp(tf32_env, "1") == 0 || std::strcmp(tf32_env, "true") == 0 ||
       std::strcmp(tf32_env, "ON") == 0);

  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(end - start).count();
  const double ms_per_step = elapsed_ms / static_cast<double>(cfg.bench_steps);
  const double global_bs =
      static_cast<double>(cfg.batch_size) * static_cast<double>(ddp_world_size);
  const double images_per_sec = global_bs / (ms_per_step / 1000.0);
  auto [peak_used_mb, peak_reserved_mb] = impl->GetMemPoolPeakMB(device);
  const char *memory_scope = device.IsCPU() ? "cpu_untracked" : "device_pool";
#ifdef __linux__
  if (device.IsCPU()) {
    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
      peak_used_mb = usage.ru_maxrss / 1024;
      memory_scope = "process_peak_rss";
    }
  }
#endif

  if (rank.IsMainRank()) {
    LOG(ERROR) << std::format(
        "[BENCH] model={} device={} dtype={} bs={}x{} img={} tf32={} "
        "scaler={} upd={}/{} skip={} | {:.2f} ms/step "
        "| {:.1f} img/s | peak used: {} MB | peak reserved: {} MB",
        cfg.model, cfg.device, cfg.dtype, cfg.batch_size, ddp_world_size,
        cfg.image_size, allow_tf32 ? 1 : 0, scaler.enabled() ? 1 : 0,
        updated_steps, cfg.bench_steps, skipped_steps, ms_per_step,
        images_per_sec, peak_used_mb, peak_reserved_mb);
    AppendJsonLine(
        cfg.metrics_jsonl,
        std::format("{{\"framework\":\"infinitrain\",\"mode\":\"bench\","
                    "\"model\":\"{}\",\"device\":\"{}\","
                    "\"dtype\":\"{}\",\"batch_size\":{},\"world_size\":{},"
                    "\"image_size\":{},\"warmup_steps\":{},\"bench_steps\":{},"
                    "\"updated_steps\":{},\"skipped_steps\":{},"
                    "\"grad_scaler\":{},\"grad_scale\":{:.1f},"
                    "\"allow_tf32\":{},\"input_mode\":\"{}\",\"seed\":{},"
                    "\"shared_bundle\":{},\"memory_scope\":\"{}\","
                    "\"last_loss\":{},\"finite_ok\":{},\"ms_per_step\":{:.4f},"
                    "\"images_per_sec\":{:.2f},"
                    "\"peak_used_mb\":{},\"peak_reserved_mb\":{}}}",
                    cfg.model, cfg.device, cfg.dtype, cfg.batch_size,
                    ddp_world_size, cfg.image_size, cfg.warmup_steps,
                    cfg.bench_steps, updated_steps, skipped_steps,
                    scaler.enabled() ? "true" : "false",
                    scaler.enabled() ? scaler.scale() : 1.0f,
                    allow_tf32 ? "true" : "false", input_mode, cfg.seed,
                    bench_ref.empty() ? "false" : "true", memory_scope,
                    finite_ok ? std::format("{:.9g}", last_loss_val) : "null",
                    finite_ok ? "true" : "false", ms_per_step, images_per_sec,
                    peak_used_mb, peak_reserved_mb));
  }
  CHECK(finite_ok) << "RunBenchMode detected non-finite loss: "
                   << last_loss_val;
}

}  // namespace infini_train::vision
