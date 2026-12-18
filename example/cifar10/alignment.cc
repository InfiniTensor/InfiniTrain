#include "example/cifar10/alignment.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <memory>
#include <ostream>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/amp/grad_scaler.h"
#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/common/hook.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel.h"  // IWYU pragma: keep
#include "infini_train/include/nn/parallel/utils.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

namespace infini_train::example::cifar10 {
namespace {

using TensorDict = std::unordered_map<std::string, std::shared_ptr<Tensor>>;

void CreateDirectoriesSafe(const std::filesystem::path &dir) {
  if (dir.empty()) {
    return;
  }
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  CHECK(!ec || std::filesystem::is_directory(dir))
      << "Failed to create directory " << dir << ": " << ec.message();
}

std::string ResolveTensorKey(const TensorDict &dict,
                             const std::vector<std::string> &candidates,
                             const char *desc) {
  for (const auto &key : candidates) {
    if (dict.contains(key)) {
      return key;
    }
  }
  CHECK(!candidates.empty());
  LOG(FATAL) << "Alignment " << desc << " file missing key '"
             << candidates.back() << "'";
  return {};
}

void MaybeBroadcastBuffers(const AlignmentOptions &options,
                           const AlignmentContext &ctx) {
  if (options.broadcast_buffers && ctx.broadcast_buffers) {
    ctx.broadcast_buffers();
  }
}

void MaybeSaveCheckpoint(const AlignmentOptions &options,
                         const AlignmentContext &ctx) {
  if (!options.save_dir.empty()) {
    CHECK(ctx.save_checkpoint) << "Alignment checkpoint callback is not set";
    ctx.save_checkpoint(options.save_dir, *ctx.state);
  }
}

// Registers forward pre-hooks on all ReLU/ReLU6 modules to capture pre-kink
// activations for FP64 oracle boundary diagnostics.
std::vector<std::shared_ptr<HookHandle>> RegisterPreActHooks(
    nn::Module &raw_model, TensorDict *pre_acts) {
  std::vector<std::shared_ptr<HookHandle>> handles;
  for (const auto &[name, mod] : raw_model.NamedModules()) {
    if (mod->type() == nn::ReLU::kType || mod->type() == nn::ReLU6::kType) {
      handles.push_back(mod->RegisterForwardPreHook(
          [pre_acts, name, call_count = 0](
              nn::Module *,
              const std::vector<std::shared_ptr<Tensor>> &inputs) mutable {
            if (!inputs.empty() && inputs[0] != nullptr) {
              ++call_count;
              const std::string key =
                  call_count == 1 ? name
                                  : std::format("{}#{}", name, call_count);
              pre_acts->emplace(key, inputs[0]);
            }
          }));
    }
  }
  return handles;
}

TensorDict CollectParameterGrads(const nn::Module &raw_model) {
  TensorDict grads;
  for (const auto &[name, param] : raw_model.NamedParameters()) {
    if (param->grad() != nullptr) {
      grads.emplace(name, param->grad());
    }
  }
  return grads;
}

amp::GradScaler BuildAlignmentGradScaler(const AlignmentOptions &options,
                                         const AlignmentContext &ctx) {
  return BuildGradScaler(options.enable_grad_scaler, options.init_scale,
                         options.growth_interval, ctx.state);
}

// Case A: Forward-only alignment (eval or post-load checkpoint verification).
// Runs through raw_model (ddp->module()) so DDP Reducer::PrepareForBackward()
// is never triggered without a matching backward pass.
int RunForwardOnlyAlignment(const AlignmentOptions &options,
                            const AlignmentContext &ctx,
                            const TensorDict &input_dict,
                            const std::filesystem::path &dump_dir) {
  const std::string key =
      ResolveTensorKey(input_dict, {"input", "input_0"}, "input");
  MaybeBroadcastBuffers(options, ctx);
  auto x = std::make_shared<Tensor>(input_dict.at(key)->To(ctx.device));
  autograd::NoGradGuard no_grad;
  std::shared_ptr<Tensor> logits;
  {
    AutocastGuard autocast_guard(ctx.device.type(), options.compute_dtype,
                                 options.compute_dtype != DataType::kFLOAT32);
    logits = (*ctx.raw_model)({x})[0];
  }
  ctx.device_guard_impl->SynchronizeDevice(ctx.device);
  if (!dump_dir.empty()) {
    auto logits_fp32 =
        logits->Dtype() == DataType::kFLOAT32
            ? logits
            : std::make_shared<Tensor>(logits->To(DataType::kFLOAT32));
    Checkpoint::SaveStateDictFile(dump_dir / "logits.bin",
                                  {{"logits", logits_fp32}});
    Checkpoint::SaveStateDictFile(dump_dir / "state_after_step.bin",
                                  ctx.raw_model->StateDict());
  }
  return 0;
}

// Case B: Single-step full alignment (logits, loss, post-allreduce gradients,
// 1-step SGD update, and BN running statistics). Prefers per-rank keys
// (`input_rank<r>`/`target_rank<r>`) so DDP verification can test both disjoint
// rank shards and shared-input equivalence.
int RunSingleStepAlignment(const AlignmentOptions &options,
                           const AlignmentContext &ctx,
                           const TensorDict &input_dict,
                           const TensorDict &target_dict,
                           const std::filesystem::path &dump_dir) {
  const std::string in_key = ResolveTensorKey(
      input_dict,
      {std::format("input_rank{}", ctx.ddp_rank), "input", "input_0"}, "input");
  const std::string tgt_key = ResolveTensorKey(
      target_dict,
      {std::format("target_rank{}", ctx.ddp_rank), "target", "target_0"},
      "target");

  auto x = std::make_shared<Tensor>(input_dict.at(in_key)->To(ctx.device));
  auto y = std::make_shared<Tensor>(target_dict.at(tgt_key)->To(ctx.device));

  TensorDict pre_acts;
  std::vector<std::shared_ptr<HookHandle>> pre_act_hooks;
  if (options.dump_pre_acts && !dump_dir.empty()) {
    pre_act_hooks = RegisterPreActHooks(*ctx.raw_model, &pre_acts);
  }

  MaybeBroadcastBuffers(options, ctx);

  ctx.optimizer->ZeroGrad();
  std::shared_ptr<Tensor> logits;
  std::shared_ptr<Tensor> loss;
  {
    AutocastGuard autocast_guard(ctx.device.type(), options.compute_dtype,
                                 options.compute_dtype != DataType::kFLOAT32);
    logits = (*ctx.exec_model)({x})[0];
    for (const auto &hook : pre_act_hooks) {
      hook->Remove();
    }
    loss = (*ctx.loss_fn)({logits, y})[0];
  }
  auto scaler = BuildAlignmentGradScaler(options, ctx);

  scaler.Scale(loss)->Backward();
  if (ctx.ddp_model != nullptr) {
    nn::parallel::FinalizeModelGrads({ctx.ddp_model});
  }
  if (options.enable_grad_scaler) {
    scaler.UnscaleGrads(ctx.optimizer.get());
  }
  ctx.device_guard_impl->SynchronizeDevice(ctx.device);

  if (!dump_dir.empty()) {
    auto logits_fp32 =
        logits->Dtype() == DataType::kFLOAT32
            ? logits
            : std::make_shared<Tensor>(logits->To(DataType::kFLOAT32));
    auto loss_fp32 =
        loss->Dtype() == DataType::kFLOAT32
            ? loss
            : std::make_shared<Tensor>(loss->To(DataType::kFLOAT32));
    Checkpoint::SaveStateDictFile(dump_dir / "logits.bin",
                                  {{"logits", logits_fp32}});
    Checkpoint::SaveStateDictFile(dump_dir / "loss.bin", {{"loss", loss_fp32}});
    if (options.dump_pre_acts) {
      Checkpoint::SaveStateDictFile(dump_dir / "pre_acts.bin", pre_acts);
    }
    Checkpoint::SaveStateDictFile(dump_dir / "grads.bin",
                                  CollectParameterGrads(*ctx.raw_model));
  }

  scaler.Step(ctx.optimizer.get());
  scaler.Update();
  if (ctx.scheduler) {
    ctx.scheduler->Step();
  }
  ++ctx.state->global_step;
  ctx.state->consumed_train_samples +=
      x->Dims()[0] * static_cast<int64_t>(ctx.ddp_world_size);
  ctx.state->ddp_size = ctx.ddp_world_size;
  StoreGradScalerState(&scaler, ctx.state);

  MaybeSaveCheckpoint(options, ctx);
  ctx.device_guard_impl->SynchronizeDevice(ctx.device);

  if (!dump_dir.empty()) {
    Checkpoint::SaveStateDictFile(dump_dir / "state_after_step.bin",
                                  ctx.raw_model->StateDict());
  }
  return 0;
}

// Case C: Multi-step alignment (loss curve and checkpoint-resume continuity).
int RunMultiStepAlignment(const AlignmentOptions &options,
                          const AlignmentContext &ctx,
                          const TensorDict &input_dict,
                          const TensorDict &target_dict,
                          const std::filesystem::path &dump_dir) {
  const int64_t start_step = ctx.state->global_step;
  CHECK_LE(start_step, options.steps)
      << "Loaded global_step (" << start_step << ") exceeds --align_steps ("
      << options.steps << ")";

  const Device cpu_device;
  std::vector<float> step_losses;
  step_losses.reserve(static_cast<size_t>(options.steps - start_step));

  auto scaler = BuildAlignmentGradScaler(options, ctx);

  for (int64_t step = start_step; step < options.steps; ++step) {
    const std::string in_key =
        ResolveTensorKey(input_dict, {std::format("input_{}", step)}, "input");
    const std::string tgt_key = ResolveTensorKey(
        target_dict, {std::format("target_{}", step)}, "target");

    auto x = std::make_shared<Tensor>(input_dict.at(in_key)->To(ctx.device));
    auto y = std::make_shared<Tensor>(target_dict.at(tgt_key)->To(ctx.device));

    MaybeBroadcastBuffers(options, ctx);

    ctx.optimizer->ZeroGrad();
    std::shared_ptr<Tensor> logits;
    std::shared_ptr<Tensor> loss;
    {
      AutocastGuard autocast_guard(ctx.device.type(), options.compute_dtype,
                                   options.compute_dtype != DataType::kFLOAT32);
      logits = (*ctx.exec_model)({x})[0];
      loss = (*ctx.loss_fn)({logits, y})[0];
    }
    scaler.Scale(loss)->Backward();
    if (ctx.ddp_model != nullptr) {
      nn::parallel::FinalizeModelGrads({ctx.ddp_model});
    }

    auto loss_fp32 =
        loss->Dtype() == DataType::kFLOAT32
            ? loss
            : std::make_shared<Tensor>(loss->To(DataType::kFLOAT32));
    auto loss_cpu = loss_fp32->To(cpu_device);
    step_losses.push_back(static_cast<const float *>(loss_cpu.DataPtr())[0]);

    scaler.Step(ctx.optimizer.get());
    scaler.Update();
    if (ctx.scheduler) {
      ctx.scheduler->Step();
    }
    ctx.state->global_step = step + 1;
    ctx.state->consumed_train_samples +=
        x->Dims()[0] * static_cast<int64_t>(ctx.ddp_world_size);
    ctx.state->ddp_size = ctx.ddp_world_size;
  }

  StoreGradScalerState(&scaler, ctx.state);
  MaybeSaveCheckpoint(options, ctx);
  ctx.device_guard_impl->SynchronizeDevice(ctx.device);

  if (!dump_dir.empty()) {
    auto losses_tensor = std::make_shared<Tensor>(
        std::vector<int64_t>{static_cast<int64_t>(step_losses.size())},
        DataType::kFLOAT32, cpu_device);
    std::copy(step_losses.begin(), step_losses.end(),
              static_cast<float *>(losses_tensor->DataPtr()));
    Checkpoint::SaveStateDictFile(dump_dir / "losses.bin",
                                  {{"losses", losses_tensor}});
    Checkpoint::SaveStateDictFile(dump_dir / "state_after_step.bin",
                                  ctx.raw_model->StateDict());
  }
  return 0;
}

}  // namespace

amp::GradScaler BuildGradScaler(bool enabled, float init_scale,
                                int64_t growth_interval,
                                const TrainerState *state,
                                bool warn_missing_state,
                                const std::string &load_path) {
  amp::GradScalerOptions scaler_opts;
  scaler_opts.enabled = enabled;
  scaler_opts.init_scale = init_scale;
  scaler_opts.growth_interval = growth_interval;
  amp::GradScaler scaler(scaler_opts);
  if (scaler.enabled() && state != nullptr) {
    if (state->has_grad_scaler_state) {
      scaler.LoadStateDict(amp::GradScalerState{
          state->grad_scaler_scale, state->grad_scaler_growth_tracker,
          state->grad_scaler_skipped_steps});
    } else if (warn_missing_state) {
      LOG(WARNING) << "Loaded checkpoint " << load_path
                   << " has no GradScaler state; starting from init_scale="
                   << scaler.scale();
    }
  }
  return scaler;
}

void StoreGradScalerState(const amp::GradScaler *scaler, TrainerState *state) {
  CHECK(state != nullptr);
  if (scaler != nullptr && scaler->enabled()) {
    const auto s = scaler->StateDict();
    state->has_grad_scaler_state = true;
    state->grad_scaler_scale = s.scale;
    state->grad_scaler_growth_tracker = s.growth_tracker;
    state->grad_scaler_skipped_steps = s.skipped_steps;
  } else {
    state->has_grad_scaler_state = false;
  }
}

int RunAlignmentMode(const AlignmentOptions &options,
                     const AlignmentContext &ctx) {
  CHECK(ctx.raw_model != nullptr);
  CHECK(ctx.exec_model != nullptr);
  CHECK(ctx.optimizer != nullptr);
  CHECK(ctx.loss_fn != nullptr);
  CHECK(ctx.state != nullptr);
  CHECK(ctx.device_guard_impl != nullptr);

  const TensorDict input_dict =
      Checkpoint::LoadStateDictFile(options.input_path);
  TensorDict target_dict;
  if (!options.target_path.empty()) {
    target_dict = Checkpoint::LoadStateDictFile(options.target_path);
  }

  // Keep single-rank dump layout flat for align_pytorch.py; isolate per-rank
  // files under rank_<r>/ when running with DDP.
  std::filesystem::path dump_dir(options.dump_dir);
  if (!dump_dir.empty()) {
    if (ctx.ddp_world_size > 1) {
      dump_dir /= std::format("rank_{}", ctx.ddp_rank);
    }
    CreateDirectoriesSafe(dump_dir);
  }

  if (options.eval_mode) {
    ctx.raw_model->Eval();
  } else {
    ctx.raw_model->Train();
  }

  if (target_dict.empty()) {
    return RunForwardOnlyAlignment(options, ctx, input_dict, dump_dir);
  }
  if (options.steps <= 1) {
    return RunSingleStepAlignment(options, ctx, input_dict, target_dict,
                                  dump_dir);
  }
  return RunMultiStepAlignment(options, ctx, input_dict, target_dict, dump_dir);
}

}  // namespace infini_train::example::cifar10
