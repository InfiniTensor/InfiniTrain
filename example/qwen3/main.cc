#include <stdint.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <ostream>
#include <ratio>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/lora/lora_config.h"
#include "infini_train/include/nn/lora/projection_reuse.h"
#include "infini_train/include/nn/modules/transformer/transformer_config.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel_config.h"
#include "infini_train/include/tensor.h"

// Out-of-tree builds inject the selected provider's declaration without adding
// a vendor dependency to the upstream example.
#ifdef INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_HEADER
#include INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_HEADER
#endif

#ifdef INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_WORKAROUNDS
#include "infini_train/include/feedback.h"
#endif

#include "infini_train/include/autocast.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/checkpoint/checkpoint_manager.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dataloader.h"
#include "infini_train/include/device.h"
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/nn/lora/lora_utils.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/transformer/transformer.h"
#include "infini_train/include/nn/parallel/comm.h"
#include "infini_train/include/nn/parallel/context_parallel.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel.h"
#include "infini_train/include/nn/parallel/ddp/distributed_optimizer.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"
#include "infini_train/include/nn/parallel/pp/pipeline_parallel.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/rank.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/nn/parallel/tensor_parallel.h"
#include "infini_train/include/nn/parallel/utils.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/utils/precision_check_config.h"
#include "infini_train/include/utils/precision_checker.h"

#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif

#include "example/common/cli.h"
#include "example/common/tiny_shakespeare_dataset.h"
#include "example/common/tokenizer.h"
#include "example/qwen3/checkpoint_loader.h"
#include "example/qwen3/config.h"

namespace infini_train::compact_trial {
// Single-rank LLMC LoRA experiment. Keep the actual FP32 CPU tensors alive.
// Each projection visits FP32 device memory individually only during casting.
class Scope {
 public:
  Scope() = default;
  Scope(const Scope &) = delete;
  Scope &operator=(const Scope &) = delete;
  void Measure(const char *phase, Device device) const {
    if (!device.IsPrivateUse1()) return;
    auto *impl = core::GetDeviceGuardImpl(device.type());
    impl->SynchronizeDevice(device);
    auto [used, reserved] = impl->GetMemPoolPeakMB(device);
    auto stamp = std::chrono::duration_cast<std::chrono::milliseconds>(
                     std::chrono::steady_clock::now().time_since_epoch())
                     .count();
    std::printf("P22_PHASE %s %lld %zu %zu\n", phase,
                static_cast<long long>(stamp), used, reserved);
    std::fflush(stdout);
  }

  void Stage(nn::Module &model, Device device) {
    CHECK(entries_.empty() && device.IsPrivateUse1());
    std::size_t bytes = 0;
    for (const auto &[name, module] : model.NamedModules()) {
      if (!name.ends_with(".attn.c_attn") && !name.ends_with(".attn.c_proj") &&
          !name.ends_with(".mlp.c_fc") && !name.ends_with(".mlp.c_proj"))
        continue;
      if (!module->has_parameter("weight")) continue;
      auto *slot = module->mutable_parameter("weight");
      const auto &w = *slot;
      if (!w || w.use_count() != 1 || w->IsView() || !w->IsContiguous() ||
          !w->HasUniqueStorage() || w->StorageOffset() != 0 || !w->is_leaf() ||
          w->grad() || w->grad_fn() || w->Dims().size() != 2 ||
          !w->GetDevice().IsCPU() || w->Dtype() != DataType::kFLOAT32 ||
          w->pre_accumulate_grad_hook() || w->post_accumulate_grad_hook())
        continue;
      auto upload = std::make_shared<Tensor>(w->To(device));
      auto cast = std::make_shared<Tensor>(upload->To(DataType::kBFLOAT16));
      core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
      CHECK(cast->Dims() == w->Dims() && cast->IsContiguous());
      CHECK_EQ(w->SizeInBytes(), 2 * cast->SizeInBytes());
      bytes += w->SizeInBytes();
      CHECK(entries_.emplace(name, Entry{w, cast->DataPtr(), nullptr, nullptr})
                .second);
      *slot = std::move(cast);
    }
    std::printf("P22_STAGE %zu %zu %zu\n", entries_.size(), bytes, bytes / 2);
    std::fflush(stdout);
    CHECK(!entries_.empty());
  }

  void Bind(nn::Module &model) {
    std::size_t n = 0;
    for (const auto &[name, module] : model.NamedModules()) {
      auto found = entries_.find(name);
      if (found == entries_.end()) continue;
      auto &entry = found->second;
      CHECK(!entry.layer);
      entry.layer = module;
      entry.weight = module->parameter("weight");
      ++n;
    }
    CHECK_EQ(n, entries_.size());
    CheckFrozen();
  }

  void CheckFrozen() const {
    for (const auto &[name, entry] : entries_) {
      const auto &w = entry.layer->parameter("weight");
      CHECK(w.get() == entry.weight.get() && w->DataPtr() == entry.buffer)
          << "Projection replaced: " << name;
      CHECK(!w->requires_grad() && !w->grad() && !w->grad_fn() &&
            w->IsContiguous() && w->Dtype() == DataType::kBFLOAT16 &&
            w->GetDevice().IsPrivateUse1() && w->Dims() == entry.host->Dims())
          << "Invalid frozen projection: " << name;
    }
  }

  void Verify(Device device) const {
    CheckFrozen();
    std::size_t checked = 0;
    for (const auto &[name, entry] : entries_) {
      auto upload = std::make_shared<Tensor>(entry.host->To(device));
      auto expected = upload->To(DataType::kBFLOAT16);
      auto ref = expected.To(Device());
      auto trained = entry.weight->To(Device());
      core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
      CHECK_EQ(ref.SizeInBytes(), trained.SizeInBytes());
      CHECK_EQ(std::memcmp(ref.DataPtr(), trained.DataPtr(), ref.SizeInBytes()),
               0)
          << name;
      ++checked;
    }
    std::printf("P22_VERIFIED %zu\n", checked);
    std::fflush(stdout);
  }

  void RestoreHost(nn::Module &model, Device device) {
    CheckFrozen();
    for (auto &[name, entry] : entries_) {
      entry.host->set_requires_grad(false);
      *entry.layer->mutable_parameter("weight") = entry.host;
      entry.weight.reset();
    }
    // Transfer the remaining modules and buffers. Transfer to the same CPU
    // aliases each master allocation, but Module::To creates a tensor wrapper.
    model.To(Device());
    core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    std::size_t restored = 0;
    for (auto &[name, entry] : entries_) {
      auto *slot = entry.layer->mutable_parameter("weight");
      CHECK((*slot)->GetDevice().IsCPU() &&
            (*slot)->DataPtr() == entry.host->DataPtr() &&
            (*slot)->Dtype() == DataType::kFLOAT32 &&
            (*slot)->Dims() == entry.host->Dims())
          << name;
      *slot = entry.host;
      CHECK(entry.layer->parameter("weight").get() == entry.host.get());
      ++restored;
    }
    std::printf("P22_RESTORED %zu\n", restored);
    std::fflush(stdout);
    entries_.clear();
  }

 private:
  struct Entry {
    std::shared_ptr<Tensor> host;
    const void *buffer;
    std::shared_ptr<nn::Module> layer;
    std::shared_ptr<Tensor> weight;
  };
  std::map<std::string, Entry> entries_;
};
}  // namespace infini_train::compact_trial

// TODO(jym): Reorganize CLI flags into categories for better readability and
// maintainability. I/O
DEFINE_string(input_bin, "", "input .bin to train on");
DEFINE_string(input_val_bin, "", "input .bin to eval validation loss on");
DEFINE_string(tokenizer_bin, "", "input .bin to tokenizer");
// model bin file is downloaded and processed using the script at
// Converted from the official Hugging Face checkpoint into the shared LLMC v4
// format.
DEFINE_string(llmc_filepath, "", "llmc model file path to load from");
DEFINE_string(model, "qwen3", "Qwen/Qwen3-8B");
// token layout for each step of the optimization
DEFINE_uint32(batch_size, 4, "batch size, in units of #batch dimensions");
DEFINE_uint32(sequence_length, 64, "sequence length");
DEFINE_uint32(total_batch_size, 256,
              "total desired batch size, in units of #tokens");
// workload (number of steps)
DEFINE_uint32(num_iteration, 10, "number of iterations to run");
DEFINE_uint32(freq_generate_txt, 10, "frequency of text generation");
DEFINE_uint32(text_length, 64, "the length of the generated text");
// optimization
DEFINE_double(learning_rate, 1e-5, "Peak learning rate.");
DEFINE_int32(zero_stage, 0,
             "ZeRO stage (0/1/2/3); 0 disables DistributedOptimizer");
// lr scheduler
DEFINE_double(min_lr, 0.0, "Minimum learning rate.");
DEFINE_string(
    lr_decay_style, "constant",
    "LR decay style: none|constant|linear|cosine|inverse-square-root");
DEFINE_int64(lr_warmup_iters, 0, "Number of linear warmup iterations.");
DEFINE_double(lr_warmup_init, 0.0,
              "Initial learning rate at the start of warmup.");
DEFINE_int64(lr_decay_iters, 0,
             "Number of iterations to decay LR over (0 = num_iteration).");
// evaluation
DEFINE_uint32(val_loss_every, 0, "every how many steps to evaluate val loss?");
DEFINE_uint32(sample_every, 0, "how often to sample from the model?");
// debugging
DEFINE_bool(overfit_single_batch, true, "overfit just one batch of data");
// memory management
DEFINE_string(device, "cuda",
              "device type (cpu/cuda/privateuse1/<registered privateuse1 "
              "backend name>), useless if using parallel "
              "training mode");
// parallel
DEFINE_int32(nthread_per_process, 1,
             "Number of threads to use for each process. "
             "When set > 1, enables data parallelism on the specified "
             "accelerator devices.");
DEFINE_uint32(tensor_parallel, 1, "Tensor Parallel world size");
DEFINE_bool(sequence_parallel, false, "Whether to enable Sequence Parallel");
DEFINE_bool(tp_comm_overlap, false,
            "Overlap tensor-parallel communication with Linear GEMMs");
DEFINE_bool(tp_comm_bulk_wgrad, true,
            "Overlap backward dgrad ReduceScatter with wgrad GEMM");
DEFINE_bool(tp_comm_bulk_dgrad, true,
            "Overlap backward activation AllGather with dgrad GEMM");
DEFINE_bool(tp_comm_overlap_ag, true,
            "Pipeline AllGather with Column forward / Row dgrad GEMMs");
DEFINE_bool(tp_comm_overlap_rs, true,
            "Pipeline Row forward GEMM with ReduceScatter");
DEFINE_bool(tp_comm_overlap_rs_dgrad, false,
            "Pipeline Column dgrad GEMM with ReduceScatter");
DEFINE_bool(tp_comm_overlap_disable_qkv, false,
            "Disable QKV forward AG and split dgrad RS overlap");
DEFINE_bool(tp_comm_overlap_disable_fc1, false,
            "Disable FC1 forward AG and split dgrad RS overlap");
DEFINE_uint32(context_parallel, 1, "Context Parallel world size");
DEFINE_string(
    cp_comm_type, "p2p",
    "Context Parallel communication type (all_gather|p2p|a2a|a2a+p2p)");
DEFINE_string(attention_cp_layout, "zigzag",
              "Context Parallel sequence layout (contiguous|zigzag)");
DEFINE_string(hierarchical_context_parallel_sizes, "",
              "A2A,P2P subgroup sizes for a2a+p2p, e.g. 2,2");
DEFINE_uint32(
    pipeline_parallel, 1,
    "Pipeline Parallel world size, specified the number of PP stages.");
DEFINE_uint32(virtual_pipeline_parallel, 1, "Number of chunks in PP stage.");

// activation recompute
DEFINE_bool(activation_recompute, false,
            "Enable activation recompute to trade compute for memory.");
DEFINE_string(recompute_granularity, "full",
              "Activation recompute granularity: none|full|selective");
DEFINE_string(recompute_method, "none",
              "Activation recompute method: none|uniform|block");
DEFINE_uint32(recompute_num_layers, 0,
              "Number of transformer layers per recompute region for "
              "uniform/block methods.");
// precision
DEFINE_string(dtype, "float32",
              "precision used in training (float32/bfloat16)");
DEFINE_string(pipeline_dtype, "float32",
              "dtype used for pipeline parallel communication "
              "(float32/bfloat16)");
DEFINE_uint32(save_interval, 0,
              "save checkpoint every N steps; 0 disables saving");
DEFINE_string(load, "", "checkpoint directory to resume from");
DEFINE_string(save, "", "root directory used to store checkpoints");
DEFINE_uint32(max_checkpoint_keep, 3, "max number of checkpoint steps to keep");
DEFINE_bool(load_optimizer_state, true,
            "whether optimizer state is restored from checkpoints");
DEFINE_bool(save_optimizer_state, true,
            "whether optimizer state is persisted in checkpoints");

// precision check
DEFINE_string(precision_check, "",
              "precision check config: "
              "level=N,format=simple|table,output_md5=true|false,output_path="
              "PATH,baseline=PATH");
// LoRA parameters
DEFINE_int32(lora_rank, 0, "LoRA rank (0 = disabled)");
DEFINE_double(lora_alpha, 16.0, "LoRA alpha scaling factor");
DEFINE_string(lora_target_modules, "c_attn,c_proj,c_fc,c_fc2",
              "LoRA target modules (comma-separated)");
DEFINE_string(lora_save_path, "", "Path to save LoRA weights after training");
DEFINE_string(lora_load_path, "", "Path to load LoRA weights from");

using namespace infini_train;

namespace {
// validation
const std::unordered_set<std::string> kSupportedModels = {"qwen3"};
const std::unordered_set<std::string> kSupportedLRDecayStyles = {
    "none", "constant", "linear", "cosine", "inverse-square-root"};

}  // namespace

DEFINE_validator(model, [](const char *, const std::string &value) {
  return kSupportedModels.contains(value);
});
DEFINE_validator(device, [](const char *, const std::string &value) {
  return Device::ParseType(value).has_value();
});
DEFINE_validator(zero_stage, [](const char *, int32_t value) {
  return value >= 0 && value <= 3;
});
DEFINE_validator(lr_decay_style, [](const char *, const std::string &value) {
  return kSupportedLRDecayStyles.contains(value);
});
DEFINE_validator(attention_cp_layout,
                 [](const char *, const std::string &value) {
                   return value == "contiguous" || value == "zigzag";
                 });
DEFINE_validator(cp_comm_type, [](const char *, const std::string &value) {
  return value == "all_gather" || value == "p2p" || value == "a2a" ||
         value == "a2a+p2p";
});

void Train(const nn::parallel::Rank &rank) {
  using namespace nn::parallel;

  {
    if (rank.IsLastRank()) {
      if (!FLAGS_save.empty() && FLAGS_save_interval == 0) {
        LOG(FATAL) << "Invalid configuration: --save is set ('" << FLAGS_save
                   << "'), but --save_interval is 0. "
                   << "They must be set together.";
      }

      if (FLAGS_save.empty() && FLAGS_save_interval > 0) {
        LOG(FATAL) << "Invalid configuration: --save_interval is set to "
                   << FLAGS_save_interval << ", but --save is empty. "
                   << "They must be set together.";
      }
    }
  }

  // select the device
  Device device;
  const auto device_type = Device::ParseType(FLAGS_device).value();

  int ddp_world_size = global::GetDataParallelSize();
  int tp_world_size = global::GetTensorParallelSize();
  int sp_world_size = global::GetSequenceParallelEnabled() ? tp_world_size : 1;
  int cp_world_size = global::GetContextParallelSize();
  int dp_cp_world_size = ddp_world_size * cp_world_size;
  int pp_world_size = global::GetPipelineParallelSize();
  const auto cp_local_sequence_length = FLAGS_sequence_length / cp_world_size;

  if (cp_world_size > 1) {
    const int sequence_parts =
        cp_world_size * (global::GetAttentionCPLayout() == "zigzag" ? 2 : 1);
    CHECK_EQ(FLAGS_sequence_length % sequence_parts, 0)
        << "sequence_length must be divisible by CP size (2 * CP for zigzag).";
  }
  if (FLAGS_sequence_parallel) {
    CHECK_EQ(cp_local_sequence_length % tp_world_size, 0)
        << "CP-local sequence_length must be divisible by tp_world_size when "
           "SP is enabled.";
  }
  if (FLAGS_zero_stage >= 1) {
    CHECK_GT(dp_cp_world_size, 1)
        << "ZeRO requires DP or CP world size greater than 1.";
    CHECK_LE(FLAGS_zero_stage, 2) << "ZeRO-3 is not supported yet.";
  }

  int ddp_rank = 0;
  int dp_cp_rank = 0;
  int tp_rank = 0;
  int cp_rank = 0;
  int pp_rank = 0;

  // Set thread-local global rank
  nn::parallel::global::thread_global_rank = rank.GlobalRank();

  const ProcessGroup *ddp_pg = nullptr;
  const ProcessGroup *dp_cp_pg = nullptr;
  const ProcessGroup *tp_pg = nullptr;
  const ProcessGroup *cp_pg = nullptr;
  const ProcessGroup *pp_pg = nullptr;

  if (rank.IsParallel()) {
    CHECK(device_type != Device::DeviceType::kCPU)
        << "Parallel training requires an accelerator backend";
    device = Device(device_type, global::GetDeviceIndex(rank.thread_rank()));
    auto *pg_factory = ProcessGroupFactory::Instance(device.type());

    if (ddp_world_size > 1) {
      ddp_pg = pg_factory->GetOrCreate(
          GetDataParallelProcessGroupName(rank.GlobalRank()),
          GetDataParallelGroupRanks(rank.GlobalRank()));
      ddp_rank = ddp_pg->GetGroupRank(rank.GlobalRank());
    }

    if (dp_cp_world_size > 1) {
      dp_cp_pg = pg_factory->GetOrCreate(
          GetDataParallelWithContextProcessGroupName(rank.GlobalRank()),
          GetDataParallelWithContextGroupRanks(rank.GlobalRank()));
      dp_cp_rank = dp_cp_pg->GetGroupRank(rank.GlobalRank());
    }

    if (tp_world_size > 1) {
      tp_pg = pg_factory->GetOrCreate(
          GetTensorParallelProcessGroupName(rank.GlobalRank()),
          GetTensorParallelGroupRanks(rank.GlobalRank()));
      tp_rank = tp_pg->GetGroupRank(rank.GlobalRank());
      // NOTE(zbl): Reserved for VocabParallelEmbedding
      nn::parallel::tp_rank = tp_rank;
    }

    if (cp_world_size > 1) {
      cp_pg = pg_factory->GetOrCreate(
          GetContextParallelProcessGroupName(rank.GlobalRank()),
          GetContextParallelGroupRanks(rank.GlobalRank()));
      cp_rank = cp_pg->GetGroupRank(rank.GlobalRank());
      nn::parallel::cp_rank = cp_rank;
      if (global::GetContextParallelCommType() ==
          global::ContextParallelCommType::kA2AP2P) {
        for (int level = 0; level < 2; ++level) {
          pg_factory->GetOrCreate(
              GetHierarchicalContextParallelProcessGroupName(rank.GlobalRank(),
                                                             level),
              GetHierarchicalContextParallelGroupRanks(rank.GlobalRank(),
                                                       level));
        }
      }
    }

    if (pp_world_size > 1) {
      pp_pg = pg_factory->GetOrCreate(
          GetPipelineParallelProcessGroupName(rank.GlobalRank()),
          GetPipelineParallelGroupRanks(rank.GlobalRank()));
      pp_rank = pp_pg->GetGroupRank(rank.GlobalRank());

      nn::parallel::pp_rank = pp_rank;
    }
  } else {
    device = Device(device_type, 0);
  }

  // calculate gradient accumulation from the desired total batch size and the
  // current run configuration
  const auto tokens_per_fwdbwd =
      FLAGS_batch_size * FLAGS_sequence_length * ddp_world_size;
  CHECK_EQ(FLAGS_total_batch_size % tokens_per_fwdbwd, 0);
  const auto grad_accum_steps = FLAGS_total_batch_size / tokens_per_fwdbwd;
  if (rank.IsMainRank()) {
    LOG(INFO) << "total desired batch size: " << FLAGS_total_batch_size
              << " => calculated gradient accumulation steps: "
              << grad_accum_steps;
  }

  // rng / reproducibility
  // ManualSeed(42);

  nn::TransformerConfig model_config = qwen3::Qwen3Config();
  std::shared_ptr<nn::Module> model = nullptr;
  const auto recompute_options = nn::ParseActivationRecomputeOptions(
      FLAGS_activation_recompute, FLAGS_recompute_granularity,
      FLAGS_recompute_method, static_cast<int64_t>(FLAGS_recompute_num_layers));
  if (!FLAGS_llmc_filepath.empty()) {
    model = qwen3::LoadFromLLMC(FLAGS_llmc_filepath, recompute_options);
  } else {
    nn::ApplyActivationRecomputeOptions(&model_config, recompute_options);
    qwen3::SanitizeQwen3Config(model_config);
    model = std::make_shared<nn::TransformerModel>(model_config);
  }

  // Standalone LoRA training only. Stage the projection tensors before the
  // existing module transfer and verify that LoRA keeps them frozen.
  const auto *opt = std::getenv("P22_STREAM");
  const bool stream = opt && std::string(opt) == "1";
  const bool eligible =
      FLAGS_lora_rank > 0 && !FLAGS_llmc_filepath.empty() &&
      ParseDtype(FLAGS_dtype) == DataType::kBFLOAT16 &&
      device.IsPrivateUse1() && ddp_world_size == 1 && tp_world_size == 1 &&
      pp_world_size == 1 && cp_world_size == 1 && sp_world_size == 1 &&
      FLAGS_load.empty() && FLAGS_save.empty() && FLAGS_tokenizer_bin.empty() &&
      FLAGS_val_loss_every == 0 && FLAGS_zero_stage == 0 &&
      !FLAGS_lora_load_path.empty() && !FLAGS_lora_save_path.empty();
  CHECK(!stream || eligible) << "P22_STREAM requires isolated LoRA training";
  infini_train::compact_trial::Scope compact;
  if (stream) compact.Measure("load", device);
  if (stream) compact.Stage(*model, device);
  model->To(device);

#ifdef INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_WORKAROUNDS
  // FIXME(cx): MACA requires model upload to finish before communication
  // begins.
  if (INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_WORKAROUNDS &&
      device.type() == Device::DeviceType::kPrivateUse1) {
    core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
  }
#endif

  utils::PrecisionChecker::BuildNameMap(model.get());

  // Apply LoRA using GetLoRAModel (in-place injection)
  bool lora_enabled = FLAGS_lora_rank > 0;
  if (lora_enabled) {
    nn::lora::LoRAConfig lora_config{
        FLAGS_lora_rank, static_cast<float>(FLAGS_lora_alpha), 0.0f,
        nn::lora::ParseLoRATargetModules(FLAGS_lora_target_modules)};

    // GetLoRAModel: in-place injection, modifies module tree directly
    const auto *request = std::getenv("P22_REUSE");
    bool reuse = request && std::string(request) == "1";
    CHECK(!reuse || stream);
    {
      nn::lora::ProjectionReuse scope(reuse);
      model = nn::lora::GetLoRAModel(model, lora_config);
      LOG(INFO) << "Existing LoRA shards: " << scope.Count();
      if (reuse) {
        CHECK_GT(scope.Count(), 0u);
        std::printf("P22_ADOPT %zu\n", scope.Count());
      }
    }

    // Load LoRA weights if specified
    if (!FLAGS_lora_load_path.empty()) {
      LOG(INFO) << "Loading LoRA weights from: " << FLAGS_lora_load_path;
      nn::lora::LoadLoRAWeights(model, FLAGS_lora_load_path);
      if (reuse) {
        auto audit_file = FLAGS_lora_save_path + ".initial";
        CHECK(!std::filesystem::exists(audit_file));
        nn::lora::SaveLoRAWeights(model, audit_file);
      }
    }

    // Print LoRA summary
    nn::lora::PrintLoRASummary(model, rank.GlobalRank());
  }

  LOG(INFO) << "Rank " << rank.GlobalRank() << ": Model loaded to device.";

  if (stream) compact.Bind(*model);
  if (stream) compact.Measure("upload", device);
  const DataType dtype = ParseDtype(FLAGS_dtype);

  auto num_micro_batches =
      FLAGS_total_batch_size /
      (FLAGS_batch_size * FLAGS_sequence_length * ddp_world_size);

  if (pp_world_size > 1) {
    // NOTE(dcj): To ensure that the tensor shapes at the pipeline stage
    // boundaries remain correct when context/sequence parallelism is enabled,
    // use the CP-local and SP-local sequence length.
    auto shapes = std::vector<std::vector<int64_t>>{
        {FLAGS_batch_size, cp_local_sequence_length / sp_world_size,
         model_config.n_embd}};

    model = std::make_shared<nn::parallel::PipelineParallel>(
        model, pp_world_size, num_micro_batches, shapes, pp_rank, device,
        model_config.GetChunkSize());
    if (dp_cp_world_size > 1) {
      auto ddp_config =
          DistributedDataParallelConfig{.zero_stage = FLAGS_zero_stage};
      auto *mutable_chunks =
          dynamic_cast<nn::parallel::PipelineParallel *>(model.get())
              ->mutable_chunks();
      for (int chunk_id = 0; chunk_id < mutable_chunks->size(); ++chunk_id) {
        (*mutable_chunks)[chunk_id] = std::make_shared<DistributedDataParallel>(
            mutable_chunks->at(chunk_id), rank, ddp_config);
      }
    }
  } else if (dp_cp_world_size > 1) {
    // NOTE(dcj): Complete all device (.to(device)) and dtype (.to(dtype))
    // conversions before wrapping the model with DistributedDataParallel (DDP).
    // Otherwise, DDP's gradient hooks may be lost because new parameter tensors
    // are created during the conversion.

    auto ddp_config =
        DistributedDataParallelConfig{.zero_stage = FLAGS_zero_stage};
    model = std::make_shared<DistributedDataParallel>(model, rank, ddp_config);
  }

  const size_t train_loader_batch_size =
      pp_world_size > 1 ? FLAGS_batch_size * num_micro_batches
                        : FLAGS_batch_size;
  DistributedDataLoader train_loader(
      std::make_shared<TinyShakespeareDataset>(FLAGS_input_bin,
                                               FLAGS_sequence_length),
      train_loader_batch_size, ddp_rank, ddp_world_size);

  std::optional<DistributedDataLoader> val_loader = std::nullopt;
  if (!FLAGS_input_val_bin.empty()) {
    val_loader =
        DistributedDataLoader(std::make_shared<TinyShakespeareDataset>(
                                  FLAGS_input_val_bin, FLAGS_sequence_length),
                              FLAGS_batch_size, ddp_rank, ddp_world_size);
  }

  //
  // main training loop
  //
  std::unique_ptr<Tokenizer> tokenizer = nullptr;
  if (!FLAGS_tokenizer_bin.empty()) {
    tokenizer = std::make_unique<Tokenizer>(FLAGS_tokenizer_bin);
  }

  // TODO(dcj): support more complex optimizer later
  // auto optimizer = optimizers::Adam(model->Parameters(),
  // FLAGS_learning_rate);
  auto optimizer_creator = optimizers::Adam::CreateNamed(FLAGS_learning_rate);
  std::shared_ptr<Optimizer> optimizer = nullptr;

  std::vector<std::shared_ptr<Tensor>> params_to_optimize;
  if (lora_enabled) {
    params_to_optimize = nn::lora::GetLoRAParameters(model);
    LOG(INFO) << "Optimizing " << params_to_optimize.size()
              << " LoRA parameters";
  } else {
    params_to_optimize = model->Parameters();
    LOG(INFO) << "Optimizing " << params_to_optimize.size()
              << " model parameters";
  }
  std::unordered_set<const Tensor *> params_to_optimize_set;
  params_to_optimize_set.reserve(params_to_optimize.size());
  for (const auto &param : params_to_optimize) {
    params_to_optimize_set.insert(param.get());
  }

  NamedParameterList named_parameters;
  for (const auto &[name, param] : model->NamedParameters()) {
    if (params_to_optimize_set.contains(param.get())) {
      named_parameters.emplace_back(name, param);
    }
  }
  CHECK_EQ(named_parameters.size(), params_to_optimize.size());

  if (FLAGS_zero_stage >= 1) {
    auto model_chunks =
        (pp_world_size > 1)
            ? *(dynamic_cast<nn::parallel::PipelineParallel *>(model.get())
                    ->mutable_chunks())
            : std::vector<std::shared_ptr<nn::Module>>{model};
    optimizer = std::make_shared<nn::parallel::DistributedOptimizer>(
        optimizer_creator, named_parameters, model_chunks, dp_cp_world_size,
        dp_cp_rank);
  } else {
    optimizer = optimizer_creator(named_parameters);
  }

  const int64_t lr_decay_iters =
      FLAGS_lr_decay_iters > 0 ? FLAGS_lr_decay_iters : FLAGS_num_iteration;
  TrainingLRSchedulerConfig sched_config;
  sched_config.lr = static_cast<float>(FLAGS_learning_rate);
  sched_config.min_lr = static_cast<float>(FLAGS_min_lr);
  sched_config.lr_decay_style = FLAGS_lr_decay_style;
  sched_config.lr_decay_iters = lr_decay_iters;
  sched_config.lr_warmup_iters = FLAGS_lr_warmup_iters;
  sched_config.lr_warmup_init = static_cast<float>(FLAGS_lr_warmup_init);
  auto scheduler = CreateLRScheduler(optimizer, sched_config);

  auto train_iter = train_loader.begin();
  std::shared_ptr<nn::Module> loss_fn =
      (tp_world_size > 1)
          ? std::static_pointer_cast<nn::Module>(
                std::make_shared<VocabParallelCrossEntropyLoss>())
          : std::static_pointer_cast<nn::Module>(
                std::make_shared<nn::CrossEntropyLoss>());
  loss_fn->To(device);
  LOG(INFO) << "Rank " << rank.GlobalRank() << ": start training";

  auto impl = core::GetDeviceGuardImpl(device.type());

  int start_step = 0;
  TrainerState state;
  const auto resume_result = ResumeFromCheckpoint(
      {.resume_root = FLAGS_load,
       .rank = rank,
       .model = model,
       .optimizer = FLAGS_load_optimizer_state ? optimizer : nullptr,
       .model_config = model_config,
       .state = state,
       .lr_scheduler = scheduler});

  start_step = resume_result.global_step;
  size_t consumed_train_samples = resume_result.consumed_train_samples;

  auto advance_train_iter = [&]() {
    ++train_iter;
    if (train_iter == train_loader.end()) {
      train_iter = train_loader.begin();
    }
  };

  // TODO(jym): Replace with Sampler abstraction when available.
  if (consumed_train_samples > 0) {
    const size_t num_skips = DataLoaderBatchesToSkip(
        consumed_train_samples, train_loader_batch_size, ddp_world_size);
    for (size_t i = 0; i < num_skips; ++i) {
      advance_train_iter();
    }
  }

  auto next_train_batch = [&]() {
    auto batch = *train_iter;
    // if we are trying to overfit a single batch, we reset the loader here by
    // commenting out the line below
    // TODO(dcj): support dataloader.reset() later
    advance_train_iter();
    consumed_train_samples += train_loader_batch_size * ddp_world_size;
    return batch;
  };

  auto save_checkpoint = [&](const std::filesystem::path &save_dir,
                             int64_t global_step) {
    SaveCheckpoint({
        .save_dir = save_dir,
        .global_step = global_step,
        .consumed_train_samples = consumed_train_samples,
        .n_layer = model_config.n_layer,
        .n_head = model_config.n_head,
        .n_kv_head = model_config.n_kv_head,
        .n_embd = model_config.n_embd,
        .original_vocab_size = model_config.original_vocab_size,
        .padded_vocab_size = model_config.vocab_size,
        .ddp_size = ddp_world_size,
        .tp_size = tp_world_size,
        .sp_size = sp_world_size,
        .cp_size = cp_world_size,
        .pp_size = pp_world_size,
        .vpp_size = static_cast<int>(FLAGS_virtual_pipeline_parallel),
        .checkpoint_root_dir = FLAGS_save,
        .max_checkpoint_keep = FLAGS_max_checkpoint_keep,
        .rank = rank,
        .model = *model,
        .optimizer = FLAGS_save_optimizer_state ? optimizer.get() : nullptr,
        .lr_scheduler = scheduler.get(),
    });
  };

  if (stream) compact.Measure("setup", device);
  for (int step = start_step; step < FLAGS_num_iteration + 1; ++step) {
    if (stream) compact.CheckFrozen();
    // Reset precision check counters at start of each iteration for file
    // overwrite
    utils::PrecisionChecker::ResetCounters();

    const bool last_step = step == FLAGS_num_iteration;

    impl->ResetMemPoolHighWatermarks(device);

    const auto iter_start = std::chrono::high_resolution_clock::now();

    // once in a while evaluate the validation dataset
    if (FLAGS_val_loss_every > 0 &&
        (step % FLAGS_val_loss_every == 0 || last_step) &&
        val_loader.has_value()) {
      // TODO(dcj): implement this after model.eval() is supported
    }
    // once in a while perform model inference on the master process
    if (FLAGS_sample_every > 0 &&
        (step % FLAGS_sample_every == 0 || last_step)) {
      // TODO(dcj): implement this after model.eval() is supported
    }

    // bit confusing: we want to make sure to eval and sample on 0th iteration
    // but also after the very last iteration. so we loop for step <=
    // num_iterations instead of just < num_iterations (one extra due to <=),
    // only to do the validation/sampling one last time, and then we break right
    // here as we're done.
    if (last_step) {
      break;
    }

#ifdef PROFILE_MODE
    Profiler::Instance().SetTag("Step_" + std::to_string(step));
#endif

    const float current_lr = scheduler
                                 ? scheduler->learning_rate()
                                 : static_cast<float>(FLAGS_learning_rate);
    float lossf = 0.0f;
    if (pp_world_size == 1) {
      // model->Train();
      optimizer->ZeroGrad();

      // if we are trying to overfit a single batch, we reset the loader here
      if (FLAGS_overfit_single_batch) {
        // train_loader.Reset();
      }

      for (int micro_step = 0; micro_step < grad_accum_steps; ++micro_step) {
        // enable autocast for the current step
        infini_train::AutocastGuard autocast_guard(device.type(), dtype);

        // (bs, seq_len), (bs, seq_len)
        auto [x, y] = next_train_batch();
        x = std::make_shared<Tensor>(x->To(device));
        y = std::make_shared<Tensor>(y->To(device));
        if (cp_world_size > 1) {
          x = nn::parallel::SliceAlongCPRegionFunc(x, 1);
          y = nn::parallel::SliceAlongCPRegionFunc(y, 1);
        }

        LOG(INFO) << "Rank " << rank.GlobalRank() << ": start forward";
        // (bs, seq_len, vocab_size)
        auto logits = (*model)({x, y})[0];
        LOG(INFO) << "Rank " << rank.GlobalRank()
                  << ": finish model forward, start loss forward";
        auto loss = (*loss_fn)({logits, y})[0];
        // FIXME(jym): verify gradient accumulation precision
        loss = loss / grad_accum_steps;

        // disable autocast for the current step (backward is not under
        // autocast)
        autocast_guard.Disable();

        LOG(INFO) << "Rank " << rank.GlobalRank() << ": finish loss forward";

        LOG(INFO) << "Rank " << rank.GlobalRank() << ": start backward";
        std::unique_ptr<nn::NoSyncGuard> no_sync_guard;
        if (dp_cp_world_size > 1 && micro_step != grad_accum_steps - 1) {
          no_sync_guard = model->no_sync();
        }
        loss->Backward();
        // Defer the loss D2H copy until after backward; reading it earlier
        // would synchronize CUDA between forward and backward.
        auto loss_cpu = loss->To(Device());
        lossf += static_cast<const float *>(loss_cpu.DataPtr())[0];
        LOG(INFO) << "Rank " << rank.GlobalRank() << ": finish backward";
      }

      nn::parallel::FinalizeModelGrads({model});
      optimizer->Step();
      if (scheduler) {
        scheduler->Step();
      }
    } else {
      auto [x, y] = next_train_batch();
      x = std::make_shared<Tensor>(x->To(device));
      y = std::make_shared<Tensor>(y->To(device));
      if (cp_world_size > 1) {
        x = nn::parallel::SliceAlongCPRegionFunc(x, 1);
        y = nn::parallel::SliceAlongCPRegionFunc(y, 1);
      }

      lossf = model->TrainStep({x}, {y}, optimizer, loss_fn, dtype);
      if (scheduler) {
        scheduler->Step();
      }
    }

    if (dp_cp_world_size > 1) {
      auto lossf_tensor = std::make_shared<Tensor>(
          &lossf, std::vector<int64_t>{}, DataType::kFLOAT32, device);
      comm::AllReduce(lossf_tensor, comm::ReduceOpType::kAvg, dp_cp_pg);
      lossf =
          static_cast<const float *>(lossf_tensor->To(Device()).DataPtr())[0];
    }

    const auto iter_end = std::chrono::high_resolution_clock::now();
    const double duration_us =
        std::chrono::duration<double, std::micro>(iter_end - iter_start)
            .count();
    const double tps = FLAGS_total_batch_size / (duration_us / 1e6);

    if (rank.IsLastRank()) {
      size_t used_mb = 0, reserved_mb = 0;
      std::tie(used_mb, reserved_mb) = impl->GetMemPoolPeakMB(device);
      LOG(ERROR) << std::format(
          "step {:4d}/{} | train loss {:.6f} | lr {:.2e} | ({:.2f} ms | {:.0f} "
          "tok/s | "
          "peak used: {:5d} MB | peak reserved: {:5d} MB, DP={}, TP={}, SP={}, "
          "CP={}, "
          "PP={})",
          step + 1, FLAGS_num_iteration, lossf, current_lr, duration_us / 1e3f,
          tps, used_mb, reserved_mb, ddp_world_size, tp_world_size,
          sp_world_size, cp_world_size, pp_world_size);

      if ((step + 1) % FLAGS_freq_generate_txt == 0) {
        // FIXME(jym): to support PP
        if (tokenizer) {
          CHECK_EQ(pp_world_size, 1);
          tokenizer->GenerateText(*model, FLAGS_batch_size,
                                  FLAGS_sequence_length, FLAGS_text_length,
                                  device);
        }
      }
    }

    if (!FLAGS_save.empty() && FLAGS_save_interval > 0) {
      if ((step + 1) % FLAGS_save_interval == 0 ||
          (step + 1) == FLAGS_num_iteration) {
        std::filesystem::path step_dir =
            std::filesystem::path(FLAGS_save) /
            std::format("checkpoint_step_{:06d}", step + 1);
        if (rank.IsParallel()) {
          step_dir /= std::format("rank_{:06d}", rank.GlobalRank());
        }
        save_checkpoint(step_dir, step + 1);
      }
    }
  }

  if (stream) compact.Measure("trained", device);
  if (stream) compact.Verify(device);
  if (stream) compact.Measure("verified", device);
  // Save LoRA weights if enabled and path specified
  if (lora_enabled && !FLAGS_lora_save_path.empty()) {
    LOG(INFO) << "Saving LoRA weights to: " << FLAGS_lora_save_path;
    nn::lora::SaveLoRAWeights(model, FLAGS_lora_save_path);
  }
  if (stream) compact.Measure("saved", device);
  // This is a terminal boundary. No optimizer steps after CPU restoration.
  if (stream) compact.RestoreHost(*model, device);
  if (stream) compact.Measure("finished", device);

#ifdef PROFILE_MODE
  Profiler::Instance().Report("qwen3.report",
                              Profiler::SortBy::kDeviceTimePercentage);
  Profiler::Instance().PrintRecords("qwen3.records.log");
#endif

#ifdef INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_WORKAROUNDS
  // FIXME(cx): MACA needs synchronization before training teardown.
  if (INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_WORKAROUNDS &&
      device.type() == Device::DeviceType::kPrivateUse1) {
    impl->SynchronizeDevice(device);
  }
#endif
}

int main(int argc, char *argv[]) {
  gflags::SetUsageMessage(
      "Train a Qwen3 model with InfiniTrain.\nUsage: " + std::string(argv[0]) +
      " --input_bin=<training.bin> [options]\n"
      "Model options: --help\nAll options: --helpfull");
  // Register provider metadata and implementations before gflags validates
  // --device. The device runtime initializes lazily on first DeviceGuard use.
#ifdef INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_REGISTRAR
  INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_REGISTRAR();
#endif
  example::ParseModelFlags(&argc, &argv, "example/qwen3/");
  google::InitGoogleLogging(argv[0]);

  auto precision_config =
      utils::PrecisionCheckConfig::Parse(FLAGS_precision_check);
  nn::parallel::ModelParallelConfig model_parallel_config;
  model_parallel_config.pipeline_dtype = ParseDtype(FLAGS_pipeline_dtype);
  model_parallel_config.tensor_model_parallel_size = FLAGS_tensor_parallel;
  model_parallel_config.pipeline_model_parallel_size = FLAGS_pipeline_parallel;
  model_parallel_config.virtual_pipeline_model_parallel_size =
      FLAGS_virtual_pipeline_parallel;
  model_parallel_config.sequence_parallel = FLAGS_sequence_parallel;
  model_parallel_config.tp_comm_overlap = FLAGS_tp_comm_overlap;
  model_parallel_config.tp_comm_bulk_wgrad = FLAGS_tp_comm_bulk_wgrad;
  model_parallel_config.tp_comm_bulk_dgrad = FLAGS_tp_comm_bulk_dgrad;
  model_parallel_config.tp_comm_overlap_ag = FLAGS_tp_comm_overlap_ag;
  model_parallel_config.tp_comm_overlap_rs = FLAGS_tp_comm_overlap_rs;
  model_parallel_config.tp_comm_overlap_rs_dgrad =
      FLAGS_tp_comm_overlap_rs_dgrad;
  model_parallel_config.tp_comm_overlap_disable_qkv =
      FLAGS_tp_comm_overlap_disable_qkv;
  model_parallel_config.tp_comm_overlap_disable_fc1 =
      FLAGS_tp_comm_overlap_disable_fc1;
  model_parallel_config.context_parallel.size = FLAGS_context_parallel;
  model_parallel_config.context_parallel.comm_type =
      nn::parallel::global::ParseContextParallelCommType(FLAGS_cp_comm_type);
  model_parallel_config.context_parallel.hierarchical_sizes =
      FLAGS_hierarchical_context_parallel_sizes;
  model_parallel_config.context_parallel.attention_layout =
      FLAGS_attention_cp_layout;
  model_parallel_config.expert_tensor_parallel_size = 1;
  nn::parallel::global::InitAllEnv(FLAGS_nthread_per_process,
                                   model_parallel_config);

  utils::PrecisionCheckEnv::Instance().Init(precision_config);

  LOG(INFO) << nn::parallel::global::ProcessGroupOverview();
  if (FLAGS_nthread_per_process > 1) {
    std::vector<std::thread> threads;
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

#ifdef INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_WORKAROUNDS
  // FIXME(cx): MACA parallel execution bypasses static destruction to avoid
  // teardown failures.
  if (INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_WORKAROUNDS &&
      Device::ParseType(FLAGS_device).value() ==
          Device::DeviceType::kPrivateUse1) {
    feedback::StrideFeedback::DumpReportIfEnabled();
    std::_Exit(0);
  }
#endif
  return 0;
}
