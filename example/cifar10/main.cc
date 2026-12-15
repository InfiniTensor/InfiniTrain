#include <cstdint>
#include <cstdlib>
#include <optional>
#include <ostream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/rank.h"
#include "infini_train/include/nn/parallel/utils.h"

#include "example/cifar10/eval_and_align.h"
#include "example/cifar10/trainer.h"
#include "example/common/cli.h"

namespace infini_train {
enum class DataType : int8_t;
}  // namespace infini_train

DEFINE_string(mode, "train",
              "Execution mode: train|align|align_ops|verify_ddp_grad|bench");
DEFINE_string(model, "resnet18", "Vision model: resnet18|mobilenetv2");
DEFINE_string(dataset, "", "Path to CIFAR-10 binary dataset directory");
DEFINE_string(device, "cuda", "Device type: cpu|cuda");
DEFINE_string(dtype, "float32", "Compute dtype: float32|bfloat16|float16");
DEFINE_int32(batch_size, 128, "Per-rank training batch size");
DEFINE_int32(eval_batch_size, 256, "Per-rank evaluation batch size");
DEFINE_int32(num_epoch, 20, "Total training epochs");
DEFINE_int64(max_steps, 0,
             "Optional cap on global training steps (0 = unlimited)");
DEFINE_double(lr, 0.1, "Initial learning rate");
DEFINE_double(momentum, 0.9, "SGD momentum");
DEFINE_double(weight_decay, 5e-4, "SGD weight decay (L2)");
DEFINE_string(lr_decay_style, "cosine",
              "LR decay style: none|constant|linear|cosine");
DEFINE_double(min_lr, 0.0, "Minimum learning rate");
DEFINE_int64(lr_warmup_iters, 0, "Linear warmup steps");
DEFINE_int64(seed, 42, "Random seed for dataset shuffle and augmentation");
DEFINE_bool(augment, true,
            "Enable CIFAR-10 train augmentation (RandomCrop+HFlip)");
DEFINE_bool(prefetch, true,
            "Enable deterministic async CPU batch prefetch on accelerators");
DEFINE_bool(eval_only, false, "Run evaluation only on test split");
DEFINE_int32(log_interval, 50, "Log training loss every N steps");
DEFINE_bool(grad_scaler, true,
            "Enable dynamic GradScaler when dtype is float16");
DEFINE_double(grad_scaler_init_scale, 65536.0,
              "Initial loss scale for FP16 GradScaler");
DEFINE_int64(grad_scaler_growth_interval, 2000,
             "Finite steps before doubling FP16 GradScaler scale");

DEFINE_string(save, "", "Root directory to save checkpoints");
DEFINE_int32(save_every_epoch, 0,
             "Save checkpoint every N epochs (0 disables periodic saving)");
DEFINE_string(load, "", "Checkpoint directory (or root) to resume from");
DEFINE_string(load_weights_bin, "",
              "Optional raw CKPT state_dict .bin to initialize model weights");
DEFINE_string(save_state_dict_bin, "",
              "Optional path to save final raw model state_dict .bin");
DEFINE_string(metrics_jsonl, "",
              "Optional JSONL output file for structured epoch/bench metrics");
DEFINE_string(dump_indices_dir, "",
              "Optional directory to dump per-rank sample indices per epoch");

DEFINE_int32(nthread_per_process, 1,
             "Number of threads per process (>1 enables multi-thread DDP)");

DEFINE_string(align_ref_dir, "",
              "Directory with PyTorch reference CKPT files for alignment");
DEFINE_string(align_out_dir, "",
              "Directory to write InfiniTrain alignment outputs");
DEFINE_int32(align_steps, 5, "Number of optimization steps in align mode");
DEFINE_bool(
    trace_activations, false,
    "Include first training step BN and activation outputs in align mode");
DEFINE_bool(trace_bn_inputs, false,
            "Include first training step BN inputs in align mode");
DEFINE_bool(verify_ddp_split_batch, true,
            "Split step_0 batch across DDP ranks in verify_ddp_grad mode");
DEFINE_int32(image_size, 32, "Input spatial size in bench mode");
DEFINE_int32(warmup_steps, 5, "Warmup steps in bench mode");
DEFINE_int32(bench_steps, 20, "Measured steps in bench mode");
DEFINE_string(bench_input_mode, "constant",
              "Synthetic input mode in bench mode: constant|random");
DEFINE_string(bench_ref_dir, "",
              "Use PyTorch benchmark weights and inputs from this directory");

using namespace infini_train;
namespace nn = infini_train::nn;
namespace vision = infini_train::vision;

namespace {

const std::unordered_set<std::string> kSupportedModes = {
    "train", "align", "align_ops", "verify_ddp_grad", "bench"};
const std::unordered_set<std::string> kSupportedModels = {"resnet18",
                                                          "mobilenetv2"};
const std::unordered_set<std::string> kSupportedDtypes = {"float32", "bfloat16",
                                                          "float16"};
const std::unordered_set<std::string> kSupportedLRStyles = {"none", "constant",
                                                            "linear", "cosine"};
const std::unordered_set<std::string> kSupportedBenchInputModes = {"constant",
                                                                   "random"};

vision::Cifar10Config BuildConfigFromFlags() {
  return vision::Cifar10Config{
      .mode = FLAGS_mode,
      .model = FLAGS_model,
      .dataset = FLAGS_dataset,
      .device = FLAGS_device,
      .dtype = FLAGS_dtype,
      .batch_size = FLAGS_batch_size,
      .eval_batch_size = FLAGS_eval_batch_size,
      .num_epoch = FLAGS_num_epoch,
      .max_steps = FLAGS_max_steps,
      .lr = FLAGS_lr,
      .momentum = FLAGS_momentum,
      .weight_decay = FLAGS_weight_decay,
      .lr_decay_style = FLAGS_lr_decay_style,
      .min_lr = FLAGS_min_lr,
      .lr_warmup_iters = FLAGS_lr_warmup_iters,
      .seed = FLAGS_seed,
      .augment = FLAGS_augment,
      .prefetch = FLAGS_prefetch,
      .eval_only = FLAGS_eval_only,
      .log_interval = FLAGS_log_interval,
      .grad_scaler = FLAGS_grad_scaler,
      .grad_scaler_init_scale = FLAGS_grad_scaler_init_scale,
      .grad_scaler_growth_interval = FLAGS_grad_scaler_growth_interval,
      .save = FLAGS_save,
      .save_every_epoch = FLAGS_save_every_epoch,
      .load = FLAGS_load,
      .load_weights_bin = FLAGS_load_weights_bin,
      .save_state_dict_bin = FLAGS_save_state_dict_bin,
      .metrics_jsonl = FLAGS_metrics_jsonl,
      .dump_indices_dir = FLAGS_dump_indices_dir,
      .align_ref_dir = FLAGS_align_ref_dir,
      .align_out_dir = FLAGS_align_out_dir,
      .align_steps = FLAGS_align_steps,
      .trace_activations = FLAGS_trace_activations,
      .trace_bn_inputs = FLAGS_trace_bn_inputs,
      .verify_ddp_split_batch = FLAGS_verify_ddp_split_batch,
      .image_size = FLAGS_image_size,
      .warmup_steps = FLAGS_warmup_steps,
      .bench_steps = FLAGS_bench_steps,
      .bench_input_mode = FLAGS_bench_input_mode,
      .bench_ref_dir = FLAGS_bench_ref_dir,
  };
}

void RunWorker(const nn::parallel::Rank &rank) {
  using namespace nn::parallel;
  global::thread_global_rank = rank.GlobalRank();

  const auto cfg = BuildConfigFromFlags();
  const auto device_type = Device::ParseType(cfg.device).value();
  const int ddp_world_size = global::GetDataParallelSize();
  const DataType compute_dtype = vision::ParseVisionDtype(cfg.dtype);

  Device device;
  const ProcessGroup *ddp_pg = nullptr;
  int ddp_rank = 0;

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
  } else {
    device = Device(device_type, 0);
  }

  vision::ValidateVisionDeviceAndDtype(device, compute_dtype);

  if (cfg.mode == "align") {
    vision::RunAlignMode(cfg, device);
  } else if (cfg.mode == "align_ops") {
    vision::RunAlignOpsMode(cfg, device);
  } else if (cfg.mode == "verify_ddp_grad") {
    vision::RunVerifyDdpGradMode(cfg, rank, device, ddp_rank, ddp_world_size);
  } else if (cfg.mode == "bench") {
    vision::RunBenchMode(cfg, rank, device, compute_dtype, ddp_rank,
                         ddp_world_size, ddp_pg);
  } else {
    vision::RunTrainMode(cfg, rank, device, compute_dtype, ddp_rank,
                         ddp_world_size, ddp_pg);
  }
}

}  // namespace

DEFINE_validator(mode, [](const char *, const std::string &value) {
  return kSupportedModes.contains(value);
});
DEFINE_validator(model, [](const char *, const std::string &value) {
  return kSupportedModels.contains(value);
});
DEFINE_validator(device, [](const char *, const std::string &value) {
  return Device::ParseType(value).has_value();
});
DEFINE_validator(dtype, [](const char *, const std::string &value) {
  return kSupportedDtypes.contains(value);
});
DEFINE_validator(lr_decay_style, [](const char *, const std::string &value) {
  return kSupportedLRStyles.contains(value);
});
DEFINE_validator(batch_size,
                 [](const char *, int32_t value) { return value > 0; });
DEFINE_validator(eval_batch_size,
                 [](const char *, int32_t value) { return value > 0; });
DEFINE_validator(num_epoch,
                 [](const char *, int32_t value) { return value >= 0; });
DEFINE_validator(max_steps,
                 [](const char *, int64_t value) { return value >= 0; });
DEFINE_validator(save_every_epoch,
                 [](const char *, int32_t value) { return value >= 0; });
DEFINE_validator(nthread_per_process,
                 [](const char *, int32_t value) { return value > 0; });
DEFINE_validator(image_size,
                 [](const char *, int32_t value) { return value > 0; });
DEFINE_validator(warmup_steps,
                 [](const char *, int32_t value) { return value >= 0; });
DEFINE_validator(bench_steps,
                 [](const char *, int32_t value) { return value > 0; });
DEFINE_validator(align_steps,
                 [](const char *, int32_t value) { return value > 0; });
DEFINE_validator(bench_input_mode, [](const char *, const std::string &value) {
  return kSupportedBenchInputModes.contains(value);
});

int main(int argc, char *argv[]) {
  gflags::SetUsageMessage(
      "Train, evaluate, align, or benchmark CIFAR-10 vision models with "
      "InfiniTrain.\nUsage: " +
      std::string(argv[0]) +
      " --model=resnet18|mobilenetv2 --dataset=<cifar-10-batches-bin> "
      "[options]\nModel options: --help\nAll options: --helpfull");
  example::ParseModelFlags(&argc, &argv, "example/cifar10/");
  google::InitGoogleLogging(argv[0]);

  // Retain CUDA stream-ordered memory pool allocations across steps for vision
  // training unless the caller explicitly configured a release threshold.
  setenv("INFINI_CUDA_MEMPOOL_RELEASE_THRESHOLD_MB", "max", /*overwrite=*/0);

  nn::parallel::ModelParallelConfig mp_config;
  nn::parallel::global::InitAllEnv(FLAGS_nthread_per_process, mp_config);

  if (FLAGS_nthread_per_process > 1) {
    std::vector<std::thread> threads;
    for (int idx = 0; idx < FLAGS_nthread_per_process; ++idx) {
      nn::parallel::Rank rank(nn::parallel::global::GetGlobalProcRank(), idx,
                              nn::parallel::global::GetNprocPerNode(),
                              FLAGS_nthread_per_process);
      threads.emplace_back(RunWorker, rank);
    }
    for (auto &t : threads) {
      t.join();
    }
  } else {
    nn::parallel::Rank rank(nn::parallel::global::GetGlobalProcRank(), 0,
                            nn::parallel::global::GetNprocPerNode(),
                            FLAGS_nthread_per_process);
    RunWorker(rank);
  }

  gflags::ShutDownCommandLineFlags();
  google::ShutdownGoogleLogging();
  return 0;
}
