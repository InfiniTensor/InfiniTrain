#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

#include "infini_train/include/datatype.h"

namespace infini_train {
class Device;
class Tensor;
namespace nn {
class Module;
namespace parallel {
class ProcessGroup;
class Rank;
}  // namespace parallel
}  // namespace nn
}  // namespace infini_train

namespace infini_train::vision {

class VisionDataLoader;

struct Cifar10Config {
  std::string mode;
  std::string model;
  std::string dataset;
  std::string device;
  std::string dtype;
  int32_t batch_size = 128;
  int32_t eval_batch_size = 256;
  int32_t num_epoch = 20;
  int64_t max_steps = 0;
  double lr = 0.1;
  double momentum = 0.9;
  double weight_decay = 5e-4;
  std::string lr_decay_style;
  double min_lr = 0.0;
  int64_t lr_warmup_iters = 0;
  int64_t seed = 42;
  bool augment = true;
  bool prefetch = true;
  bool eval_only = false;
  int32_t log_interval = 50;
  bool grad_scaler = true;
  double grad_scaler_init_scale = 65536.0;
  int64_t grad_scaler_growth_interval = 2000;
  std::string save;
  int32_t save_every_epoch = 0;
  std::string load;
  std::string load_weights_bin;
  std::string save_state_dict_bin;
  std::string metrics_jsonl;
  std::string dump_indices_dir;
  std::string align_ref_dir;
  std::string align_out_dir;
  int32_t align_steps = 5;
  bool trace_activations = false;
  bool trace_bn_inputs = false;
  bool verify_ddp_split_batch = true;
  int32_t image_size = 32;
  int32_t warmup_steps = 5;
  int32_t bench_steps = 20;
  std::string bench_input_mode = "constant";
  std::string bench_ref_dir;
};

struct EvalMetrics {
  double loss = 0.0;
  double accuracy = 0.0;
  int64_t total_samples = 0;
};

DataType ParseVisionDtype(const std::string &dtype_str);

bool IsSupportedVisionDtype(Device device, DataType compute_dtype);

void ValidateVisionDeviceAndDtype(Device device, DataType compute_dtype);

float ReadScalarFloat(const std::shared_ptr<Tensor> &tensor, Device device);

void AppendJsonLine(const std::filesystem::path &path,
                    const std::string &json_line);

std::shared_ptr<Tensor> CloneToHost(const std::shared_ptr<Tensor> &src,
                                    Device device);

void BroadcastInitialModelFromRank0(
    const std::shared_ptr<nn::Module> &raw_model, int ddp_rank,
    const nn::parallel::ProcessGroup *ddp_pg, Device device);

void AccumulatePooledVarianceContribution(const float *local_mean,
                                          const float *global_mean,
                                          const float *local_var,
                                          float *var_contrib,
                                          size_t num_channels);

void SynchronizeModelBuffers(const std::shared_ptr<nn::Module> &model,
                             int ddp_world_size,
                             const nn::parallel::ProcessGroup *ddp_pg,
                             Device device);

EvalMetrics Evaluate(const std::shared_ptr<nn::Module> &model,
                     const std::shared_ptr<nn::Module> &loss_fn,
                     VisionDataLoader &loader, Device device,
                     DataType compute_dtype, int ddp_world_size,
                     const nn::parallel::ProcessGroup *ddp_pg);

void RunAlignMode(const Cifar10Config &cfg, Device device);

void RunAlignOpsMode(const Cifar10Config &cfg, Device device);

void RunVerifyDdpGradMode(const Cifar10Config &cfg,
                          const nn::parallel::Rank &rank, Device device,
                          int ddp_rank, int ddp_world_size);

void RunBenchMode(const Cifar10Config &cfg, const nn::parallel::Rank &rank,
                  Device device, DataType compute_dtype, int ddp_rank,
                  int ddp_world_size, const nn::parallel::ProcessGroup *ddp_pg);

}  // namespace infini_train::vision
