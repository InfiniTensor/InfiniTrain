#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <ostream>
#include <string>
#include <utility>
#include <unordered_map>
#include <vector>

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/autograd/function_hook.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dataloader.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/nn/parallel/work.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/dataset.h"
#include "example/cifar10/mobilenet_v2.h"
#include "example/cifar10/resnet18.h"

DEFINE_string(dataset, "", "CIFAR-10 binary dataset directory");
DEFINE_string(device, "cpu", "cpu or cuda");
DEFINE_string(model, "resnet18", "resnet18 or mobilenet_v2");
DEFINE_int32(batch_size, 2, "Global samples per batch");
DEFINE_int32(steps, 1, "Training steps per epoch (0 for the full dataset)");
DEFINE_int32(epochs, 1, "Number of training epochs (0 for evaluation only)");
DEFINE_bool(augment, true, "Use training crop and horizontal flip");
DEFINE_bool(evaluate, false, "Evaluate on the test split after each epoch");
DEFINE_int32(eval_steps, 0, "Evaluation batches (0 for the full test set)");
DEFINE_int32(log_interval, 50, "Full training steps between progress lines");
DEFINE_string(load_model, "", "Load model parameters and BatchNorm buffers");
DEFINE_string(save_model, "", "Save model parameters and BatchNorm buffers");
DEFINE_string(checkpoint, "", "Save an epoch-boundary training checkpoint");
DEFINE_string(resume, "", "Load an epoch-boundary training checkpoint");
DEFINE_uint64(seed, 42, "Dataset order and augmentation seed");
DEFINE_double(lr, 0.01, "SGD learning rate");
DEFINE_double(momentum, 0, "SGD momentum coefficient");
DEFINE_double(weight_decay, 0, "SGD L2 weight decay coefficient");
DEFINE_bool(cosine, false, "Cosine decay over the requested training epochs");
DEFINE_int32(schedule_epochs, 0, "Cosine horizon (0 uses --epochs)");
DEFINE_string(parity_dir, "", "Optional directory for one-step parity tensors");
DEFINE_string(shard_audit_dir, "",
              "Write two-rank sample order for epoch zero and exit");
DEFINE_bool(overlap_allreduce, true,
            "Overlap CUDA gradient averaging with CIFAR-10 backpropagation");
DEFINE_uint32(cuda_pool_mib, 2048,
              "Unused CUDA pool memory retained across step synchronizations");
DEFINE_string(benchmark_dir, "",
              "Export one resident batch and benchmark training");
DEFINE_int32(benchmark_warmup, 5, "Untimed benchmark training steps");
DEFINE_int32(benchmark_steps, 20, "Training steps per benchmark window");
DEFINE_int32(benchmark_repeats, 3, "Benchmark measurement windows");
DEFINE_bool(benchmark_loss_trace, false,
            "Save per-step loss for fixed-input numerical comparisons");

namespace {

using infini_train::Checkpoint;
using infini_train::DataType;
using infini_train::Device;
using infini_train::NamedParameterList;
using infini_train::Tensor;

void WriteShardAudit(
    const std::filesystem::path &directory,
    const std::shared_ptr<infini_train::example::cifar10::Cifar10Dataset>
        &dataset,
    std::size_t global_batch) {
  constexpr std::size_t world_size = 2;
  CHECK_EQ(global_batch % world_size, 0)
      << "--shard_audit_dir needs an even global --batch_size";
  const auto local_batch = global_batch / world_size;
  std::filesystem::create_directories(directory);
  for (std::size_t rank = 0; rank < world_size; ++rank) {
    const infini_train::example::cifar10::Cifar10Shard shard(dataset, rank,
                                                             world_size);
    const auto path = directory / ("rank-" + std::to_string(rank) + ".csv");
    std::ofstream output(path);
    CHECK(output.is_open()) << path;
    output << "step,sample_index\n";
    for (std::size_t index = 0; index < shard.Size(); ++index) {
      output << index / local_batch << ',' << shard.SampleIndex(index) << '\n';
    }
    output.close();
    CHECK(output.good()) << path;
    std::cout << "rank=" << rank << " samples=" << shard.Size()
              << " local_batch=" << local_batch << " audit=" << path
              << std::endl;
  }
}

// Position 0 is the next epoch. The remaining fields pin the configuration
// needed to reconstruct the sampler, augmentation, optimizer and scheduler.
using Progress = std::array<int64_t, 11>;

void SaveTraining(const std::string &path, infini_train::nn::Module &model,
                  const NamedParameterList &parameters,
                  const std::vector<std::shared_ptr<Tensor>> &velocity,
                  Progress progress, int64_t next_epoch) {
  auto state = model.StateDict();
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    if (velocity[i]) {
      state.emplace("training.velocity." + parameters[i].first, velocity[i]);
    }
  }
  progress[0] = next_epoch;
  auto metadata = std::make_shared<Tensor>(
      std::vector<int64_t>{static_cast<int64_t>(progress.size())},
      DataType::kINT64, Device());
  std::copy(progress.begin(), progress.end(),
            static_cast<int64_t *>(metadata->DataPtr()));
  state.emplace("training.progress", metadata);
  const auto temporary = path + ".tmp";
  Checkpoint::SaveStateDictFile(temporary, state);
  std::filesystem::rename(temporary, path);
}

int64_t LoadTraining(const std::string &path, infini_train::nn::Module &model,
                     const NamedParameterList &parameters,
                     std::vector<std::shared_ptr<Tensor>> &velocity,
                     const Progress &progress, bool use_momentum) {
  auto state = Checkpoint::LoadStateDictFile(path);
  const auto entry = state.extract("training.progress");
  CHECK(!entry.empty()) << "Missing training progress";
  const auto &metadata = *entry.mapped();
  CHECK(metadata.Dtype() == DataType::kINT64);
  CHECK_EQ(metadata.NumElements(), progress.size());
  const auto *saved = static_cast<const int64_t *>(metadata.DataPtr());
  CHECK(std::equal(progress.begin() + 1, progress.end(), saved + 1))
      << "Checkpoint training configuration differs";
  CHECK_GT(saved[0], 0);
  if (use_momentum) {
    for (std::size_t i = 0; i < parameters.size(); ++i) {
      const auto &[name, parameter] = parameters[i];
      const auto buffer = state.extract("training.velocity." + name);
      CHECK(!buffer.empty()) << "Missing optimizer momentum for " << name;
      CHECK(buffer.mapped()->Dims() == parameter->Dims());
      CHECK(buffer.mapped()->Dtype() == parameter->Dtype());
      velocity[i] =
          std::make_shared<Tensor>(buffer.mapped()->To(parameter->GetDevice()));
    }
  }
  model.LoadStateDict(state);
  return saved[0];
}

std::vector<float> CopyValues(Tensor &tensor) {
  const auto cpu = tensor.To(Device());
  const auto *data = static_cast<const float *>(cpu.DataPtr());
  return {data, data + cpu.NumElements()};
}

double GradientNorm(const std::shared_ptr<Tensor> &parameter) {
  CHECK(parameter->grad() != nullptr);
  double squared_norm = 0;
  for (const float value : CopyValues(*parameter->grad())) {
    CHECK(std::isfinite(value));
    squared_norm += static_cast<double>(value) * value;
  }
  return std::sqrt(squared_norm);
}

// Both CIFAR models traverse the same static graph in the same order on
// every rank. A leaf is reduced only after all its incoming edges finish.
class GradientAverage final
    : public infini_train::autograd::PostAccumulateGradHook {
 public:
  explicit GradientAverage(const infini_train::nn::parallel::ProcessGroup *pg)
      : pg_(pg) {}

  void operator()(const std::shared_ptr<Tensor> &gradient) override {
    using infini_train::nn::parallel::comm::ReduceOpType;
    pending_.push_back(pg_->AllReduce(gradient, ReduceOpType::kAvg, true));
  }

  void Finish(std::size_t expected) {
    CHECK_EQ(pending_.size(), expected);
    // Order the optimizer after NCCL without synchronizing the host.
    for (const auto &work : pending_) {
      CHECK(work->WaitNonBlocking());
    }
    pending_.clear();
  }

 private:
  const infini_train::nn::parallel::ProcessGroup *pg_;
  std::vector<std::shared_ptr<infini_train::nn::parallel::Work>> pending_;
};

void PrepareSgdGradients(const std::vector<std::shared_ptr<Tensor>> &parameters,
                         std::vector<std::shared_ptr<Tensor>> &velocity,
                         float momentum, float weight_decay) {
  const infini_train::autograd::NoGradGuard no_grad;
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    const auto &parameter = parameters[i];
    auto gradient = parameter->grad();
    if (weight_decay != 0) {
      gradient = gradient->Add(parameter->Mul(weight_decay));
    }
    if (momentum != 0) {
      if (velocity[i]) {
        gradient = gradient->Add(velocity[i]->Mul(momentum));
      }
      velocity[i] = gradient;
    }
    parameter->set_grad(gradient);
  }
}

void Evaluate(infini_train::nn::Module &model,
              const infini_train::DataLoader &loader, const Device &device,
              int64_t epoch, int max_steps) {
  model.Eval();
  const infini_train::autograd::NoGradGuard no_grad;
  int64_t total = 0;
  int64_t correct = 0;
  double loss_sum = 0;
  int step = 0;
  for (const auto &[images, labels] : loader) {
    const auto batch = images->Dims()[0];
    auto input = std::make_shared<Tensor>(images->To(device));
    auto logits = model({input->View({batch, 3, 32, 32})})[0];
    const auto values = CopyValues(*logits);
    const auto *classes = static_cast<const uint8_t *>(labels->DataPtr());
    for (int64_t i = 0; i < batch; ++i) {
      const auto first = values.begin() + i * 10;
      const auto max = std::max_element(first, first + 10);
      correct += (max - first) == classes[i];
      double sum = 0;
      for (auto it = first; it != first + 10; ++it) {
        sum += std::exp(static_cast<double>(*it) - *max);
      }
      loss_sum += static_cast<double>(*max) - first[classes[i]] + std::log(sum);
    }
    CHECK(std::isfinite(loss_sum));
    total += batch;
    if (++step == max_steps) {
      break;
    }
  }
  CHECK_GT(total, 0);
  std::cout << "eval epoch=" << epoch << " samples=" << total
            << " correct=" << correct
            << " accuracy=" << static_cast<double>(correct) / total
            << " loss=" << loss_sum / total << std::endl;
}

void Benchmark(infini_train::nn::Module &model,
               const infini_train::DataLoader &loader, const Device &device) {
  using namespace infini_train;
  CHECK_GT(FLAGS_benchmark_steps, 0);
  CHECK_GT(FLAGS_benchmark_repeats, 0);
  CHECK_GE(FLAGS_benchmark_warmup, 0);
  const std::filesystem::path directory(FLAGS_benchmark_dir);
  std::filesystem::create_directories(directory);
  const auto [images, labels] = *loader.begin();
  auto input = std::make_shared<Tensor>(images->To(device));
  auto target = std::make_shared<Tensor>(labels->To(device));
  input = input->View({images->Dims()[0], 3, 32, 32});
  Checkpoint::SaveStateDictFile(directory / "before.bin", model.StateDict());
  Checkpoint::SaveStateDictFile(directory / "batch.bin",
                                {{"images", input}, {"labels", target}});
  model.Train();
  const auto parameters = model.Parameters();
  optimizers::SGD optimizer(parameters, static_cast<float>(FLAGS_lr));
  std::vector<std::shared_ptr<Tensor>> velocity(parameters.size());
  nn::CrossEntropyLoss criterion;
  const auto synchronize = [&]() {
#ifdef USE_CUDA
    if (device.IsCUDA()) {
      CHECK_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }
#endif
  };
  std::shared_ptr<Tensor> loss;
  const auto step = [&]() {
    optimizer.ZeroGrad();
    loss = criterion({model({input})[0], target})[0];
    loss->Backward();
    if (FLAGS_momentum != 0 || FLAGS_weight_decay != 0) {
      PrepareSgdGradients(parameters, velocity,
                          static_cast<float>(FLAGS_momentum),
                          static_cast<float>(FLAGS_weight_decay));
    }
    optimizer.Step();
  };
  for (int i = 0; i < FLAGS_benchmark_warmup; ++i) {
    step();
  }
  synchronize();
  std::ofstream result(directory / "infinitrain.csv");
  CHECK(result.is_open());
  result << "repeat,seconds,samples_per_second\n";
  std::ofstream losses;
  if (FLAGS_benchmark_loss_trace) {
    losses.open(directory / "infinitrain-loss.csv");
    CHECK(losses.is_open());
    losses << "repeat,step,loss\n"
           << std::setprecision(std::numeric_limits<float>::max_digits10);
  }
  for (int repeat = 0; repeat < FLAGS_benchmark_repeats; ++repeat) {
    std::vector<std::shared_ptr<Tensor>> step_losses;
    if (FLAGS_benchmark_loss_trace) {
      step_losses.reserve(FLAGS_benchmark_steps);
    }
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < FLAGS_benchmark_steps; ++i) {
      step();
      if (FLAGS_benchmark_loss_trace) {
        step_losses.push_back(loss);
      }
    }
    synchronize();
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    const auto value = CopyValues(*loss)[0];
    CHECK(std::isfinite(value));
    const auto throughput = images->Dims()[0] * FLAGS_benchmark_steps / seconds;
    result << repeat << ',' << seconds << ',' << throughput << '\n';
    std::cout << "benchmark repeat=" << repeat << " seconds=" << seconds
              << " samples_per_second=" << throughput << " loss=" << value
              << std::endl;
    for (std::size_t i = 0; i < step_losses.size(); ++i) {
      const auto step_loss = CopyValues(*step_losses[i])[0];
      CHECK(std::isfinite(step_loss));
      losses << repeat << ',' << i + 1 << ',' << step_loss << '\n';
    }
  }
  if (device.IsCUDA()) {
    const auto [used, reserved] =
        core::GetDeviceGuardImpl(device.type())->GetMemPoolPeakMB(device);
    std::cout << "pool_peak_used_mib=" << used
              << " pool_peak_reserved_mib=" << reserved << std::endl;
  }
  result.close();
  CHECK(result.good());
  if (FLAGS_benchmark_loss_trace) {
    losses.close();
    CHECK(losses.good());
  }
}

}  // namespace

int main(int argc, char **argv) {
  using namespace infini_train;

  // === 读取 DDP 环境变量 ===
  int rank = 0, local_rank = 0, world_size = 1;
  if (const char *r = std::getenv("RANK")) rank = std::stoi(r);
  if (const char *lr = std::getenv("LOCAL_RANK")) local_rank = std::stoi(lr);
  if (const char *ws = std::getenv("WORLD_SIZE")) world_size = std::stoi(ws);

  google::InitGoogleLogging(argv[0]);
  gflags::SetUsageMessage("Run training steps on CIFAR-10 with ResNet-18.");
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  CHECK(!FLAGS_dataset.empty()) << "--dataset is required";
  CHECK(FLAGS_device == "cpu" || FLAGS_device == "cuda");
  CHECK(FLAGS_model == "resnet18" || FLAGS_model == "mobilenet_v2");
  CHECK_GT(FLAGS_batch_size, 0);
  if (!FLAGS_shard_audit_dir.empty()) {
    auto dataset = std::make_shared<example::cifar10::Cifar10Dataset>(
        FLAGS_dataset, true, FLAGS_seed, FLAGS_augment);
    WriteShardAudit(FLAGS_shard_audit_dir, dataset, FLAGS_batch_size);
    return 0;
  }
  CHECK_GE(FLAGS_steps, 0);
  CHECK_GE(FLAGS_epochs, 0);
  CHECK_GE(FLAGS_eval_steps, 0);
  CHECK_GT(FLAGS_log_interval, 0);
  CHECK_GE(FLAGS_schedule_epochs, 0);
  CHECK(FLAGS_resume.empty() || (FLAGS_load_model.empty() && FLAGS_epochs > 0));
  CHECK(FLAGS_epochs > 0 || (FLAGS_evaluate && !FLAGS_load_model.empty()));
  CHECK(std::isfinite(FLAGS_lr) && FLAGS_lr > 0.0);
  CHECK(FLAGS_momentum >= 0 && FLAGS_momentum < 1);
  CHECK(std::isfinite(FLAGS_weight_decay) && FLAGS_weight_decay >= 0);

  // 校验全局 Batch Size
  CHECK_EQ(FLAGS_batch_size % world_size, 0)
      << "Global batch size must be divisible by world_size";
  int local_batch_size = FLAGS_batch_size / world_size;

  const std::filesystem::path parity_dir(FLAGS_parity_dir);
  if (!parity_dir.empty()) {
    CHECK_EQ(FLAGS_steps, 1) << "--parity_dir captures exactly one step";
    CHECK_EQ(FLAGS_epochs, 1);
    CHECK_EQ(FLAGS_momentum, 0);
    CHECK_EQ(FLAGS_weight_decay, 0);
    CHECK(FLAGS_resume.empty());
    std::filesystem::create_directories(parity_dir);
  }

  // === 绑定设备到 local_rank ===
  const Device device = (FLAGS_device == "cuda")
                            ? Device(Device::DeviceType::kCUDA, local_rank)
                            : Device();

#ifdef USE_CUDA
  if (device.IsCUDA()) {
    // The example owns its process. Retain freed stream-ordered allocations
    // across epoch/step barriers without changing the library-wide policy.
    cudaMemPool_t pool;
    CHECK_EQ(cudaDeviceGetDefaultMemPool(&pool, device.index()), cudaSuccess);
    uint64_t bytes = static_cast<uint64_t>(FLAGS_cuda_pool_mib) << 20;
    CHECK_EQ(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold,
                                     &bytes),
             cudaSuccess);
  }
#endif

  // === 初始化 NCCL ProcessGroup ===
  const nn::parallel::ProcessGroup *pg = nullptr;
  if (world_size > 1) {
    nn::parallel::global::InitAllEnv(1);
    auto *factory = nn::parallel::ProcessGroupFactory::Instance(device.type());
    pg = factory->GetOrCreate("default", {local_rank});
  }

  // === 数据分片 ===
  auto full_dataset = std::make_shared<example::cifar10::Cifar10Dataset>(
      FLAGS_dataset, true, FLAGS_seed, FLAGS_augment);
  auto dataset = std::make_shared<example::cifar10::Cifar10Shard>(
      full_dataset, rank, world_size);
  DataLoader loader(dataset, local_batch_size);

  // 测试集不分片（仅在 Rank 0 测全量）
  std::unique_ptr<DataLoader> test_loader;
  if (FLAGS_evaluate && rank == 0) {
    test_loader = std::make_unique<DataLoader>(
        std::make_shared<example::cifar10::Cifar10Dataset>(FLAGS_dataset,
                                                           false),
        FLAGS_batch_size);
  }

  std::shared_ptr<nn::Module> model;
  if (FLAGS_model == "resnet18") {
    model = std::make_shared<example::cifar10::ResNet18>();
  } else {
    model = std::make_shared<example::cifar10::MobileNetV2>();
  }
  model->To(device);

  // 所有 rank 都加载同样的权重，保证起点一致
  if (!FLAGS_load_model.empty()) {
    model->LoadStateDict(Checkpoint::LoadStateDictFile(FLAGS_load_model));
  }
  if (!FLAGS_benchmark_dir.empty()) {
    CHECK_EQ(world_size, 1);
    CHECK(FLAGS_parity_dir.empty() && FLAGS_resume.empty());
    Benchmark(*model, loader, device);
    return 0;
  }

  std::unordered_map<std::string, std::shared_ptr<Tensor>> relu_inputs;
  if (!parity_dir.empty()) {
    for (const auto &[name, module] : model->NamedModules()) {
      if (module->type() == "ReLU" || module->type() == "ReLU6") {
        module->RegisterForwardPreHook(
            [name, &relu_inputs, calls = 0](
                nn::Module *,
                const std::vector<std::shared_ptr<Tensor>> &inputs) mutable {
              relu_inputs.emplace(name + "." + std::to_string(calls++),
                                  inputs.at(0));
            });
      }
    }
  }

  nn::CrossEntropyLoss criterion;
  const auto named_params = model->NamedParameters();
  std::vector<std::shared_ptr<Tensor>> params;
  params.reserve(named_params.size());
  for (const auto &entry : named_params) {
    params.push_back(entry.second);
  }
  auto optimizer =
      std::make_shared<optimizers::SGD>(params, static_cast<float>(FLAGS_lr));
  std::vector<std::shared_ptr<Tensor>> velocity(params.size());

  // 计算步数（基于本地分片的大小）
  const auto batches =
      (dataset->Size() + local_batch_size - 1) / local_batch_size;
  CHECK_LE(static_cast<std::size_t>(FLAGS_steps), batches);
  const auto steps = FLAGS_steps > 0 ? static_cast<int64_t>(FLAGS_steps)
                                     : static_cast<int64_t>(batches);
  const auto horizon =
      FLAGS_schedule_epochs > 0 ? FLAGS_schedule_epochs : FLAGS_epochs;
  CHECK(!FLAGS_cosine || horizon >= FLAGS_epochs);
  auto scheduler = CreateLRScheduler(
      optimizer,
      {.lr_decay_style = FLAGS_cosine && FLAGS_epochs > 0 ? "cosine" : "none",
       .lr_decay_iters = steps * horizon});

  const Progress progress{0,
                          steps,
                          FLAGS_batch_size,  // 这里保存全局 batch_size
                          std::bit_cast<int64_t>(FLAGS_seed),
                          FLAGS_augment,
                          FLAGS_cosine,
                          FLAGS_cosine ? horizon : 0,
                          static_cast<int64_t>(full_dataset->Size()),
                          std::bit_cast<int64_t>(FLAGS_lr),
                          std::bit_cast<int64_t>(FLAGS_momentum),
                          std::bit_cast<int64_t>(FLAGS_weight_decay)};

  int64_t first_epoch = 0;
  if (!FLAGS_resume.empty()) {
    first_epoch = LoadTraining(FLAGS_resume, *model, named_params, velocity,
                               progress, FLAGS_momentum != 0);
    CHECK_LT(first_epoch, FLAGS_epochs);
    if (scheduler) {
      scheduler->Step(first_epoch * steps);
    }
  }

  std::shared_ptr<GradientAverage> average;
  if (world_size > 1 && device.IsCUDA() && FLAGS_overlap_allreduce) {
    average = std::make_shared<GradientAverage>(pg);
    for (const auto &parameter : params) {
      parameter->RegisterPostAccumulateGradHook(average);
    }
  }

  const auto &stem = model->module("conv1").parameter("weight");
  const auto &head = model->module("fc").parameter("weight");
  const bool smoke = FLAGS_steps > 0;
  auto previous = smoke ? CopyValues(*head) : std::vector<float>{};

  for (auto epoch = first_epoch; epoch < FLAGS_epochs; ++epoch) {
    model->Train();
    full_dataset->SetEpoch(epoch);
    if (epoch == first_epoch) {
      std::cout << "[DDP] Rank " << rank << " local_samples=" << dataset->Size()
                << " start_sample_idx=" << dataset->SampleIndex(0)
                << " end_sample_idx="
                << dataset->SampleIndex(dataset->Size() - 1) << std::endl;
    }
    const auto epoch_start = std::chrono::steady_clock::now();
    double loss_sum = 0;
    int64_t seen = 0;
    int64_t step = 0;
    double compute_duration_sum = 0.0;
    for (const auto &[images, labels] : loader) {
      const auto start = std::chrono::steady_clock::now();
      const auto batch = images->Dims()[0];
      auto input = std::make_shared<Tensor>(images->To(device));
      auto target = std::make_shared<Tensor>(labels->To(device));
      auto input_nchw = input->View({batch, 3, 32, 32});

      if (!parity_dir.empty()) {
        Checkpoint::SaveStateDictFile(parity_dir / "before.bin",
                                      model->StateDict());
        Checkpoint::SaveStateDictFile(
            parity_dir / "batch.bin",
            {{"images", input_nchw}, {"labels", target}});
      }

#ifdef USE_CUDA
      cudaDeviceSynchronize();
#endif
      const auto compute_start = std::chrono::steady_clock::now();
      optimizer->ZeroGrad();
      auto logits = (*model)({input_nchw})[0];
      CHECK(logits->Dims() == (std::vector<int64_t>{batch, 10}));
      auto loss = criterion({logits, target})[0];
      loss->Backward();

      // === DDP 梯度同步 ===
      if (average) {
        average->Finish(params.size());
      } else if (world_size > 1) {
        for (const auto &parameter : params) {
          auto grad = parameter->grad();
          if (grad) {
            // 对所有 rank 的梯度求和
            pg->AllReduce(grad);
            // 除以 world_size 求平均，保证等价于全量大 Batch 训练
            auto scaled_grad = grad->Mul(1.0f / static_cast<float>(world_size));
            parameter->set_grad(scaled_grad);
          }
        }
      }

      for (const auto &parameter : params) {
        CHECK(parameter->grad() != nullptr)
            << "Missing model parameter gradient";
      }

      const float loss_value = CopyValues(*loss)[0];
      CHECK(std::isfinite(loss_value));
      const double stem_grad = smoke ? GradientNorm(stem) : 0;
      const double head_grad = smoke ? GradientNorm(head) : 0;

      if (!parity_dir.empty()) {
        std::unordered_map<std::string, std::shared_ptr<Tensor>> gradients;
        for (const auto &[name, parameter] : model->NamedParameters()) {
          gradients.emplace(name, parameter->grad());
        }
        Checkpoint::SaveStateDictFile(parity_dir / "grads.bin", gradients);
        Checkpoint::SaveStateDictFile(parity_dir / "result.bin",
                                      {{"logits", logits}, {"loss", loss}});
        Checkpoint::SaveStateDictFile(parity_dir / "relu_inputs.bin",
                                      relu_inputs);
      }

      if (FLAGS_momentum != 0 || FLAGS_weight_decay != 0) {
        PrepareSgdGradients(params, velocity,
                            static_cast<float>(FLAGS_momentum),
                            static_cast<float>(FLAGS_weight_decay));
      }

      const auto lr = optimizer->learning_rate();
      optimizer->Step();
      if (scheduler) {
        scheduler->Step();
      }
#ifdef USE_CUDA
      cudaDeviceSynchronize();
#endif
      const auto compute_end = std::chrono::steady_clock::now();
      compute_duration_sum +=
          std::chrono::duration<double>(compute_end - compute_start).count();

      if (!parity_dir.empty()) {
        Checkpoint::SaveStateDictFile(parity_dir / "after.bin",
                                      model->StateDict());
      }

      loss_sum += loss_value * batch;
      seen += batch;
      ++step;

      if (smoke) {
        const auto after = CopyValues(*head);
        float max_update = 0.0f;
        for (std::size_t i = 0; i < after.size(); ++i) {
          CHECK(std::isfinite(after[i]));
          max_update = std::max(max_update, std::abs(after[i] - previous[i]));
        }
        CHECK_GT(max_update, 0.0f);
        previous = after;
        const auto duration = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start);
        if (rank == 0) {
          std::cout << "epoch=" << epoch << " step=" << step
                    << " device=" << FLAGS_device << " logits=[" << batch
                    << ",10] loss=" << loss_value
                    << " stem_grad_l2=" << stem_grad
                    << " head_grad_l2=" << head_grad
                    << " head_max_update=" << max_update << " lr=" << lr
                    << " step_ms=" << duration.count() << std::endl;
        }
      } else if (step % FLAGS_log_interval == 0 || step == steps) {
        if (rank == 0) {
          std::cout << "epoch=" << epoch << " step=" << step << '/' << steps
                    << " device=" << FLAGS_device << " loss=" << loss_value
                    << " lr=" << lr << std::endl;
        }
      }

      if (step == steps) {
        break;
      }
    }

    CHECK_EQ(step, steps);
    const auto seconds = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - epoch_start)
                             .count();
    if (rank == 0) {
      // 这里的 seen 是本地数据量，全局处理量要乘以 world_size
      std::size_t peak_used = 0;
      std::size_t peak_reserved = 0;
      if (device.IsCUDA()) {
        const auto peaks =
            core::GetDeviceGuardImpl(device.type())->GetMemPoolPeakMB(device);
        peak_used = peaks.first;
        peak_reserved = peaks.second;
      }
      std::cout << "train epoch=" << epoch << " samples=" << seen * world_size
                << " loss=" << loss_sum / seen << " seconds=" << seconds
                << " samples_per_second=" << (seen * world_size) / seconds
                << " peak_mem_mb=" << peak_used
                << " pool_peak_reserved_mib=" << peak_reserved
                << " pure_compute_sps="
                << (seen * world_size) / compute_duration_sum << std::endl;
    }

    if (test_loader && rank == 0) {
      Evaluate(*model, *test_loader, device, epoch, FLAGS_eval_steps);
    }

    // 只在主进程保存 Checkpoint 和模型，保证所有 rank 能读到同一个权重
    if (rank == 0) {
      if (!FLAGS_checkpoint.empty()) {
        SaveTraining(FLAGS_checkpoint, *model, named_params, velocity, progress,
                     epoch + 1);
      }
    }
  }

  if (FLAGS_epochs == 0 && rank == 0) {
    Evaluate(*model, *test_loader, device, 0, FLAGS_eval_steps);
  }
  if (!FLAGS_save_model.empty() && rank == 0) {
    Checkpoint::SaveStateDictFile(FLAGS_save_model, model->StateDict());
  }

  return 0;
}
