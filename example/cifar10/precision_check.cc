#include <stdint.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel_config.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/rank.h"
#include "infini_train/include/nn/parallel/utils.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/net.h"

namespace infini_train {
class HookHandle;
}

DEFINE_string(model, "resnet18", "resnet18 or mobilenetv2");
DEFINE_string(device, "cpu", "cpu or cuda");
DEFINE_string(weights, "", "InfiniTrain binary state-dict file");
DEFINE_string(input, "", "contiguous NCHW float32 input file");
DEFINE_string(labels, "", "int64 label file");
DEFINE_string(output, "", "directory for InfiniTrain parity outputs");
DEFINE_int32(batch_size, 1, "per-rank input batch size");
DEFINE_int32(height, 32, "input image height");
DEFINE_int32(width, 32, "input image width");
DEFINE_int32(num_steps, 3, "training steps used for loss-curve comparison");
DEFINE_bool(dump_features, false,
            "write feature-stage activations for diagnostics");
DEFINE_bool(dump_gradients, false,
            "write module output gradients for diagnostics");
DEFINE_bool(shard_input, false,
            "in DDP mode, slice input/labels of size world_size*batch_size "
            "across ranks instead of feeding the same batch to every rank");

namespace {

using namespace infini_train;

std::shared_ptr<nn::Module> CreateModel(const std::string &name) {
  if (name == "resnet18") {
    return std::make_shared<ResNet18>(10);
  }
  CHECK_EQ(name, "mobilenetv2") << "Unsupported model: " << name;
  return std::make_shared<MobileNetV2>(10);
}

std::vector<char> ReadBytes(const std::string &path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  CHECK(file.is_open()) << "Failed to open input: " << path;
  const auto size = file.tellg();
  CHECK_GT(size, 0);
  std::vector<char> bytes(static_cast<size_t>(size));
  file.seekg(0);
  file.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  CHECK(file.good()) << "Failed to read input: " << path;
  return bytes;
}

void WriteFloats(const std::filesystem::path &path,
                 const std::vector<float> &values) {
  std::ofstream file(path, std::ios::binary);
  CHECK(file.is_open()) << "Failed to write output: " << path;
  file.write(reinterpret_cast<const char *>(values.data()),
             static_cast<std::streamsize>(values.size() * sizeof(float)));
}

void SaveStateDict(
    const std::filesystem::path &path,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>> &state) {
  Checkpoint::SaveStateDictFile(path, state);
}

}  // namespace

int main(int argc, char **argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging(argv[0]);
  CHECK(!FLAGS_weights.empty());
  CHECK(!FLAGS_input.empty());
  CHECK(!FLAGS_labels.empty());
  CHECK(!FLAGS_output.empty());
  CHECK_GT(FLAGS_batch_size, 0);
  CHECK_GT(FLAGS_height, 0);
  CHECK_GT(FLAGS_width, 0);
  CHECK_GT(FLAGS_num_steps, 0);
  if (FLAGS_model == "mobilenetv2" && FLAGS_batch_size == 1) {
    CHECK(FLAGS_height > 32 || FLAGS_width > 32)
        << "MobileNetV2 training BatchNorm requires more than one value per "
           "channel. Use 64x64 inputs or a larger batch.";
  }

  CHECK(FLAGS_device == "cpu" || FLAGS_device == "cuda");
  nn::parallel::global::InitAllEnv(1, nn::parallel::ModelParallelConfig{});
  const nn::parallel::Rank rank(nn::parallel::global::GetGlobalProcRank(), 0,
                                nn::parallel::global::GetNprocPerNode(), 1);
  nn::parallel::global::thread_global_rank = rank.GlobalRank();

  const int ddp_world_size = nn::parallel::global::GetDataParallelSize();
  int ddp_rank = 0;
  const nn::parallel::ProcessGroup *ddp_pg = nullptr;

  Device device;
  if (rank.IsParallel()) {
    CHECK(FLAGS_device == "cuda")
        << "DDP precision check requires --device=cuda";
    device = Device(Device::DeviceType::kCUDA,
                    nn::parallel::global::GetDeviceIndex(rank.thread_rank()));
    auto *pg_factory =
        nn::parallel::ProcessGroupFactory::Instance(device.type());
    ddp_pg = pg_factory->GetOrCreate(
        nn::parallel::GetDataParallelProcessGroupName(rank.GlobalRank()),
        nn::parallel::GetDataParallelGroupRanks(rank.GlobalRank()));
    ddp_rank = ddp_pg->GetGroupRank(rank.GlobalRank());
  } else {
    device =
        FLAGS_device == "cpu" ? Device() : Device(Device::DeviceType::kCUDA, 0);
  }
  core::DeviceGuard device_guard(device);

  const std::filesystem::path output_dir =
      ddp_world_size > 1 ? std::filesystem::path(FLAGS_output) /
                               std::format("rank_{}", rank.GlobalRank())
                         : std::filesystem::path(FLAGS_output);
  std::filesystem::create_directories(output_dir);
  auto base_model = CreateModel(FLAGS_model);
  base_model->LoadStateDict(Checkpoint::LoadStateDictFile(FLAGS_weights));
  base_model->To(device);
  base_model->train();
  std::shared_ptr<nn::Module> model = base_model;
  if (ddp_pg != nullptr) {
    nn::parallel::DistributedDataParallelConfig ddp_config;
    model = std::make_shared<nn::parallel::DistributedDataParallel>(
        base_model, rank, ddp_config);
  }

  bool capture_features = false;
  std::vector<std::shared_ptr<HookHandle>> feature_hooks;
  std::vector<std::shared_ptr<HookHandle>> gradient_hooks;
  bool capture_gradients = false;
  if (FLAGS_dump_features && FLAGS_model == "mobilenetv2") {
    const auto activation_dir = output_dir / "activations";
    std::filesystem::create_directories(activation_dir);
    for (const auto &[name, module] : base_model->NamedModules()) {
      if (!name.starts_with("features.")) {
        continue;
      }
      feature_hooks.push_back(module->RegisterForwardPostHook(
          [&, name, activation_dir](
              nn::Module *, const std::vector<std::shared_ptr<Tensor>> &,
              const std::vector<std::shared_ptr<Tensor>> &outputs) {
            if (!capture_features || outputs.empty()) {
              return;
            }
            const auto cpu_output = outputs[0]->To(Device());
            std::vector<float> values(cpu_output.NumElements());
            std::memcpy(values.data(), cpu_output.DataPtr(),
                        cpu_output.SizeInBytes());
            WriteFloats(activation_dir / (name + ".bin"), values);
          }));
    }
  }
  if (FLAGS_dump_gradients && FLAGS_model == "mobilenetv2") {
    const auto gradient_dir = output_dir / "grad_activations";
    std::filesystem::create_directories(gradient_dir);
    for (const auto &[name, module] : base_model->NamedModules()) {
      if (!name.starts_with("features.")) {
        continue;
      }
      gradient_hooks.push_back(module->RegisterBackwardPostHook(
          [&, name, gradient_dir](
              nn::Module *, const std::vector<std::shared_ptr<Tensor>> &,
              const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
            if (!capture_gradients || grad_outputs.empty() ||
                !grad_outputs[0]) {
              return;
            }
            const auto cpu_gradient = grad_outputs[0]->To(Device());
            std::vector<float> values(cpu_gradient.NumElements());
            std::memcpy(values.data(), cpu_gradient.DataPtr(),
                        cpu_gradient.SizeInBytes());
            WriteFloats(gradient_dir / (name + ".bin"), values);
          }));
    }
  }

  const std::vector<int64_t> input_dims{FLAGS_batch_size, 3, FLAGS_height,
                                        FLAGS_width};
  Tensor input_host(input_dims, DataType::kFLOAT32);
  Tensor labels_host({FLAGS_batch_size}, DataType::kINT64);
  const auto input_bytes = ReadBytes(FLAGS_input);
  const auto label_bytes = ReadBytes(FLAGS_labels);
  if (FLAGS_shard_input && ddp_world_size > 1) {
    CHECK_EQ(input_bytes.size(),
             static_cast<size_t>(ddp_world_size) * input_host.SizeInBytes());
    CHECK_EQ(label_bytes.size(),
             static_cast<size_t>(ddp_world_size) * labels_host.SizeInBytes());
    std::memcpy(input_host.DataPtr(),
                input_bytes.data() +
                    static_cast<size_t>(ddp_rank) * input_host.SizeInBytes(),
                input_host.SizeInBytes());
    std::memcpy(labels_host.DataPtr(),
                label_bytes.data() +
                    static_cast<size_t>(ddp_rank) * labels_host.SizeInBytes(),
                labels_host.SizeInBytes());
  } else {
    CHECK_EQ(input_bytes.size(), input_host.SizeInBytes());
    CHECK_EQ(label_bytes.size(), labels_host.SizeInBytes());
    std::memcpy(input_host.DataPtr(), input_bytes.data(), input_bytes.size());
    std::memcpy(labels_host.DataPtr(), label_bytes.data(), label_bytes.size());
  }
  auto input = input_host.To(device);
  auto labels = labels_host.To(device);

  base_model->eval();
  {
    autograd::NoGradGuard no_grad;
    auto eval_logits = (*base_model)({std::make_shared<Tensor>(input)})[0];
    const auto cpu_logits = eval_logits->To(Device());
    std::vector<float> values(cpu_logits.NumElements());
    std::memcpy(values.data(), cpu_logits.DataPtr(), cpu_logits.SizeInBytes());
    WriteFloats(output_dir / "eval_logits.bin", values);
  }
  model->train();

  auto loss_fn = std::make_shared<nn::CrossEntropyLoss>();
  loss_fn->To(device);
  optimizers::SGD optimizer(model->NamedParameters(), 0.01f, 0.9f, 0.0f, 5e-4f,
                            false);
  std::vector<float> losses;
  std::unordered_map<std::string, std::shared_ptr<Tensor>> gradients;
  std::unordered_map<std::string, std::shared_ptr<Tensor>> running_stats;
  std::unordered_map<std::string, std::shared_ptr<Tensor>>
      parameters_after_step;
  const auto impl = core::GetDeviceGuardImpl(device.type());
  for (int32_t step = 0; step < FLAGS_num_steps; ++step) {
    optimizer.ZeroGrad();
    capture_features = step == 0;
    auto logits = (*model)({std::make_shared<Tensor>(input)})[0];
    capture_features = false;
    auto loss = (*loss_fn)({logits, std::make_shared<Tensor>(labels)})[0];
    const auto cpu_loss = loss->To(Device());
    losses.push_back(*static_cast<const float *>(cpu_loss.DataPtr()));
    std::shared_ptr<HookHandle> logits_gradient_hook;

    if (step == 0) {
      const auto cpu_logits = logits->To(Device());
      std::vector<float> values(cpu_logits.NumElements());
      std::memcpy(values.data(), cpu_logits.DataPtr(),
                  cpu_logits.SizeInBytes());
      WriteFloats(output_dir / "logits.bin", values);

      for (const auto &[name, value] : base_model->StateDict()) {
        if (name.find("running_") != std::string::npos ||
            name.ends_with("num_batches_tracked")) {
          running_stats.emplace(name, value);
        }
      }
      SaveStateDict(output_dir / "running_stats.bin", running_stats);
      const auto logits_function = logits->grad_fn();
      CHECK(logits_function);
      logits_gradient_hook = logits_function->RegisterBackwardPreHook(
          [&](autograd::Function *,
              const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
            CHECK_EQ(grad_outputs.size(), 1);
            const auto cpu_gradient = grad_outputs[0]->To(Device());
            std::vector<float> gradient_values(cpu_gradient.NumElements());
            std::memcpy(gradient_values.data(), cpu_gradient.DataPtr(),
                        cpu_gradient.SizeInBytes());
            WriteFloats(output_dir / "logits_gradient.bin", gradient_values);
          });
      CHECK(logits_gradient_hook);
    }

    capture_gradients = step == 0;
    loss->Backward();
    capture_gradients = false;
    if (ddp_pg != nullptr) {
      nn::parallel::FinalizeModelGrads({model});
      impl->SynchronizeDevice(device);
    }
    if (step == 0) {
      for (const auto &[name, parameter] : base_model->NamedParameters()) {
        const auto gradient = parameter->grad();
        CHECK(gradient) << "Missing gradient for parameter " << name;
        gradients.emplace("grad/" + name, gradient);
      }
      SaveStateDict(output_dir / "gradients.bin", gradients);
    }
    optimizer.Step();
    if (step == 0) {
      parameters_after_step = base_model->StateDict();
      SaveStateDict(output_dir / "parameters_after_step.bin",
                    parameters_after_step);
    }
  }

  WriteFloats(output_dir / "losses.bin", losses);
  return 0;
}
