// InfiniTrain side of the alignment matrix: shared PyTorch weights, fixed
// deterministic input, CrossEntropyLoss, SGD step(s), BN train/eval modes,
// running statistics, and checkpoint reload. Mirrors align_matrix_torch.py.
#include <stddef.h>

#include <algorithm>
#include <compare>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/models.h"

using namespace infini_train;

DEFINE_string(output_dir, "/tmp/opencode/align_matrix/infini",
              "directory for exported tensors and metadata");
DEFINE_string(device, "cuda", "cpu or cuda");
DEFINE_string(model, "resnet18", "resnet18 or mobilenetv2");
DEFINE_string(weights, "", "shared state-dict .bin exported from PyTorch");
DEFINE_int32(batch, 8, "batch size");
DEFINE_int32(height, 32, "input height");
DEFINE_int32(width, 32, "input width");
DEFINE_bool(bn_train, false, "keep model in training mode (default eval)");
DEFINE_int32(steps, 1, "number of SGD optimizer steps");
DEFINE_double(lr, 0.01, "SGD learning rate");
DEFINE_double(momentum, 0.9, "SGD momentum");
DEFINE_double(weight_decay, 5e-4, "SGD weight decay");

namespace {
std::shared_ptr<Tensor> MakeInput(const Device &device, int64_t batch,
                                  int64_t height, int64_t width,
                                  bool requires_grad) {
  const size_t numel =
      static_cast<size_t>(batch) * 3 * static_cast<size_t>(height) * width;
  std::vector<float> data(numel);
  for (size_t i = 0; i < data.size(); ++i) {
    const uint64_t hash = (i * 2654435761ULL) & 0xFFFFFF;
    data[i] = (static_cast<float>(hash) / 16777215.0f - 0.5f) * 3.0f;
  }
  auto tensor = std::make_shared<Tensor>(
      data.data(), std::vector<int64_t>{batch, 3, height, width},
      DataType::kFLOAT32, device);
  if (requires_grad) {
    tensor->RequiresGrad();
  }
  return tensor;
}

std::shared_ptr<Tensor> MakeTarget(const Device &device, int64_t batch) {
  std::vector<int64_t> labels(batch);
  for (int64_t i = 0; i < batch; ++i) {
    labels[i] = (i * 7 + 3) % 10;
  }
  auto cpu = std::make_shared<Tensor>(std::vector<int64_t>{batch},
                                      DataType::kINT64, Device());
  std::copy(labels.begin(), labels.end(),
            static_cast<int64_t *>(cpu->DataPtr()));
  return std::make_shared<Tensor>(cpu->To(device));
}

std::shared_ptr<nn::Module> MakeModel(const std::string &name,
                                      const Device &device) {
  if (name == "resnet18") {
    return std::make_shared<nn::ResNet18>(10, device);
  }
  if (name == "mobilenetv2") {
    return std::make_shared<nn::MobileNetV2>(10, device);
  }
  LOG(FATAL) << "Unknown model: " << name;
  return nullptr;
}

void WriteFloats(const std::filesystem::path &path,
                 const std::shared_ptr<Tensor> &tensor) {
  auto cpu = tensor->To(Device());
  std::ofstream ofs(path, std::ios::binary);
  ofs.write(static_cast<const char *>(cpu.DataPtr()), cpu.SizeInBytes());
}

void WriteNamedTensors(
    const std::filesystem::path &prefix,
    const std::vector<std::pair<std::string, std::shared_ptr<Tensor>>> &items) {
  std::ofstream names(prefix.string() + "_names.txt");
  std::ofstream data(prefix.string() + ".bin", std::ios::binary);
  for (const auto &[name, tensor] : items) {
    names << name << "\n";
    auto cpu = tensor->To(Device());
    data.write(static_cast<const char *>(cpu.DataPtr()),
               static_cast<std::streamsize>(cpu.SizeInBytes()));
  }
}

std::vector<std::pair<std::string, std::shared_ptr<Tensor>>> SortedParameters(
    const std::shared_ptr<nn::Module> &model) {
  auto parameters = model->NamedParameters();
  std::sort(parameters.begin(), parameters.end(),
            [](const auto &a, const auto &b) { return a.first < b.first; });
  return parameters;
}

std::vector<std::pair<std::string, std::shared_ptr<Tensor>>> SortedBuffers(
    const std::shared_ptr<nn::Module> &model) {
  auto buffers = model->NamedBuffers();
  std::sort(buffers.begin(), buffers.end(),
            [](const auto &a, const auto &b) { return a.first < b.first; });
  return buffers;
}

float ScalarValue(const std::shared_ptr<Tensor> &tensor) {
  auto cpu = tensor->To(Device());
  return static_cast<const float *>(cpu.DataPtr())[0];
}
}  // namespace

int main(int argc, char *argv[]) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging(argv[0]);
  nn::parallel::ModelParallelConfig parallel_config;
  nn::parallel::global::GlobalEnv::Instance().Init(1, parallel_config);

  const Device device =
      FLAGS_device == "cpu" ? Device() : Device(Device::DeviceType::kCUDA, 0);
  std::filesystem::create_directories(FLAGS_output_dir);
  CHECK_GT(FLAGS_batch, 0);
  CHECK_GE(FLAGS_steps, 1);
  CHECK(!FLAGS_weights.empty()) << "--weights is required";

  auto model = MakeModel(FLAGS_model, device);
  model->To(device);
  model->LoadStateDict(Checkpoint::LoadStateDictFile(FLAGS_weights));
  if (FLAGS_bn_train) {
    model->Train();
  } else {
    model->Eval();
  }

  auto optimizer = std::make_shared<optimizers::SGD>(
      model->NamedParameters(), static_cast<float>(FLAGS_lr),
      static_cast<float>(FLAGS_momentum),
      static_cast<float>(FLAGS_weight_decay));
  nn::CrossEntropyLoss loss_fn;
  auto input = MakeInput(device, FLAGS_batch, FLAGS_height, FLAGS_width, true);
  auto target = MakeTarget(device, FLAGS_batch);

  std::ofstream losses_file(std::filesystem::path(FLAGS_output_dir) /
                            "losses.txt");
  losses_file << std::setprecision(9);
  for (int step = 0; step < FLAGS_steps; ++step) {
    if (step > 0) {
      input->ZeroGrad(true);
    }
    optimizer->ZeroGrad();
    auto logits = model->Forward({input})[0];
    auto loss = loss_fn.Forward({logits, target})[0];
    loss->Backward();
    const float loss_value = ScalarValue(loss);
    losses_file << loss_value << "\n";
    if (step == 0) {
      WriteFloats(std::filesystem::path(FLAGS_output_dir) / "logits.bin",
                  logits);
      WriteFloats(std::filesystem::path(FLAGS_output_dir) / "loss.bin", loss);
      WriteFloats(std::filesystem::path(FLAGS_output_dir) / "input_grad.bin",
                  input->grad());
      std::vector<std::pair<std::string, std::shared_ptr<Tensor>>> grads;
      for (const auto &[name, param] : SortedParameters(model)) {
        auto grad = param->grad();
        CHECK(grad) << "missing gradient for " << name;
        grads.emplace_back(name, grad);
      }
      WriteNamedTensors(std::filesystem::path(FLAGS_output_dir) / "param_grads",
                        grads);
    }
    optimizer->Step();
  }
  losses_file.flush();

  WriteNamedTensors(std::filesystem::path(FLAGS_output_dir) / "after_params",
                    SortedParameters(model));
  WriteNamedTensors(std::filesystem::path(FLAGS_output_dir) / "buffers",
                    SortedBuffers(model));

  const auto state_path = std::filesystem::path(FLAGS_output_dir) / "state.bin";
  Checkpoint::SaveStateDictFile(state_path, model->StateDict());

  // Reload the just-saved state dict into a fresh model and export eval logits.
  auto reloaded = MakeModel(FLAGS_model, device);
  reloaded->To(device);
  reloaded->LoadStateDict(Checkpoint::LoadStateDictFile(state_path));
  reloaded->Eval();
  auto eval_input =
      MakeInput(device, FLAGS_batch, FLAGS_height, FLAGS_width, false);
  auto reload_logits = reloaded->Forward({eval_input})[0];
  WriteFloats(std::filesystem::path(FLAGS_output_dir) / "reload_logits.bin",
              reload_logits);
  LOG(INFO) << "alignment matrix export complete: " << FLAGS_output_dir;
  return 0;
}
