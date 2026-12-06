// InfiniTrain side of the full-network numerical alignment. Mirrors
// align_torch_networks.py: fixed weights, BN eval stats, fixed input.
#include <stddef.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/models.h"

using namespace infini_train;

DEFINE_string(output_dir, "/tmp/opencode/infini_network_ref",
              "directory for exported logits/gradients");
DEFINE_string(device, "cuda", "cpu or cuda");
DEFINE_string(resnet18_weights, "", "optional shared ResNet18 state-dict .bin");
DEFINE_string(mobilenetv2_weights, "",
              "optional shared MobileNetV2 state-dict .bin");

namespace {
void WriteFloats(const std::filesystem::path &path,
                 const std::shared_ptr<Tensor> &tensor) {
  auto cpu = tensor->To(Device());
  std::ofstream ofs(path, std::ios::binary);
  ofs.write(static_cast<const char *>(cpu.DataPtr()), cpu.SizeInBytes());
}

void Configure(std::shared_ptr<nn::Module> &model) {
  model->Eval();
  for (const auto &p : model->Parameters()) {
    p->Fill(0.01f);
  }
  // Match the PyTorch reference: BN affine parameters are identity. Names
  // follow nn.BatchNorm2d's "weight"/"bias" children (including the 1x1
  // projection shortcuts, registered as "shortcut.1").
  for (const auto &[name, param] : model->NamedParameters()) {
    if (name.find("bn") != std::string::npos ||
        name.find("shortcut.1.") != std::string::npos) {
      if (name.size() >= 7 &&
          name.compare(name.size() - 7, 7, ".weight") == 0) {
        param->Fill(1.0f);
      } else if (name.size() >= 5 &&
                 name.compare(name.size() - 5, 5, ".bias") == 0) {
        param->Fill(0.0f);
      }
    }
  }
  // BatchNorm2d buffers are running mean / running var. buffers_ is an
  // unordered_map, so identify them by name instead of by position.
  for (const auto &[name, buffer] : model->NamedBuffers()) {
    if (name.ends_with("running_mean")) {
      buffer->Fill(0.0f);
    } else if (name.ends_with("running_var")) {
      buffer->Fill(1.0f);
    } else {
      LOG(FATAL) << "Unexpected buffer: " << name;
    }
  }
}

std::shared_ptr<Tensor> MakeInput(const Device &device) {
  std::vector<float> data(2 * 3 * 32 * 32);
  for (size_t i = 0; i < data.size(); ++i) {
    const uint64_t hash = (i * 2654435761ULL) & 0xFFFFFF;
    data[i] = (static_cast<float>(hash) / 16777215.0f - 0.5f) * 0.2f;
  }
  auto tensor =
      std::make_shared<Tensor>(data.data(), std::vector<int64_t>{2, 3, 32, 32},
                               DataType::kFLOAT32, device);
  tensor->RequiresGrad();
  return tensor;
}

std::shared_ptr<Tensor> SumToScalar(std::shared_ptr<Tensor> t) {
  while (t->Dims().size() > 1) {
    t = t->Sum(0);
  }
  if (t->Dims().size() == 1) {
    t = t->Sum(0);
  }
  if (t->Dims().size() == 1) {
    t = t->Squeeze(0);
  }
  return t;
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

  for (const std::string name : {"resnet18", "mobilenetv2"}) {
    std::shared_ptr<nn::Module> model =
        name == "resnet18" ? std::shared_ptr<nn::Module>(
                                 std::make_shared<nn::ResNet18>(10, device))
                           : std::shared_ptr<nn::Module>(
                                 std::make_shared<nn::MobileNetV2>(10, device));
    model->To(device);
    const std::string &weights =
        name == "resnet18" ? FLAGS_resnet18_weights : FLAGS_mobilenetv2_weights;
    if (weights.empty()) {
      Configure(model);
    } else {
      model->LoadStateDict(Checkpoint::LoadStateDictFile(weights));
      model->Eval();
    }

    auto x = MakeInput(device);
    auto y = model->Forward({x})[0];
    auto loss = SumToScalar(y->Mul(y));
    loss->Backward();

    WriteFloats(
        std::filesystem::path(FLAGS_output_dir) / (name + "_logits.bin"), y);
    WriteFloats(std::filesystem::path(FLAGS_output_dir) / (name + "_loss.bin"),
                loss);
    WriteFloats(
        std::filesystem::path(FLAGS_output_dir) / (name + "_input_grad.bin"),
        x->grad());

    std::ofstream names(std::filesystem::path(FLAGS_output_dir) /
                        (name + "_param_names.txt"));
    std::ofstream grads(
        std::filesystem::path(FLAGS_output_dir) / (name + "_param_grads.bin"),
        std::ios::binary);
    for (const auto &[key, param] : model->NamedParameters()) {
      names << key << "\n";
      auto grad = param->grad();
      if (!grad) {
        LOG(FATAL) << "missing gradient for " << key;
      }
      WriteFloats(std::filesystem::path(FLAGS_output_dir) / "tmp_grad.bin",
                  grad);
      std::ifstream tmp(
          std::filesystem::path(FLAGS_output_dir) / "tmp_grad.bin",
          std::ios::binary);
      grads << tmp.rdbuf();
    }
    LOG(INFO) << "exported " << name;
  }
  std::filesystem::remove(std::filesystem::path(FLAGS_output_dir) /
                          "tmp_grad.bin");
  return 0;
}
