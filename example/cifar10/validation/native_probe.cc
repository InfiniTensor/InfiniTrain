#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/vision.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/models.h"

namespace {
using infini_train::Checkpoint;
using infini_train::DataType;
using infini_train::Device;
using infini_train::LRScheduler;
using infini_train::Tensor;
using infini_train::TrainerState;
using infini_train::optimizers::SGD;
namespace nn = infini_train::nn;
namespace fs = std::filesystem;
using Ptr = std::shared_ptr<Tensor>;
using State = std::unordered_map<std::string, Ptr>;

class Probe : public nn::Module {
 public:
  Probe(bool projection, bool trace_bn)
      : projection_(projection), trace_bn_(trace_bn) {
    if (projection) {
      AddConv("block.conv1", 3, 4, 3, 2, 1);
      AddBN("block.bn1", 4);
      AddConv("block.conv2", 4, 4, 3, 1, 1);
      AddBN("block.bn2", 4);
      AddConv("block.downsample.0", 3, 4, 1, 2, 0);
      AddBN("block.downsample.1", 4);
    } else {
      AddConv("block.conv.0.0", 3, 6, 1, 1, 0);
      AddBN("block.conv.0.1", 6);
      AddConv("block.conv.1.0", 6, 6, 3, 1, 1, 6);
      AddBN("block.conv.1.1", 6);
      AddConv("block.conv.2", 6, 3, 1, 1, 0);
      AddBN("block.conv.3", 3);
    }
    modules_["act"] =
        projection ? std::shared_ptr<nn::Module>(std::make_shared<nn::ReLU>())
                   : std::shared_ptr<nn::Module>(std::make_shared<nn::ReLU6>());
    modules_["pool"] = std::make_shared<nn::AdaptiveAvgPool2d>(1);
    modules_["head"] = std::make_shared<nn::Linear>(projection ? 4 : 3, 5);
  }

  std::vector<Ptr> Forward(const std::vector<Ptr> &inputs) override {
    activations.clear();
    const auto &x = inputs.at(0);
    Ptr result;
    if (projection_) {
      auto main = Call("act", Call("block.bn1", Call("block.conv1", x)));
      main = Call("block.bn2", Call("block.conv2", main));
      auto skip = Call("block.downsample.1", Call("block.downsample.0", x));
      result = Call("act", main->Add(skip));
    } else {
      auto main =
          Call("act", Call("block.conv.0.1", Call("block.conv.0.0", x)));
      main = Call("act", Call("block.conv.1.1", Call("block.conv.1.0", main)));
      result = Call("block.conv.3", Call("block.conv.2", main))->Add(x);
    }
    return {Call("head", Call("pool", result)->Flatten(1))};
  }

  State activations;
  State bn_trace;

 private:
  void AddConv(const std::string &name, int cin, int cout, int kernel,
               int stride, int padding, int groups = 1) {
    modules_[name] = std::make_shared<nn::Conv2d>(cin, cout, kernel, stride,
                                                  padding, groups, false);
  }
  void AddBN(const std::string &name, int channels) {
    modules_[name] = std::make_shared<nn::BatchNorm2d>(channels);
  }
  Ptr Call(const std::string &name, const Ptr &x) {
    const auto &layer = modules_.at(name);
    Ptr y;
    if (trace_bn_ && name == "block.conv.0.1" && IsTraining()) {
      // The BN Function saves x, gamma, mean and invstd in this order.
      std::vector<Ptr> saved;
      infini_train::autograd::FunctionCtx::SavedTensorHooksGuard guard(
          {[&saved](const Ptr &tensor) {
             saved.push_back(tensor);
             return std::static_pointer_cast<void>(tensor);
           },
           [](const std::shared_ptr<void> &tensor) {
             return std::static_pointer_cast<Tensor>(tensor);
           }});
      y = (*layer)({x}).at(0);
      CHECK_EQ(saved.size(), 4);
      bn_trace = {{"x", saved[0]}, {"mean", saved[2]}, {"invstd", saved[3]}};
      y->grad_fn()->RegisterBackwardPreHook(
          [this](infini_train::autograd::Function *,
                 const std::vector<Ptr> &dy) { bn_trace["dy"] = dy.at(0); });
    } else {
      y = (*layer)({x}).at(0);
    }
    if (name != "act" && name != "pool") {
      activations.emplace("activation." + name, y);
    }
    return y;
  }
  bool projection_;
  bool trace_bn_;
};

Ptr ScalarTensor(float value) {
  auto scalar =
      std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32);
  scalar->Fill(value);
  return scalar;
}

State Snapshot(const Probe &model, const SGD &optimizer) {
  State state;
  for (const auto &[key, tensor] : model.StateDict()) {
    state["state." + key] = tensor;
  }
  for (const auto &[key, tensor] : optimizer.StateDict()) {
    std::string prefix(infini_train::optimizers::kSGDMomentumPrefix);
    CHECK(key.starts_with(prefix)) << key;
    state["momentum." + key.substr(prefix.size())] = tensor;
  }
  state["next_lr"] = ScalarTensor(optimizer.learning_rate());
  return state;
}

void TrainBatch(nn::Module &model, const State &batch, Device device,
                SGD &optimizer, State &result) {
  auto x =
      std::make_shared<Tensor>(batch.at("image")->To(device))->RequiresGrad();
  auto labels = std::make_shared<Tensor>(batch.at("label")->To(device));
  optimizer.ZeroGrad();
  auto logits = model({x}).at(0);
  nn::CrossEntropyLoss criterion;
  auto loss = criterion({logits, labels}).at(0);
  loss->Backward();
  result["logits"] = logits;
  result["loss"] = loss;
  CHECK(x->grad());
  result["input_grad"] = x->grad();
  for (const auto &[key, param] : model.NamedParameters()) {
    CHECK(param->grad()) << key;
    result["grad." + key] = param->grad();
  }
  optimizer.Step();
}

void FullModel(const std::string &name, const fs::path &spec, Device device,
               const fs::path &fixtures, const fs::path &output, bool layers) {
  auto model = cifar10::MakeModel(name, spec, 0);
  model->LoadStateDict(Checkpoint::LoadStateDictFile(fixtures / "initial.bin"));
  model->To(device);
  model->Train();
  SGD optimizer(model->NamedParameters(), 0.1f, 0.9f, 0.0005f);
  State result;
  if (layers) {
    for (const auto &[key, layer] : model->NamedModules()) {
      if (std::dynamic_pointer_cast<nn::Conv2d>(layer) ||
          std::dynamic_pointer_cast<nn::BatchNorm2d>(layer) ||
          std::dynamic_pointer_cast<nn::Linear>(layer)) {
        layer->RegisterForwardPostHook(
            [&result, key](nn::Module *, const std::vector<Ptr> &,
                           const std::vector<Ptr> &out) {
              result["activation." + key] = out.at(0);
            });
      }
    }
  }
  TrainBatch(*model, Checkpoint::LoadStateDictFile(fixtures / "batch.bin"),
             device, optimizer, result);
  for (const auto &[key, tensor] : model->StateDict())
    result["state." + key] = tensor;
  Checkpoint::SaveStateDictFile(output / "actual.bin", result);
}
}  // namespace

int main(int argc, char **argv) {
  if (argc != 6 && argc != 7) {
    std::cerr << "Usage: cifar10_validate projection|depthwise cpu|cuda "
                 "FIXTURES OUTPUT continuous|save|resume|trace_bn\n"
                 "       cifar10_validate resnet18|mobilenet_v2 cpu|cuda "
                 "FIXTURES OUTPUT STAGE_CSV [layers]\n";
    return 2;
  }
  google::InitGoogleLogging(argv[0]);
  nn::parallel::global::InitAllEnv(1);
  const std::string block(argv[1]), backend(argv[2]), mode(argv[5]);
  CHECK(backend == "cpu" || backend == "cuda");
  const fs::path fixtures(argv[3]), output(argv[4]);
  fs::create_directories(output);
  const Device device =
      backend == "cpu" ? Device() : Device(Device::DeviceType::kCUDA, 0);
  if (block == "resnet18" || block == "mobilenet_v2") {
    CHECK(argc == 6 || std::string(argv[6]) == "layers");
    FullModel(block, mode, device, fixtures, output, argc == 7);
    return 0;
  }
  CHECK_EQ(argc, 6);
  CHECK(block == "projection" || block == "depthwise");
  const bool trace_bn = mode == "trace_bn" && block == "depthwise";
  CHECK(mode == "continuous" || mode == "save" || mode == "resume" || trace_bn);
  auto owned_model = std::make_shared<Probe>(block == "projection", trace_bn);
  auto &model = *owned_model;
  model.To(device);
  auto optimizer =
      std::make_shared<SGD>(model.NamedParameters(), 0.025f, 0.9f, 0.0005f);
  auto scheduler = LRScheduler::Create<infini_train::lr_schedulers::StepLR>(
      optimizer, 2, 0.5f);
  TrainerState state;
  if (mode == "resume") {
    Checkpoint::Load(output / "checkpoint", model, optimizer.get(), state,
                     scheduler.get());
    CHECK_EQ(state.global_step, 2);
    auto batch_size = Checkpoint::LoadStateDictFile(fixtures / "batch0.bin")
                          .at("label")
                          ->NumElements();
    auto consumed = static_cast<int64_t>(2 * batch_size);
    CHECK_EQ(state.sample_cursor, consumed);
    CHECK_EQ(state.consumed_train_samples, consumed);
    CHECK_EQ(state.rng_state, "fixed-batches-v1");
    Checkpoint::SaveStateDictFile(output / "load.bin",
                                  Snapshot(model, *optimizer));
  } else {
    model.LoadStateDict(
        Checkpoint::LoadStateDictFile(fixtures / "initial.bin"));
  }
  model.Train();
  const int end = mode == "save" ? 2 : 3;
  for (int step = static_cast<int>(state.global_step); step < end; ++step) {
    const auto batch = Checkpoint::LoadStateDictFile(
        fixtures / ("batch" + std::to_string(step) + ".bin"));
    State result;
    TrainBatch(model, batch, device, *optimizer, result);
    if (trace_bn) {
      CHECK(model.bn_trace.contains("dy"));
      model.bn_trace["dgamma"] = result.at("grad.block.conv.0.1.weight");
      Checkpoint::SaveStateDictFile(
          output / ("bn" + std::to_string(step) + ".bin"), model.bn_trace);
    }
    result.merge(model.activations);
    scheduler->Step();
    result.merge(Snapshot(model, *optimizer));
    Checkpoint::SaveStateDictFile(
        output / ("step" + std::to_string(step) + ".bin"), result);
    state.global_step = step + 1;
    state.consumed_train_samples += batch.at("image")->Dims()[0];
    state.sample_cursor = state.consumed_train_samples;
    if (step == 2) {
      model.Eval();
      auto x = std::make_shared<Tensor>(batch.at("image")->To(device));
      auto eval_logits = model({x}).at(0);
      State eval = model.activations;
      eval["logits"] = eval_logits;
      for (const auto &[key, tensor] : model.StateDict()) {
        if (key.ends_with("running_mean") || key.ends_with("running_var") ||
            key.ends_with("num_batches_tracked")) {
          eval["state." + key] = tensor;
        }
      }
      Checkpoint::SaveStateDictFile(output / "eval.bin", eval);
    }
  }
  if (mode == "save") {
    state.rng_state = "fixed-batches-v1";
    Checkpoint::SaveStateDictFile(output / "save.bin",
                                  Snapshot(model, *optimizer));
    Checkpoint::Save(output / "checkpoint", model, optimizer.get(), state,
                     scheduler.get());
  }
  return 0;
}
