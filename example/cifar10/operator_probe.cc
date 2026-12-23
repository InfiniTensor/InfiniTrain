#include "example/cifar10/operator_probe.h"

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gflags/gflags.h"

#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/vision.h"
#include "infini_train/include/tensor.h"
DEFINE_string(op, "conv",
              "operator probe: conv, bn, relu, relu6, maxpool, avgpool");
DEFINE_int32(kernel, 3, "operator probe kernel width");
DEFINE_int32(stride, 1, "operator probe stride");
DEFINE_int32(padding, 0, "operator probe padding");
DEFINE_int32(groups, 1, "operator probe convolution groups");
DEFINE_bool(training, true, "operator probe BN mode");
namespace cifar10 {
void ProbeOperator(const std::string &input, const std::string &output,
                   infini_train::Device device) {
  using namespace infini_train;
  using namespace nn;
  auto state = Checkpoint::LoadStateDictFile(input);
  auto x = std::make_shared<Tensor>(state.at("x")->To(device))->RequiresGrad();
  auto dy = std::make_shared<Tensor>(state.at("dy")->To(device));
  std::shared_ptr<Module> op;
  if (FLAGS_op == "conv")
    op = std::make_shared<Conv2d>(
        x->Dims().at(1), state.at("weight")->Dims().at(0), FLAGS_kernel,
        FLAGS_stride, FLAGS_padding, FLAGS_groups, state.contains("bias"));
  else if (FLAGS_op == "bn")
    op = std::make_shared<BatchNorm2d>(x->Dims().at(1));
  else if (FLAGS_op == "relu" || FLAGS_op == "relu6")
    op = std::make_shared<ReLU>(FLAGS_op == "relu6");
  else if (FLAGS_op == "maxpool")
    op = std::make_shared<MaxPool2d>(FLAGS_kernel, FLAGS_stride, FLAGS_padding);
  else if (FLAGS_op == "avgpool")
    op = std::make_shared<AdaptiveAvgPool2d>();
  else
    throw std::invalid_argument("unknown operator");
  op->To(device);
  auto initial = op->StateDict();
  for (auto &[name, t] : initial) t = state.at(name);
  op->LoadStateDict(initial);
  op->Train(FLAGS_training);
  auto y = (*op)({x})[0];
  y->Backward(dy);
  auto out = op->StateDict();
  out["y"] = y;
  out["dx"] = x->grad();
  for (auto &[name, p] : op->NamedParameters()) out["grad." + name] = p->grad();
  Checkpoint::SaveStateDictFile(output, out);
}
}  // namespace cifar10
