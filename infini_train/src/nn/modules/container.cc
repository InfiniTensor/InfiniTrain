#include "infini_train/include/nn/modules/container.h"

#include <memory>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/utils/global_module_hook_registry.h"
#include "infini_train/include/utils/precision_check_config.h"

namespace infini_train::nn {
Sequential::Sequential(std::vector<std::shared_ptr<Module>> &&layers)
    : CloneableModule(kType) {
  int idx = 0;
  for (auto &layer : layers) {
    modules_[std::to_string(idx)] = std::move(layer);
    ++idx;
  }
}

std::vector<std::shared_ptr<Tensor>> Sequential::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  auto &x = const_cast<std::vector<std::shared_ptr<Tensor>> &>(input_tensors);
  const bool allow_fusion =
      !utils::GlobalModuleHookRegistry::Instance().HasModuleBackwardHooks() &&
      utils::PrecisionCheckEnv::Instance().GetConfig().level ==
          utils::PrecisionCheckLevel::kOff;
  for (size_t idx = 0; idx < modules_.size(); ++idx) {
    auto &cur = modules_[std::to_string(idx)];
    if (allow_fusion && idx + 1 < modules_.size() &&
        cur->type() == BatchNorm2d::kType) {
      auto &next = modules_[std::to_string(idx + 1)];
      if ((next->type() == ReLU::kType || next->type() == ReLU6::kType) &&
          !cur->HasLocalHooks() && !next->HasLocalHooks()) {
        if (auto *bn = dynamic_cast<BatchNorm2d *>(cur.get())) {
          const auto act = (next->type() == ReLU::kType)
                               ? autograd::BatchNormAct::kReLU
                               : autograd::BatchNormAct::kReLU6;
          x = bn->ForwardWithAct(x, act);
          ++idx;
          continue;
        }
      }
    }
    x = (*cur)(x);
  }
  return x;
}

ModuleDict::ModuleDict(
    std::unordered_map<std::string, std::shared_ptr<Module>> modules)
    : CloneableModule(kType) {
  for (auto &[name, layer] : modules) {
    modules_[name] = std::move(layer);
  }
}

std::vector<std::shared_ptr<Tensor>> ModuleDict::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  LOG(FATAL) << "Not implemented";
}

ModuleList::ModuleList(std::vector<std::shared_ptr<Module>> &&layers)
    : CloneableModule(kType), module_list_(std::move(layers)) {
  int idx = 0;
  for (auto &layer : module_list_) {
    modules_[std::to_string(idx)] = layer;
    ++idx;
  }
}

std::vector<std::shared_ptr<Tensor>> ModuleList::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  LOG(FATAL) << "Not implemented";
}

std::vector<std::shared_ptr<Module>>::iterator ModuleList::begin() {
  return module_list_.begin();
}
std::vector<std::shared_ptr<Module>>::iterator ModuleList::end() {
  return module_list_.end();
}
std::vector<std::shared_ptr<Module>>::const_iterator ModuleList::begin() const {
  return module_list_.begin();
}
std::vector<std::shared_ptr<Module>>::const_iterator ModuleList::end() const {
  return module_list_.end();
}

std::shared_ptr<Module> &ModuleList::operator[](std::size_t idx) {
  return module_list_.at(idx);
}

}  // namespace infini_train::nn
