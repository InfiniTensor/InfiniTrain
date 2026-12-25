#include "infini_train/include/nn/modules/container.h"

#include <memory>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "glog/logging.h"

namespace infini_train::nn {
Sequential::Sequential() : CloneableModule(kType) {}

Sequential::Sequential(std::vector<std::shared_ptr<Module>> &&layers)
    : CloneableModule(kType) {
  layer_keys_.reserve(layers.size());
  int idx = 0;
  for (auto &layer : layers) {
    std::string key = std::to_string(idx);
    layer_keys_.push_back(key);
    modules_[key] = std::move(layer);
    ++idx;
  }
}

void Sequential::AddModule(const std::string &name,
                           std::shared_ptr<Module> module) {
  CHECK(!name.empty()) << "Sequential::AddModule name must not be empty";
  if (!modules_.contains(name)) {
    layer_keys_.push_back(name);
  }
  modules_[name] = std::move(module);
}

std::vector<std::shared_ptr<Tensor>> Sequential::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  std::vector<std::shared_ptr<Tensor>> x = input_tensors;
  for (const auto &key : layer_keys_) {
    x = (*modules_.at(key))(x);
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
    const std::vector<std::shared_ptr<Tensor>> &) {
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
    const std::vector<std::shared_ptr<Tensor>> &) {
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
