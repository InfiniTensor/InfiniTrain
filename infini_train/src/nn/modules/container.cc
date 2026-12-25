#include "infini_train/include/nn/modules/container.h"

#include <memory>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/tensor.h"

namespace infini_train::nn {
Flatten::Flatten(int64_t start_dim, int64_t end_dim)
    : CloneableModule(kType), start_dim_(start_dim), end_dim_(end_dim) {}

std::vector<std::shared_ptr<Tensor>> Flatten::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors.front();
  const auto rank = static_cast<int64_t>(input->Dims().size());
  const auto start = start_dim_ < 0 ? start_dim_ + rank : start_dim_;
  const auto end = end_dim_ < 0 ? end_dim_ + rank : end_dim_;
  CHECK(0 <= start && start <= end && end < rank)
      << "Invalid Flatten dimension range";
  return {input->Flatten(start, end)};
}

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
  auto outputs = input_tensors;
  for (int idx = 0; idx < modules_.size(); ++idx) {
    outputs = (*modules_[std::to_string(idx)])(outputs);
  }
  return outputs;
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
