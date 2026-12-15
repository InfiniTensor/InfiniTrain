#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "infini_train/include/dataset.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::example::cifar10 {
class CIFAR10Dataset : public Dataset {
 public:
  CIFAR10Dataset(const std::string &directory, bool train, bool augment = true,
                 uint32_t seed = 42, size_t limit = 0, size_t offset = 0);
  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> operator[](
      size_t index) const override;
  size_t Size() const override;
  size_t SampleIndex(size_t index) const;
  void SetEpoch(uint32_t epoch);

 private:
  bool train_;
  bool augment_;
  uint32_t seed_;
  uint32_t epoch_ = 0;
  std::vector<uint8_t> records_;
  std::vector<size_t> indices_;
};
}  // namespace infini_train::example::cifar10
