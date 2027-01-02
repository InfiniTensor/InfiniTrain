#pragma once

#include <cstddef>

namespace infini_train::nn::lora {

// Only for constructing adapters on an otherwise untouched model, when all
// adapter tensors are about to be loaded. Avoids creating an unused base shard.
class ProjectionReuse {
 public:
  explicit ProjectionReuse(bool enabled);
  ProjectionReuse(const ProjectionReuse &) = delete;
  ProjectionReuse &operator=(const ProjectionReuse &) = delete;
  ~ProjectionReuse();
  std::size_t Count() const;

 private:
  bool enabled_;
};

}  // namespace infini_train::nn::lora
