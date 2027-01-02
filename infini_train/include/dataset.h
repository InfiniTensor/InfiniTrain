#pragma once

#include <cstddef>
#include <memory>
#include <utility>

namespace infini_train {
class Tensor;
}
namespace infini_train {
class Dataset {
 public:
  virtual ~Dataset() = default;

  virtual std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
  operator[](size_t idx) const = 0;
  virtual size_t Size() const = 0;

  // Whether operator[] may be called concurrently from several threads.
  // Datasets that only read immutable state and use thread-safe augmentation
  // random numbers can opt in; DataLoader then assembles batches in parallel.
  virtual bool ThreadSafeRead() const;
};
}  // namespace infini_train
