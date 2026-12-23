#pragma once
#include <cstddef>
#include <memory>

namespace infini_train {
class Tensor;
namespace nn {
class Module;
}
}  // namespace infini_train

namespace cifar10 {
class LocalGroup;

// Only the CIFAR graph path uses persistent grad views. A single rank keeps
// ordinary autograd behavior. The reducer must outlive all captured graphs.
class GraphDDP {
 public:
  GraphDDP(const std::shared_ptr<infini_train::nn::Module> &model,
           LocalGroup &group, size_t bucket_bytes);
  ~GraphDDP();
  GraphDDP(const GraphDDP &) = delete;
  GraphDDP &operator=(const GraphDDP &) = delete;

  void Broadcast() const;
  void Backward(const std::shared_ptr<infini_train::Tensor> &loss,
                const std::shared_ptr<infini_train::Tensor> &upstream,
                int local_count, int total_count);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace cifar10
