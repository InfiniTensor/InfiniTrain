#pragma once

#include <memory>
#include <string_view>

namespace infini_train {
class Tensor;
class TensorBuffer;

namespace core {
class Stream;

enum class TensorAccessMode { kRead, kWrite, kReadWrite };

// Declare the Tensor regions accessed by a submission before handing their
// pointers to CUDA. Cross-stream conflicts raise before the submission begins.
class TensorAccessGuard {
 public:
  explicit TensorAccessGuard(std::string_view operation);
  ~TensorAccessGuard();
  TensorAccessGuard(const TensorAccessGuard &) = delete;
  TensorAccessGuard &operator=(const TensorAccessGuard &) = delete;

  void Add(const Tensor &tensor, TensorAccessMode mode,
           Stream *stream = nullptr);
  void Begin();
  void Finish();

 private:
  friend class infini_train::TensorBuffer;
  static void RecordAllocation(TensorBuffer &buffer);

  struct State;
  std::string_view operation_;
  std::unique_ptr<State> state_;
};

}  // namespace core
}  // namespace infini_train
