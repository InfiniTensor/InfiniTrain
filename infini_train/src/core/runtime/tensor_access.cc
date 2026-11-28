#include "infini_train/include/core/runtime/tensor_access.h"

#ifndef USE_CUDA
#include <string_view>

#include "infini_train/include/tensor.h"

namespace infini_train {

// Only CUDA registers asynchronous storage uses. The CUDA implementation
// lives in cuda/cuda_tensor_access.cc and is excluded from CPU-only builds.
struct core::TensorAccessGuard::State {};

core::TensorAccessGuard::TensorAccessGuard(std::string_view operation)
    : operation_(operation) {}

core::TensorAccessGuard::~TensorAccessGuard() = default;
void core::TensorAccessGuard::Add(const Tensor &, TensorAccessMode, Stream *) {}
void core::TensorAccessGuard::Begin() {}
void core::TensorAccessGuard::Finish() {}
void core::TensorAccessGuard::RecordAllocation(TensorBuffer &) {}

void TensorBuffer::RecordStream(core::Stream *) {}
bool Tensor::CanReuseAsCudaGradient() const { return false; }

}  // namespace infini_train
#endif
