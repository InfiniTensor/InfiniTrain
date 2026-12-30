#pragma once

#include <cstddef>

namespace infini_train::core::cuda {

// Call after the last BLAS user has finished, before CUDA shutdown. This
// invalidates the caller's borrowed handles on released devices. A device
// with handles still reserved by another thread is skipped. The function
// returns the number of destroyed handles and is safe to call again.
std::size_t ReleaseIdleBlasHandles();

}  // namespace infini_train::core::cuda
