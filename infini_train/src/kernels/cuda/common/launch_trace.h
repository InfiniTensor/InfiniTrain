#pragma once

#include <cstddef>

namespace infini_train::kernels::cuda {
enum class CastPath { kNone, kGeneric, kSmallDense };
inline thread_local CastPath last_cast = CastPath::kNone;
#ifdef USE_CUDA
size_t ProbeCrossEntropyOffset(int row, int classes);
#endif
}  // namespace infini_train::kernels::cuda
