#pragma once

#include <cstddef>

namespace infini_train::kernels::cuda {
enum class CastPath { kNone, kGeneric, kSmallDense };
inline thread_local CastPath last_cast = CastPath::kNone;
struct FillLaunch {
  int blocks;
  int threads;
  bool strided;
};
inline thread_local FillLaunch last_fill{};
inline thread_local int last_gemm_group_size = 0;
#ifdef USE_CUDA
size_t ProbeCrossEntropyOffset(int row, int classes);
#endif
}  // namespace infini_train::kernels::cuda
