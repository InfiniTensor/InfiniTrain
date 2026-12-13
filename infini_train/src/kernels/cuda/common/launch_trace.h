#pragma once

namespace infini_train::kernels::cuda {
enum class CastPath { kNone, kGeneric, kSmallDense };
inline thread_local CastPath last_cast = CastPath::kNone;
}  // namespace infini_train::kernels::cuda
