#pragma once

// Keep ordinary CPU and GPU builds free of both annotation and
// string-formatting costs.
#ifdef INFINI_USE_NVTX
#include <nvtx3/nvtx3.hpp>

namespace infini_train::profiling {
struct TrainingDomain {
  static constexpr char const *name = "InfiniTrain";
};
}  // namespace infini_train::profiling

#define INFINI_TRACE_RANGE(name)                                  \
  nvtx3::scoped_range_in<infini_train::profiling::TrainingDomain> \
      trace_range {                                               \
    name                                                          \
  }
#else
#define INFINI_TRACE_RANGE(name) ((void)0)
#endif
