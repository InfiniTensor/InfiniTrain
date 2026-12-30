#pragma once

// Persist only the selection among backend-generated candidates. No
// descriptors, pointers, timings, or user-supplied algorithm parameters enter
// the cache.
#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <vector>

#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"

#include <cublasLt.h>
#include <cudnn.h>

namespace infini_train::kernels::cuda {
namespace {

// Keys start with 0 for Lt and 1 for cuDNN, followed by geometry and dtypes.
// The CUDA backend creates a separate descriptor cache per thread and GPU.
using TuningKey = std::array<int64_t, 13>;
struct Selection {
  int64_t rank = -1;
  int64_t workspace = -1;
  bool wide = false;  // FP32 filter gradient instead of low precision
};
using Selections = std::map<TuningKey, Selection>;
Selections &VisionTuning(int device) {
  thread_local std::map<int, Selections> devices;
  return devices[device];
}

std::vector<int64_t> TuningSignature(int device) {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  int runtime = 0, driver = 0;
  CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
  CUDA_CHECK(cudaDriverGetVersion(&driver));
  // Bump the schema when changing the candidate enumeration.
  return {1,
          prop.major,
          prop.minor,
          prop.multiProcessorCount,
          driver,
          runtime,
          int64_t(cublasLtGetVersion()),
          int64_t(cudnnGetVersion())};
}

std::vector<int64_t> ExportVisionTuning(int device) {
  auto data = TuningSignature(device);
  for (const auto &[key, pick] : VisionTuning(device)) {
    if (pick.rank < 0) continue;
    data.insert(data.end(), key.begin(), key.end());
    data.insert(data.end(), {pick.rank, pick.workspace, pick.wide});
  }
  return data;
}

bool ImportVisionTuning(int device, std::vector<int64_t> data) {
  const auto signature = TuningSignature(device);
  constexpr size_t fields = TuningKey{}.size() + 3;
  if (data.size() <= signature.size() ||
      (data.size() - signature.size()) % fields ||
      !std::equal(signature.begin(), signature.end(), data.begin())) {
    LOG(WARNING) << "Incompatible CUDA tuning data";
    return false;
  }
  Selections pending;
  for (size_t i = signature.size(); i < data.size(); i += fields) {
    TuningKey key{};
    std::copy_n(data.data() + i, key.size(), key.begin());
    const int64_t *record = data.data() + i + key.size();
    if ((key[0] != 0 && key[0] != 1) || record[0] < 0 || record[0] >= 32 ||
        record[1] < 0 || (record[2] != 0 && record[2] != 1) ||
        pending.count(key))
      return false;
    pending[key] = {record[0], record[1], record[2] != 0};
  }
  auto &cache = VisionTuning(device);
  for (const auto &[key, selection] : pending) cache[key] = selection;
  return true;
}
}  // namespace
}  // namespace infini_train::kernels::cuda
