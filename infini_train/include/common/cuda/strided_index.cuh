#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "glog/logging.h"

namespace infini_train::common::cuda {

// 跨步布局描述（Stride Meta）：只描述"如何把线性下标映射成存储偏移"。
//
// 设计要点：
// 1. POD，按值传入 __global__ 函数，元数据落在 Kernel 参数内存（常量缓存）里，
//    避免每次调用都 cudaMalloc + cudaMemcpy + cudaFree 上传 strides；
// 2. 按张量真实秩右对齐，不足的前导维填 shape=1 / stride=0，因此调用方无需
//    关心各算子自己对广播维度的补齐规则；
// 3. 与 Tensor 的 StorageOffset 解耦：DataPtr() 已经包含 offset，下标从 0
// 开始。
inline constexpr int kMaxStridedDims = 8;

struct StridedMeta {
  int ndim = 0;
  int64_t shape[kMaxStridedDims] = {};
  int64_t strides[kMaxStridedDims] = {};
};

// host 侧构造。dims/strides 必须等长且秩不超过 kMaxStridedDims。
inline StridedMeta MakeStridedMeta(const std::vector<int64_t> &dims,
                                   const std::vector<int64_t> &strides) {
  CHECK_EQ(dims.size(), strides.size())
      << "StridedMeta rank mismatch: dims(" << dims.size() << ") strides("
      << strides.size() << ")";
  const int ndim = static_cast<int>(dims.size());
  CHECK_LE(ndim, kMaxStridedDims)
      << "Strided ndim exceeds kMaxStridedDims (" << kMaxStridedDims << ")";
  StridedMeta meta;
  meta.ndim = ndim;
  for (int d = 0; d < kMaxStridedDims; ++d) {
    const bool valid = d < ndim;
    meta.shape[d] = valid ? dims[d] : 1;
    meta.strides[d] = valid ? strides[d] : 0;
  }
  return meta;
}

// host 侧构造：以 out_dims 为迭代空间，把 dims 右对齐后按连续布局补 strides。
// 用于"输出连续、输入需要广播"的场景（如 elementwise 的广播路径）。
inline StridedMeta MakeContiguousStridedMeta(
    const std::vector<int64_t> &dims, const std::vector<int64_t> &out_dims) {
  const int ndim = static_cast<int>(out_dims.size());
  CHECK_LE(ndim, kMaxStridedDims)
      << "Strided ndim exceeds kMaxStridedDims (" << kMaxStridedDims << ")";
  CHECK_LE(dims.size(), out_dims.size())
      << "StridedMeta: input rank exceeds output rank";

  std::vector<int64_t> padded(ndim, 1);
  std::copy_backward(dims.begin(), dims.end(), padded.end());

  std::vector<int64_t> strides(ndim, 0);
  int64_t acc = 1;
  for (int d = ndim - 1; d >= 0; --d) {
    strides[d] = acc;
    acc *= padded[d];
  }

  StridedMeta meta;
  meta.ndim = ndim;
  for (int d = 0; d < kMaxStridedDims; ++d) {
    const bool valid = d < ndim;
    meta.shape[d] = valid ? padded[d] : 1;
    meta.strides[d] = valid ? strides[d] : 0;
  }
  return meta;
}

// 线性下标 -> 存储偏移：从最内维向外逐维取模/整除。
__device__ inline int64_t StridedOffset(int64_t linear,
                                        const StridedMeta &meta) {
  int64_t offset = 0;
  for (int d = meta.ndim - 1; d >= 0; --d) {
    offset += (linear % meta.shape[d]) * meta.strides[d];
    linear /= meta.shape[d];
  }
  return offset;
}

}  // namespace infini_train::common::cuda
