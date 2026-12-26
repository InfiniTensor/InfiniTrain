#pragma once

#include <cstddef>
#include <string>

namespace infini_train {

class Tensor;
enum class StrideFallbackReason;

namespace detail {

// Live and retired worker buckets still included in snapshots.
size_t StrideFeedbackBucketCount();

void RecordStrideEvent(const std::string &op, const Tensor &tensor,
                       StrideFallbackReason reason, size_t bytes = 0,
                       unsigned arg_index = 0,
                       bool is_materialization_kernel = false);

void RecordKernelStrideFallback(const std::string &op, const Tensor &tensor,
                                StrideFallbackReason reason, size_t bytes,
                                unsigned arg_index);

}  // namespace detail
}  // namespace infini_train
