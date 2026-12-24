#include "infini_train/include/stride_feedback.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
namespace {
thread_local bool enabled = false;
thread_local bool forced = false;
thread_local std::vector<StrideRecord> records;
}  // namespace
void StrideFeedback::Enable(bool value) { enabled = value; }
bool StrideFeedback::Enabled() { return enabled; }
void StrideFeedback::ForceContiguous(bool value) { forced = value; }
bool StrideFeedback::Forced() { return forced; }
void StrideFeedback::Reset() { records.clear(); }
std::vector<StrideRecord> StrideFeedback::Snapshot() { return records; }
void StrideFeedback::Record(std::string_view op, size_t input,
                            const Tensor &tensor, StridePath path,
                            std::string_view reason) {
  if (!enabled) return;
  const auto device = tensor.GetDevice().ToString();
  const auto bytes =
      path == StridePath::kMaterialized ? tensor.SizeInBytes() : 0;
  for (auto &record : records) {
    if (record.op == op && record.path == path && record.input == input &&
        record.reason == reason && record.device == device &&
        record.offset == tensor.StorageOffset() &&
        record.sizes == tensor.Dims() && record.strides == tensor.Strides()) {
      ++record.calls;
      record.copied_bytes += bytes;
      return;
    }
  }
  records.push_back({std::string(op), input, path, std::string(reason), device,
                     tensor.Dims(), tensor.Strides(), tensor.StorageOffset(), 1,
                     bytes});
}
}  // namespace infini_train
