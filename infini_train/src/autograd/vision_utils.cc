#include "infini_train/include/autograd/vision_utils.h"

#include <memory>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
std::shared_ptr<Tensor> EnsureContiguousNCHW(
    const std::shared_ptr<Tensor> &tensor, const char *op_name) {
  CHECK_NOTNULL(tensor);
  CHECK_EQ(tensor->Dims().size(), 4)
      << op_name
      << " expects a 4D NCHW tensor, got ndim=" << tensor->Dims().size();
  if (!tensor->IsContiguous()) {
    return tensor->Contiguous();
  }
  return tensor;
}
}  // namespace infini_train::autograd
