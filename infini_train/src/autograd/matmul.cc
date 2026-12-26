#include "infini_train/include/autograd/matmul.h"

#include <limits.h>

#include <algorithm>
#include <cstdlib>
#include <optional>
#include <ostream>
#include <string_view>
#include <unordered_map>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::autograd {
namespace {
using kernels::GemmParams;
using kernels::GemmTranspose;
struct Matrix {
  GemmTranspose trans;
  int leading;
};
// GEMM interprets row-major storage as column-major with reversed operands.
std::optional<Matrix> MatrixLayout(const Tensor &t) {
  const auto &s = t.Strides();
  auto i = s.size() - 2;
  if (s[i + 1] == 1 && s[i] >= t.Dims()[i + 1] && s[i] <= INT_MAX)
    return Matrix{GemmTranspose::kNoTranspose, static_cast<int>(s[i])};
  if (s[i] == 1 && s[i + 1] >= t.Dims()[i] && s[i + 1] <= INT_MAX)
    return Matrix{GemmTranspose::kTranspose, static_cast<int>(s[i + 1])};
  return std::nullopt;
}
size_t BatchOffset(const Tensor &t, size_t batch) {
  size_t offset = 0;
  for (int i = static_cast<int>(t.Dims().size()) - 3; i >= 0; --i) {
    offset += (batch % t.Dims()[i]) * t.Strides()[i];
    batch /= t.Dims()[i];
  }
  return offset;
}

// One strided call processes 'count' matrices. 'output_step' counts matrices,
// while the two input strides are measured in elements.
struct BatchGroup {
  int64_t count = 1;
  int64_t output_step = 1;
  int64_t left_stride = 0;
  int64_t right_stride = 0;
};

bool ExtendsBatch(int64_t stride, int64_t count, int64_t step) {
  // Compare stride == count * step without overflowing the product.
  return stride % count == 0 && stride / count == step;
}

BatchGroup SelectBatchGroup(const Tensor &left, const Tensor &right) {
  const auto &sizes = left.Dims();
  const auto &lhs = left.Strides();
  const auto &rhs = right.Strides();
  BatchGroup best;
  int64_t inner = 1;
  // Consider each possible innermost batch axis. Interleaved heads can
  // batch over the outer sequences even if consecutive heads have gaps.
  for (int last = static_cast<int>(sizes.size()) - 3; last >= 0; --last) {
    if (sizes[last] == 1) continue;
    int64_t count = 1;
    for (int first = last; first >= 0; --first) {
      if (sizes[first] == 1) continue;
      if (sizes[first] > INT_MAX / count ||
          !ExtendsBatch(lhs[first], count, lhs[last]) ||
          !ExtendsBatch(rhs[first], count, rhs[last])) {
        break;
      }
      count *= sizes[first];
      if (count > best.count) best = {count, inner, lhs[last], rhs[last]};
    }
    inner *= sizes[last];
  }
  return best;
}

std::shared_ptr<Tensor> StridedGemm(const std::shared_ptr<Tensor> &a,
                                    const std::shared_ptr<Tensor> &b,
                                    bool backward = false) {
  static const bool pack_gemm = [] {
    const char *value = std::getenv("INFINITRAIN_PACK_GEMM");
    return value && std::string_view(value) == "1";
  }();
  if (pack_gemm) return nullptr;
  if (a->IsContiguous() && b->IsContiguous()) return nullptr;
  const auto device = a->GetDevice();
  // The MACA BF16 transposed/batched route produces a different loss trajectory
  // from the packed forward and backward GEMMs. Preserve the backend contract.
  if (device.type() == Device::DeviceType::kPrivateUse1 &&
      a->Dtype() == DataType::kBFLOAT16 &&
      Dispatcher::Instance().HasKernel({device.type(), "CopyStrided"})) {
    layout::Report("Matmul", a->IsContiguous() ? *b : *a,
                   "pack: preserve MACA BF16 GEMM numerics");
    return nullptr;
  }
  if (b->GetDevice() != device || a->Dtype() != b->Dtype() ||
      !Dispatcher::Instance().HasKernel({device.type(), "Gemm"}))
    return nullptr;
  const auto &x = a->Dims(), &y = b->Dims();
  if (x.size() < 2 || x.size() != y.size() || !a->NumElements() ||
      !b->NumElements())
    return nullptr;
  const auto rank = x.size();
  const auto m = x[rank - 2], k = x.back(), n = y.back();
  if (m > INT_MAX || n > INT_MAX || k > INT_MAX || k != y[rank - 2] ||
      !std::equal(x.begin(), x.end() - 2, y.begin()))
    return nullptr;
  auto la = MatrixLayout(*a), lb = MatrixLayout(*b);
  if (!la || !lb) return nullptr;
  auto dims = x;
  dims.back() = n;
  auto output_dtype = backward && a->Dtype() == DataType::kBFLOAT16
                          ? DataType::kFLOAT32
                          : a->Dtype();
  auto out = std::make_shared<Tensor>(dims, output_dtype, device);
  const int64_t batch = a->NumElements() / m / k;
  const auto group = SelectBatchGroup(*a, *b);
  const auto step = group.output_step;
  const bool batched = group.count > 1;
  auto width = kDataTypeToSize.at(a->Dtype());
  layout::Report("Matmul", !a->IsContiguous() ? *a : *b, "direct strided GEMM");
  for (int64_t call = 0; call < batch / group.count; ++call) {
    const int64_t start = (call / step) * step * group.count + call % step;
    GemmParams params{.trans_a = lb->trans,
                      .trans_b = la->trans,
                      .m = static_cast<int>(n),
                      .n = static_cast<int>(m),
                      .k = static_cast<int>(k),
                      .A = static_cast<const char *>(b->DataPtr()) +
                           BatchOffset(*b, start) * width,
                      .lda = lb->leading,
                      .B = static_cast<const char *>(a->DataPtr()) +
                           BatchOffset(*a, start) * width,
                      .ldb = la->leading,
                      .C = static_cast<char *>(out->DataPtr()) +
                           start * m * n * kDataTypeToSize.at(output_dtype),
                      .ldc = static_cast<int>(n),
                      .batch_count = static_cast<int>(group.count),
                      .stride_a = batched ? group.right_stride : 0,
                      .stride_b = batched ? group.left_stride : 0,
                      .stride_c = batched ? step * m * n : 0,
                      .input_dtype = a->Dtype(),
                      .output_dtype = output_dtype};
    Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device, params);
  }
  return out;
}
}  // namespace

std::vector<std::shared_ptr<Tensor>> Matmul::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &input1 = input_tensors[0];
  const auto &input2 = input_tensors[1];

  if (auto out = StridedGemm(input1, input2)) return {out};
  auto device = input1->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MatmulForward"}, input1, input2)};
}

void Matmul::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &input1 = input_tensors[0];
  const auto &input2 = input_tensors[1];
  const auto &output = output_tensors[0];

  // grad_input1 = grad_output @ input2^T, so input2 is needed
  // grad_input2 = grad_output^T @ input1, so input1 is needed
  bool need_grad_input1 =
      ctx_.needs_input_grad().size() > 0 && ctx_.needs_input_grad()[0];
  bool need_grad_input2 =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];

  ctx_.SaveForBackward({need_grad_input2 ? input1 : nullptr,
                        need_grad_input1 ? input2 : nullptr});
  input1_dims_ = input1->Dims();
  input2_dims_ = input2->Dims();
  out_features_ = output->Dims()[0];
}

std::vector<std::shared_ptr<Tensor>> Matmul::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  const auto &input1 = saved_tensors[0];
  const auto &input2 = saved_tensors[1];
  CHECK_EQ(grad_outputs.size(), 1);
  auto grad_output = grad_outputs[0];

  CHECK(!ctx_.needs_input_grad().empty())
      << "needs_input_grad not populated in Matmul::Backward";
  bool need_grad_input1 =
      ctx_.needs_input_grad().size() > 0 && ctx_.needs_input_grad()[0];
  bool need_grad_input2 =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];

  auto device = grad_output->GetDevice().type();
  // Both backend GEMMs cast the output gradient to their operand dtype. Do
  // that once while the stride information is available, before dispatch.
  auto operand = input1 ? input1 : input2;
  if (operand && operand->Dtype() == DataType::kBFLOAT16 &&
      grad_output->Dtype() == DataType::kFLOAT32 &&
      (!grad_output->IsContiguous() || (input2 && !input2->IsContiguous())) &&
      Dispatcher::Instance().HasKernel({device, "CastStrided"})) {
    grad_output = std::make_shared<Tensor>(grad_output->To(operand->Dtype()));
  }

  std::shared_ptr<Tensor> grad_input = nullptr;
  std::shared_ptr<Tensor> grad_other = nullptr;

  if (need_grad_input1) {
    CHECK(input2 != nullptr) << "input2 not saved but need_grad_input1 is true";
    if (!input2->IsContiguous() || !grad_output->IsContiguous())
      grad_input =
          StridedGemm(grad_output, layout::Transpose(*input2, -2, -1), true);
    if (!grad_input)
      grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device, "MatmulBackwardInput"}, input2, grad_output, input1_dims_);
  }
  if (need_grad_input2) {
    CHECK(input1 != nullptr) << "input1 not saved but need_grad_input2 is true";
    if (!input1->IsContiguous() || !grad_output->IsContiguous())
      grad_other =
          StridedGemm(layout::Transpose(*input1, -2, -1), grad_output, true);
    if (!grad_other)
      grad_other = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device, "MatmulBackwardOther"}, input1, grad_output, input2_dims_);
  }

  return {grad_input, grad_other};
}
}  // namespace infini_train::autograd
