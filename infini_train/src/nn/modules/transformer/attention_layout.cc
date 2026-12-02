#include "infini_train/include/nn/modules/transformer/attention_layout.h"

#include <limits.h>

#include <cmath>
#include <limits>
#include <unordered_map>
#include <vector>

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::nn {
namespace {
using Ptr = std::shared_ptr<Tensor>;
using Tensors = std::vector<Ptr>;
using Shape = std::vector<int64_t>;
using kernels::GemmParams;
using kernels::GemmTranspose;

Ptr AsType(const Ptr& x, DataType type) {
  return x->Dtype() == type ? x : std::make_shared<Tensor>(x->CastValues(type));
}

// All three tensors describe [batch,heads,rows,cols] matrices with a unit
// column stride. Interleaved heads and padded rows are legal. Column-major
// BLAS evaluates the transpose of the product with operands in reverse order.
void Multiply(const Ptr& left, bool tl, const Ptr& right, bool tr,
              const Ptr& out) {
  const auto& shape = out->Dims();
  const int group = shape[0] > shape[1] ? 0 : 1;
  const int outer = 1 - group;
  const auto pointer = [&](const Ptr& x, int64_t index) {
    return static_cast<char*>(x->DataPtr()) +
           index * x->Strides()[outer] * kDataTypeToSize.at(x->Dtype());
  };
  const auto stride = [&](const Ptr& x) {
    return shape[group] == 1 ? 0LL
                             : static_cast<long long>(x->Strides()[group]);
  };
  const auto device = out->GetDevice();
  for (int64_t i = 0; i < shape[outer]; ++i) {
    GemmParams p{
        .trans_a = tr ? GemmTranspose::kTranspose : GemmTranspose::kNoTranspose,
        .trans_b = tl ? GemmTranspose::kTranspose : GemmTranspose::kNoTranspose,
        .m = static_cast<int>(shape[3]),
        .n = static_cast<int>(shape[2]),
        .k = static_cast<int>(left->Dims()[tl ? 2 : 3]),
        .A = pointer(right, i),
        .lda = static_cast<int>(right->Strides()[2]),
        .B = pointer(left, i),
        .ldb = static_cast<int>(left->Strides()[2]),
        .C = pointer(out, i),
        .ldc = static_cast<int>(out->Strides()[2]),
        .batch_count = static_cast<int>(shape[group]),
        .stride_a = stride(right),
        .stride_b = stride(left),
        .stride_c = stride(out),
        .input_dtype = left->Dtype(),
        .output_dtype = out->Dtype()};
    if (left->Dtype() == DataType::kBFLOAT16) {
      int64_t bs[] = {right->Strides()[0], left->Strides()[0],
                      out->Strides()[0]};
      int64_t hs[] = {right->Strides()[1], left->Strides()[1],
                      out->Strides()[1]};
      p.batch_count = shape[0] * shape[1];
      Dispatcher::Instance().Call<void>(
          {device.type(), "HeadBatchGemm"}, device, p, shape[1],
          static_cast<const int64_t*>(bs), static_cast<const int64_t*>(hs));
      return;
    }
    Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device, p);
  }
}

struct PackedSelfAttention : autograd::Function {
  explicit PackedSelfAttention(int64_t h)
      : Function("PackedSelfAttentionFunction"), heads(h) {}

  // x is contiguous [batch,tokens,parts*heads*width]; select one whole
  // projection without collapsing the gap between adjacent tokens.
  Ptr Heads(const Ptr& x, int parts, int index) const {
    const auto& s = x->Dims();
    int64_t width = s[2] / parts / heads;
    return x->Alias({s[0], heads, s[1], width}, {s[1] * s[2], width, s[2], 1},
                    index * heads * width);
  }

  Tensors Forward(const Tensors& inputs) override {
    auto x = inputs[0];
    const auto& mask = inputs[1];
    auto q = Heads(x, 3, 0), k = Heads(x, 3, 1), v = Heads(x, 3, 2);
    const auto& s = q->Dims();
    auto device = x->GetDevice();
    const auto t = s[2];
    auto kt = layout::Transpose(*k, 2, 3)->DenseCopy();
    auto scores =
        std::make_shared<Tensor>(Shape{s[0], heads, t, t}, x->Dtype(), device);
    Multiply(q, false, kt, false, scores);
    auto excluded =
        std::make_shared<Tensor>(Shape{1, 1, t, t}, DataType::kFLOAT32, device);
    Dispatcher::Instance().Call<void>(
        {device.type(), "AttentionMaskEqualsZero"}, device, t,
        mask->Strides()[2], mask->Strides()[3],
        static_cast<const float*>(mask->DataPtr()),
        static_cast<float*>(excluded->DataPtr()));
    auto scale = 1.f / std::sqrt(static_cast<float>(s[3]));
    auto masked =
        (scores * scale)
            ->MaskedFill(excluded, -std::numeric_limits<float>::infinity());
    auto prob = function::Softmax(masked, -1);
    auto operand = AsType(prob, x->Dtype());
    auto output = std::make_shared<Tensor>(Shape{s[0], t, heads * s[3]},
                                           x->Dtype(), device);
    Multiply(operand, false, v, false, Heads(output, 1, 0));
    ctx_.SaveForBackward({x, kt, excluded, prob, operand});
    return {output};
  }

  Tensors Backward(const Tensors& gradients) override {
    auto saved = ctx_.GetSavedTensors();
    const auto &x = saved[0], &kt = saved[1], &mask = saved[2],
               &prob = saved[3], &operand = saved[4];
    auto q = Heads(x, 3, 0), v = Heads(x, 3, 2);
    auto dy = Heads(AsType(gradients.at(0), x->Dtype())->Contiguous(), 1, 0);
    auto device = x->GetDevice();
    auto grad = std::make_shared<Tensor>(x->Dims(), DataType::kFLOAT32, device);
    auto dp =
        std::make_shared<Tensor>(prob->Dims(), DataType::kFLOAT32, device);
    Multiply(operand, true, dy, false, Heads(grad, 3, 2));
    Multiply(dy, false, v, true, dp);
    auto& dispatch = Dispatcher::Instance();
    auto ds = dispatch.Call<Ptr>({device.type(), "SoftmaxBackward"}, dp, prob,
                                 int64_t{-1});
    ds = dispatch.Call<Ptr>({device.type(), "MaskBackward"}, ds, mask);
    float scale = 1.f / std::sqrt(static_cast<float>(q->Dims()[3]));
    ds = AsType(
        dispatch.Call<Ptr>({device.type(), "MulScalarBackward"}, ds, scale),
        x->Dtype());
    Multiply(ds, false, kt, true, Heads(grad, 3, 0));
    Multiply(ds, true, q, false, Heads(grad, 3, 1));
    return {grad, nullptr};
  }
  int64_t heads;
};
}  // namespace

Ptr TryPackedSelfAttention(const Ptr& projection, const Ptr& mask,
                           int64_t heads) {
  const auto& s = projection->Dims();
  if (!mask || mask->requires_grad() || layout::LegacyViews() ||
      !projection->IsContiguous() || s.size() != 3 || heads <= 0 ||
      heads > INT_MAX || s[0] <= 0 || s[0] > INT_MAX / heads || s[1] <= 0 ||
      s[1] > INT_MAX || s[2] <= 0 || s[2] > INT_MAX || s[2] % (3 * heads) ||
      mask->GetDevice() != projection->GetDevice() ||
      mask->Dtype() != DataType::kFLOAT32 || mask->Dims().size() != 4 ||
      mask->Dims()[0] != 1 || mask->Dims()[1] != 1 || mask->Dims()[2] < s[1] ||
      mask->Dims()[3] < s[1] ||
      (projection->Dtype() != DataType::kFLOAT32 &&
       projection->Dtype() != DataType::kBFLOAT16) ||
      !Dispatcher::Instance().HasKernel(
          {projection->GetDevice().type(), "AttentionMaskEqualsZero"}))
    return nullptr;
  auto amp = GetCurrentAutocastContext();
  if (amp.enabled && amp.device_type == projection->GetDevice().type() &&
      amp.autocast_dtype != projection->Dtype())
    return nullptr;
  return std::make_shared<PackedSelfAttention>(heads)->Apply(
      {projection, mask})[0];
}
}  // namespace infini_train::nn
