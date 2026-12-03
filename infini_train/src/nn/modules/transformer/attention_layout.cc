#include "infini_train/include/nn/modules/transformer/attention_layout.h"

#include <limits.h>

#include <cmath>
#include <limits>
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
  const auto device = out->GetDevice();
  GemmParams p{
      .trans_a = tr ? GemmTranspose::kTranspose : GemmTranspose::kNoTranspose,
      .trans_b = tl ? GemmTranspose::kTranspose : GemmTranspose::kNoTranspose,
      .m = static_cast<int>(shape[3]),
      .n = static_cast<int>(shape[2]),
      .k = static_cast<int>(left->Dims()[tl ? 2 : 3]),
      .A = right->DataPtr(),
      .lda = static_cast<int>(right->Strides()[2]),
      .B = left->DataPtr(),
      .ldb = static_cast<int>(left->Strides()[2]),
      .C = out->DataPtr(),
      .ldc = static_cast<int>(out->Strides()[2]),
      .batch_count = static_cast<int>(shape[0] * shape[1]),
      .input_dtype = left->Dtype(),
      .output_dtype = out->Dtype()};
  const int64_t batch[] = {right->Strides()[0], left->Strides()[0],
                           out->Strides()[0]};
  const int64_t head[] = {right->Strides()[1], left->Strides()[1],
                          out->Strides()[1]};
  Dispatcher::Instance().Call<void>(
      {device.type(), "HeadBatchGemm"}, device, p, shape[1],
      static_cast<const int64_t*>(batch), static_cast<const int64_t*>(head));
}

struct PackedSelfAttention : autograd::Function {
  explicit PackedSelfAttention(int64_t h)
      : Function("PackedSelfAttentionFunction"), heads(h) {}

  // x has adjacent features in [batch,tokens,parts*heads*width]; select one
  // projection without collapsing the gap between adjacent tokens.
  Ptr Heads(const Ptr& x, int parts, int index) const {
    const auto& s = x->Dims();
    int64_t width = s[2] / parts / heads;
    return x->Alias({s[0], heads, s[1], width},
                    {x->Strides()[0], width, x->Strides()[1], 1},
                    index * heads * width);
  }

  Tensors Forward(const Tensors& inputs) override {
    auto x = inputs[0];
    const auto& mask = inputs[1];
    auto q = Heads(x, 3, 0), k = Heads(x, 3, 1), v = Heads(x, 3, 2);
    const auto& s = q->Dims();
    auto device = x->GetDevice();
    const auto t = s[2];
    auto key_transpose = layout::Transpose(*k, 2, 3);
    layout::Report("PackedSelfAttention.key", *key_transpose,
                   "materialize transposed key for GEMM");
    auto kt = key_transpose->DenseCopy();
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
      s.size() != 3 || projection->Strides()[2] != 1 ||
      projection->Strides()[1] < s[2] || projection->Strides()[1] > INT_MAX ||
      heads <= 0 || heads > INT_MAX || s[0] <= 0 || s[0] > INT_MAX / heads ||
      s[1] <= 0 || s[1] > INT_MAX || s[2] <= 0 || s[2] > INT_MAX ||
      s[2] % (3 * heads) || mask->GetDevice() != projection->GetDevice() ||
      mask->Dtype() != DataType::kFLOAT32 || mask->Dims().size() != 4 ||
      mask->Dims()[0] != 1 || mask->Dims()[1] != 1 || mask->Dims()[2] < s[1] ||
      mask->Dims()[3] < s[1] ||
      (projection->Dtype() != DataType::kFLOAT32 &&
       projection->Dtype() != DataType::kBFLOAT16) ||
      !Dispatcher::Instance().HasKernel(
          {projection->GetDevice().type(), "HeadBatchGemm"}) ||
      !Dispatcher::Instance().HasKernel(
          {projection->GetDevice().type(), "AttentionMaskEqualsZero"}))
    return nullptr;
  // The vectorized MACA batched kernels require aligned matrix bases.
  const int64_t align = projection->Dtype() == DataType::kBFLOAT16 ? 8 : 4;
  if (projection->StorageOffset() % align || projection->Strides()[0] % align ||
      projection->Strides()[1] % align || (s[2] / (3 * heads)) % align) {
    layout::Report("PackedSelfAttention.qkv", *projection,
                   "fallback: unaligned matrix rows");
    return nullptr;
  }
  auto amp = GetCurrentAutocastContext();
  if (amp.enabled && amp.device_type == projection->GetDevice().type() &&
      amp.autocast_dtype != projection->Dtype())
    return nullptr;
  layout::Report("PackedSelfAttention.qkv", *projection,
                 "alias packed heads; direct batch GEMM");
  return std::make_shared<PackedSelfAttention>(heads)->Apply(
      {projection, mask})[0];
}
}  // namespace infini_train::nn
