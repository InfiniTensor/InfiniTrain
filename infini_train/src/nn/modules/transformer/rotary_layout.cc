#include "infini_train/include/nn/modules/transformer/rotary_layout.h"

#include <stddef.h>

#include <memory>
#include <vector>

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train::nn {
namespace {
using Tensors = std::vector<std::shared_ptr<Tensor>>;

// Raw strides are passed with the data pointer to keep this op independent of
// the contiguous-only argument adapter used by older kernels.
struct RotaryProjection : autograd::Function {
  explicit RotaryProjection(RotaryHeadLayout configuration)
      : Function("RotaryProjectionFunction"), spec(configuration) {}

  Tensors Forward(const Tensors& inputs) override {
    const auto& x = inputs.at(0);
    const auto& f = inputs.at(1);
    const auto [b, t, h, g, d, interleaved] = spec;
    const auto device = x->GetDevice();
    const auto allocate = [&](std::vector<int64_t> dims, DataType dtype) {
      return std::make_shared<Tensor>(dims, dtype, device);
    };
    // Q and K feed only the two inputs of the score GEMM. Fold its BF16
    // autocast into the final store, after evaluating the rotation in FP32.
    const auto amp = GetCurrentAutocastContext();
    const auto qk_type = amp.enabled && amp.device_type == device.type() &&
                                 amp.autocast_dtype == DataType::kBFLOAT16 &&
                                 x->Dtype() == DataType::kBFLOAT16
                             ? DataType::kBFLOAT16
                             : DataType::kFLOAT32;
    Tensors out{allocate({b, g, (h / g) * t, d}, qk_type),
                allocate({b, g, d, t}, qk_type),
                allocate({b, g, t, d}, x->Dtype())};
    Dispatcher::Instance().Call<void>(
        {device.type(), "RotaryHeadForward"}, device, spec, x->Dtype(), qk_type,
        x->Strides().data(), f->Strides().data(),
        static_cast<const void*>(x->DataPtr()),
        static_cast<const void*>(f->DataPtr()), out[0]->DataPtr(),
        out[1]->DataPtr(), out[2]->DataPtr());
    return out;
  }

  void SetupContext(const Tensors& in, const Tensors&) override {
    ctx_.SaveForBackward({in[1]});
  }

  Tensors Backward(const Tensors& grads) override {
    auto f = ctx_.GetSavedTensors().at(0);
    auto device = f->GetDevice();
    const auto [b, t, h, g, d, interleaved] = spec;
    auto out =
        std::make_shared<Tensor>(std::vector<int64_t>{b, t, (h + 2 * g) * d},
                                 DataType::kFLOAT32, device);
    // Matmul returns float gradients for both BF16 and FP32 compute. Also
    // support other callers that supply a lower-precision or missing gradient.
    auto fp = grads;
    for (auto& v : fp)
      if (v && v->Dtype() != DataType::kFLOAT32)
        v = std::make_shared<Tensor>(v->To(DataType::kFLOAT32));
    auto strides = [&](size_t i) -> const int64_t* {
      return fp[i] ? fp[i]->Strides().data() : nullptr;
    };
    auto ptr = [&](size_t i) -> const void* {
      return fp[i] ? fp[i]->DataPtr() : nullptr;
    };
    Dispatcher::Instance().Call<void>({device.type(), "RotaryHeadBackward"},
                                      device, spec, f->Strides().data(),
                                      strides(0), strides(1), strides(2),
                                      static_cast<const void*>(f->DataPtr()),
                                      ptr(0), ptr(1), ptr(2), out->DataPtr());
    return {out, nullptr};
  }

  RotaryHeadLayout spec;
};
}  // namespace

std::vector<std::shared_ptr<Tensor>> TryRotaryHeadLayout(
    const std::shared_ptr<Tensor>& x, const std::shared_ptr<Tensor>& f,
    RotaryHeadLayout s) {
  if (!f || f->requires_grad() || layout::LegacyViews() ||
      x->GetDevice() != f->GetDevice() || f->Dtype() != DataType::kFLOAT32 ||
      (x->Dtype() != DataType::kFLOAT32 && x->Dtype() != DataType::kBFLOAT16) ||
      s.batch <= 0 || s.tokens <= 0 || s.kv_heads <= 0 || s.heads <= 0 ||
      s.heads % s.kv_heads || s.width <= 0 || s.width % 2 ||
      x->Dims() != std::vector<int64_t>{s.batch, s.tokens,
                                        (s.heads + 2 * s.kv_heads) * s.width} ||
      f->Dims() != std::vector<int64_t>{s.tokens, s.width / 2, 2} ||
      !Dispatcher::Instance().HasKernel(
          {x->GetDevice().type(), "RotaryHeadForward"}))
    return {};
  layout::Report("RotaryProjection", *x,
                 "stride-aware rotary, grouped KV without repetition");
  return std::make_shared<RotaryProjection>(s)->Apply({x, f});
}
}  // namespace infini_train::nn
