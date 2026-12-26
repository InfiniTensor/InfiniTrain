#include "infini_train/include/nn/modules/transformer/utils.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/strided_blas.h"
#include "infini_train/src/layout_internal.h"

namespace infini_train {
namespace {
class AutocastCast final : public autograd::Function {
 public:
  AutocastCast(DataType source_dtype, DataType target_dtype)
      : Function("AutocastCast"),
        source_dtype_(source_dtype),
        target_dtype_(target_dtype) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    return {std::make_shared<Tensor>(inputs[0]->To(target_dtype_))};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grads) override {
    if (grads[0]->Dtype() == source_dtype_) return {grads[0]};
    return {std::make_shared<Tensor>(grads[0]->To(source_dtype_))};
  }

 private:
  DataType source_dtype_;
  DataType target_dtype_;
};

// Apply a constant 2x2 rotation with broadcast reads and ordinary binary
// operators. The transpose Jacobian uses the same expression with the two
// backward rows. No rotary device kernel or activation-sized join is needed.
class ViewRotary final : public autograd::Function {
 public:
  ViewRotary() : Function("ViewRotary") {}
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    return {Rotate(inputs[0], inputs[1], 0)};
  }
  void SetupContext(const std::vector<std::shared_ptr<Tensor>> &inputs,
                    const std::vector<std::shared_ptr<Tensor>> &) override {
    ctx_.SaveForBackward({inputs[1]});
  }
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grads) override {
    return {Rotate(grads[0], ctx_.GetSavedTensors()[0], 2), nullptr};
  }

 private:
  static std::shared_ptr<Tensor> Rotate(const std::shared_ptr<Tensor> &x,
                                        const std::shared_ptr<Tensor> &table,
                                        int row) {
    const auto &d = x->Dims();
    const auto pairs = d[3] / 2;
    // The split input still has a dense feature axis before selecting a lane.
    const DataType compute_dtype = PromoteDataTypes(x->Dtype(), table->Dtype());
    auto x_compute = x->Dtype() == compute_dtype
                         ? x
                         : std::make_shared<Tensor>(x->To(compute_dtype));
    auto table_compute =
        table->Dtype() == compute_dtype
            ? table
            : std::make_shared<Tensor>(table->To(compute_dtype));
    auto lanes = x_compute->View({d[0], d[1], d[2], pairs, 2});
    CHECK(table_compute->Dims() == (std::vector<int64_t>{4, d[1], pairs, 2}));
    auto coefficient = [&](int r) {
      return table_compute->Slice(0, r, r + 1)->View({1, d[1], 1, pairs, 2});
    };
    auto left = lanes->Slice(-1, 0, 1) * coefficient(row);
    auto right = lanes->Slice(-1, 1, 2) * coefficient(row + 1);
    return (left + right)->View(d);
  }
};
}  // namespace

std::shared_ptr<Tensor> nn::RotaryCoefficientRows(
    const std::shared_ptr<Tensor> &freqs) {
  auto c = freqs->Narrow(-1, 0, 1);
  auto s = freqs->Narrow(-1, 1, 1);
  auto neg_s = s * -1.0f;
  // Put rows first so a sequence slice within each row stays contiguous.
  return nn::function::Stack(
      {freqs, nn::function::Concat({neg_s, c}, -1),
       nn::function::Concat({c, neg_s}, -1), nn::function::Concat({s, c}, -1)},
      0);
}

bool nn::UseFiveDimensionalGQA(const Tensor &q) {
  bool backend_supports_grouped =
      q.GetDevice().IsCPU() ||
      Dispatcher::Instance().HasKernel({q.GetDevice().type(), "GroupedGemm"});
#ifndef USE_CUDA
  if (!backend_supports_grouped && q.GetDevice().IsPrivateUse1()) {
    DataType effective_dtype = q.Dtype();
    const auto ac = GetCurrentAutocastContext();
    if (ac.enabled &&
        (effective_dtype == DataType::kFLOAT32 ||
         effective_dtype == DataType::kFLOAT16 ||
         effective_dtype == DataType::kBFLOAT16) &&
        Dispatcher::Instance().SupportsLayoutViews(q.GetDevice().type(),
                                                   ac.autocast_dtype)) {
      effective_dtype = ac.autocast_dtype;
    }
    backend_supports_grouped = kernels::common::CanUsePrivateUse1StridedGemm(
        q.GetDevice(), effective_dtype);
  }
#endif
  return backend_supports_grouped && !LayoutConfig::Forced() &&
         detail::UseLayoutViews(q);
}

std::shared_ptr<Tensor> nn::AutocastGQAOperand(
    const std::shared_ptr<Tensor> &x) {
  const auto ac = GetCurrentAutocastContext();
  const auto dtype = x->Dtype();
  if (!ac.enabled || dtype == ac.autocast_dtype ||
      (dtype != DataType::kFLOAT32 && dtype != DataType::kFLOAT16 &&
       dtype != DataType::kBFLOAT16) ||
      !Dispatcher::Instance().SupportsLayoutViews(x->GetDevice().type(),
                                                  ac.autocast_dtype)) {
    return x;
  }
  if (!autograd::GradMode::IsEnabled() &&
      !autograd::GradMode::PropagateRequiresGrad()) {
    return std::make_shared<Tensor>(x->To(ac.autocast_dtype));
  }
  return std::make_shared<AutocastCast>(dtype, ac.autocast_dtype)
      ->Apply({x})[0];
}

std::shared_ptr<Tensor> PrecomputeFreqsCis(int64_t dim, int64_t end,
                                           float theta, bool use_scaled,
                                           Device device) {
  auto dtype = DataType::kFLOAT32;
  CHECK_GE(dim, 2) << "dim must be >= 2 for slicing";

  auto arange = nn::init::Arange(0, dim, dtype, device)->Slice(0, 0, dim, 2);
  auto freqs = 1.0f / nn::function::Pow(theta, arange / float(dim));
  // TODO(zbl): use_scaled
  // if (use_scaled) {
  //     freqs = ApplyScaling(freqs, 8192.0f);
  // }
  auto t = nn::init::Arange(0, end, dtype, device);
  // (end, dim / 2)
  auto freqs_outer = t->Outer(freqs);
  auto cos = nn::function::Cos(freqs_outer);
  auto sin = nn::function::Sin(freqs_outer);
  // NOTE(zbl): torch script uses cis expression, here use stack
  // (end, dim / 2, 2)
  auto freqs_cis =
      nn::function::Stack(std::vector<std::shared_ptr<Tensor>>{cos, sin}, -1)
          ->Contiguous();

  return freqs_cis;
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
ApplyRotaryEmbedding(const std::shared_ptr<Tensor> &xq,
                     const std::shared_ptr<Tensor> &xk,
                     const std::shared_ptr<Tensor> &freqs_cis,
                     bool rotary_interleaved) {
  const auto &x_shape = xq->Dims();  // (B, T, H, D)
  const int64_t T = x_shape[1];
  const int64_t D = x_shape[3];

  if (freqs_cis->Dims().size() == 4) {
    if (freqs_cis->Dims() != (std::vector<int64_t>{4, T, D / 2, 2})) {
      throw std::invalid_argument(
          "Rotary coefficient table must have shape {4, T, D/2, 2}");
    }
    CHECK(rotary_interleaved && !freqs_cis->requires_grad());
    auto rotate = [&](const std::shared_ptr<Tensor> &x) {
      return std::make_shared<ViewRotary>()->Apply({x, freqs_cis})[0];
    };
    return {rotate(xq), rotate(xk)};
  }
  std::vector<int64_t> target_shape = {1, T, 1, D / 2, 2};
  auto cos_sin = freqs_cis->View(target_shape);  // -> (1, T, 1, D/2, 2)

  auto cos = cos_sin->Slice(-1, 0, 1, 1)->Squeeze(-1);  // (1, T, 1, D/2)
  auto sin = cos_sin->Slice(-1, 1, 2, 1)->Squeeze(-1);  // (1, T, 1, D/2)

#ifndef USE_CUDA
  // Q and K each multiply by both coefficients twice. Pack each constant
  // once for a dense-only multiplier and reuse it in backward as well.
  if (freqs_cis->GetDevice().IsPrivateUse1() && !freqs_cis->requires_grad() &&
      !cos->IsContiguous() &&
      !Dispatcher::Instance()
           .GetKernel({freqs_cis->GetDevice().type(), "MulForward"})
           .Capabilities()
           .SupportsStridedArgument(1)) {
    cos = cos->Contiguous();
    sin = sin->Contiguous();
  }
#endif

  auto slice_pair = [rotary_interleaved](const std::shared_ptr<Tensor> &x) {
    const auto dim = x->Dims().back();
    if (rotary_interleaved) {
      return std::make_pair(x->Slice(-1, 0, dim, 2), x->Slice(-1, 1, dim, 2));
    }
    return std::make_pair(x->Slice(-1, 0, dim / 2), x->Slice(-1, dim / 2, dim));
  };

  auto rotate = [&](const std::shared_ptr<Tensor> &x) {
    auto [left, right] = slice_pair(x);
    auto rotated_left = left * cos - right * sin;
    auto rotated_right = left * sin + right * cos;
    if (rotary_interleaved) {
      return nn::function::Stack(
                 std::vector<std::shared_ptr<Tensor>>{rotated_left,
                                                      rotated_right},
                 -1)
          ->Flatten(-2);
    }
    return nn::function::Concat(
        std::vector<std::shared_ptr<Tensor>>{rotated_left, rotated_right}, -1);
  };

  return {rotate(xq), rotate(xk)};
}

std::shared_ptr<Tensor> RepeatKVHeads(const std::shared_ptr<Tensor> &x,
                                      int64_t n_rep) {
  if (n_rep == 1) {
    return x;
  }

  const auto &shape = x->Dims();
  const int64_t B = shape[0], H = shape[1], T = shape[2], D = shape[3];
  if (detail::UseLayoutViews(*x)) {
    return x->Unsqueeze(2)
        ->Expand({B, H, n_rep, T, D})
        ->Reshape({B, H * n_rep, T, D});
  }
  return x->View({B, H, 1, T, D})
      ->RepeatInterleave(n_rep, 2)
      ->Contiguous()
      ->View({B, H * n_rep, T, D});
}

std::shared_ptr<Tensor> ScaledDotProductAttention(
    const std::shared_ptr<Tensor> &q, const std::shared_ptr<Tensor> &k,
    const std::shared_ptr<Tensor> &v, int64_t num_gqa_groups,
    const std::shared_ptr<Tensor> &mask) {
  const int64_t num_q_heads = q->Dims()[1];
  CHECK_EQ(k->Dims()[1], num_gqa_groups);
  CHECK_EQ(v->Dims()[1], num_gqa_groups);
  CHECK_EQ(num_q_heads % num_gqa_groups, 0);
  const int64_t n_rep = num_q_heads / num_gqa_groups;
  if (n_rep > 1 && nn::UseFiveDimensionalGQA(*q)) {
    const auto &qd = q->Dims();
    const auto &kd = k->Dims();
    const auto &vd = v->Dims();
    auto queries = q->View({qd[0], num_gqa_groups, n_rep, qd[2], qd[3]});
    auto k_t =
        nn::AutocastGQAOperand(k)->Transpose(-2, -1)->Unsqueeze(2)->Expand(
            {kd[0], kd[1], n_rep, kd[3], kd[2]});
    const auto keys = kd[2];
    auto scores =
        queries->Matmul(k_t) *
        static_cast<float>(1.0 / std::sqrt(static_cast<double>(qd[3])));
    scores = scores->View({qd[0], qd[1], qd[2], keys});
    if (mask)
      scores = scores->MaskedFill(mask, std::numeric_limits<float>::lowest());
    auto probs = nn::function::Softmax(scores, -1)
                     ->View({qd[0], num_gqa_groups, n_rep, qd[2], keys});
    auto values = nn::AutocastGQAOperand(v)->Unsqueeze(2)->Expand(
        {vd[0], vd[1], n_rep, vd[2], vd[3]});
    return probs->Matmul(values)->View({qd[0], qd[1], qd[2], v->Dims().back()});
  }
  auto k_for_attn = RepeatKVHeads(k, n_rep);
  auto v_for_attn = RepeatKVHeads(v, n_rep);
  const float scale = static_cast<float>(
      1.0 / std::sqrt(static_cast<double>(q->Dims().back())));
  auto scores = q->Matmul(k_for_attn->Transpose(-2, -1)) * scale;
  if (mask) {
    scores = scores->MaskedFill(mask, std::numeric_limits<float>::lowest());
  }
  auto probs = nn::function::Softmax(scores, -1);
  return probs->Matmul(v_for_attn);
}
}  // namespace infini_train
