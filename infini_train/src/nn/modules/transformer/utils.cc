#include "infini_train/include/nn/modules/transformer/utils.h"

#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <ostream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/attention_ultra.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/core/privateuse1_backend.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/utils/global_module_hook_registry.h"
#include "infini_train/include/utils/precision_check_config.h"
#include "infini_train/include/view_mode.h"

#include "infini_train/src/autograd/tensor_observers.h"

namespace infini_train {
std::shared_ptr<Tensor> PrecomputeFreqsCis(int64_t dim, int64_t end,
                                           float theta, bool use_scaled,
                                           Device device) {
  auto dtype = DataType::kFLOAT32;
  CHECK_GE(dim, 2) << "dim must be >= 2 for slicing";

  std::shared_ptr<Tensor> arange;
  if (autograd::GetChunkUltraContext().active) {
    // Arange already stages host indices. Stage only the even indices so
    // the scalar division never has to pack a step-two slice on first use.
    std::vector<float> indices(dim / 2);
    for (int64_t j = 0; j < dim / 2; ++j) {
      indices[j] = static_cast<float>(2 * j);
    }
    arange = std::make_shared<Tensor>(
        indices.data(), std::vector<int64_t>{dim / 2}, dtype, device);
  } else {
    arange = nn::init::Arange(0, dim, dtype, device)->Slice(0, 0, dim, 2);
  }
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

namespace {
using RotaryTensor = std::shared_ptr<Tensor>;
using RotaryTensors = std::vector<RotaryTensor>;

bool CanRotateRows(const Tensor &q, const Tensor &k, const Tensor &table) {
  static const bool enabled = [] {
    const char *flag = std::getenv("INFINITRAIN_MACA_PLAIN_ROPE");
    return flag && std::string_view(flag) == "1";
  }();
  if (!enabled || !q.GetDevice().IsPrivateUse1() || !IsStridedViewMode() ||
      q.GetDevice() != k.GetDevice() || q.GetDevice() != table.GetDevice() ||
      table.requires_grad() || table.grad_fn() || !table.IsContiguous() ||
      table.Dtype() != DataType::kFLOAT32 ||
      core::GetPrivateUse1BackendName() != "maca" ||
      autograd::HasTensorObservers() ||
      utils::GlobalModuleHookRegistry::Instance().HasAnyHooks() ||
      utils::PrecisionCheckEnv::Instance().GetConfig().level !=
          utils::PrecisionCheckLevel::kOff)
    return false;
  auto valid = [](const Tensor &x) {
    return (x.Dtype() == DataType::kFLOAT32 ||
            x.Dtype() == DataType::kBFLOAT16) &&
           x.Dims().size() == 4 && x.Dims()[3] % 2 == 0 &&
           x.NumElements() > 0 &&
           x.NumElements() <= std::numeric_limits<int>::max() &&
           !x.pre_accumulate_grad_hook() && !x.post_accumulate_grad_hook();
  };
  if (!valid(q) || !valid(k) || q.Dims()[0] != k.Dims()[0] ||
      q.Dims()[1] != k.Dims()[1] || q.Dims()[3] != k.Dims()[3] ||
      table.NumElements() != static_cast<size_t>(q.Dims()[1] * q.Dims()[3]))
    return false;
  const auto kind = q.GetDevice().type();
  auto &dispatch = Dispatcher::Instance();
  return dispatch.HasKernel({kind, "MacaPlainRotaryForward"}) &&
         dispatch.HasKernel({kind, "MacaPlainRotaryBackward"});
}

class RotaryRows final : public autograd::Function {
 public:
  explicit RotaryRows(bool interleaved)
      : Function("MacaPlainRotary"), interleaved_(interleaved) {}
  RotaryTensors Forward(const RotaryTensors &args) override {
    return {Dispatcher::Instance().Call<RotaryTensor>(
        {args[0]->GetDevice().type(), "MacaPlainRotaryForward"}, args[0],
        args[1], interleaved_)};
  }
  void SetupContext(const RotaryTensors &args, const RotaryTensors &) override {
    // Preserve version checks on both operands, including detached aliases.
    ctx_.SaveForBackward(args);
  }
  RotaryTensors Backward(const RotaryTensors &grads) override {
    const auto saved = ctx_.GetSavedTensors();
    CHECK_EQ(grads.size(), 1);
    CHECK(grads[0] && grads[0]->Dims() == saved[0]->Dims());
    const auto &dy = grads[0];
    const auto g =
        dy->Dtype() == DataType::kFLOAT32 || dy->Dtype() == DataType::kBFLOAT16
            ? dy
            : std::make_shared<Tensor>(dy->To(DataType::kFLOAT32));
    return {Dispatcher::Instance().Call<RotaryTensor>(
                {g->GetDevice().type(), "MacaPlainRotaryBackward"}, g, saved[1],
                interleaved_),
            nullptr};
  }

 private:
  const bool interleaved_;
};
}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
ApplyRotaryEmbedding(const std::shared_ptr<Tensor> &xq,
                     const std::shared_ptr<Tensor> &xk,
                     const std::shared_ptr<Tensor> &freqs_cis,
                     bool rotary_interleaved) {
  if (CanRotateRows(*xq, *xk, *freqs_cis)) {
    auto rotate_one = [&](const RotaryTensor &input) {
      return std::make_shared<RotaryRows>(rotary_interleaved)
          ->Apply({input, freqs_cis})[0];
    };
    return {rotate_one(xq), rotate_one(xk)};
  }
  const auto &x_shape = xq->Dims();  // (B, T, H, D)
  const int64_t T = x_shape[1];
  const int64_t D = x_shape[3];

  std::vector<int64_t> target_shape = {1, T, 1, D / 2, 2};
  auto cos_sin = freqs_cis->View(target_shape);  // -> (1, T, 1, D/2, 2)

  auto cos = cos_sin->Slice(-1, 0, 1, 1)->Squeeze(-1);  // (1, T, 1, D/2)
  auto sin = cos_sin->Slice(-1, 1, 2, 1)->Squeeze(-1);  // (1, T, 1, D/2)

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
  // TODO(zbl): Replace the materialized GQA repeat with a kernel that consumes
  //            KV heads directly.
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
