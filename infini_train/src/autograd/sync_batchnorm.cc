// SyncBatchNorm autograd node.
//
// Design: reuse the framework's existing BatchNorm2d CUDA/CPU kernels and
// Tensor elementwise ops; only the cross-rank reduction of the tiny [C]
// statistics tensors is new. Backend neutral (CUDA via NCCL, CPU via the same
// ProcessGroup API). No new CUDA kernels are required.
//
// Forward:
//   1. local BN stats -> (local_mean, local_invstd) with running update off
//   2. derive local (sum_x, sum_x2) from them, AllReduce(SUM) across ranks
//   3. global mean/var -> global invstd; update running_mean/var with them
//   4. normalize input with GLOBAL stats (tensor ops, [1,C,1,1] broadcast)
// Backward:
//   1. xhat from GLOBAL save stats; local dgamma/dbeta via tensor ops
//   2. AllReduce(SUM) dgamma/dbeta for the grad_input correction only
//   3. return (grad_input, local_dgamma, local_dbeta) -- parameter grads are
//      left as local partials so DDP's existing average hook stays correct.
#include "infini_train/include/autograd/sync_batchnorm.h"

#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/parallel/comm.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {

namespace {

// Sum a [N,C,H,W] tensor over N,H,W, returning a [1,C,1,1] tensor.
std::shared_ptr<Tensor> SumNHW(const std::shared_ptr<Tensor> &t) {
  return t->Sum(3, true)->Sum(2, true)->Sum(0, true);
}

std::shared_ptr<Tensor> BroadcastNC11(const std::shared_ptr<Tensor> &t,
                                      int64_t C) {
  return t->View({1, C, 1, 1});
}

std::shared_ptr<Tensor> CloneTensor(const std::shared_ptr<Tensor> &t) {
  auto out = std::make_shared<Tensor>(t->Dims(), t->Dtype(), t->GetDevice());
  out->CopyFrom(t);
  return out;
}

std::shared_ptr<Tensor> ToF32(const std::shared_ptr<Tensor> &t) {
  if (t->Dtype() == DataType::kFLOAT32) {
    return t;
  }
  return std::make_shared<Tensor>(t->To(DataType::kFLOAT32));
}

}  // namespace

SyncBatchNorm2d::SyncBatchNorm2d(std::shared_ptr<Tensor> running_mean,
                                 std::shared_ptr<Tensor> running_var,
                                 bool training, float momentum, float eps)
    : Function(kType),
      running_mean_(std::move(running_mean)),
      running_var_(std::move(running_var)),
      training_(training),
      momentum_(momentum),
      eps_(eps) {}

std::vector<std::shared_ptr<Tensor>> SyncBatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 3);
  // BatchNorm2d is an FP32 autocast op: compute in FP32 even under AMP.
  const auto &input = ToF32(input_tensors[0])->Contiguous();
  const auto &weight = input_tensors[1];
  const auto &bias = input_tensors[2];
  auto device = input->GetDevice().type();

  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t C = dims[1];
  const float m_local = static_cast<float>(dims[0] * dims[2] * dims[3]);

  const int world = nn::parallel::global::GetWorldSize();
  const float m_global = m_local * static_cast<float>(world);

  std::shared_ptr<Tensor> global_mean;
  std::shared_ptr<Tensor> global_var;

  if (!training_) {
    // Eval: use running stats verbatim (globally shared from training).
    global_mean = running_mean_;
    global_var = running_var_;
  } else {
    // Step 1: local statistics. The CUDA stats kernel dereferences
    // running_mean/running_var unconditionally in training mode, so pass
    // throwaway scratch tensors (we overwrite running stats with global
    // values below anyway).
    auto scratch_mean =
        std::make_shared<Tensor>(std::vector<int64_t>{C},
                                 DataType::kFLOAT32, input->GetDevice());
    auto scratch_var =
        std::make_shared<Tensor>(std::vector<int64_t>{C},
                                 DataType::kFLOAT32, input->GetDevice());
    auto [local_out, local_mean, local_invstd] =
        Dispatcher::Instance()
            .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                             std::shared_ptr<Tensor>>>(
                {device, "BatchNorm2dForward"}, input, weight, bias,
                scratch_mean, scratch_var, true, momentum_, eps_);

    // Step 2: local sum_x / sum_x2, then AllReduce over the DP group.
    // var_biased = 1/invstd^2 - eps ; sum_x2 = (var + mean^2) * M
    auto var_biased = local_invstd->Pow(2.f)->Reciprocal()->Add(-eps_);
    auto sum_x = local_mean->Mul(m_local);
    auto sum_x2 = var_biased->Add(local_mean->Mul(local_mean))->Mul(m_local);
    nn::parallel::comm::AllReduce(sum_x, nn::parallel::comm::ReduceOpType::kSum);
    nn::parallel::comm::AllReduce(sum_x2, nn::parallel::comm::ReduceOpType::kSum);

    global_mean = sum_x / m_global;
    global_var = (sum_x2 / m_global)->Sub(global_mean->Mul(global_mean));

    // Step 3: update running stats with the globally shared statistics.
    // Use unbiased global variance (M/(M-1)) like the original kernel.
    const float unbiased_scale =
        m_global > 1.f ? m_global / (m_global - 1.f) : 1.f;
    auto new_mean = running_mean_ * (1.f - momentum_);
    new_mean = new_mean->Add(global_mean * momentum_);
    auto new_var = running_var_ * (1.f - momentum_);
    new_var = new_var->Add(global_var * (unbiased_scale * momentum_));
    running_mean_->CopyFrom(new_mean);
    running_var_->CopyFrom(new_var);
  }

  // Step 4: normalize with GLOBAL stats via tensor ops ([1,C,1,1] broadcast).
  auto mean4 = BroadcastNC11(global_mean, C);
  auto var4 = BroadcastNC11(global_var, C);
  auto invstd4 = var4->Add(eps_)->Rsqrt();
  auto gamma4 = BroadcastNC11(ToF32(weight), C);
  auto beta4 = BroadcastNC11(ToF32(bias), C);
  auto out = input->Sub(mean4)->Mul(gamma4->Mul(invstd4))->Add(beta4);

  // save_mean / save_invstd are [C] and hold the GLOBAL stats for backward.
  auto save_mean = global_mean;
  auto save_invstd = global_var->Add(eps_)->Rsqrt();
  return {out, save_mean, save_invstd};
}

void SyncBatchNorm2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 3);
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  const auto &save_mean = output_tensors[1];
  const auto &save_invstd = output_tensors[2];
  ctx_.MarkNonDifferentiable({save_mean, save_invstd});
  ctx_.SaveForBackward({input, weight, save_mean, save_invstd});
}

std::vector<std::shared_ptr<Tensor>> SyncBatchNorm2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 4);
  CHECK_GE(grad_outputs.size(), 1);
  const auto &input = ToF32(saved[0])->Contiguous();
  const auto &weight = saved[1];
  const auto &save_mean = saved[2];
  const auto &save_invstd = saved[3];
  const auto &grad_output = ToF32(grad_outputs[0])->Contiguous();

  const auto &dims = input->Dims();
  const int64_t C = dims[1];
  const float m_local = static_cast<float>(dims[0] * dims[2] * dims[3]);
  const float m_global =
      m_local * static_cast<float>(nn::parallel::global::GetWorldSize());

  auto mean4 = BroadcastNC11(save_mean, C);
  auto invstd4 = BroadcastNC11(save_invstd, C);
  auto gamma4 = BroadcastNC11(ToF32(weight), C);
  auto xhat = input->Sub(mean4)->Mul(invstd4);

  // Local partial derivatives of gamma/beta.
  auto local_dgamma = SumNHW(grad_output->Mul(xhat))->View({C});
  auto local_dbeta = SumNHW(grad_output)->View({C});

  // Globally summed derivatives are needed for the correct dinput.
  auto global_dgamma = CloneTensor(local_dgamma);
  auto global_dbeta = CloneTensor(local_dbeta);
  nn::parallel::comm::AllReduce(global_dgamma, nn::parallel::comm::ReduceOpType::kSum);
  nn::parallel::comm::AllReduce(global_dbeta, nn::parallel::comm::ReduceOpType::kSum);

  // corr is [N,C,H,W]: global_dbeta4([1,C,1,1]) + xhat([N,C,H,W]) *
  // global_dgamma4([1,C,1,1]).
  auto global_dgamma4 = BroadcastNC11(global_dgamma, C);
  auto global_dbeta4 = BroadcastNC11(global_dbeta, C);
  // Elementwise ops require the larger tensor as the LEFT operand.
  auto corr = xhat->Mul(global_dgamma4)->Add(global_dbeta4)
                  ->Mul(1.f / m_global);
  auto grad_input = grad_output->Sub(corr)->Mul(gamma4->Mul(invstd4));

  // Parameter grads stay as LOCAL partials so DDP's average hook remains
  // consistent with the non-sync BN path.
  return {grad_input, local_dgamma, local_dbeta};
}

}  // namespace infini_train::autograd
