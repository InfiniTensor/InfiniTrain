#include <stddef.h>
#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/transformer/causal_self_attention.h"
#include "infini_train/include/nn/modules/transformer/transformer.h"
#include "infini_train/include/nn/modules/transformer/transformer_config.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;
namespace nn = infini_train::nn;

class Qwen3ArchitectureTest : public infini_train::test::InfiniTrainTest {};

TEST_P(Qwen3ArchitectureTest, AttentionRegistersQKNormParameters) {
  SKIP_CPU();
  nn::TransformerConfig config;
  config.block_size = 16;
  config.vocab_size = 128;
  config.n_layer = 1;
  config.n_head = 4;
  config.n_kv_head = 2;
  config.n_embd = 32;
  config.qk_layernorm = true;

  auto attention = std::make_shared<nn::CausalSelfAttention>(config);
  attention->To(GetDevice());
  auto state_dict = attention->StateDict();

  EXPECT_TRUE(state_dict.contains(
      std::string(nn::CausalSelfAttention::kQNormLayerName) + "." +
      nn::RMSNorm::kParamWeightName));
  EXPECT_TRUE(state_dict.contains(
      std::string(nn::CausalSelfAttention::kKNormLayerName) + "." +
      nn::RMSNorm::kParamWeightName));
  EXPECT_EQ(attention->Parameters().size(), 6);
}

TEST_P(Qwen3ArchitectureTest, QwenStyleModelForward) {
  SKIP_CPU();
  nn::TransformerConfig config;
  config.block_size = 16;
  config.vocab_size = 128;
  config.n_layer = 1;
  config.n_head = 4;
  config.n_kv_head = 2;
  config.n_embd = 32;

  auto model = std::make_shared<nn::TransformerModel>(config);
  model->To(GetDevice());
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                        DataType::kINT64, GetDevice());
  input->Fill(0);

  auto output = (*model)({input});
  ASSERT_EQ(output.size(), 1);
  EXPECT_EQ(output[0]->Dims(), (std::vector<int64_t>{2, 4, config.vocab_size}));
}

TEST_P(Qwen3ArchitectureTest, RotaryEmbeddingSupportsInterleavedAndHalfSplit) {
  const float q_data[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  const float k_data[] = {9.0f,  10.0f, 11.0f, 12.0f,
                          13.0f, 14.0f, 15.0f, 16.0f};
  const float freqs_data[] = {1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f};
  const std::vector<int64_t> shape = {1, 2, 1, 4};

  auto q =
      std::make_shared<Tensor>(q_data, shape, DataType::kFLOAT32, GetDevice());
  auto k =
      std::make_shared<Tensor>(k_data, shape, DataType::kFLOAT32, GetDevice());
  auto freqs =
      std::make_shared<Tensor>(freqs_data, std::vector<int64_t>{2, 2, 2},
                               DataType::kFLOAT32, GetDevice());

  auto [interleaved_q, interleaved_k] = ApplyRotaryEmbedding(q, k, freqs, true);
  test::ExpectTensorFloatEqual(
      interleaved_q, {1.0f, 2.0f, 3.0f, 4.0f, -6.0f, 5.0f, -8.0f, 7.0f});
  test::ExpectTensorFloatEqual(
      interleaved_k, {9.0f, 10.0f, 11.0f, 12.0f, -14.0f, 13.0f, -16.0f, 15.0f});

  auto [half_split_q, half_split_k] = ApplyRotaryEmbedding(q, k, freqs, false);
  test::ExpectTensorFloatEqual(
      half_split_q, {1.0f, 2.0f, 3.0f, 4.0f, -7.0f, -8.0f, 5.0f, 6.0f});
  test::ExpectTensorFloatEqual(
      half_split_k, {9.0f, 10.0f, 11.0f, 12.0f, -15.0f, -16.0f, 13.0f, 14.0f});
}

TEST_P(Qwen3ArchitectureTest, FusedRotaryEmbeddingForwardBackwardParity) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "Fused RotaryEmbedding kernel is CUDA-only";
  }
  auto sum_all = [](std::shared_ptr<Tensor> t) {
    while (t->Dims().size() > 1) {
      t = t->Sum(static_cast<int64_t>(t->Dims().size()) - 1);
    }
    return t->Sum(0);
  };
  auto run_ref =
      [](const std::shared_ptr<Tensor> &xq, const std::shared_ptr<Tensor> &xk,
         const std::shared_ptr<Tensor> &freqs_cis, bool interleaved) {
        const auto &xs = xq->Dims();
        const int64_t T = xs[1];
        const int64_t D = xs[3];
        auto cs = freqs_cis->View({1, T, 1, D / 2, 2});
        auto cos = cs->Slice(-1, 0, 1, 1)->Squeeze(-1);
        auto sin = cs->Slice(-1, 1, 2, 1)->Squeeze(-1);
        auto rot = [&](const std::shared_ptr<Tensor> &x) {
          std::shared_ptr<Tensor> l;
          std::shared_ptr<Tensor> r;
          if (interleaved) {
            auto parts = x->View({x->Dims()[0], T, x->Dims()[2], D / 2, 2})
                             ->Split({1, 1}, -1);
            l = parts[0]->Squeeze(-1);
            r = parts[1]->Squeeze(-1);
          } else {
            auto parts = x->Split({D / 2, D / 2}, -1);
            l = parts[0];
            r = parts[1];
          }
          auto rl = l * cos - r * sin;
          auto rr = l * sin + r * cos;
          if (interleaved) {
            return nn::function::Stack({rl, rr}, -1)->Flatten(-2);
          }
          return nn::function::Concat({rl, rr}, -1);
        };
        return std::make_pair(rot(xq), rot(xk));
      };
  auto run_ref_bwd = [](const std::shared_ptr<Tensor> &g,
                        const std::shared_ptr<Tensor> &freqs_cis,
                        bool interleaved) {
    const auto &gs = g->Dims();
    const int64_t T = gs[1];
    const int64_t D = gs[3];
    auto cs = freqs_cis->View({1, T, 1, D / 2, 2});
    auto cos = cs->Slice(-1, 0, 1, 1)->Squeeze(-1);
    auto sin = cs->Slice(-1, 1, 2, 1)->Squeeze(-1);
    std::shared_ptr<Tensor> gl;
    std::shared_ptr<Tensor> gr;
    if (interleaved) {
      auto parts = g->View({gs[0], T, gs[2], D / 2, 2})->Split({1, 1}, -1);
      gl = parts[0]->Squeeze(-1);
      gr = parts[1]->Squeeze(-1);
    } else {
      auto parts = g->Split({D / 2, D / 2}, -1);
      gl = parts[0];
      gr = parts[1];
    }
    auto dl = gl * cos + gr * sin;
    auto dr = gr * cos - gl * sin;
    if (interleaved) {
      return nn::function::Stack({dl, dr}, -1)->Flatten(-2);
    }
    return nn::function::Concat({dl, dr}, -1);
  };

  auto to_f32_vec = [&](const std::shared_ptr<Tensor> &t) {
    auto f =
        (t->Dtype() == DataType::kFLOAT32)
            ? t->Contiguous()
            : std::make_shared<Tensor>(t->Contiguous()->To(DataType::kFLOAT32));
    auto cpu = f->To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    const auto *p = static_cast<const float *>(cpu.DataPtr());
    return std::vector<float>(p, p + cpu.NumElements());
  };

  const std::vector<int64_t> dims_d = {6, 64, 128, 130};
  const std::vector<DataType> dtypes = {DataType::kFLOAT32, DataType::kBFLOAT16,
                                        DataType::kFLOAT16};
  for (bool interleaved : {false, true}) {
    for (int64_t D : dims_d) {
      for (DataType dt : dtypes) {
        const int64_t B = 2;
        const int64_t T = 3;
        const int64_t Hq = 4;
        const int64_t Hk = 2;
        const float tol = (dt == DataType::kFLOAT32) ? 1e-4f : 2e-2f;

        auto freqs = PrecomputeFreqsCis(D, T, 10000.0f, false, GetDevice());
        // Build non-contiguous QKV-split view along head/channel dim.
        std::vector<float> qkv_vals(static_cast<size_t>(B * T * (Hq + Hk) * D));
        for (size_t i = 0; i < qkv_vals.size(); ++i) {
          qkv_vals[i] =
              static_cast<float>(static_cast<int>((i * 17) % 29) - 14) * 0.125f;
        }
        auto qkv_f32 = std::make_shared<Tensor>(
            qkv_vals.data(), std::vector<int64_t>{B, T, Hq + Hk, D},
            DataType::kFLOAT32, GetDevice());
        auto qkv = (dt == DataType::kFLOAT32)
                       ? qkv_f32
                       : std::make_shared<Tensor>(qkv_f32->To(dt));
        qkv->set_requires_grad(true);
        auto qkv_ref =
            (dt == DataType::kFLOAT32)
                ? std::make_shared<Tensor>(
                      qkv_vals.data(), std::vector<int64_t>{B, T, Hq + Hk, D},
                      DataType::kFLOAT32, GetDevice())
                : std::make_shared<Tensor>(qkv_f32->To(dt));
        qkv_ref->set_requires_grad(true);

        auto q_nc = qkv->Slice(2, 0, Hq, 1);
        auto k_nc = qkv->Slice(2, Hq, Hq + Hk, 1);
        auto q_ref = qkv_ref->Slice(2, 0, Hq, 1);
        auto k_ref = qkv_ref->Slice(2, Hq, Hq + Hk, 1);

        auto [oq, ok] = ApplyRotaryEmbedding(q_nc, k_nc, freqs, interleaved);
        auto [rq, rk] = run_ref(q_ref, k_ref, freqs, interleaved);
        EXPECT_EQ(oq->Dtype(), rq->Dtype());
        EXPECT_EQ(ok->Dtype(), rk->Dtype());
        test::ExpectTensorNear(
            std::make_shared<Tensor>(oq->To(DataType::kFLOAT32)),
            to_f32_vec(rq), tol);
        test::ExpectTensorNear(
            std::make_shared<Tensor>(ok->To(DataType::kFLOAT32)),
            to_f32_vec(rk), tol);

        // Non-contiguous transposed grad_output.
        std::vector<float> gq_vals(static_cast<size_t>(B * Hq * T * D));
        std::vector<float> gk_vals(static_cast<size_t>(B * Hk * T * D));
        for (size_t i = 0; i < gq_vals.size(); ++i) {
          gq_vals[i] =
              static_cast<float>(static_cast<int>((i * 11) % 23) - 11) * 0.1f;
        }
        for (size_t i = 0; i < gk_vals.size(); ++i) {
          gk_vals[i] =
              static_cast<float>(static_cast<int>((i * 7) % 19) - 9) * 0.1f;
        }
        auto gq = std::make_shared<Tensor>(gq_vals.data(),
                                           std::vector<int64_t>{B, Hq, T, D},
                                           DataType::kFLOAT32, GetDevice())
                      ->Transpose(1, 2);
        auto gk = std::make_shared<Tensor>(gk_vals.data(),
                                           std::vector<int64_t>{B, Hk, T, D},
                                           DataType::kFLOAT32, GetDevice())
                      ->Transpose(1, 2);
        EXPECT_FALSE(gq->IsContiguous());

        auto fn_q = std::make_shared<autograd::RotaryEmbedding>(interleaved);
        (void)fn_q->Apply({q_nc, freqs});
        auto gx_q = fn_q->Backward({gq})[0];
        auto fn_k = std::make_shared<autograd::RotaryEmbedding>(interleaved);
        (void)fn_k->Apply({k_nc, freqs});
        auto gx_k = fn_k->Backward({gk})[0];

        // Composite adjoint matches fused backward dtype and values (including
        // mixed BF16/FP16 input + FP32 freqs, where AccumulateGrad rejects
        // FP32 grad directly on a low-precision leaf tensor).
        auto adj_q = run_ref_bwd(gq, freqs, interleaved);
        auto adj_k = run_ref_bwd(gk, freqs, interleaved);
        EXPECT_EQ(gx_q->Dtype(), adj_q->Dtype());
        EXPECT_EQ(gx_k->Dtype(), adj_k->Dtype());
        test::ExpectTensorNear(
            std::make_shared<Tensor>(gx_q->To(DataType::kFLOAT32)),
            to_f32_vec(adj_q), tol);
        test::ExpectTensorNear(
            std::make_shared<Tensor>(gx_k->To(DataType::kFLOAT32)),
            to_f32_vec(adj_k), tol);
        if (dt == DataType::kFLOAT32) {
          auto ref_loss = sum_all(rq * gq) + sum_all(rk * gk);
          ref_loss->Backward();
          ASSERT_NE(qkv_ref->grad(), nullptr);
          auto ref_gq = qkv_ref->grad()->Slice(2, 0, Hq, 1);
          auto ref_gk = qkv_ref->grad()->Slice(2, Hq, Hq + Hk, 1);
          test::ExpectTensorNear(
              std::make_shared<Tensor>(gx_q->To(DataType::kFLOAT32)),
              to_f32_vec(ref_gq), tol);
          test::ExpectTensorNear(
              std::make_shared<Tensor>(gx_k->To(DataType::kFLOAT32)),
              to_f32_vec(ref_gk), tol);
        }
      }
    }
  }

  // Empty tensors (B=0 and T=0).
  auto freqs_empty = std::make_shared<Tensor>(std::vector<int64_t>{0, 32, 2},
                                              DataType::kFLOAT32, GetDevice());
  auto q_empty = std::make_shared<Tensor>(std::vector<int64_t>{0, 0, 2, 64},
                                          DataType::kFLOAT32, GetDevice());
  auto [eq, ek] = ApplyRotaryEmbedding(q_empty, q_empty, freqs_empty, false);
  EXPECT_EQ(eq->NumElements(), 0);
  EXPECT_EQ(ek->NumElements(), 0);

  // Single-sided requires_grad: only q requires grad, k is dropped/unused.
  auto freqs2 = PrecomputeFreqsCis(64, 2, 10000.0f, false, GetDevice());
  auto q_req = std::make_shared<Tensor>(std::vector<int64_t>{1, 2, 2, 64},
                                        DataType::kFLOAT32, GetDevice(), true);
  q_req->Fill(0.5f);
  auto k_noreq =
      std::make_shared<Tensor>(std::vector<int64_t>{1, 2, 2, 64},
                               DataType::kFLOAT32, GetDevice(), false);
  k_noreq->Fill(0.5f);
  auto [sq, sk] = ApplyRotaryEmbedding(q_req, k_noreq, freqs2, true);
  EXPECT_TRUE(sq->requires_grad());
  EXPECT_FALSE(sk->requires_grad());
  sum_all(sq)->Backward();
  ASSERT_NE(q_req->grad(), nullptr);
  EXPECT_EQ(k_noreq->grad(), nullptr);

  // freqs_cis requires_grad falls back to composite path and populates grad.
  auto freqs_req =
      std::make_shared<Tensor>(freqs2->Contiguous()->To(GetDevice()));
  freqs_req->set_requires_grad(true);
  auto q_nr = std::make_shared<Tensor>(std::vector<int64_t>{1, 2, 1, 64},
                                       DataType::kFLOAT32, GetDevice());
  q_nr->Fill(0.25f);
  auto [fq, fk] = ApplyRotaryEmbedding(q_nr, q_nr, freqs_req, false);
  (sum_all(fq) + sum_all(fk))->Backward();
  ASSERT_NE(freqs_req->grad(), nullptr);
}

TEST_P(Qwen3ArchitectureTest, ApplyRotaryEmbeddingVec4AndTransposedT) {
  auto to_f32_vec = [&](const std::shared_ptr<Tensor> &t) {
    auto c = t->IsContiguous() ? t : t->Contiguous();
    auto f = std::make_shared<Tensor>(c->To(DataType::kFLOAT32));
    auto cpu = f->To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    const auto *p = static_cast<const float *>(cpu.DataPtr());
    return std::vector<float>(p, p + cpu.NumElements());
  };

  struct Shape {
    int64_t B;
    int64_t T;
    int64_t H;
    int64_t D;
  };
  const std::vector<Shape> shapes = {
      {2, 3, 2, 8},
      {2, 3, 2, 12},
      {2, 37, 2, 64},
      {2, 64, 2, 128},
  };
  for (bool interleaved : {false, true}) {
    for (const auto &sh : shapes) {
      for (DataType dt : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        if (!GetDevice().IsCUDA() && dt != DataType::kFLOAT32) {
          continue;
        }
        const float tol = (dt == DataType::kFLOAT32) ? 1e-4f : 2e-2f;
        auto freqs =
            PrecomputeFreqsCis(sh.D, sh.T, 10000.0f, false, GetDevice());
        const size_t n = static_cast<size_t>(sh.B * sh.H * sh.D * sh.T);
        std::vector<float> q_vals(n), k_vals(n), go_vals(n);
        for (size_t i = 0; i < n; ++i) {
          q_vals[i] =
              static_cast<float>(static_cast<int>((i * 13) % 23) - 11) * 0.125f;
          k_vals[i] =
              static_cast<float>(static_cast<int>((i * 7) % 19) - 9) * 0.125f;
          go_vals[i] =
              static_cast<float>(static_cast<int>((i * 11) % 17) - 8) * 0.0625f;
        }
        auto make_t = [&](const std::vector<float> &v,
                          const std::vector<int64_t> &dims, bool req) {
          auto f = std::make_shared<Tensor>(v.data(), dims, DataType::kFLOAT32,
                                            GetDevice());
          auto t = (dt == DataType::kFLOAT32)
                       ? f
                       : std::make_shared<Tensor>(f->To(dt));
          t->set_requires_grad(req);
          return t;
        };
        // k_raw (B, H, D, T) -> Transpose(-2,-1) -> Transpose(1,2) gives
        // (B, T, H, D) with xs[1] == 1 (unit stride along T).
        auto q_nc = make_t(q_vals, {sh.B, sh.T, sh.H, sh.D}, true);
        auto k_raw = make_t(k_vals, {sh.B, sh.H, sh.D, sh.T}, true);
        auto k_t_view = k_raw->Transpose(-2, -1)->Transpose(1, 2);
        auto [oq, ok] =
            ApplyRotaryEmbedding(q_nc, k_t_view, freqs, interleaved);

        // Reference on contiguous inputs (built from requires_grad=false so
        // k_t_view does not gain a second un-traversed autograd consumer).
        auto q_ref = make_t(q_vals, {sh.B, sh.T, sh.H, sh.D}, true);
        auto k_ref_raw = make_t(k_vals, {sh.B, sh.H, sh.D, sh.T}, false);
        auto k_ref = std::make_shared<Tensor>(
            k_ref_raw->Transpose(-2, -1)->Transpose(1, 2)->Contiguous()->To(
                dt));
        k_ref->set_requires_grad(true);
        auto [oq_ref, ok_ref] =
            ApplyRotaryEmbedding(q_ref, k_ref, freqs, interleaved);

        test::ExpectTensorNear(
            std::make_shared<Tensor>(oq->To(DataType::kFLOAT32)),
            to_f32_vec(oq_ref), tol);
        test::ExpectTensorNear(
            std::make_shared<Tensor>(ok->To(DataType::kFLOAT32)),
            to_f32_vec(ok_ref), tol);

        // Backward: send transposed-T grad (B, H, D, T) into ok -> mirrors
        // attention Q @ K^T backward feeding RoPE backward with xs[1] == 1.
        auto g_raw = std::make_shared<Tensor>(
            go_vals.data(), std::vector<int64_t>{sh.B, sh.H, sh.D, sh.T},
            DataType::kFLOAT32, GetDevice());
        auto g_cast = (ok->Dtype() == DataType::kFLOAT32)
                          ? g_raw
                          : std::make_shared<Tensor>(g_raw->To(ok->Dtype()));
        auto g_t_view = g_cast->Transpose(-2, -1)->Transpose(1, 2);
        auto g_contig = g_t_view->Contiguous();
        if (ok->Dtype() == dt) {
          ok->Backward(g_t_view);
          ok_ref->Backward(g_contig);
          ASSERT_NE(k_raw->grad(), nullptr);
          ASSERT_NE(k_ref->grad(), nullptr);
          auto dk_from_raw = k_raw->grad()->Transpose(-2, -1)->Transpose(1, 2);
          test::ExpectTensorNear(
              std::make_shared<Tensor>(
                  dk_from_raw->Contiguous()->To(DataType::kFLOAT32)),
              to_f32_vec(k_ref->grad()), tol);
          oq->Backward(g_contig);
          oq_ref->Backward(g_contig);
          ASSERT_NE(q_nc->grad(), nullptr);
          ASSERT_NE(q_ref->grad(), nullptr);
          test::ExpectTensorNear(
              std::make_shared<Tensor>(q_nc->grad()->To(DataType::kFLOAT32)),
              to_f32_vec(q_ref->grad()), tol);
        } else if (GetDevice().IsCUDA()) {
          // Mixed BF16 input + FP32 freqs: AccumulateGrad rejects FP32 grad on
          // a BF16 leaf, so compare fused RotaryEmbedding::Backward directly.
          auto fn_k = std::make_shared<autograd::RotaryEmbedding>(interleaved);
          (void)fn_k->Apply({k_t_view, freqs});
          auto gx_k = fn_k->Backward({g_t_view})[0];
          auto fn_ref =
              std::make_shared<autograd::RotaryEmbedding>(interleaved);
          (void)fn_ref->Apply({k_ref, freqs});
          auto gx_ref = fn_ref->Backward({g_contig})[0];
          test::ExpectTensorNear(
              std::make_shared<Tensor>(gx_k->To(DataType::kFLOAT32)),
              to_f32_vec(gx_ref), tol);
        }
      }
    }
  }
}

INFINI_TRAIN_REGISTER_TEST(Qwen3ArchitectureTest);
