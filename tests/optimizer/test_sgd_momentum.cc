#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

namespace {

std::shared_ptr<Tensor> MakeTensorFromValues(const std::vector<float> &values,
                                             const std::vector<int64_t> &dims,
                                             Device device) {
  auto cpu = std::make_shared<Tensor>(dims, DataType::kFLOAT32, Device());
  auto *ptr = static_cast<float *>(cpu->DataPtr());
  for (size_t i = 0; i < values.size(); ++i) {
    ptr[i] = values[i];
  }
  return std::make_shared<Tensor>(cpu->To(device));
}

struct ReferenceSGDResult {
  std::vector<float> param;
  std::vector<float> momentum_buf;
};

// Analytical PyTorch torch.optim.SGD reference update over multiple steps.
ReferenceSGDResult RunReferenceSGD(const std::vector<float> &init_param,
                                   const std::vector<std::vector<float>> &grads,
                                   float lr, float momentum, float weight_decay,
                                   float dampening, bool nesterov) {
  std::vector<float> p = init_param;
  std::vector<float> v(init_param.size(), 0.0f);
  for (size_t step = 0; step < grads.size(); ++step) {
    for (size_t i = 0; i < p.size(); ++i) {
      float d_p = grads[step][i];
      if (weight_decay != 0.0f) {
        d_p += weight_decay * p[i];
      }
      if (momentum != 0.0f) {
        if (step == 0) {
          v[i] = d_p;
        } else {
          v[i] = momentum * v[i] + (1.0f - dampening) * d_p;
        }
        if (nesterov) {
          d_p = d_p + momentum * v[i];
        } else {
          d_p = v[i];
        }
      }
      p[i] -= lr * d_p;
    }
  }
  return {.param = std::move(p), .momentum_buf = std::move(v)};
}

}  // namespace

class SGDMomentumTest : public test::InfiniTrainTest {};

TEST_P(SGDMomentumTest, PlainSGDMatchesAnalyticalReference) {
  const std::vector<float> init_p = {1.0f, -2.0f, 3.5f, 0.25f};
  const std::vector<std::vector<float>> grads = {
      {0.5f, -1.0f, 2.0f, 0.4f},
      {-0.2f, 0.8f, -1.5f, 0.1f},
      {1.1f, 0.3f, 0.7f, -0.9f},
  };
  const float lr = 0.1f;

  auto param = MakeTensorFromValues(init_p, {2, 2}, GetDevice());
  param->set_requires_grad(true);
  auto opt = std::make_shared<optimizers::SGD>(
      std::vector<std::shared_ptr<Tensor>>{param}, lr);

  for (const auto &g : grads) {
    param->set_grad(MakeTensorFromValues(g, {2, 2}, GetDevice()));
    opt->Step();
  }

  const auto ref = RunReferenceSGD(init_p, grads, lr, 0.0f, 0.0f, 0.0f, false);
  test::ExpectTensorNear(param, ref.param, 1e-6f);
  EXPECT_TRUE(opt->StateDict().empty());
}

TEST_P(SGDMomentumTest, WeightDecayWithoutMomentumMatchesReference) {
  const std::vector<float> init_p = {1.5f, -0.5f, 2.0f, -3.0f};
  const std::vector<std::vector<float>> grads = {
      {0.2f, 0.4f, -0.6f, 0.8f},
      {-0.3f, 0.1f, 0.5f, -0.2f},
  };
  const float lr = 0.05f;
  const float wd = 0.02f;

  auto param = MakeTensorFromValues(init_p, {4}, GetDevice());
  param->set_requires_grad(true);
  auto opt = std::make_shared<optimizers::SGD>(
      std::vector<std::shared_ptr<Tensor>>{param}, lr, /*momentum=*/0.0f, wd);

  for (const auto &g : grads) {
    param->set_grad(MakeTensorFromValues(g, {4}, GetDevice()));
    opt->Step();
  }

  const auto ref = RunReferenceSGD(init_p, grads, lr, 0.0f, wd, 0.0f, false);
  test::ExpectTensorNear(param, ref.param, 1e-6f);
  EXPECT_TRUE(opt->StateDict().empty());
}

TEST_P(SGDMomentumTest, MomentumAndWeightDecayMatchPyTorchFormula) {
  const std::vector<float> init_p = {1.0f, -1.5f, 0.5f, 2.5f};
  const std::vector<std::vector<float>> grads = {
      {0.4f, -0.8f, 1.2f, -0.2f},
      {-0.5f, 0.3f, 0.6f, 0.9f},
      {0.7f, -0.1f, -0.4f, 0.2f},
      {0.1f, 0.5f, -0.8f, -0.6f},
  };
  const float lr = 0.1f;
  const float momentum = 0.9f;
  const float wd = 5e-4f;

  auto param = MakeTensorFromValues(init_p, {2, 2}, GetDevice());
  param->set_requires_grad(true);
  auto opt = optimizers::SGD::Create(lr, momentum, wd)({param});

  for (const auto &g : grads) {
    param->set_grad(MakeTensorFromValues(g, {2, 2}, GetDevice()));
    opt->Step();
  }

  const auto ref =
      RunReferenceSGD(init_p, grads, lr, momentum, wd, 0.0f, false);
  test::ExpectTensorNear(param, ref.param, 1e-5f);

  const auto state = opt->StateDict();
  ASSERT_TRUE(state.contains("sgd.v.0"));
  ASSERT_TRUE(state.contains("sgd.t"));
  test::ExpectTensorNear(state.at("sgd.v.0"), ref.momentum_buf, 1e-5f);
  auto t_cpu = state.at("sgd.t")->To(Device());
  EXPECT_EQ(*static_cast<const int64_t *>(t_cpu.DataPtr()),
            static_cast<int64_t>(grads.size()));
}

TEST_P(SGDMomentumTest, DampeningFirstStepMatchesPyTorchFormula) {
  const std::vector<float> init_p = {2.0f, -1.0f, 0.75f, -0.25f};
  const std::vector<std::vector<float>> grads = {
      {1.0f, -0.5f, 0.25f, 2.0f},
      {-0.5f, 1.5f, -1.0f, 0.5f},
      {0.25f, 0.25f, 0.5f, -0.75f},
  };
  const float lr = 0.1f;
  const float momentum = 0.8f;
  const float wd = 0.01f;
  const float dampening = 0.25f;

  auto param = MakeTensorFromValues(init_p, {4}, GetDevice());
  param->set_requires_grad(true);
  auto opt = std::make_shared<optimizers::SGD>(
      std::vector<std::shared_ptr<Tensor>>{param}, lr, momentum, wd, dampening,
      /*nesterov=*/false);

  for (const auto &g : grads) {
    param->set_grad(MakeTensorFromValues(g, {4}, GetDevice()));
    opt->Step();
  }

  const auto ref =
      RunReferenceSGD(init_p, grads, lr, momentum, wd, dampening, false);
  test::ExpectTensorNear(param, ref.param, 1e-5f);
  test::ExpectTensorNear(opt->StateDict().at("sgd.v.0"), ref.momentum_buf,
                         1e-5f);
}

TEST_P(SGDMomentumTest, NesterovMatchesPyTorchFormula) {
  const std::vector<float> init_p = {0.5f, -2.0f, 1.25f, 3.0f};
  const std::vector<std::vector<float>> grads = {
      {0.3f, -0.6f, 0.9f, -1.2f},
      {-0.4f, 0.2f, 0.5f, 0.8f},
      {0.6f, -0.7f, -0.2f, 0.3f},
  };
  const float lr = 0.05f;
  const float momentum = 0.9f;
  const float wd = 1e-3f;

  auto param = MakeTensorFromValues(init_p, {4}, GetDevice());
  param->set_requires_grad(true);
  auto opt = std::make_shared<optimizers::SGD>(
      std::vector<std::shared_ptr<Tensor>>{param}, lr, momentum, wd,
      /*dampening=*/0.0f, /*nesterov=*/true);

  for (const auto &g : grads) {
    param->set_grad(MakeTensorFromValues(g, {4}, GetDevice()));
    opt->Step();
  }

  const auto ref = RunReferenceSGD(init_p, grads, lr, momentum, wd, 0.0f, true);
  test::ExpectTensorNear(param, ref.param, 1e-5f);
  test::ExpectTensorNear(opt->StateDict().at("sgd.v.0"), ref.momentum_buf,
                         1e-5f);
}

TEST_P(SGDMomentumTest, StateDictRoundTripMatchesContinuousSteps) {
  const std::vector<float> init_p = {1.0f, -0.5f, 2.0f, -1.5f};
  const std::vector<std::vector<float>> grads = {
      {0.6f, -0.4f, 0.8f, -0.2f},
      {-0.3f, 0.7f, -0.5f, 0.9f},
      {0.2f, -0.1f, 0.4f, -0.6f},
      {0.5f, 0.3f, -0.7f, 0.1f},
  };
  const float lr = 0.1f;
  const float momentum = 0.85f;
  const float wd = 1e-2f;
  const float dampening = 0.2f;

  // Continuous 4-step run.
  auto p_cont = MakeTensorFromValues(init_p, {2, 2}, GetDevice());
  p_cont->set_requires_grad(true);
  auto opt_cont = optimizers::SGD::CreateNamed(
      lr, momentum, wd, dampening,
      /*nesterov=*/false)({{"conv.weight", p_cont}});
  for (const auto &g : grads) {
    p_cont->set_grad(MakeTensorFromValues(g, {2, 2}, GetDevice()));
    opt_cont->Step();
  }

  // Run 2 steps, snapshot state, load into fresh pre-step-1 SGD, run steps 3-4.
  auto p_split = MakeTensorFromValues(init_p, {2, 2}, GetDevice());
  p_split->set_requires_grad(true);
  auto opt_first = optimizers::SGD::CreateNamed(
      lr, momentum, wd, dampening,
      /*nesterov=*/false)({{"conv.weight", p_split}});
  for (size_t s = 0; s < 2; ++s) {
    p_split->set_grad(MakeTensorFromValues(grads[s], {2, 2}, GetDevice()));
    opt_first->Step();
  }
  const auto saved_state = opt_first->StateDict();
  ASSERT_TRUE(saved_state.contains("sgd.v.conv.weight"));
  ASSERT_TRUE(saved_state.contains("sgd.t"));

  auto p_resumed = std::make_shared<Tensor>(p_split->Dims(), DataType::kFLOAT32,
                                            GetDevice());
  p_resumed->CopyFrom(*p_split);
  p_resumed->set_requires_grad(true);
  auto opt_resumed = optimizers::SGD::CreateNamed(
      lr, momentum, wd, dampening,
      /*nesterov=*/false)({{"conv.weight", p_resumed}});
  // Pre-allocated buffers must exist before Step() is ever called.
  EXPECT_TRUE(opt_resumed->StateDict().contains("sgd.v.conv.weight"));
  opt_resumed->LoadStateDict(saved_state);

  for (size_t s = 2; s < grads.size(); ++s) {
    p_resumed->set_grad(MakeTensorFromValues(grads[s], {2, 2}, GetDevice()));
    opt_resumed->Step();
  }

  auto cont_cpu = p_cont->To(Device());
  const auto *cont_ptr = static_cast<const float *>(cont_cpu.DataPtr());
  std::vector<float> expected_p(cont_ptr, cont_ptr + cont_cpu.NumElements());
  test::ExpectTensorNear(p_resumed, expected_p, 1e-6f);

  auto cont_v_cpu = opt_cont->StateDict().at("sgd.v.conv.weight")->To(Device());
  const auto *cont_v_ptr = static_cast<const float *>(cont_v_cpu.DataPtr());
  std::vector<float> expected_v(cont_v_ptr,
                                cont_v_ptr + cont_v_cpu.NumElements());
  test::ExpectTensorNear(opt_resumed->StateDict().at("sgd.v.conv.weight"),
                         expected_v, 1e-6f);
  auto resumed_t = opt_resumed->StateDict().at("sgd.t")->To(Device());
  EXPECT_EQ(*static_cast<const int64_t *>(resumed_t.DataPtr()), 4);
}

TEST_P(SGDMomentumTest, PlainSGDNonFP32MatchesAnalyticalReference) {
  const std::vector<float> init_p = {1.0f, -2.0f, 3.5f, 0.25f};
  const std::vector<float> grad_vals = {0.5f, -1.0f, 2.0f, 0.4f};
  const float lr = 0.1f;
  const auto ref =
      RunReferenceSGD(init_p, {grad_vals}, lr, 0.0f, 0.0f, 0.0f, false);

  for (const DataType dtype :
       {DataType::kBFLOAT16, DataType::kFLOAT16, DataType::kFLOAT64}) {
    auto param_fp32 = MakeTensorFromValues(init_p, {2, 2}, GetDevice());
    auto param = std::make_shared<Tensor>(param_fp32->To(dtype));
    param->set_requires_grad(true);
    auto grad_fp32 = MakeTensorFromValues(grad_vals, {2, 2}, GetDevice());
    param->set_grad(std::make_shared<Tensor>(grad_fp32->To(dtype)));

    auto opt = std::make_shared<optimizers::SGD>(
        std::vector<std::shared_ptr<Tensor>>{param}, lr);
    opt->Step();

    auto out_fp32 = std::make_shared<Tensor>(param->To(DataType::kFLOAT32));
    const float tol = dtype == DataType::kFLOAT64 ? 1e-6f : 2e-2f;
    test::ExpectTensorNear(out_fp32, ref.param, tol);
  }
}

TEST_P(SGDMomentumTest, RejectsNegativeHyperparameters) {
  ONLY_CPU();
  auto param = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                        DataType::kFLOAT32, GetDevice());
  EXPECT_DEATH(optimizers::SGD({param}, 0.1f, /*momentum=*/-0.1f),
               "Invalid momentum");
  EXPECT_DEATH(optimizers::SGD({param}, 0.1f, /*momentum=*/0.0f,
                               /*weight_decay=*/-1e-4f),
               "Invalid weight_decay");
}

TEST_P(SGDMomentumTest, RejectsInvalidNesterovConfig) {
  ONLY_CPU();
  auto param = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                        DataType::kFLOAT32, GetDevice());
  EXPECT_DEATH(optimizers::SGD({param}, 0.1f, /*momentum=*/0.0f,
                               /*weight_decay=*/0.0f, /*dampening=*/0.0f,
                               /*nesterov=*/true),
               "Nesterov momentum requires");
  EXPECT_DEATH(optimizers::SGD({param}, 0.1f, /*momentum=*/0.9f,
                               /*weight_decay=*/0.0f, /*dampening=*/0.1f,
                               /*nesterov=*/true),
               "Nesterov momentum requires");
}

TEST_P(SGDMomentumTest, VectorizedOddAndUnalignedSliceSizes) {
  const float lr = 0.05f;
  const float momentum = 0.9f;
  const float wd = 5e-4f;

  // Covers scalar (< VecSize), vectorized + tail (odd), multi-block + tail,
  // and pure vectorized counts.
  for (const int64_t len :
       {int64_t{1}, int64_t{3}, int64_t{13}, int64_t{1027}, int64_t{4096}}) {
    std::vector<float> init_p(static_cast<size_t>(len));
    std::vector<std::vector<float>> grads(
        3, std::vector<float>(static_cast<size_t>(len)));
    for (int64_t i = 0; i < len; ++i) {
      init_p[i] = std::sin(static_cast<float>(i) * 0.13f);
      for (int s = 0; s < 3; ++s) {
        grads[s][i] = std::cos(static_cast<float>(i + s * 17) * 0.21f) * 0.5f;
      }
    }
    const auto ref = RunReferenceSGD(init_p, grads, lr, momentum, wd, 0.0f,
                                     /*nesterov=*/true);

    auto param = MakeTensorFromValues(init_p, {len}, GetDevice());
    param->set_requires_grad(true);
    auto opt = std::make_shared<optimizers::SGD>(
        std::vector<std::shared_ptr<Tensor>>{param}, lr, momentum, wd, 0.0f,
        /*nesterov=*/true);
    for (const auto &g : grads) {
      param->set_grad(MakeTensorFromValues(g, {len}, GetDevice()));
      opt->Step();
    }
    test::ExpectTensorNear(param, ref.param, 1e-5f);
    test::ExpectTensorNear(opt->StateDict().at("sgd.v.0"), ref.momentum_buf,
                           1e-5f);
  }

  // Non-16B-aligned tensor view (offset = 4 bytes) exercises scalar fallback.
  const int64_t slice_len = 15;
  std::vector<float> base_vals(static_cast<size_t>(slice_len + 1), 0.0f);
  std::vector<float> slice_init(static_cast<size_t>(slice_len));
  std::vector<std::vector<float>> slice_grads(
      2, std::vector<float>(static_cast<size_t>(slice_len)));
  for (int64_t i = 0; i < slice_len; ++i) {
    slice_init[i] = 0.2f * static_cast<float>(i - 7);
    base_vals[i + 1] = slice_init[i];
    slice_grads[0][i] = 0.1f * static_cast<float>((i % 5) - 2);
    slice_grads[1][i] = -0.15f * static_cast<float>((i % 7) - 3);
  }
  auto base_tensor =
      MakeTensorFromValues(base_vals, {slice_len + 1}, GetDevice());
  auto unaligned_param = std::make_shared<Tensor>(
      *base_tensor, sizeof(float), std::vector<int64_t>{slice_len});
  unaligned_param->set_requires_grad(true);
  auto opt = std::make_shared<optimizers::SGD>(
      std::vector<std::shared_ptr<Tensor>>{unaligned_param}, lr, momentum, wd);
  for (const auto &g : slice_grads) {
    unaligned_param->set_grad(
        MakeTensorFromValues(g, {slice_len}, GetDevice()));
    opt->Step();
  }
  const auto slice_ref =
      RunReferenceSGD(slice_init, slice_grads, lr, momentum, wd, 0.0f, false);
  test::ExpectTensorNear(unaligned_param, slice_ref.param, 1e-5f);

  // Verify aligned (vectorized) and unaligned-grad (scalar fallback) updates
  // produce bitwise-identical parameters and momentum buffers across steps.
  const int64_t parity_len = 64;
  std::vector<float> p_init(static_cast<size_t>(parity_len));
  std::vector<std::vector<float>> g_steps(
      4, std::vector<float>(static_cast<size_t>(parity_len)));
  for (int64_t i = 0; i < parity_len; ++i) {
    p_init[i] = std::sin(static_cast<float>(i + 1) * 0.37f) * 1.3f;
    for (int s = 0; s < 4; ++s) {
      g_steps[s][i] =
          std::cos(static_cast<float>((i + 3) * (s + 5)) * 0.19f) * 0.7f;
    }
  }
  for (const bool use_nesterov : {false, true}) {
    const float damp = use_nesterov ? 0.0f : 0.25f;
    auto p_aligned = MakeTensorFromValues(p_init, {parity_len}, GetDevice());
    auto p_unaligned = MakeTensorFromValues(p_init, {parity_len}, GetDevice());
    p_aligned->set_requires_grad(true);
    p_unaligned->set_requires_grad(true);
    auto opt_aligned = std::make_shared<optimizers::SGD>(
        std::vector<std::shared_ptr<Tensor>>{p_aligned}, lr, momentum, wd, damp,
        use_nesterov);
    auto opt_unaligned = std::make_shared<optimizers::SGD>(
        std::vector<std::shared_ptr<Tensor>>{p_unaligned}, lr, momentum, wd,
        damp, use_nesterov);
    for (const auto &g : g_steps) {
      p_aligned->set_grad(MakeTensorFromValues(g, {parity_len}, GetDevice()));
      std::vector<float> padded_g(static_cast<size_t>(parity_len + 1), 0.0f);
      for (int64_t i = 0; i < parity_len; ++i) {
        padded_g[i + 1] = g[i];
      }
      auto g_base =
          MakeTensorFromValues(padded_g, {parity_len + 1}, GetDevice());
      p_unaligned->set_grad(std::make_shared<Tensor>(
          *g_base, sizeof(float), std::vector<int64_t>{parity_len}));
      opt_aligned->Step();
      opt_unaligned->Step();
    }
    auto pa_cpu = p_aligned->To(Device());
    auto pu_cpu = p_unaligned->To(Device());
    auto va_cpu = opt_aligned->StateDict().at("sgd.v.0")->To(Device());
    auto vu_cpu = opt_unaligned->StateDict().at("sgd.v.0")->To(Device());
    const auto *pa = static_cast<const float *>(pa_cpu.DataPtr());
    const auto *pu = static_cast<const float *>(pu_cpu.DataPtr());
    const auto *va = static_cast<const float *>(va_cpu.DataPtr());
    const auto *vu = static_cast<const float *>(vu_cpu.DataPtr());
    for (int64_t i = 0; i < parity_len; ++i) {
      EXPECT_EQ(pa[i], pu[i]) << "param mismatch at idx=" << i;
      EXPECT_EQ(va[i], vu[i]) << "velocity mismatch at idx=" << i;
    }
  }
}

TEST_P(SGDMomentumTest, MultiTensorBitwiseParityAcrossChunkBoundaries) {
  // Verifies 1, 64 (aligned_mask word boundary), 108 (exact chunk boundary),
  // and 120 (multi-chunk) tensors of mixed sizes and alignments (aligned +
  // 4B-offset DDP-bucket-like views) match single-tensor SGD bitwise (0.0 ULP)
  // across multiple steps.
  const float lr = 0.075f;
  const float momentum = 0.9f;
  const float wd = 5e-4f;
  const float dampening = 0.1f;

  for (const size_t num_tensors :
       {size_t{1}, size_t{64}, size_t{108}, size_t{120}}) {
    SCOPED_TRACE("num_tensors=" + std::to_string(num_tensors));
    std::vector<std::shared_ptr<Tensor>> backing_storage;
    std::vector<std::shared_ptr<Tensor>> multi_params;
    std::vector<std::shared_ptr<Tensor>> single_params;
    std::vector<std::shared_ptr<Tensor>> single_vels;
    std::vector<int64_t> lengths(num_tensors);
    multi_params.reserve(num_tensors);
    single_params.reserve(num_tensors);

    for (size_t t = 0; t < num_tensors; ++t) {
      // Mix tiny BN-like vectors, odd lengths, and multi-block (>16384)
      // tensors to exercise binary search across multi-block offsets.
      const int64_t len = (t == 2)        ? 16385
                          : (t == 5)      ? 40000
                          : (t % 11 == 0) ? 1
                          : (t % 7 == 0)  ? 13
                          : (t % 5 == 0)  ? 2048
                                          : 37;
      lengths[t] = len;
      const bool unaligned = (t % 3 == 1);
      std::vector<float> init_vals(
          static_cast<size_t>(len + (unaligned ? 1 : 0)), 0.0f);
      for (int64_t i = 0; i < len; ++i) {
        init_vals[static_cast<size_t>(i + (unaligned ? 1 : 0))] =
            std::sin(static_cast<float>(t * 97 + i) * 0.17f);
      }
      auto base_m = MakeTensorFromValues(
          init_vals, {static_cast<int64_t>(init_vals.size())}, GetDevice());
      auto base_s = MakeTensorFromValues(
          init_vals, {static_cast<int64_t>(init_vals.size())}, GetDevice());
      backing_storage.push_back(base_m);
      backing_storage.push_back(base_s);
      const size_t byte_off = unaligned ? sizeof(float) : 0u;
      auto pm = std::make_shared<Tensor>(*base_m, byte_off,
                                         std::vector<int64_t>{len});
      auto ps = std::make_shared<Tensor>(*base_s, byte_off,
                                         std::vector<int64_t>{len});
      pm->set_requires_grad(true);
      ps->set_requires_grad(true);
      multi_params.push_back(pm);
      single_params.push_back(ps);
    }

    auto opt_multi = std::make_shared<optimizers::SGD>(
        multi_params, lr, momentum, wd, dampening, /*nesterov=*/false);
    std::vector<std::shared_ptr<optimizers::SGD>> single_opts;
    single_opts.reserve(num_tensors);
    for (const auto &ps : single_params) {
      single_opts.push_back(std::make_shared<optimizers::SGD>(
          std::vector<std::shared_ptr<Tensor>>{ps}, lr, momentum, wd, dampening,
          /*nesterov=*/false));
    }

    for (int step = 0; step < 3; ++step) {
      std::vector<std::shared_ptr<Tensor>> step_grads;
      step_grads.reserve(num_tensors);
      for (size_t t = 0; t < num_tensors; ++t) {
        const int64_t len = lengths[t];
        const bool unaligned_g = (t % 4 == 2);
        std::vector<float> g_vals(
            static_cast<size_t>(len + (unaligned_g ? 1 : 0)), 0.0f);
        for (int64_t i = 0; i < len; ++i) {
          g_vals[static_cast<size_t>(i + (unaligned_g ? 1 : 0))] = std::cos(
              static_cast<float>((step + 1) * 31 + t * 19 + i) * 0.23f);
        }
        auto g_base = MakeTensorFromValues(
            g_vals, {static_cast<int64_t>(g_vals.size())}, GetDevice());
        backing_storage.push_back(g_base);
        auto g_view =
            std::make_shared<Tensor>(*g_base, unaligned_g ? sizeof(float) : 0u,
                                     std::vector<int64_t>{len});
        multi_params[t]->set_grad(g_view);
        single_params[t]->set_grad(g_view);
        step_grads.push_back(g_view);
      }

      if (num_tensors == 1u &&
          Dispatcher::Instance().HasKernel(
              {GetDevice().type(), "SGDAccumulateGradMultiTensor"})) {
        // Also exercise the 1-tensor multi-tensor kernel directly on CUDA.
        auto v_map = opt_multi->StateDict();
        std::vector<std::shared_ptr<Tensor>> v_vec{v_map.at("sgd.v.0")};
        auto kernel = Dispatcher::Instance().GetKernel(
            {GetDevice().type(), "SGDAccumulateGradMultiTensor"});
        kernel.Call<void, const std::vector<std::shared_ptr<Tensor>> &,
                    const std::vector<std::shared_ptr<Tensor>> &,
                    const std::vector<std::shared_ptr<Tensor>> &, float, float,
                    float, float, bool, int64_t>(
            step_grads, multi_params, v_vec, lr, momentum, wd, dampening,
            /*nesterov=*/false, static_cast<int64_t>(step + 1));
      } else {
        opt_multi->Step();
      }
      for (auto &so : single_opts) {
        so->Step();
      }
    }

    const auto multi_state = opt_multi->StateDict();
    for (size_t t = 0; t < num_tensors; ++t) {
      auto pm_cpu = multi_params[t]->To(Device());
      auto ps_cpu = single_params[t]->To(Device());
      const auto *pm_ptr = static_cast<const float *>(pm_cpu.DataPtr());
      const auto *ps_ptr = static_cast<const float *>(ps_cpu.DataPtr());
      for (int64_t i = 0; i < lengths[t]; ++i) {
        EXPECT_EQ(pm_ptr[i], ps_ptr[i])
            << "param mismatch tensor=" << t << " idx=" << i;
      }
      auto vm_cpu = multi_state.at("sgd.v." + std::to_string(t))->To(Device());
      auto vs_cpu = single_opts[t]->StateDict().at("sgd.v.0")->To(Device());
      const auto *vm_ptr = static_cast<const float *>(vm_cpu.DataPtr());
      const auto *vs_ptr = static_cast<const float *>(vs_cpu.DataPtr());
      for (int64_t i = 0; i < lengths[t]; ++i) {
        EXPECT_EQ(vm_ptr[i], vs_ptr[i])
            << "velocity mismatch tensor=" << t << " idx=" << i;
      }
    }
  }

  // Cover momentum=0 with weight_decay!=0 (empty velocities) across multiple
  // tensors including multi-block (>16384) lengths.
  {
    const std::vector<int64_t> wd_lens{1, 17, 16385, 32768};
    std::vector<std::shared_ptr<Tensor>> mp;
    std::vector<std::shared_ptr<Tensor>> sp;
    std::vector<std::shared_ptr<optimizers::SGD>> so;
    for (size_t t = 0; t < wd_lens.size(); ++t) {
      std::vector<float> vals(static_cast<size_t>(wd_lens[t]));
      for (int64_t i = 0; i < wd_lens[t]; ++i) {
        vals[i] = std::sin(static_cast<float>(t * 53 + i) * 0.13f);
      }
      auto pm = MakeTensorFromValues(vals, {wd_lens[t]}, GetDevice());
      auto ps = MakeTensorFromValues(vals, {wd_lens[t]}, GetDevice());
      pm->set_requires_grad(true);
      ps->set_requires_grad(true);
      mp.push_back(pm);
      sp.push_back(ps);
      so.push_back(std::make_shared<optimizers::SGD>(
          std::vector<std::shared_ptr<Tensor>>{ps}, lr, /*momentum=*/0.0f, wd,
          /*dampening=*/0.0f, /*nesterov=*/false));
    }
    auto opt_m = std::make_shared<optimizers::SGD>(
        mp, lr, /*momentum=*/0.0f, wd, /*dampening=*/0.0f, /*nesterov=*/false);
    for (int step = 0; step < 2; ++step) {
      for (size_t t = 0; t < wd_lens.size(); ++t) {
        std::vector<float> g_vals(static_cast<size_t>(wd_lens[t]));
        for (int64_t i = 0; i < wd_lens[t]; ++i) {
          g_vals[i] =
              std::cos(static_cast<float>(step * 17 + t * 7 + i) * 0.19f);
        }
        auto g = MakeTensorFromValues(g_vals, {wd_lens[t]}, GetDevice());
        mp[t]->set_grad(g);
        sp[t]->set_grad(g);
      }
      opt_m->Step();
      for (auto &o : so) {
        o->Step();
      }
    }
    for (size_t t = 0; t < wd_lens.size(); ++t) {
      auto pm_cpu = mp[t]->To(Device());
      auto ps_cpu = sp[t]->To(Device());
      const auto *pm_ptr = static_cast<const float *>(pm_cpu.DataPtr());
      const auto *ps_ptr = static_cast<const float *>(ps_cpu.DataPtr());
      for (int64_t i = 0; i < wd_lens[t]; ++i) {
        EXPECT_EQ(pm_ptr[i], ps_ptr[i]);
      }
    }
  }

  // Cover FP64 (VecSize=2), BF16 and FP16 (VecSize=8) through multi-tensor SGD.
  for (const DataType dt :
       {DataType::kFLOAT64, DataType::kBFLOAT16, DataType::kFLOAT16}) {
    const std::vector<int64_t> dt_lens{3, 16, 20000};
    std::vector<std::shared_ptr<Tensor>> mp;
    std::vector<std::shared_ptr<Tensor>> sp;
    std::vector<std::shared_ptr<optimizers::SGD>> so;
    for (size_t t = 0; t < dt_lens.size(); ++t) {
      std::vector<float> vals(static_cast<size_t>(dt_lens[t]));
      for (int64_t i = 0; i < dt_lens[t]; ++i) {
        vals[i] = std::sin(static_cast<float>(t * 41 + i) * 0.11f);
      }
      auto pm_f = MakeTensorFromValues(vals, {dt_lens[t]}, GetDevice());
      auto pm = std::make_shared<Tensor>(pm_f->To(dt));
      auto ps = std::make_shared<Tensor>(pm_f->To(dt));
      pm->set_requires_grad(true);
      ps->set_requires_grad(true);
      mp.push_back(pm);
      sp.push_back(ps);
      so.push_back(std::make_shared<optimizers::SGD>(
          std::vector<std::shared_ptr<Tensor>>{ps}, lr, momentum, wd, dampening,
          /*nesterov=*/false));
    }
    auto opt_m =
        std::make_shared<optimizers::SGD>(mp, lr, momentum, wd, dampening,
                                          /*nesterov=*/false);
    for (int step = 0; step < 2; ++step) {
      for (size_t t = 0; t < dt_lens.size(); ++t) {
        std::vector<float> g_vals(static_cast<size_t>(dt_lens[t]));
        for (int64_t i = 0; i < dt_lens[t]; ++i) {
          g_vals[i] =
              std::cos(static_cast<float>(step * 23 + t * 5 + i) * 0.17f);
        }
        auto gf = MakeTensorFromValues(g_vals, {dt_lens[t]}, GetDevice());
        auto g = std::make_shared<Tensor>(gf->To(dt));
        mp[t]->set_grad(g);
        sp[t]->set_grad(g);
      }
      opt_m->Step();
      for (auto &o : so) {
        o->Step();
      }
    }
    for (size_t t = 0; t < dt_lens.size(); ++t) {
      auto pm_cpu = mp[t]->To(Device());
      auto ps_cpu = sp[t]->To(Device());
      ASSERT_EQ(pm_cpu.SizeInBytes(), ps_cpu.SizeInBytes());
      EXPECT_EQ(
          std::memcmp(pm_cpu.DataPtr(), ps_cpu.DataPtr(), pm_cpu.SizeInBytes()),
          0)
          << "dtype=" << static_cast<int>(dt) << " tensor=" << t;
    }
  }
}

INFINI_TRAIN_REGISTER_TEST(SGDMomentumTest);
