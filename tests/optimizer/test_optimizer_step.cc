#include <stddef.h>
#include <stdint.h>

#include <cmath>
#include <initializer_list>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class OptimizerStepTest : public infini_train::test::InfiniTrainTest {};

TEST_P(OptimizerStepTest, SGDStep) {
  auto param = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice());
  param->set_requires_grad(true);
  param->Fill(1.0f);
  auto optimizer = std::make_shared<optimizers::SGD>(
      std::vector<std::shared_ptr<Tensor>>{param}, 0.01);
  optimizer->ZeroGrad();
  optimizer->Step();
}

TEST_P(OptimizerStepTest, AdamStep) {
  auto param = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice());
  param->set_requires_grad(true);
  param->Fill(1.0f);
  auto optimizer = std::make_shared<optimizers::Adam>(
      std::vector<std::shared_ptr<Tensor>>{param}, 0.001);
  optimizer->ZeroGrad();
  optimizer->Step();
}

TEST_P(OptimizerStepTest, ZeroGrad) {
  auto param = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice());
  param->set_requires_grad(true);
  auto optimizer = std::make_shared<optimizers::SGD>(
      std::vector<std::shared_ptr<Tensor>>{param}, 0.01);
  optimizer->ZeroGrad();
}

TEST_P(OptimizerStepTest, ZeroGradWithNone) {
  auto param = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice());
  param->set_requires_grad(true);
  auto optimizer = std::make_shared<optimizers::SGD>(
      std::vector<std::shared_ptr<Tensor>>{param}, 0.01);
  optimizer->ZeroGrad(false);
}

TEST_P(OptimizerStepTest, SGDMultiParams) {
  std::vector<std::shared_ptr<Tensor>> params;
  for (int i = 0; i < 3; ++i) {
    auto param = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                          DataType::kFLOAT32, GetDevice());
    param->set_requires_grad(true);
    params.push_back(param);
  }
  auto optimizer = std::make_shared<optimizers::SGD>(params, 0.01);
  EXPECT_NE(optimizer, nullptr);
  optimizer->ZeroGrad();
}

TEST_P(OptimizerStepTest, SGDVectorizedAndTailShapes) {
  constexpr float kLr = 0.05f;
  for (const int64_t len : {int64_t{3}, int64_t{275}, int64_t{1024}}) {
    SCOPED_TRACE(::testing::Message() << "len=" << len);
    const size_t n = static_cast<size_t>(len);
    std::vector<float> p_vals(n);
    std::vector<float> g_vals(n);
    std::vector<float> expected(n);
    for (size_t i = 0; i < n; ++i) {
      p_vals[i] =
          static_cast<float>(static_cast<int>((i * 7) % 19) - 9) * 0.25f;
      g_vals[i] =
          static_cast<float>(static_cast<int>((i * 11) % 17) - 8) * 0.125f;
      expected[i] = p_vals[i] - kLr * g_vals[i];
    }
    auto param =
        std::make_shared<Tensor>(p_vals.data(), std::vector<int64_t>{len},
                                 DataType::kFLOAT32, GetDevice());
    auto grad =
        std::make_shared<Tensor>(g_vals.data(), std::vector<int64_t>{len},
                                 DataType::kFLOAT32, GetDevice());
    param->set_requires_grad(true);
    param->set_grad(grad);
    auto optimizer = std::make_shared<optimizers::SGD>(
        std::vector<std::shared_ptr<Tensor>>{param}, kLr);
    optimizer->Step();
    test::ExpectTensorNear(param, expected, 1e-6f);
  }
}

TEST_P(OptimizerStepTest, AdamVectorizedAndTailShapes) {
  constexpr float kLr = 0.01f;
  constexpr float kBeta1 = 0.9f;
  constexpr float kBeta2 = 0.999f;
  constexpr float kEps = 1e-8f;
  for (const int64_t len : {int64_t{3}, int64_t{275}, int64_t{1024}}) {
    SCOPED_TRACE(::testing::Message() << "len=" << len);
    const size_t n = static_cast<size_t>(len);
    std::vector<float> p_vals(n);
    std::vector<float> g1_vals(n);
    std::vector<float> g2_vals(n);
    std::vector<float> expected(n);
    for (size_t i = 0; i < n; ++i) {
      const double p0 =
          static_cast<double>(static_cast<int>((i * 5) % 13) - 6) * 0.25;
      const double g1 =
          static_cast<double>(static_cast<int>((i * 9) % 15) - 7) * 0.1;
      const double g2 =
          static_cast<double>(static_cast<int>((i * 3) % 11) - 5) * 0.1;
      p_vals[i] = static_cast<float>(p0);
      g1_vals[i] = static_cast<float>(g1);
      g2_vals[i] = static_cast<float>(g2);
      double m = 0.0;
      double v = 0.0;
      double p = p0;
      for (int step = 1; step <= 2; ++step) {
        const double g = step == 1 ? g1 : g2;
        m = kBeta1 * m + (1.0 - kBeta1) * g;
        v = kBeta2 * v + (1.0 - kBeta2) * g * g;
        const double m_hat = m / (1.0 - std::pow(kBeta1, step));
        const double v_hat = v / (1.0 - std::pow(kBeta2, step));
        p -= kLr * m_hat / (std::sqrt(v_hat) + kEps);
      }
      expected[i] = static_cast<float>(p);
    }
    auto param =
        std::make_shared<Tensor>(p_vals.data(), std::vector<int64_t>{len},
                                 DataType::kFLOAT32, GetDevice());
    auto g1 =
        std::make_shared<Tensor>(g1_vals.data(), std::vector<int64_t>{len},
                                 DataType::kFLOAT32, GetDevice());
    auto g2 =
        std::make_shared<Tensor>(g2_vals.data(), std::vector<int64_t>{len},
                                 DataType::kFLOAT32, GetDevice());
    param->set_requires_grad(true);
    auto optimizer = std::make_shared<optimizers::Adam>(
        std::vector<std::shared_ptr<Tensor>>{param}, kLr, kBeta1, kBeta2, kEps);
    param->set_grad(g1);
    optimizer->Step();
    param->set_grad(g2);
    optimizer->Step();
    test::ExpectTensorNear(param, expected, 1e-5f);
  }
}

TEST_P(OptimizerStepTest, SGDBFloat16VectorizedAndTail) {
  SKIP_CPU();
  constexpr int64_t kLen = 275;
  constexpr float kLr = 0.25f;
  std::vector<float> p_vals(kLen);
  std::vector<float> g_vals(kLen);
  std::vector<float> expected(kLen);
  for (int64_t i = 0; i < kLen; ++i) {
    // Exact in BF16.
    p_vals[static_cast<size_t>(i)] =
        static_cast<float>(((i * 7) % 17) - 8) * 0.5f;
    g_vals[static_cast<size_t>(i)] =
        static_cast<float>(((i * 5) % 13) - 6) * 0.5f;
    expected[static_cast<size_t>(i)] =
        p_vals[static_cast<size_t>(i)] - kLr * g_vals[static_cast<size_t>(i)];
  }
  auto p_fp32 =
      std::make_shared<Tensor>(p_vals.data(), std::vector<int64_t>{kLen},
                               DataType::kFLOAT32, GetDevice());
  auto g_fp32 =
      std::make_shared<Tensor>(g_vals.data(), std::vector<int64_t>{kLen},
                               DataType::kFLOAT32, GetDevice());
  auto param = std::make_shared<Tensor>(p_fp32->To(DataType::kBFLOAT16));
  auto grad = std::make_shared<Tensor>(g_fp32->To(DataType::kBFLOAT16));
  param->set_requires_grad(true);
  param->set_grad(grad);
  auto optimizer = std::make_shared<optimizers::SGD>(
      std::vector<std::shared_ptr<Tensor>>{param}, kLr);
  optimizer->Step();
  auto param_fp32 = std::make_shared<Tensor>(param->To(DataType::kFLOAT32));
  test::ExpectTensorNear(param_fp32, expected, 1e-5f);
}

TEST_P(OptimizerStepTest, MultiTensorSGDAndAdamAcrossChunksAndAliasing) {
  constexpr int kNumParams = 70;
  constexpr float kLr = 0.01f;
  constexpr float kBeta1 = 0.9f;
  constexpr float kBeta2 = 0.999f;
  constexpr float kEps = 1e-8f;
  const std::vector<int64_t> lens = {1, 3, 4, 7, 16, 257, 1024};

  std::vector<std::shared_ptr<Tensor>> sgd_params;
  std::vector<std::shared_ptr<Tensor>> adam_params;
  std::vector<std::vector<float>> init_p(kNumParams);
  std::vector<std::vector<float>> init_g(kNumParams);
  for (int i = 0; i < kNumParams; ++i) {
    const int64_t len = lens[static_cast<size_t>(i) % lens.size()];
    init_p[static_cast<size_t>(i)].resize(static_cast<size_t>(len));
    init_g[static_cast<size_t>(i)].resize(static_cast<size_t>(len));
    for (int64_t j = 0; j < len; ++j) {
      init_p[static_cast<size_t>(i)][static_cast<size_t>(j)] =
          static_cast<float>(((i * 5 + j * 3) % 13) - 6) * 0.25f;
      init_g[static_cast<size_t>(i)][static_cast<size_t>(j)] =
          static_cast<float>(((i * 7 + j * 11) % 11) - 5) * 0.1f;
    }
    auto sp = std::make_shared<Tensor>(init_p[static_cast<size_t>(i)].data(),
                                       std::vector<int64_t>{len},
                                       DataType::kFLOAT32, GetDevice());
    auto ap = std::make_shared<Tensor>(init_p[static_cast<size_t>(i)].data(),
                                       std::vector<int64_t>{len},
                                       DataType::kFLOAT32, GetDevice());
    sp->set_requires_grad(true);
    ap->set_requires_grad(true);
    if (i != 17) {
      auto sg = std::make_shared<Tensor>(init_g[static_cast<size_t>(i)].data(),
                                         std::vector<int64_t>{len},
                                         DataType::kFLOAT32, GetDevice());
      auto ag = std::make_shared<Tensor>(init_g[static_cast<size_t>(i)].data(),
                                         std::vector<int64_t>{len},
                                         DataType::kFLOAT32, GetDevice());
      sp->set_grad(sg);
      ap->set_grad(ag);
    }
    sgd_params.push_back(sp);
    adam_params.push_back(ap);
  }
  // Append an aliased parameter (same tensor as index 4) to verify overlap
  // flushes preserve sequential update semantics.
  sgd_params.push_back(sgd_params[4]);

  auto sgd = std::make_shared<optimizers::SGD>(sgd_params, kLr);
  sgd->Step();
  auto adam = std::make_shared<optimizers::Adam>(adam_params, kLr, kBeta1,
                                                 kBeta2, kEps);
  adam->Step();

  const double bc_m = 1.0 - kBeta1;
  const double bc_v = 1.0 - kBeta2;
  for (int i = 0; i < kNumParams; ++i) {
    const auto &pv = init_p[static_cast<size_t>(i)];
    const auto &gv = init_g[static_cast<size_t>(i)];
    std::vector<float> exp_sgd = pv;
    std::vector<float> exp_adam = pv;
    if (i != 17) {
      const float mult = (i == 4) ? 2.0f : 1.0f;
      for (size_t j = 0; j < pv.size(); ++j) {
        exp_sgd[j] = pv[j] - mult * kLr * gv[j];
        const double g = gv[j];
        const double m = (1.0 - kBeta1) * g;
        const double v = (1.0 - kBeta2) * g * g;
        exp_adam[j] = static_cast<float>(
            pv[j] - kLr * (m / bc_m) / (std::sqrt(v / bc_v) + kEps));
      }
    }
    test::ExpectTensorNear(sgd_params[static_cast<size_t>(i)], exp_sgd, 1e-6f);
    test::ExpectTensorNear(adam_params[static_cast<size_t>(i)], exp_adam,
                           1e-5f);
  }
}

INFINI_TRAIN_REGISTER_TEST(OptimizerStepTest);
