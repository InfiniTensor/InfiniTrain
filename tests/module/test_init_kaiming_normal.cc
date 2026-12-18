#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <thread>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class InitKaimingNormalTest : public test::InfiniTrainTest {};

TEST_P(InitKaimingNormalTest, DeterministicAndAdvancesGenerator) {
  std::mt19937 gen1(12345);
  std::mt19937 gen2(12345);

  auto t1 = std::make_shared<Tensor>(std::vector<int64_t>{16, 8, 3, 3},
                                     DataType::kFLOAT32, GetDevice());
  auto t2 = std::make_shared<Tensor>(std::vector<int64_t>{16, 8, 3, 3},
                                     DataType::kFLOAT32, GetDevice());
  auto t3 = std::make_shared<Tensor>(std::vector<int64_t>{16, 8, 3, 3},
                                     DataType::kFLOAT32, GetDevice());

  nn::init::KaimingNormal(t1, 0.0f, nn::init::KaimingMode::kFanOut,
                          nn::init::NonLinearityType::kReLU, &gen1);
  nn::init::KaimingNormal(t2, 0.0f, nn::init::KaimingMode::kFanOut,
                          nn::init::NonLinearityType::kReLU, &gen2);
  // Second call on gen1 must advance the RNG state and yield distinct values.
  nn::init::KaimingNormal(t3, 0.0f, nn::init::KaimingMode::kFanOut,
                          nn::init::NonLinearityType::kReLU, &gen1);

  auto t1_cpu = t1->To(Device());
  auto t2_cpu = t2->To(Device());
  auto t3_cpu = t3->To(Device());
  const auto *d1 = static_cast<const float *>(t1_cpu.DataPtr());
  const auto *d2 = static_cast<const float *>(t2_cpu.DataPtr());
  const auto *d3 = static_cast<const float *>(t3_cpu.DataPtr());

  bool any_diff = false;
  for (size_t i = 0; i < t1_cpu.NumElements(); ++i) {
    EXPECT_FLOAT_EQ(d1[i], d2[i]) << "Mismatch at index " << i;
    if (d1[i] != d3[i]) {
      any_diff = true;
    }
  }
  EXPECT_TRUE(any_diff);
}

TEST_P(InitKaimingNormalTest, DefaultGeneratorProducesDistinctTensors) {
  auto w1 = std::make_shared<Tensor>(std::vector<int64_t>{32, 32, 3, 3},
                                     DataType::kFLOAT32, GetDevice());
  auto w2 = std::make_shared<Tensor>(std::vector<int64_t>{32, 32, 3, 3},
                                     DataType::kFLOAT32, GetDevice());

  nn::init::KaimingNormal(w1, 0.0f, nn::init::KaimingMode::kFanOut,
                          nn::init::NonLinearityType::kReLU);
  nn::init::KaimingNormal(w2, 0.0f, nn::init::KaimingMode::kFanOut,
                          nn::init::NonLinearityType::kReLU);

  auto w1_cpu = w1->To(Device());
  auto w2_cpu = w2->To(Device());
  const auto *d1 = static_cast<const float *>(w1_cpu.DataPtr());
  const auto *d2 = static_cast<const float *>(w2_cpu.DataPtr());

  bool any_diff = false;
  for (size_t i = 0; i < w1_cpu.NumElements(); ++i) {
    if (d1[i] != d2[i]) {
      any_diff = true;
      break;
    }
  }
  EXPECT_TRUE(any_diff);
}

TEST_P(InitKaimingNormalTest, MatchesExpectedFanInAndFanOutVariance) {
  std::mt19937 gen(2026);

  // [C_out=64, C_in=32, kH=3, kW=3] -> fan_in = 288, fan_out = 576.
  auto fan_in_t = std::make_shared<Tensor>(std::vector<int64_t>{64, 32, 3, 3},
                                           DataType::kFLOAT32, GetDevice());
  nn::init::KaimingNormal(fan_in_t, 0.2f, nn::init::KaimingMode::kFanIn,
                          nn::init::NonLinearityType::kLeakyReLU, &gen);

  auto fan_out_t = std::make_shared<Tensor>(std::vector<int64_t>{64, 32, 3, 3},
                                            DataType::kFLOAT32, GetDevice());
  nn::init::KaimingNormal(fan_out_t, 0.0f, nn::init::KaimingMode::kFanOut,
                          nn::init::NonLinearityType::kReLU, &gen);

  auto check_stats = [](const std::shared_ptr<Tensor> &tensor,
                        double expected_std) {
    auto cpu = tensor->To(Device());
    const auto *data = static_cast<const float *>(cpu.DataPtr());
    const size_t n = cpu.NumElements();
    double sum = 0.0;
    double sum_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
      sum += data[i];
      sum_sq += static_cast<double>(data[i]) * data[i];
    }
    const double mean = sum / static_cast<double>(n);
    const double variance = sum_sq / static_cast<double>(n) - mean * mean;
    const double sample_std = std::sqrt(variance);
    EXPECT_NEAR(mean, 0.0, 5e-3);
    EXPECT_NEAR(sample_std, expected_std, expected_std * 0.05);
  };

  const double expected_fan_in_std =
      std::sqrt(2.0 / (1.0 + 0.2 * 0.2)) / std::sqrt(32.0 * 9.0);
  const double expected_fan_out_std = std::sqrt(2.0) / std::sqrt(64.0 * 9.0);
  check_stats(fan_in_t, expected_fan_in_std);
  check_stats(fan_out_t, expected_fan_out_std);
}

TEST_P(InitKaimingNormalTest, ZeroElementTensorIsNoOp) {
  std::mt19937 gen(7);
  auto empty = std::make_shared<Tensor>(std::vector<int64_t>{0, 4, 3, 3},
                                        DataType::kFLOAT32, GetDevice());
  auto ret = nn::init::KaimingNormal(empty, 0.0f, nn::init::KaimingMode::kFanIn,
                                     nn::init::NonLinearityType::kReLU, &gen);
  EXPECT_EQ(ret.get(), empty.get());
  EXPECT_EQ(ret->NumElements(), 0);
}

TEST_P(InitKaimingNormalTest, NormalAndUniformPointerOverloadsAndDefaultRng) {
  std::mt19937 gen_n1(4242);
  std::mt19937 gen_n2(4242);
  auto n1 = std::make_shared<Tensor>(std::vector<int64_t>{8, 16},
                                     DataType::kFLOAT32, GetDevice());
  auto n2 = std::make_shared<Tensor>(std::vector<int64_t>{8, 16},
                                     DataType::kFLOAT32, GetDevice());
  auto n3 = std::make_shared<Tensor>(std::vector<int64_t>{8, 16},
                                     DataType::kFLOAT32, GetDevice());
  nn::init::Normal(n1, 0.5f, 0.25f, &gen_n1);
  nn::init::Normal(n2, 0.5f, 0.25f, &gen_n2);
  nn::init::Normal(n3, 0.5f, 0.25f, &gen_n1);

  auto n1_cpu = n1->To(Device());
  auto n2_cpu = n2->To(Device());
  auto n3_cpu = n3->To(Device());
  const auto *nd1 = static_cast<const float *>(n1_cpu.DataPtr());
  const auto *nd2 = static_cast<const float *>(n2_cpu.DataPtr());
  const auto *nd3 = static_cast<const float *>(n3_cpu.DataPtr());
  bool normal_advanced = false;
  for (size_t i = 0; i < n1_cpu.NumElements(); ++i) {
    EXPECT_FLOAT_EQ(nd1[i], nd2[i]);
    if (nd1[i] != nd3[i]) {
      normal_advanced = true;
    }
  }
  EXPECT_TRUE(normal_advanced);

  // Uniform pointer overload: deterministic, in [a, b], and advances generator.
  std::mt19937 gen_u1(9001);
  std::mt19937 gen_u2(9001);
  auto u1 = std::make_shared<Tensor>(std::vector<int64_t>{16, 8},
                                     DataType::kFLOAT32, GetDevice());
  auto u2 = std::make_shared<Tensor>(std::vector<int64_t>{16, 8},
                                     DataType::kFLOAT32, GetDevice());
  auto u3 = std::make_shared<Tensor>(std::vector<int64_t>{16, 8},
                                     DataType::kFLOAT32, GetDevice());
  nn::init::Uniform(u1, -0.5f, 0.75f, &gen_u1);
  nn::init::Uniform(u2, -0.5f, 0.75f, &gen_u2);
  nn::init::Uniform(u3, -0.5f, 0.75f, &gen_u1);

  auto u1_cpu = u1->To(Device());
  auto u2_cpu = u2->To(Device());
  auto u3_cpu = u3->To(Device());
  const auto *ud1 = static_cast<const float *>(u1_cpu.DataPtr());
  const auto *ud2 = static_cast<const float *>(u2_cpu.DataPtr());
  const auto *ud3 = static_cast<const float *>(u3_cpu.DataPtr());
  bool uniform_advanced = false;
  for (size_t i = 0; i < u1_cpu.NumElements(); ++i) {
    EXPECT_FLOAT_EQ(ud1[i], ud2[i]);
    EXPECT_GE(ud1[i], -0.5f);
    EXPECT_LE(ud1[i], 0.75f);
    if (ud1[i] != ud3[i]) {
      uniform_advanced = true;
    }
  }
  EXPECT_TRUE(uniform_advanced);

  // Default RNG must advance across consecutive Normal/Uniform calls.
  auto def_a = std::make_shared<Tensor>(std::vector<int64_t>{64},
                                        DataType::kFLOAT32, GetDevice());
  auto def_b = std::make_shared<Tensor>(std::vector<int64_t>{64},
                                        DataType::kFLOAT32, GetDevice());
  nn::init::Uniform(def_a, -1.0f, 1.0f);
  nn::init::Uniform(def_b, -1.0f, 1.0f);
  auto da_cpu = def_a->To(Device());
  auto db_cpu = def_b->To(Device());
  const auto *pa = static_cast<const float *>(da_cpu.DataPtr());
  const auto *pb = static_cast<const float *>(db_cpu.DataPtr());
  bool distinct_default = false;
  for (size_t i = 0; i < 64u; ++i) {
    if (pa[i] != pb[i]) {
      distinct_default = true;
      break;
    }
  }
  EXPECT_TRUE(distinct_default);

  // Thread-local default PRNG gives independent threads identical sequences.
  if (!IsAccelerator()) {
    std::vector<float> t1_vals(32, 0.0f);
    std::vector<float> t2_vals(32, 0.0f);
    auto run_thread = [](std::vector<float> *out) {
      auto t = std::make_shared<Tensor>(std::vector<int64_t>{32},
                                        DataType::kFLOAT32, Device());
      nn::init::Normal(t, 0.0f, 1.0f);
      const auto *ptr = static_cast<const float *>(t->DataPtr());
      out->assign(ptr, ptr + 32);
    };
    std::thread th1(run_thread, &t1_vals);
    std::thread th2(run_thread, &t2_vals);
    th1.join();
    th2.join();
    for (size_t i = 0; i < 32u; ++i) {
      EXPECT_FLOAT_EQ(t1_vals[i], t2_vals[i]);
    }
  }
}

TEST_P(InitKaimingNormalTest, ArangeRangeValidation) {
  auto empty = nn::init::Arange(5, 5, DataType::kINT64, GetDevice());
  EXPECT_EQ(empty->NumElements(), 0u);
  if (!IsAccelerator()) {
    EXPECT_DEATH(nn::init::Arange(5, 3, DataType::kINT64, GetDevice()),
                 "Arange requires end >= start");
  }
}

INFINI_TRAIN_REGISTER_TEST(InitKaimingNormalTest);
