#include <stddef.h>
#include <stdint.h>

#include <cmath>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradElementwiseForwardTest
    : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradElementwiseForwardTest, AddForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(2.0f);
  auto add_fn = std::make_shared<autograd::Add>();
  auto result = add_fn->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{2, 3}));
}

TEST_P(AutogradElementwiseForwardTest, SubForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(5.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(3.0f);
  auto sub_fn = std::make_shared<autograd::Sub>();
  auto result = sub_fn->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradElementwiseForwardTest, MulForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(2.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(3.0f);
  auto mul_fn = std::make_shared<autograd::Mul>();
  auto result = mul_fn->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradElementwiseForwardTest, DivForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(6.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(2.0f);
  auto div_fn = std::make_shared<autograd::Div>();
  auto result = div_fn->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradElementwiseForwardTest, NegForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(5.0f);
  auto neg_fn = std::make_shared<autograd::Neg>();
  auto result = neg_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradElementwiseForwardTest, SinForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(0.0f);
  auto sin_fn = std::make_shared<autograd::Sin>();
  auto result = sin_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradElementwiseForwardTest, CosForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(0.0f);
  auto cos_fn = std::make_shared<autograd::Cos>();
  auto result = cos_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradElementwiseForwardTest, TanhForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(0.0f);
  auto tanh_fn = std::make_shared<autograd::Tanh>();
  auto result = tanh_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradElementwiseForwardTest, ExpForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto exp_fn = std::make_shared<autograd::Exp>();
  auto result = exp_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradElementwiseForwardTest, LogForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(2.0f);
  auto log_fn = std::make_shared<autograd::Log>();
  auto result = log_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradElementwiseForwardTest, ReciprocalForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(2.0f);
  auto reciprocal_fn = std::make_shared<autograd::Reciprocal>();
  auto result = reciprocal_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradElementwiseForwardTest, PowForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(2.0f);
  auto pow_fn = std::make_shared<autograd::Pow>(2.0f);
  auto result = pow_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradElementwiseForwardTest, RsqrtForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(4.0f);
  auto rsqrt_fn = std::make_shared<autograd::Rsqrt>();
  auto result = rsqrt_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradElementwiseForwardTest, SigmoidForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(0.0f);
  auto sigmoid_fn = std::make_shared<autograd::Sigmoid>();
  auto result = sigmoid_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradElementwiseForwardTest, AddScalarForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto add_scalar_fn = std::make_shared<autograd::AddScalar>(2.0f);
  auto result = add_scalar_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradElementwiseForwardTest, MulScalarForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(2.0f);
  auto mul_scalar_fn = std::make_shared<autograd::MulScalar>(3.0f);
  auto result = mul_scalar_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradElementwiseForwardTest, LtForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(5.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(3.0f);
  auto lt_fn = std::make_shared<autograd::Lt>();
  auto result = lt_fn->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradElementwiseForwardTest, LeForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(3.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(3.0f);
  auto le_fn = std::make_shared<autograd::Le>();
  auto result = le_fn->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradElementwiseForwardTest, GtForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(5.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(3.0f);
  auto gt_fn = std::make_shared<autograd::Gt>();
  auto result = gt_fn->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradElementwiseForwardTest, GeForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(3.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(3.0f);
  auto ge_fn = std::make_shared<autograd::Ge>();
  auto result = ge_fn->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradElementwiseForwardTest, EqualsForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(3.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(3.0f);
  auto eq_fn = std::make_shared<autograd::Equals>();
  auto result = eq_fn->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradElementwiseForwardTest, AndForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(1.0f);
  auto and_fn = std::make_shared<autograd::And>();
  auto result = and_fn->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradElementwiseForwardTest, OrForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(0.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(1.0f);
  auto or_fn = std::make_shared<autograd::Or>();
  auto result = or_fn->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradElementwiseForwardTest, VectorizedUnaryAndPowSquare) {
  const std::vector<int64_t> sizes{3, 275, 1024};
  for (int64_t sz : sizes) {
    SCOPED_TRACE(::testing::Message() << "sz=" << sz);
    std::vector<float> vals(static_cast<size_t>(sz));
    std::vector<float> exp_sq(static_cast<size_t>(sz));
    std::vector<float> exp_cube(static_cast<size_t>(sz));
    for (int64_t i = 0; i < sz; ++i) {
      const float v = static_cast<float>((i % 13) - 6) * 0.5f;
      vals[static_cast<size_t>(i)] = v;
      exp_sq[static_cast<size_t>(i)] = v * v;
      exp_cube[static_cast<size_t>(i)] = v * v * v;
    }
    auto a = std::make_shared<Tensor>(vals.data(), std::vector<int64_t>{sz},
                                      DataType::kFLOAT32, GetDevice());
    test::ExpectTensorFloatEqual(
        std::make_shared<autograd::Pow>(2.0f)->Apply({a})[0], exp_sq);
    test::ExpectTensorNear(std::make_shared<autograd::Pow>(3.0f)->Apply({a})[0],
                           exp_cube, 1e-4f);
  }
}

TEST_P(AutogradElementwiseForwardTest,
       MixedPrecisionArithmeticMatchesPromotedFP32) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Mixed FP32/BF16/FP16 vectorized fast path is CUDA-only";
  }
  auto make_f32 = [&](const std::vector<int64_t> &dims, float offset) {
    int64_t n = 1;
    for (int64_t d : dims) {
      n *= d;
    }
    std::vector<float> vals(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
      float v = std::sin(static_cast<float>(i) * 0.13f + offset) * 2.5f;
      if (std::fabs(v) < 0.25f) {
        v = (v >= 0.0f) ? 0.5f : -0.5f;
      }
      vals[static_cast<size_t>(i)] = v;
    }
    if (n == 0) {
      return std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice());
    }
    return std::make_shared<Tensor>(vals.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  };
  auto to_f32_vec = [](const std::shared_ptr<Tensor> &t) {
    Tensor cpu = t->To(Device());
    const float *p = static_cast<const float *>(cpu.DataPtr());
    return std::vector<float>(p, p + cpu.NumElements());
  };
  auto check_all_ops = [&](const std::shared_ptr<Tensor> &a,
                           const std::shared_ptr<Tensor> &b,
                           const std::string &tag) {
    SCOPED_TRACE(tag);
    auto a_ref = a->Dtype() == DataType::kFLOAT32
                     ? a
                     : std::make_shared<Tensor>(a->To(DataType::kFLOAT32));
    auto b_ref = b->Dtype() == DataType::kFLOAT32
                     ? b
                     : std::make_shared<Tensor>(b->To(DataType::kFLOAT32));
    auto out_add = a + b;
    auto out_sub = a - b;
    auto out_mul = a * b;
    auto out_div = a / b;
    EXPECT_EQ(out_add->Dtype(), DataType::kFLOAT32);
    EXPECT_EQ(out_sub->Dtype(), DataType::kFLOAT32);
    EXPECT_EQ(out_mul->Dtype(), DataType::kFLOAT32);
    EXPECT_EQ(out_div->Dtype(), DataType::kFLOAT32);
    test::ExpectTensorFloatEqual(out_add, to_f32_vec(a_ref + b_ref));
    test::ExpectTensorFloatEqual(out_sub, to_f32_vec(a_ref - b_ref));
    test::ExpectTensorFloatEqual(out_mul, to_f32_vec(a_ref * b_ref));
    test::ExpectTensorFloatEqual(out_div, to_f32_vec(a_ref / b_ref));
  };

  for (DataType narrow : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
    const std::string nt = narrow == DataType::kBFLOAT16 ? "bf16" : "fp16";
    // Contiguous no-broadcast (aligned multiple of 4 and with scalar tail).
    for (int64_t sz : {0, 3, 4, 19, 1024, 1027}) {
      auto a_f = make_f32({sz}, 0.1f);
      auto b_f = make_f32({sz}, 1.7f);
      auto a_n = std::make_shared<Tensor>(a_f->To(narrow));
      auto b_n = std::make_shared<Tensor>(b_f->To(narrow));
      check_all_ops(a_f, b_n, nt + "_f32_n_sz" + std::to_string(sz));
      check_all_ops(a_n, b_f, nt + "_n_f32_sz" + std::to_string(sz));
    }
    // Contig-last row broadcast (e.g. RowParallelLinear output [B,T,C] + bias
    // [C]).
    for (int64_t cols : {4, 16, 128, 768}) {
      auto a_f = make_f32({5, 7, cols}, 0.3f);
      auto b_f = make_f32({cols}, -0.9f);
      auto a_n = std::make_shared<Tensor>(a_f->To(narrow));
      auto b_n = std::make_shared<Tensor>(b_f->To(narrow));
      check_all_ops(a_n, b_f, nt + "_bcast_n_f32_c" + std::to_string(cols));
      check_all_ops(a_f, b_n, nt + "_bcast_f32_n_c" + std::to_string(cols));
    }
    // Unaligned slice fallback & non-multiple-of-4 broadcast cols.
    {
      auto a_f = make_f32({20}, 0.2f)->Slice(0, 1, 17);
      auto b_n = std::make_shared<Tensor>(make_f32({20}, 1.1f)->To(narrow))
                     ->Slice(0, 1, 17);
      check_all_ops(a_f, b_n, nt + "_unaligned");
      auto c_n = std::make_shared<Tensor>(make_f32({4, 10}, 0.5f)->To(narrow));
      auto d_f = make_f32({10}, -0.4f);
      check_all_ops(c_n, d_f, nt + "_bcast_odd_cols");
    }
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradElementwiseForwardTest);
