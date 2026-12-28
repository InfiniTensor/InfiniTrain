#include <stddef.h>

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace {

using namespace infini_train;

std::vector<float> ReadFloatTensor(const Tensor &tensor) {
  Tensor cpu_copy(tensor.Dims(), DataType::kFLOAT32, Device());
  cpu_copy.CopyFrom(tensor);
  const float *ptr = static_cast<const float *>(cpu_copy.DataPtr());
  return std::vector<float>(ptr, ptr + cpu_copy.NumElements());
}

size_t TotalOpFallbackCopies() {
  size_t total = 0;
  for (const auto &entry : StrideFeedback::Instance().GetStats()) {
    if (entry.first == "AccumulateGrad" || entry.first == "ViewBackward") {
      continue;
    }
    total += entry.second.fallback_copies;
  }
  return total;
}

std::shared_ptr<Tensor> MakeArangeTensor(const std::vector<int64_t> &dims,
                                         Device device, float start = 0.0f,
                                         float step = 1.0f) {
  int64_t numel = 1;
  for (int64_t d : dims) {
    numel *= d;
  }
  std::vector<float> host(static_cast<size_t>(numel));
  for (int64_t i = 0; i < numel; ++i) {
    host[static_cast<size_t>(i)] = start + static_cast<float>(i) * step;
  }
  return std::make_shared<Tensor>(host.data(), dims, DataType::kFLOAT32,
                                  device);
}

class StridedElementwiseTest : public infini_train::test::InfiniTrainTest {};

TEST_P(StridedElementwiseTest, UnaryForwardAndBackwardOnStridedViews) {
  StrideFeedback::Instance().Reset();

  auto x = MakeArangeTensor({3, 4}, GetDevice(), 1.0f, 0.25f);
  x->RequiresGrad();
  auto ref_x = MakeArangeTensor({3, 4}, GetDevice(), 1.0f, 0.25f);
  ref_x->RequiresGrad();

  // Transposed + sliced non-contiguous view: (3, 4) -> T(0, 1) -> (4, 3) ->
  // Slice(0, 1, 4, 2) -> (2, 3)
  auto v = x->Transpose(0, 1)->Slice(0, 1, 4, 2);
  EXPECT_FALSE(v->IsContiguous());

  auto ref_v = ref_x->Transpose(0, 1)->Slice(0, 1, 4, 2)->Contiguous();
  EXPECT_TRUE(ref_v->IsContiguous());

  auto out = (-v->Sin())->Exp() * 2.0f + 0.5f;
  auto ref_out = (-ref_v->Sin())->Exp() * 2.0f + 0.5f;

  const auto got_out = ReadFloatTensor(*out);
  const auto exp_out = ReadFloatTensor(*ref_out);
  ASSERT_EQ(got_out.size(), exp_out.size());
  for (size_t i = 0; i < got_out.size(); ++i) {
    EXPECT_NEAR(got_out[i], exp_out[i], 1e-5f);
  }

  auto grad = MakeArangeTensor({2, 3}, GetDevice(), 0.5f, 0.5f);
  out->Backward(grad);
  ref_out->Backward(grad);

  ASSERT_NE(x->grad(), nullptr);
  ASSERT_NE(ref_x->grad(), nullptr);
  const auto got_grad = ReadFloatTensor(*x->grad());
  const auto exp_grad = ReadFloatTensor(*ref_x->grad());
  ASSERT_EQ(got_grad.size(), exp_grad.size());
  for (size_t i = 0; i < got_grad.size(); ++i) {
    EXPECT_NEAR(got_grad[i], exp_grad[i], 1e-5f);
  }

  // Zero fallback copies should be triggered by Unary ops.
  if (GetDevice().IsCPU() || GetDevice().IsCUDA()) {
    EXPECT_EQ(TotalOpFallbackCopies(), 0U);
  }
}

TEST_P(StridedElementwiseTest, BinaryForwardAndBackwardNoBroadcastStrided) {
  StrideFeedback::Instance().Reset();

  auto a = MakeArangeTensor({2, 3, 4}, GetDevice(), 1.0f, 0.5f);
  auto b = MakeArangeTensor({2, 4, 3}, GetDevice(), 2.0f, 0.25f);
  a->RequiresGrad();
  b->RequiresGrad();

  auto ref_a = MakeArangeTensor({2, 3, 4}, GetDevice(), 1.0f, 0.5f);
  auto ref_b = MakeArangeTensor({2, 4, 3}, GetDevice(), 2.0f, 0.25f);
  ref_a->RequiresGrad();
  ref_b->RequiresGrad();

  // Both inputs are non-contiguous with different stride patterns:
  // a_v: (2, 3, 2) via Slice(2, 0, 4, 2)
  // b_v: (2, 3, 2) via Transpose(1, 2) -> Slice(2, 1, 3, 1)
  auto a_v = a->Slice(2, 0, 4, 2);
  auto b_v = b->Transpose(1, 2)->Slice(2, 1, 3, 1);
  EXPECT_FALSE(a_v->IsContiguous());
  EXPECT_FALSE(b_v->IsContiguous());

  auto ref_a_v = ref_a->Slice(2, 0, 4, 2)->Contiguous();
  auto ref_b_v = ref_b->Transpose(1, 2)->Slice(2, 1, 3, 1)->Contiguous();

  auto out = (a_v * b_v + a_v) / (b_v - a_v * 0.1f);
  auto ref_out = (ref_a_v * ref_b_v + ref_a_v) / (ref_b_v - ref_a_v * 0.1f);

  const auto got_out = ReadFloatTensor(*out);
  const auto exp_out = ReadFloatTensor(*ref_out);
  ASSERT_EQ(got_out.size(), exp_out.size());
  for (size_t i = 0; i < got_out.size(); ++i) {
    EXPECT_NEAR(got_out[i], exp_out[i], 1e-4f);
  }

  auto grad = MakeArangeTensor({2, 3, 2}, GetDevice(), 0.2f, 0.3f);
  out->Backward(grad);
  ref_out->Backward(grad);

  const auto got_ga = ReadFloatTensor(*a->grad());
  const auto exp_ga = ReadFloatTensor(*ref_a->grad());
  ASSERT_EQ(got_ga.size(), exp_ga.size());
  for (size_t i = 0; i < got_ga.size(); ++i) {
    EXPECT_NEAR(got_ga[i], exp_ga[i], 1e-4f);
  }

  const auto got_gb = ReadFloatTensor(*b->grad());
  const auto exp_gb = ReadFloatTensor(*ref_b->grad());
  ASSERT_EQ(got_gb.size(), exp_gb.size());
  for (size_t i = 0; i < got_gb.size(); ++i) {
    EXPECT_NEAR(got_gb[i], exp_gb[i], 1e-4f);
  }

  if (GetDevice().IsCPU() || GetDevice().IsCUDA()) {
    EXPECT_EQ(TotalOpFallbackCopies(), 0U);
  }
}

TEST_P(StridedElementwiseTest, RopeStyleBroadcastBinaryForwardAndBackward) {
  StrideFeedback::Instance().Reset();

  // Mirrors RoPE ApplyRotaryEmbedding:
  // xq: (B=2, H=2, T=3, D=4), cos_sin: (1, 1, T=3, D=4)
  auto xq = MakeArangeTensor({2, 2, 3, 4}, GetDevice(), -1.0f, 0.1f);
  auto cos_sin = MakeArangeTensor({1, 1, 3, 4}, GetDevice(), 0.5f, 0.05f);
  xq->RequiresGrad();
  cos_sin->RequiresGrad();

  auto ref_xq = MakeArangeTensor({2, 2, 3, 4}, GetDevice(), -1.0f, 0.1f);
  auto ref_cs = MakeArangeTensor({1, 1, 3, 4}, GetDevice(), 0.5f, 0.05f);
  ref_xq->RequiresGrad();
  ref_cs->RequiresGrad();

  auto xq_left = xq->Slice(3, 0, 2, 1);
  auto xq_right = xq->Slice(3, 2, 4, 1);
  auto cos_v = cos_sin->Slice(3, 0, 2, 1);
  auto sin_v = cos_sin->Slice(3, 2, 4, 1);
  EXPECT_FALSE(xq_left->IsContiguous());
  EXPECT_FALSE(cos_v->IsContiguous());

  auto out = xq_left * cos_v - xq_right * sin_v;

  auto ref_out = ref_xq->Slice(3, 0, 2, 1)->Contiguous() *
                     ref_cs->Slice(3, 0, 2, 1)->Contiguous() -
                 ref_xq->Slice(3, 2, 4, 1)->Contiguous() *
                     ref_cs->Slice(3, 2, 4, 1)->Contiguous();

  const auto got_out = ReadFloatTensor(*out);
  const auto exp_out = ReadFloatTensor(*ref_out);
  ASSERT_EQ(got_out.size(), exp_out.size());
  for (size_t i = 0; i < got_out.size(); ++i) {
    EXPECT_NEAR(got_out[i], exp_out[i], 1e-5f);
  }

  auto grad = MakeArangeTensor({2, 2, 3, 2}, GetDevice(), 0.1f, 0.07f);
  out->Backward(grad);
  ref_out->Backward(grad);

  const auto got_gx = ReadFloatTensor(*xq->grad());
  const auto exp_gx = ReadFloatTensor(*ref_xq->grad());
  ASSERT_EQ(got_gx.size(), exp_gx.size());
  for (size_t i = 0; i < got_gx.size(); ++i) {
    EXPECT_NEAR(got_gx[i], exp_gx[i], 1e-4f);
  }

  const auto got_gcs = ReadFloatTensor(*cos_sin->grad());
  const auto exp_gcs = ReadFloatTensor(*ref_cs->grad());
  ASSERT_EQ(got_gcs.size(), exp_gcs.size());
  for (size_t i = 0; i < got_gcs.size(); ++i) {
    EXPECT_NEAR(got_gcs[i], exp_gcs[i], 1e-4f);
  }

  if (GetDevice().IsCPU() || GetDevice().IsCUDA()) {
    EXPECT_EQ(TotalOpFallbackCopies(), 0U);
  }
}

TEST_P(StridedElementwiseTest, FillOnStridedViewAndOverlapGuard) {
  auto x = MakeArangeTensor({3, 4}, GetDevice(), 1.0f, 1.0f);
  auto sub = x->Slice(1, 0, 4, 2);  // columns 0 and 2
  EXPECT_FALSE(sub->IsContiguous());

  sub->Fill(-7.0f);
  // Only columns 0 and 2 of the underlying storage should be updated.
  EXPECT_EQ(ReadFloatTensor(*x),
            (std::vector<float>{-7.0f, 2.0f, -7.0f, 4.0f, -7.0f, 6.0f, -7.0f,
                                8.0f, -7.0f, 10.0f, -7.0f, 12.0f}));

  // In-place Fill on an expanded (internally overlapping) view must fail.
  auto base = MakeArangeTensor({1, 3}, GetDevice(), 1.0f, 1.0f);
  auto expanded = base->Expand({2, 3});
  EXPECT_DEATH((void)expanded->Fill(0.0f), "internal storage overlap");
}

TEST_P(StridedElementwiseTest, CastOnStridedView) {
  StrideFeedback::Instance().Reset();

  auto x = MakeArangeTensor({2, 3}, GetDevice(), 1.0f, 1.0f);
  auto t = x->Transpose(0, 1);  // (3, 2)
  EXPECT_FALSE(t->IsContiguous());

  auto as_int = std::make_shared<Tensor>(t->To(DataType::kINT64));
  EXPECT_TRUE(as_int->IsContiguous());
  EXPECT_EQ(as_int->Dims(), (std::vector<int64_t>{3, 2}));

  Tensor back_f32 = as_int->To(DataType::kFLOAT32);
  EXPECT_EQ(ReadFloatTensor(back_f32),
            (std::vector<float>{1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f}));
  if (GetDevice().IsCPU() || GetDevice().IsCUDA()) {
    EXPECT_EQ(TotalOpFallbackCopies(), 0U);
  }
}

TEST_P(StridedElementwiseTest, BinaryBackwardRowAndColReduceFastPaths) {
  StrideFeedback::Instance().Reset();

  auto check_case = [&](int64_t rows, int64_t cols, bool col_reduce, int op,
                        DataType dtype, float tol) {
    const std::vector<int64_t> a_dims{rows, cols};
    const std::vector<int64_t> b_dims = col_reduce
                                            ? std::vector<int64_t>{1, cols}
                                            : std::vector<int64_t>{rows, 1};

    std::vector<float> a_host(static_cast<size_t>(rows * cols));
    for (size_t i = 0; i < a_host.size(); ++i) {
      a_host[i] = 0.5f + 0.01f * static_cast<float>((i % 31) + 1);
    }
    const size_t b_numel = static_cast<size_t>(col_reduce ? cols : rows);
    std::vector<float> b_host(b_numel);
    for (size_t i = 0; i < b_numel; ++i) {
      b_host[i] = 1.25f + 0.02f * static_cast<float>((i % 19) + 1);
    }
    std::vector<float> g_host(static_cast<size_t>(rows * cols));
    for (size_t i = 0; i < g_host.size(); ++i) {
      g_host[i] = -0.3f + 0.015f * static_cast<float>((i % 23) + 1);
    }

    auto make_tensor = [&](const std::vector<float> &host,
                           const std::vector<int64_t> &dims) {
      auto t = std::make_shared<Tensor>(host.data(), dims, DataType::kFLOAT32,
                                        GetDevice());
      return dtype == DataType::kFLOAT32
                 ? t
                 : std::make_shared<Tensor>(t->To(dtype));
    };

    auto a = make_tensor(a_host, a_dims);
    auto b = make_tensor(b_host, b_dims);
    auto g = make_tensor(g_host, a_dims);
    a->RequiresGrad();
    b->RequiresGrad();

    // Compute exact reference from the quantized (FP32 or BF16) inputs.
    const auto a_ref = dtype == DataType::kFLOAT32
                           ? a_host
                           : ReadFloatTensor(a->To(DataType::kFLOAT32));
    const auto b_ref = dtype == DataType::kFLOAT32
                           ? b_host
                           : ReadFloatTensor(b->To(DataType::kFLOAT32));
    const auto g_ref = dtype == DataType::kFLOAT32
                           ? g_host
                           : ReadFloatTensor(g->To(DataType::kFLOAT32));

    std::shared_ptr<Tensor> out;
    switch (op) {
      case 0:
        out = a * b;
        break;
      case 1:
        out = a + b;
        break;
      case 2:
        out = a - b;
        break;
      default:
        out = a / b;
        break;
    }
    out->Backward(g);

    ASSERT_NE(a->grad(), nullptr);
    ASSERT_NE(b->grad(), nullptr);
    const auto ga = dtype == DataType::kFLOAT32
                        ? ReadFloatTensor(*a->grad())
                        : ReadFloatTensor(a->grad()->To(DataType::kFLOAT32));
    const auto gb = dtype == DataType::kFLOAT32
                        ? ReadFloatTensor(*b->grad())
                        : ReadFloatTensor(b->grad()->To(DataType::kFLOAT32));

    std::vector<double> exp_gb(b_numel, 0.0);
    for (int64_t r = 0; r < rows; ++r) {
      for (int64_t c = 0; c < cols; ++c) {
        const size_t idx = static_cast<size_t>(r * cols + c);
        const size_t b_idx = static_cast<size_t>(col_reduce ? c : r);
        const double av = a_ref[idx];
        const double bv = b_ref[b_idx];
        const double gv = g_ref[idx];
        double exp_ga = 0.0;
        double dgb = 0.0;
        if (op == 0) {
          exp_ga = gv * bv;
          dgb = gv * av;
        } else if (op == 1) {
          exp_ga = gv;
          dgb = gv;
        } else if (op == 2) {
          exp_ga = gv;
          dgb = -gv;
        } else {
          exp_ga = gv / bv;
          dgb = -gv * av / (bv * bv);
        }
        EXPECT_NEAR(ga[idx], static_cast<float>(exp_ga), tol);
        exp_gb[b_idx] += dgb;
      }
    }
    for (size_t i = 0; i < b_numel; ++i) {
      EXPECT_NEAR(gb[i], static_cast<float>(exp_gb[i]), tol);
    }
  };

  // Row-reduce (R, C) x (R, 1): multi-warp aligned and odd tail C.
  for (int op = 0; op < 4; ++op) {
    check_case(64, 256, /*col_reduce=*/false, op, DataType::kFLOAT32, 1e-3f);
    check_case(17, 37, /*col_reduce=*/false, op, DataType::kFLOAT32, 1e-3f);
  }
  if (GetDevice().IsCUDA()) {
    check_case(64, 256, /*col_reduce=*/false, /*op=*/0, DataType::kBFLOAT16,
               2e-1f);
  }

  // Col-reduce (R, C) x (1, C): multi-block partial buffer and odd tail C.
  for (int op = 0; op < 4; ++op) {
    check_case(128, 256, /*col_reduce=*/true, op, DataType::kFLOAT32, 1e-3f);
    check_case(35, 37, /*col_reduce=*/true, op, DataType::kFLOAT32, 1e-3f);
  }
  if (GetDevice().IsCUDA()) {
    check_case(128, 256, /*col_reduce=*/true, /*op=*/0, DataType::kBFLOAT16,
               2e-1f);
  }

  if (GetDevice().IsCPU() || GetDevice().IsCUDA()) {
    EXPECT_EQ(TotalOpFallbackCopies(), 0U);
  }
}

TEST_P(StridedElementwiseTest, CastVectorizedAndStridedFastPaths) {
  StrideFeedback::Instance().Reset();
  const auto dev = GetDevice();

  // Contiguous BF16 <-> FP32: aligned multiple of 8 and odd tail (not div by
  // 8).
  if (dev.IsCUDA()) {
    for (int64_t n : {static_cast<int64_t>(7), static_cast<int64_t>(8),
                      static_cast<int64_t>(256), static_cast<int64_t>(275)}) {
      auto x = MakeArangeTensor({n}, dev, -3.5f, 0.25f);
      auto x_bf16 = std::make_shared<Tensor>(x->To(DataType::kBFLOAT16));
      auto x_back = std::make_shared<Tensor>(x_bf16->To(DataType::kFLOAT32));
      const auto ref = ReadFloatTensor(*x);
      const auto got = ReadFloatTensor(*x_back);
      ASSERT_EQ(got.size(), static_cast<size_t>(n));
      for (size_t i = 0; i < got.size(); ++i) {
        EXPECT_NEAR(got[i], ref[i], 0.5f);
      }
    }

    // Strided contiguous-last (stride[-1] == 1): 4D transposed/expanded Q/K
    // (2, 4, 3, 16) -> Transpose(1, 2) -> (2, 3, 4, 16), BF16 <-> FP32.
    auto q_f32 = MakeArangeTensor({2, 4, 3, 16}, dev, 0.0f, 0.125f);
    auto q_bf16 = std::make_shared<Tensor>(q_f32->To(DataType::kBFLOAT16));
    auto q_t = q_bf16->Transpose(1, 2);
    EXPECT_FALSE(q_t->IsContiguous());
    auto q_t_f32 = std::make_shared<Tensor>(q_t->To(DataType::kFLOAT32));
    auto q_t_ref = q_f32->Transpose(1, 2)->Contiguous();
    const auto got_qt = ReadFloatTensor(*q_t_f32);
    const auto ref_qt = ReadFloatTensor(*q_t_ref);
    ASSERT_EQ(got_qt.size(), ref_qt.size());
    for (size_t i = 0; i < got_qt.size(); ++i) {
      EXPECT_NEAR(got_qt[i], ref_qt[i], 0.25f);
    }

    // Reverse direction: FP32 transposed -> BF16 (aligned cols = 16).
    auto q_t_bf16 = std::make_shared<Tensor>(
        q_f32->Transpose(1, 2)->To(DataType::kBFLOAT16));
    const auto got_qtb = ReadFloatTensor(q_t_bf16->To(DataType::kFLOAT32));
    for (size_t i = 0; i < got_qtb.size(); ++i) {
      EXPECT_NEAR(got_qtb[i], ref_qt[i], 0.25f);
    }

    // Interleaved RoPE stride[-1] == 2 (even phase=0 and odd phase=1) inside a
    // larger QKV-like BF16 tensor: (3, 32) -> slice {16, 16} -> even/odd.
    auto qkv_f32 = MakeArangeTensor({3, 32}, dev, 1.0f, 0.5f);
    auto qkv_bf16 = std::make_shared<Tensor>(qkv_f32->To(DataType::kBFLOAT16));
    auto q_slice = qkv_bf16->Slice(1, 0, 16, 1);  // (3, 16), stride=(32, 1)
    auto pairs = q_slice->View({3, 8, 2})->Split({1, 1}, -1);
    auto even = pairs[0]->Squeeze(-1);  // (3, 8), stride=(32, 2), phase=0
    auto odd = pairs[1]->Squeeze(-1);   // (3, 8), stride=(32, 2), phase=1
    const auto got_even = ReadFloatTensor(even->To(DataType::kFLOAT32));
    const auto got_odd = ReadFloatTensor(odd->To(DataType::kFLOAT32));
    const auto ref_qkv = ReadFloatTensor(*qkv_f32);
    for (int64_t r = 0; r < 3; ++r) {
      for (int64_t c = 0; c < 8; ++c) {
        EXPECT_NEAR(got_even[static_cast<size_t>(r * 8 + c)],
                    ref_qkv[static_cast<size_t>(r * 32 + 2 * c)], 0.5f);
        EXPECT_NEAR(got_odd[static_cast<size_t>(r * 8 + c)],
                    ref_qkv[static_cast<size_t>(r * 32 + 2 * c + 1)], 0.5f);
      }
    }

    // Boundary check: 15-element buffer, even slice cols=8 (indices 0,2,...,14)
    // must NOT over-read element 15 and must fall back cleanly to FastDivMod.
    auto odd_len_f32 = MakeArangeTensor({15}, dev, 1.0f, 1.0f);
    auto odd_len_bf16 =
        std::make_shared<Tensor>(odd_len_f32->To(DataType::kBFLOAT16));
    auto even_15 = odd_len_bf16->Slice(0, 0, 15, 2);  // (8,), stride=(2,)
    const auto got_15 = ReadFloatTensor(even_15->To(DataType::kFLOAT32));
    ASSERT_EQ(got_15.size(), 8U);
    for (size_t i = 0; i < 8; ++i) {
      EXPECT_NEAR(got_15[i], static_cast<float>(1 + 2 * i), 0.125f);
    }
  }

  // Non-multiple-of-8 3D transposed cast (exercises FastDivMod generic path).
  auto g = MakeArangeTensor({3, 5, 7}, dev, 0.0f, 1.0f);
  auto gt = g->Permute({2, 0, 1});
  auto gt_i64 = std::make_shared<Tensor>(gt->To(DataType::kINT64));
  const auto got_g = ReadFloatTensor(gt_i64->To(DataType::kFLOAT32));
  const auto ref_g = ReadFloatTensor(*gt->Contiguous());
  EXPECT_EQ(got_g, ref_g);
  if (GetDevice().IsCPU() || GetDevice().IsCUDA()) {
    EXPECT_EQ(TotalOpFallbackCopies(), 0U);
  }
}

TEST_P(StridedElementwiseTest, BinaryVectorizedAndFastDivModPaths) {
  StrideFeedback::Instance().Reset();
  const auto dev = GetDevice();

  // Contiguous vectorized binary forward (aligned + tail).
  for (int64_t n : {static_cast<int64_t>(16), static_cast<int64_t>(19),
                    static_cast<int64_t>(256)}) {
    auto a = MakeArangeTensor({n}, dev, 1.0f, 0.5f);
    auto b = MakeArangeTensor({n}, dev, 2.0f, -0.25f);
    auto out = a * b;
    const auto got = ReadFloatTensor(*out);
    for (int64_t i = 0; i < n; ++i) {
      const float av = 1.0f + 0.5f * static_cast<float>(i);
      const float bv = 2.0f - 0.25f * static_cast<float>(i);
      EXPECT_NEAR(got[static_cast<size_t>(i)], av * bv, 1e-3f);
    }
  }

  // BMode=0 (R,C)x(R,1), BMode=1 (R,C)x(1,C), BMode=2 RoPE (B,T,H,D)x(1,T,1,D)
  // with b_stride[-1] == 2 (aligned cols = 16).
  auto x = MakeArangeTensor({5, 16}, dev, 0.5f, 0.25f);
  auto r_scale = MakeArangeTensor({5, 1}, dev, 1.0f, 0.5f);
  auto c_scale = MakeArangeTensor({1, 16}, dev, 2.0f, 0.125f);
  const auto got_r = ReadFloatTensor(*(x * r_scale));
  const auto got_c = ReadFloatTensor(*(x * c_scale));
  for (int64_t r = 0; r < 5; ++r) {
    for (int64_t c = 0; c < 16; ++c) {
      const size_t idx = static_cast<size_t>(r * 16 + c);
      const float xv = 0.5f + 0.25f * static_cast<float>(idx);
      EXPECT_NEAR(got_r[idx], xv * (1.0f + 0.5f * static_cast<float>(r)),
                  1e-4f);
      EXPECT_NEAR(got_c[idx], xv * (2.0f + 0.125f * static_cast<float>(c)),
                  1e-4f);
    }
  }

  auto rope_a = MakeArangeTensor({2, 3, 4, 16}, dev, 0.1f, 0.05f);
  auto freqs = MakeArangeTensor({1, 3, 1, 16, 2}, dev, 0.5f, 0.01f);
  auto cos_v = freqs->Slice(-1, 0, 1, 1)->Squeeze(-1);  // stride[-1] == 2
  const auto got_rope = ReadFloatTensor(*(rope_a * cos_v));
  const auto ref_a = ReadFloatTensor(*rope_a);
  const auto ref_f = ReadFloatTensor(*freqs);
  for (int64_t b = 0; b < 2; ++b) {
    for (int64_t t = 0; t < 3; ++t) {
      for (int64_t h = 0; h < 4; ++h) {
        for (int64_t d = 0; d < 16; ++d) {
          const size_t ai = static_cast<size_t>(((b * 3 + t) * 4 + h) * 16 + d);
          const size_t fi = static_cast<size_t>((t * 16 + d) * 2);
          EXPECT_NEAR(got_rope[ai], ref_a[ai] * ref_f[fi], 1e-3f);
        }
      }
    }
  }

  // Backward no-broadcast strided: stride[-1] == 2 (even & odd) for Sub.
  auto g_buf = MakeArangeTensor({3, 16}, dev, 0.25f, 0.25f);
  auto g_pairs = g_buf->View({3, 8, 2})->Split({1, 1}, -1);
  const auto ref_g = ReadFloatTensor(*g_buf);
  for (int phase : {0, 1}) {
    auto u = MakeArangeTensor({3, 8}, dev, 1.0f, 1.0f)->RequiresGrad();
    auto v = MakeArangeTensor({3, 8}, dev, 2.0f, -0.5f)->RequiresGrad();
    auto diff = u - v;
    auto g_view = g_pairs[phase]->Squeeze(-1);  // (3, 8), stride=(16, 2)
    diff->Backward(g_view);
    const auto got_gu = ReadFloatTensor(*u->grad());
    const auto got_gv = ReadFloatTensor(*v->grad());
    for (int64_t r = 0; r < 3; ++r) {
      for (int64_t c = 0; c < 8; ++c) {
        const float gv = ref_g[static_cast<size_t>(r * 16 + 2 * c + phase)];
        EXPECT_NEAR(got_gu[static_cast<size_t>(r * 8 + c)], gv, 1e-4f);
        EXPECT_NEAR(got_gv[static_cast<size_t>(r * 8 + c)], -gv, 1e-4f);
      }
    }
  }

  if (GetDevice().IsCPU() || GetDevice().IsCUDA()) {
    EXPECT_EQ(TotalOpFallbackCopies(), 0U);
  }
}

TEST_P(StridedElementwiseTest,
       CastStridedTransposeCoversOddBatchedAndExpandedShapes) {
  const auto dev = GetDevice();
  if (!dev.IsCUDA()) {
    GTEST_SKIP() << "CUDA-only CastStridedTransposeKernel test";
  }

  // 2D non-multiple-of-32 transpose: (69, 37) -> Transpose(0, 1) -> (37, 69).
  auto base2d = MakeArangeTensor({69, 37}, dev, -1.0f, 0.25f);
  auto ref2d = base2d->Transpose(0, 1)->Contiguous();
  for (DataType src_dt :
       {DataType::kBFLOAT16, DataType::kFLOAT16, DataType::kFLOAT32}) {
    for (DataType dst_dt : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
      auto src_c = std::make_shared<Tensor>(base2d->To(src_dt));
      auto src_t = src_c->Transpose(0, 1);
      auto got = std::make_shared<Tensor>(src_t->To(dst_dt));
      auto ref_src = std::make_shared<Tensor>(ref2d->To(src_dt));
      auto expected = std::make_shared<Tensor>(ref_src->To(dst_dt));
      const auto got_v = ReadFloatTensor(got->To(DataType::kFLOAT32));
      const auto exp_v = ReadFloatTensor(expected->To(DataType::kFLOAT32));
      ASSERT_EQ(got_v.size(), exp_v.size());
      for (size_t i = 0; i < got_v.size(); ++i) {
        EXPECT_FLOAT_EQ(got_v[i], exp_v[i]);
      }
    }
  }

  // 3D batched odd transpose + GQA-style expanded dim (stride == 0):
  // k: (2, 3, 67, 35) -> Transpose(-2, -1) -> (2, 3, 35, 67)
  //   -> Unsqueeze(2) -> Expand({2, 3, 4, 35, 67}).
  auto base4d = MakeArangeTensor({2, 3, 67, 35}, dev, 0.0f, 0.125f);
  auto k_bf16 = std::make_shared<Tensor>(base4d->To(DataType::kBFLOAT16));
  auto k_view =
      k_bf16->Transpose(-2, -1)->Unsqueeze(2)->Expand({2, 3, 4, 35, 67});
  auto got_gqa = k_view->To(DataType::kFLOAT32);
  auto exp_gqa =
      k_bf16->Transpose(-2, -1)->Contiguous()->To(DataType::kFLOAT32);
  const auto got_gv = ReadFloatTensor(got_gqa);
  const auto exp_gv = ReadFloatTensor(exp_gqa);
  constexpr size_t kMat = 35 * 67;
  ASSERT_EQ(got_gv.size(), 2 * 3 * 4 * kMat);
  for (size_t b = 0; b < 2 * 3; ++b) {
    for (size_t rep = 0; rep < 4; ++rep) {
      for (size_t i = 0; i < kMat; ++i) {
        EXPECT_FLOAT_EQ(got_gv[(b * 4 + rep) * kMat + i], exp_gv[b * kMat + i]);
      }
    }
  }

  // Expanded column (inner_stride == 0, row_stride == 1): (37, 1) -> (37, 65).
  auto col = MakeArangeTensor({37, 1}, dev, 0.5f, 0.25f);
  auto col_exp = col->Expand({37, 65});
  auto col_got_bf16 =
      std::make_shared<Tensor>(col_exp->To(DataType::kBFLOAT16));
  auto col_src_bf16 = std::make_shared<Tensor>(col->To(DataType::kBFLOAT16));
  const auto col_src_v = ReadFloatTensor(col_src_bf16->To(DataType::kFLOAT32));
  const auto col_got_v = ReadFloatTensor(col_got_bf16->To(DataType::kFLOAT32));
  ASSERT_EQ(col_got_v.size(), 37U * 65U);
  for (size_t r = 0; r < 37; ++r) {
    for (size_t c = 0; c < 65; ++c) {
      EXPECT_FLOAT_EQ(col_got_v[r * 65 + c], col_src_v[r]);
    }
  }
}

INFINI_TRAIN_REGISTER_TEST(StridedElementwiseTest);

}  // namespace
