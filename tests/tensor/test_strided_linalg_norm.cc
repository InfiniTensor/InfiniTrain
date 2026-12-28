#include <stddef.h>

#include <cmath>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/stride_utils.h"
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

class StridedLinalgNormTest : public infini_train::test::InfiniTrainTest {};

TEST_P(StridedLinalgNormTest, BlasLayoutInspectionHelper) {
  // Standard row-major (3, 4) with strides (4, 1)
  auto rm = InspectBlasMatrixLayout(3, 4, 4, 1);
  EXPECT_TRUE(rm.supported);
  EXPECT_TRUE(rm.is_row_major);
  EXPECT_EQ(rm.ld, 4);

  // Sliced row-major (3, 4) with padded row stride (12, 1)
  auto padded_rm = InspectBlasMatrixLayout(3, 4, 12, 1);
  EXPECT_TRUE(padded_rm.supported);
  EXPECT_TRUE(padded_rm.is_row_major);
  EXPECT_EQ(padded_rm.ld, 12);

  // Transposed (col-major) (4, 3) with strides (1, 12)
  auto cm = InspectBlasMatrixLayout(4, 3, 1, 12);
  EXPECT_TRUE(cm.supported);
  EXPECT_FALSE(cm.is_row_major);
  EXPECT_EQ(cm.ld, 12);

  // Step-2 inner slice (3, 4) with strides (8, 2) -> unsupported by BLAS
  auto bad = InspectBlasMatrixLayout(3, 4, 8, 2);
  EXPECT_FALSE(bad.supported);

  // Uniform batch stride check: (B=2, H=3) with strides (30, 10) -> 10
  auto uni = InspectUniformBatchStride({2, 3}, {30, 10});
  ASSERT_TRUE(uni.has_value());
  EXPECT_EQ(*uni, 10);

  // Non-uniform batch stride (Transpose(1, 2) on (B=2, T=4, H=3, D=5)):
  // batch_dims = {2, 3}, batch_strides = {60, 5} -> 60 != 3 * 5
  auto non_uni = InspectUniformBatchStride({2, 3}, {60, 5});
  EXPECT_FALSE(non_uni.has_value());
}

TEST_P(StridedLinalgNormTest, AttentionStyle4DMatmulForwardAndBackward) {
  StrideFeedback::Instance().Reset();

  // Mirrors Llama/GPT Attention:
  // qkv: (B=2, T=3, 3*H*D) with H=2, D=4 -> qkv_dim=24
  auto qkv = MakeArangeTensor({2, 3, 24}, GetDevice(), -0.5f, 0.05f);
  qkv->RequiresGrad();
  auto ref_qkv = MakeArangeTensor({2, 3, 24}, GetDevice(), -0.5f, 0.05f);
  ref_qkv->RequiresGrad();

  // Zero-copy Slice + View + Transpose(1, 2) + Transpose(-2, -1)
  auto q = qkv->Slice(2, 0, 8)->View({2, 3, 2, 4})->Transpose(1, 2);
  auto k = qkv->Slice(2, 8, 16)->View({2, 3, 2, 4})->Transpose(1, 2);
  auto kt = k->Transpose(-2, -1);  // (2, 2, 4, 3), col-major + non-uniform B/H
  EXPECT_FALSE(q->IsContiguous());
  EXPECT_FALSE(kt->IsContiguous());

  auto att = q->Matmul(kt);  // (2, 2, 3, 3)

  // Contiguous reference
  auto ref_q = ref_qkv->Slice(2, 0, 8)
                   ->View({2, 3, 2, 4})
                   ->Transpose(1, 2)
                   ->Contiguous();
  auto ref_kt = ref_qkv->Slice(2, 8, 16)
                    ->View({2, 3, 2, 4})
                    ->Transpose(1, 2)
                    ->Transpose(-2, -1)
                    ->Contiguous();
  auto ref_att = ref_q->Matmul(ref_kt);

  const auto got_att = ReadFloatTensor(*att);
  const auto exp_att = ReadFloatTensor(*ref_att);
  ASSERT_EQ(got_att.size(), exp_att.size());
  for (size_t i = 0; i < got_att.size(); ++i) {
    EXPECT_NEAR(got_att[i], exp_att[i], 1e-4f);
  }

  auto grad = MakeArangeTensor({2, 2, 3, 3}, GetDevice(), 0.1f, 0.03f);
  att->Backward(grad);
  ref_att->Backward(grad);

  ASSERT_NE(qkv->grad(), nullptr);
  ASSERT_NE(ref_qkv->grad(), nullptr);
  const auto got_g = ReadFloatTensor(*qkv->grad());
  const auto exp_g = ReadFloatTensor(*ref_qkv->grad());
  ASSERT_EQ(got_g.size(), exp_g.size());
  for (size_t i = 0; i < got_g.size(); ++i) {
    EXPECT_NEAR(got_g[i], exp_g[i], 1e-4f);
  }

  // Zero fallback copies on both CPU and CUDA (cublasGemmBatchedEx handles
  // non-uniform multi-dim batch strides directly).
  if (GetDevice().IsCPU() || GetDevice().IsCUDA()) {
    EXPECT_EQ(TotalOpFallbackCopies(), 0U);
  }
}

TEST_P(StridedLinalgNormTest,
       LinearForwardAndBackwardWithStridedInputAndWeight) {
  StrideFeedback::Instance().Reset();

  // Input: sliced last dim (2, 3, 6) -> Slice(2, 1, 5) -> (2, 3, 4), non-contig
  // Weight: transposed (4, 5) -> Transpose(0, 1) -> (5, 4), col-major
  // Bias: sliced (10) -> Slice(0, 0, 10, 2) -> (5), strided
  auto x_base = MakeArangeTensor({2, 3, 6}, GetDevice(), -0.4f, 0.1f);
  auto w_base = MakeArangeTensor({4, 5}, GetDevice(), 0.2f, -0.05f);
  auto b_base = MakeArangeTensor({10}, GetDevice(), 0.1f, 0.2f);
  x_base->RequiresGrad();
  w_base->RequiresGrad();
  b_base->RequiresGrad();

  auto rx_base = MakeArangeTensor({2, 3, 6}, GetDevice(), -0.4f, 0.1f);
  auto rw_base = MakeArangeTensor({4, 5}, GetDevice(), 0.2f, -0.05f);
  auto rb_base = MakeArangeTensor({10}, GetDevice(), 0.1f, 0.2f);
  rx_base->RequiresGrad();
  rw_base->RequiresGrad();
  rb_base->RequiresGrad();

  auto x = x_base->Slice(2, 1, 5);
  auto w = w_base->Transpose(0, 1);
  auto b = b_base->Slice(0, 0, 10, 2);
  EXPECT_FALSE(x->IsContiguous());
  EXPECT_FALSE(w->IsContiguous());
  EXPECT_FALSE(b->IsContiguous());

  auto out = std::make_shared<autograd::Linear>()->Apply({x, w, b})[0];

  auto rx = rx_base->Slice(2, 1, 5)->Contiguous();
  auto rw = rw_base->Transpose(0, 1)->Contiguous();
  auto rb = rb_base->Slice(0, 0, 10, 2)->Contiguous();
  auto ref_out = std::make_shared<autograd::Linear>()->Apply({rx, rw, rb})[0];

  const auto got_out = ReadFloatTensor(*out);
  const auto exp_out = ReadFloatTensor(*ref_out);
  ASSERT_EQ(got_out.size(), exp_out.size());
  for (size_t i = 0; i < got_out.size(); ++i) {
    EXPECT_NEAR(got_out[i], exp_out[i], 1e-4f);
  }

  auto grad = MakeArangeTensor({2, 3, 5}, GetDevice(), 0.3f, -0.04f);
  out->Backward(grad);
  ref_out->Backward(grad);

  const auto got_gx = ReadFloatTensor(*x_base->grad());
  const auto exp_gx = ReadFloatTensor(*rx_base->grad());
  ASSERT_EQ(got_gx.size(), exp_gx.size());
  for (size_t i = 0; i < got_gx.size(); ++i) {
    EXPECT_NEAR(got_gx[i], exp_gx[i], 1e-4f);
  }

  const auto got_gw = ReadFloatTensor(*w_base->grad());
  const auto exp_gw = ReadFloatTensor(*rw_base->grad());
  ASSERT_EQ(got_gw.size(), exp_gw.size());
  for (size_t i = 0; i < got_gw.size(); ++i) {
    EXPECT_NEAR(got_gw[i], exp_gw[i], 1e-4f);
  }

  const auto got_gb = ReadFloatTensor(*b_base->grad());
  const auto exp_gb = ReadFloatTensor(*rb_base->grad());
  ASSERT_EQ(got_gb.size(), exp_gb.size());
  for (size_t i = 0; i < got_gb.size(); ++i) {
    EXPECT_NEAR(got_gb[i], exp_gb[i], 1e-4f);
  }

  // Zero fallback copies: x is 2D-viewable (6, 4) with row_stride=6, w is
  // col-major (5, 4) with ld=5, b uses bias_stride=2.
  if (GetDevice().IsCPU() || GetDevice().IsCUDA()) {
    EXPECT_EQ(TotalOpFallbackCopies(), 0U);
  }
}

TEST_P(StridedLinalgNormTest, LayerNormStridedOuterAndArbitraryRank) {
  StrideFeedback::Instance().Reset();

  // 4D non-contiguous outer view with contiguous inner dim (B=2, T=3, H=2, D=4)
  // via Slice on last dim of (2, 3, 12) -> View({2, 3, 2, 4})
  auto x_base = MakeArangeTensor({2, 3, 12}, GetDevice(), -1.0f, 0.08f);
  auto w = MakeArangeTensor({4}, GetDevice(), 0.9f, 0.1f);
  auto b = MakeArangeTensor({4}, GetDevice(), -0.2f, 0.05f);
  x_base->RequiresGrad();
  w->RequiresGrad();
  b->RequiresGrad();

  auto rx_base = MakeArangeTensor({2, 3, 12}, GetDevice(), -1.0f, 0.08f);
  auto rw = MakeArangeTensor({4}, GetDevice(), 0.9f, 0.1f);
  auto rb = MakeArangeTensor({4}, GetDevice(), -0.2f, 0.05f);
  rx_base->RequiresGrad();
  rw->RequiresGrad();
  rb->RequiresGrad();

  auto x = x_base->Slice(2, 0, 8)->View({2, 3, 2, 4});
  EXPECT_FALSE(x->IsContiguous());
  EXPECT_EQ(x->Strides().back(), 1);

  auto out = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply({x, w, b})[0];

  auto rx = rx_base->Slice(2, 0, 8)->View({2, 3, 2, 4})->Contiguous();
  auto ref_out =
      std::make_shared<autograd::LayerNorm>(1e-5f)->Apply({rx, rw, rb})[0];

  const auto got_out = ReadFloatTensor(*out);
  const auto exp_out = ReadFloatTensor(*ref_out);
  ASSERT_EQ(got_out.size(), exp_out.size());
  for (size_t i = 0; i < got_out.size(); ++i) {
    EXPECT_NEAR(got_out[i], exp_out[i], 1e-4f);
  }

  auto grad = MakeArangeTensor({2, 3, 2, 4}, GetDevice(), 0.2f, -0.02f);
  out->Backward(grad);
  ref_out->Backward(grad);

  const auto got_gx = ReadFloatTensor(*x_base->grad());
  const auto exp_gx = ReadFloatTensor(*rx_base->grad());
  ASSERT_EQ(got_gx.size(), exp_gx.size());
  for (size_t i = 0; i < got_gx.size(); ++i) {
    EXPECT_NEAR(got_gx[i], exp_gx[i], 1e-4f);
  }

  const auto got_gw = ReadFloatTensor(*w->grad());
  const auto exp_gw = ReadFloatTensor(*rw->grad());
  ASSERT_EQ(got_gw.size(), exp_gw.size());
  for (size_t i = 0; i < got_gw.size(); ++i) {
    EXPECT_NEAR(got_gw[i], exp_gw[i], 1e-4f);
  }

  const auto got_gb = ReadFloatTensor(*b->grad());
  const auto exp_gb = ReadFloatTensor(*rb->grad());
  ASSERT_EQ(got_gb.size(), exp_gb.size());
  for (size_t i = 0; i < got_gb.size(); ++i) {
    EXPECT_NEAR(got_gb[i], exp_gb[i], 1e-4f);
  }

  // Zero fallback copies when inner dim is contiguous.
  if (GetDevice().IsCPU() || GetDevice().IsCUDA()) {
    EXPECT_EQ(TotalOpFallbackCopies(), 0U);
  }
}

TEST_P(StridedLinalgNormTest, RMSNorm4DNonContiguousQKNormStyle) {
  // Mirrors Qwen3 qk_layernorm: q = qkv->Slice(2, 0, H*D)->View({B, T, H, D})
  auto qkv = MakeArangeTensor({2, 3, 24}, GetDevice(), 0.3f, 0.05f);
  qkv->RequiresGrad();
  auto ref_qkv = MakeArangeTensor({2, 3, 24}, GetDevice(), 0.3f, 0.05f);
  ref_qkv->RequiresGrad();

  auto rms = std::make_shared<nn::RMSNorm>(4, 1e-5f);
  rms->To(GetDevice());
  auto ref_rms = std::make_shared<nn::RMSNorm>(4, 1e-5f);
  ref_rms->To(GetDevice());

  auto q = qkv->Slice(2, 0, 8)->View({2, 3, 2, 4});
  EXPECT_FALSE(q->IsContiguous());
  auto out = (*rms)({q})[0];

  auto ref_q = ref_qkv->Slice(2, 0, 8)->View({2, 3, 2, 4})->Contiguous();
  auto ref_out = (*ref_rms)({ref_q})[0];

  const auto got_out = ReadFloatTensor(*out);
  const auto exp_out = ReadFloatTensor(*ref_out);
  ASSERT_EQ(got_out.size(), exp_out.size());
  for (size_t i = 0; i < got_out.size(); ++i) {
    EXPECT_NEAR(got_out[i], exp_out[i], 1e-4f);
  }

  auto grad = MakeArangeTensor({2, 3, 2, 4}, GetDevice(), -0.1f, 0.04f);
  out->Backward(grad);
  ref_out->Backward(grad);

  const auto got_g = ReadFloatTensor(*qkv->grad());
  const auto exp_g = ReadFloatTensor(*ref_qkv->grad());
  ASSERT_EQ(got_g.size(), exp_g.size());
  for (size_t i = 0; i < got_g.size(); ++i) {
    EXPECT_NEAR(got_g[i], exp_g[i], 1e-4f);
  }
}

TEST_P(StridedLinalgNormTest, RMSNormFusedShapesDtypesAndMixedPrecision) {
  auto run_case = [&](const std::vector<int64_t> &shape, DataType in_dtype,
                      DataType w_dtype, bool slice_qkv, float atol) {
    const int64_t D = shape.back();
    const int64_t outer = std::accumulate(shape.begin(), shape.end() - 1,
                                          int64_t{1}, std::multiplies<>());
    const int64_t src_elems = slice_qkv ? outer * D * 3 : outer * D;
    std::vector<float> h_x(static_cast<size_t>(src_elems));
    for (size_t i = 0; i < h_x.size(); ++i) {
      h_x[i] = 0.05f * static_cast<float>((static_cast<int>(i % 29)) - 14);
    }
    std::vector<float> h_w(static_cast<size_t>(D));
    for (int64_t i = 0; i < D; ++i) {
      h_w[static_cast<size_t>(i)] = 0.7f + 0.02f * static_cast<float>(i % 17);
    }
    std::vector<float> h_g(static_cast<size_t>(outer * D));
    for (size_t i = 0; i < h_g.size(); ++i) {
      h_g[i] = -0.04f * static_cast<float>((static_cast<int>(i % 23)) - 11);
    }

    auto make_in = [&](Device dev) {
      const std::vector<int64_t> src_shape =
          slice_qkv ? std::vector<int64_t>{outer, D * 3} : shape;
      auto t = std::make_shared<Tensor>(
          std::make_shared<Tensor>(h_x.data(), src_shape, DataType::kFLOAT32,
                                   Device())
              ->To(in_dtype)
              .To(dev));
      t->RequiresGrad();
      return t;
    };
    auto make_w = [&](Device dev) {
      auto t = std::make_shared<Tensor>(
          std::make_shared<Tensor>(h_w.data(), std::vector<int64_t>{D},
                                   DataType::kFLOAT32, Device())
              ->To(w_dtype)
              .To(dev));
      t->RequiresGrad();
      return t;
    };
    auto make_g = [&](Device dev, DataType g_dtype) {
      return std::make_shared<Tensor>(
          std::make_shared<Tensor>(h_g.data(), shape, DataType::kFLOAT32,
                                   Device())
              ->To(g_dtype)
              .To(dev));
    };

    const Device cpu;
    const Device dev = GetDevice();
    if (!dev.IsCUDA() &&
        (in_dtype != DataType::kFLOAT32 || w_dtype != DataType::kFLOAT32)) {
      return;
    }
    const DataType expected_out_dtype =
        (in_dtype == DataType::kFLOAT32 || w_dtype == DataType::kFLOAT32)
            ? DataType::kFLOAT32
            : in_dtype;
    // Compute the golden reference on CPU in FP32 after round-tripping inputs
    // through their target dtypes (CPU elementwise requires matching dtypes).
    auto x_ref_base =
        std::make_shared<Tensor>(make_in(cpu)->To(DataType::kFLOAT32));
    x_ref_base->RequiresGrad();
    auto x_ref =
        slice_qkv ? x_ref_base->Slice(1, D, 2 * D)->View(shape) : x_ref_base;
    auto w_ref = std::make_shared<Tensor>(make_w(cpu)->To(DataType::kFLOAT32));
    w_ref->RequiresGrad();
    auto rms_ref = std::make_shared<nn::RMSNorm>(D, 1e-6f, cpu);
    *rms_ref->parameter(nn::RMSNorm::kParamWeightName) = *w_ref;
    rms_ref->parameter(nn::RMSNorm::kParamWeightName)->RequiresGrad();
    auto out_ref = (*rms_ref)({x_ref})[0];
    auto g_ref = make_g(cpu, DataType::kFLOAT32);
    out_ref->Backward(g_ref);

    StrideFeedback::Instance().Reset();
    auto x_base = make_in(dev);
    auto x = slice_qkv ? x_base->Slice(1, D, 2 * D)->View(shape) : x_base;
    auto w = make_w(dev);
    auto rms = std::make_shared<nn::RMSNorm>(D, 1e-6f, dev);
    *rms->parameter(nn::RMSNorm::kParamWeightName) = *w;
    rms->parameter(nn::RMSNorm::kParamWeightName)->RequiresGrad();
    auto out = (*rms)({x})[0];
    EXPECT_EQ(out->Dtype(), expected_out_dtype);
    auto g = make_g(dev, out->Dtype());

    const auto got_out = ReadFloatTensor(out->To(DataType::kFLOAT32));
    const auto exp_out = ReadFloatTensor(out_ref->To(DataType::kFLOAT32));
    ASSERT_EQ(got_out.size(), exp_out.size());
    for (size_t i = 0; i < got_out.size(); ++i) {
      ASSERT_NEAR(got_out[i], exp_out[i], atol)
          << "out idx=" << i << " D=" << D;
    }

    std::shared_ptr<Tensor> gx_tensor;
    std::shared_ptr<Tensor> gw_tensor;
    std::shared_ptr<Tensor> exp_gx_tensor;
    if (in_dtype == expected_out_dtype) {
      out->Backward(g);
      gx_tensor = x_base->grad();
      gw_tensor = rms->parameter(nn::RMSNorm::kParamWeightName)->grad();
      exp_gx_tensor = x_ref_base->grad();
    } else {
      // Matches InfiniTrain mixed-precision convention (e.g.
      // SwiGLUAutocastBackward): backward emits promoted FP32 gradients for
      // low-precision activations, so AccumulateGrad is not run on a BF16 leaf.
      auto fn = std::make_shared<autograd::RMSNorm>(1e-6f);
      auto fn_out = fn->Apply({x, w});
      EXPECT_EQ(fn_out[0]->Dtype(), expected_out_dtype);
      auto grads = fn->Backward({g});
      ASSERT_EQ(grads.size(), 2U);
      EXPECT_EQ(grads[0]->Dtype(), expected_out_dtype);
      EXPECT_EQ(grads[1]->Dtype(), expected_out_dtype);
      gx_tensor = grads[0];
      gw_tensor = grads[1];
      exp_gx_tensor = slice_qkv
                          ? x_ref_base->grad()->Slice(1, D, 2 * D)->View(shape)
                          : x_ref_base->grad();
    }

    const auto got_gx = ReadFloatTensor(gx_tensor->To(DataType::kFLOAT32));
    const auto exp_gx = ReadFloatTensor(exp_gx_tensor->To(DataType::kFLOAT32));
    ASSERT_EQ(got_gx.size(), exp_gx.size());
    for (size_t i = 0; i < got_gx.size(); ++i) {
      ASSERT_NEAR(got_gx[i], exp_gx[i], atol) << "gx idx=" << i << " D=" << D;
    }
    const auto got_gw = ReadFloatTensor(gw_tensor->To(DataType::kFLOAT32));
    const auto exp_gw =
        ReadFloatTensor(rms_ref->parameter(nn::RMSNorm::kParamWeightName)
                            ->grad()
                            ->To(DataType::kFLOAT32));
    ASSERT_EQ(got_gw.size(), exp_gw.size());
    for (size_t i = 0; i < got_gw.size(); ++i) {
      ASSERT_NEAR(got_gw[i], exp_gw[i], atol * 4.0f)
          << "gw idx=" << i << " D=" << D;
    }
    if (GetDevice().IsCPU() || GetDevice().IsCUDA()) {
      EXPECT_EQ(TotalOpFallbackCopies(), 0U);
    }
  };

  // Sub-warp vectorized contiguous & strided (Qwen3 qk_norm D=128)
  run_case({5, 128}, DataType::kFLOAT32, DataType::kFLOAT32, false, 1e-4f);
  run_case({2, 3, 4, 128}, DataType::kBFLOAT16, DataType::kFLOAT32, true,
           2e-2f);
  run_case({3, 64}, DataType::kBFLOAT16, DataType::kBFLOAT16, false, 2e-2f);
  // Block persistent vectorized (Qwen3 D=1024, Llama-3 D=2048)
  run_case({7, 1024}, DataType::kFLOAT32, DataType::kFLOAT32, false, 1e-4f);
  run_case({5, 2048}, DataType::kBFLOAT16, DataType::kFLOAT32, false, 2e-2f);
  // Unaligned tail & 1D
  run_case({4, 131}, DataType::kFLOAT32, DataType::kFLOAT32, true, 1e-4f);
  run_case({128}, DataType::kFLOAT32, DataType::kFLOAT32, false, 1e-4f);

  // Autocast parity: BF16+FP32 takes fused path (FP32 out), BF16+BF16 falls
  // back to composite path (FP32 out via Pow/Rsqrt).
  if (GetDevice().IsCUDA()) {
    AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
    auto x_fp32 = MakeArangeTensor({3, 128}, GetDevice(), -0.3f, 0.01f);
    auto x_bf16 = std::make_shared<Tensor>(x_fp32->To(DataType::kBFLOAT16));
    auto rms_fp32 = std::make_shared<nn::RMSNorm>(128, 1e-6f, GetDevice());
    EXPECT_EQ((*rms_fp32)({x_bf16})[0]->Dtype(), DataType::kFLOAT32);
    auto rms_bf16 = std::make_shared<nn::RMSNorm>(128, 1e-6f, GetDevice());
    *rms_bf16->parameter(nn::RMSNorm::kParamWeightName) =
        rms_bf16->parameter(nn::RMSNorm::kParamWeightName)
            ->To(DataType::kBFLOAT16);
    EXPECT_EQ((*rms_bf16)({x_bf16})[0]->Dtype(), DataType::kFLOAT32);
  }
}

TEST_P(StridedLinalgNormTest, CoalescedLayerNormBackwardAndTrailingZeros) {
  SKIP_CPU();
  auto to_f32_vec = [&](const std::shared_ptr<Tensor> &t) {
    auto f = std::make_shared<Tensor>(t->Contiguous()->To(DataType::kFLOAT32));
    auto cpu = f->To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    const auto *p = static_cast<const float *>(cpu.DataPtr());
    return std::vector<float>(p, p + cpu.NumElements());
  };

  const float eps = 1e-5f;
  for (int64_t d : {1, 13, 131, 768}) {
    for (int64_t n : {5, 1024}) {
      for (DataType dt : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        std::vector<float> xv(static_cast<size_t>(n * d));
        std::vector<float> gv(static_cast<size_t>(n * d));
        std::vector<float> wv(static_cast<size_t>(d));
        std::vector<float> bv(static_cast<size_t>(d));
        for (size_t i = 0; i < xv.size(); ++i) {
          xv[i] =
              static_cast<float>(static_cast<int>((i * 11) % 23) - 11) * 0.1f;
          gv[i] = static_cast<float>(static_cast<int>((i * 7) % 19) - 9) * 0.1f;
        }
        for (size_t i = 0; i < wv.size(); ++i) {
          wv[i] = 0.8f + static_cast<float>(i % 7) * 0.05f;
          bv[i] = -0.1f + static_cast<float>(i % 5) * 0.05f;
        }
        auto mk = [&](const std::vector<float> &v,
                      const std::vector<int64_t> &shape) {
          auto t = std::make_shared<Tensor>(v.data(), shape, DataType::kFLOAT32,
                                            GetDevice());
          return (dt == DataType::kFLOAT32)
                     ? t
                     : std::make_shared<Tensor>(t->To(dt));
        };
        auto x = mk(xv, {n, d});
        auto g = mk(gv, {n, d});
        auto w = mk(wv, {d});
        auto b = mk(bv, {d});
        auto fn = std::make_shared<autograd::LayerNorm>(eps);
        (void)fn->Apply({x, w, b});
        auto grads = fn->Backward({g});

        auto xq = to_f32_vec(x);
        auto gq = to_f32_vec(g);
        auto wq = to_f32_vec(w);
        std::vector<float> exp_gi(static_cast<size_t>(n * d), 0.0f);
        std::vector<float> exp_gw(static_cast<size_t>(d), 0.0f);
        std::vector<float> exp_gb(static_cast<size_t>(d), 0.0f);
        for (int64_t r = 0; r < n; ++r) {
          double mean = 0.0;
          for (int64_t c = 0; c < d; ++c) {
            mean += xq[static_cast<size_t>(r * d + c)];
          }
          mean /= static_cast<double>(d);
          double var = 0.0;
          for (int64_t c = 0; c < d; ++c) {
            const double diff = xq[static_cast<size_t>(r * d + c)] - mean;
            var += diff * diff;
          }
          var /= static_cast<double>(d);
          const double rstd = 1.0 / std::sqrt(var + static_cast<double>(eps));
          double dm = 0.0;
          double dnm = 0.0;
          for (int64_t c = 0; c < d; ++c) {
            const size_t idx = static_cast<size_t>(r * d + c);
            const double norm = (xq[idx] - mean) * rstd;
            const double dn = wq[static_cast<size_t>(c)] * gq[idx];
            dm += dn;
            dnm += dn * norm;
            exp_gw[static_cast<size_t>(c)] +=
                static_cast<float>(gq[idx] * norm);
            exp_gb[static_cast<size_t>(c)] += gq[idx];
          }
          dm /= static_cast<double>(d);
          dnm /= static_cast<double>(d);
          for (int64_t c = 0; c < d; ++c) {
            const size_t idx = static_cast<size_t>(r * d + c);
            const double norm = (xq[idx] - mean) * rstd;
            exp_gi[idx] = static_cast<float>(
                (wq[static_cast<size_t>(c)] * gq[idx] - dm - norm * dnm) *
                rstd);
          }
        }
        const float tol_i = (dt == DataType::kFLOAT32) ? 1e-4f : 5e-2f;
        const float tol_p = (dt == DataType::kFLOAT32) ? 2e-2f : 5e-1f;
        test::ExpectTensorNear(
            std::make_shared<Tensor>(grads[0]->To(DataType::kFLOAT32)), exp_gi,
            tol_i);
        test::ExpectTensorNear(
            std::make_shared<Tensor>(grads[1]->To(DataType::kFLOAT32)), exp_gw,
            tol_p);
        test::ExpectTensorNear(
            std::make_shared<Tensor>(grads[2]->To(DataType::kFLOAT32)), exp_gb,
            tol_p);
      }
    }
  }

  // Non-contiguous outer stride and trailing zeros when embed_dim < weight dim.
  auto x_big = MakeArangeTensor({64, 48}, GetDevice(), -0.5f, 0.02f);
  auto g_big = MakeArangeTensor({64, 48}, GetDevice(), 0.2f, -0.01f);
  auto x_slice = x_big->Slice(1, 0, 16, 1);  // row_stride = 48
  auto g_slice = g_big->Slice(1, 0, 16, 1);
  auto w_pad = MakeArangeTensor({24}, GetDevice(), 1.0f, 0.01f);
  auto b_pad = MakeArangeTensor({24}, GetDevice(), 0.0f, 0.01f);
  auto fn_pad = std::make_shared<autograd::LayerNorm>(eps);
  (void)fn_pad->Apply({x_slice, w_pad, b_pad});
  auto g_pad = fn_pad->Backward({g_slice});
  auto gw_vec = to_f32_vec(g_pad[1]);
  auto gb_vec = to_f32_vec(g_pad[2]);
  ASSERT_EQ(gw_vec.size(), 24U);
  for (size_t i = 16; i < 24; ++i) {
    EXPECT_FLOAT_EQ(gw_vec[i], 0.0f);
    EXPECT_FLOAT_EQ(gb_vec[i], 0.0f);
  }
}

INFINI_TRAIN_REGISTER_TEST(StridedLinalgNormTest);

}  // namespace
