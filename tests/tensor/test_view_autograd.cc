#include <stddef.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/optimizer.h"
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

std::shared_ptr<Tensor> MakeArangeTensor(const std::vector<int64_t> &dims,
                                         Device device, float start = 0.0f) {
  int64_t numel = 1;
  for (int64_t d : dims) {
    numel *= d;
  }
  std::vector<float> host(static_cast<size_t>(numel));
  for (int64_t i = 0; i < numel; ++i) {
    host[static_cast<size_t>(i)] = start + static_cast<float>(i);
  }
  return std::make_shared<Tensor>(host.data(), dims, DataType::kFLOAT32,
                                  device);
}

class ViewAutogradTest : public infini_train::test::InfiniTrainTest {};

TEST_P(ViewAutogradTest, SliceAndNarrowZeroCopyAndBackward) {
  auto x = MakeArangeTensor({3, 4}, GetDevice(), 1.0f);
  x->RequiresGrad();

  // Slice dim 1: [1, 4) step 2 -> columns 1 and 3, shape (3, 2)
  auto s = x->Slice(1, 1, 4, 2);
  EXPECT_TRUE(s->SharesStorageWith(*x));
  EXPECT_FALSE(s->IsContiguous());
  EXPECT_EQ(s->Dims(), (std::vector<int64_t>{3, 2}));
  EXPECT_EQ(s->Strides(), (std::vector<int64_t>{4, 2}));
  EXPECT_EQ(s->StorageOffset(), 1);
  EXPECT_EQ(ReadFloatTensor(*s),
            (std::vector<float>{2.0f, 4.0f, 6.0f, 8.0f, 10.0f, 12.0f}));

  auto grad_s = MakeArangeTensor({3, 2}, GetDevice(), 10.0f);
  s->Backward(grad_s);
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_TRUE(x->grad()->IsContiguous());
  EXPECT_EQ(ReadFloatTensor(*x->grad()),
            (std::vector<float>{0.0f, 10.0f, 0.0f, 11.0f, 0.0f, 12.0f, 0.0f,
                                13.0f, 0.0f, 14.0f, 0.0f, 15.0f}));

  // Narrow: dim 0, start 1, length 2 -> contiguous sub-view
  auto x2 = MakeArangeTensor({3, 4}, GetDevice(), 0.0f);
  auto n = x2->Narrow(0, 1, 2);
  EXPECT_TRUE(n->SharesStorageWith(*x2));
  EXPECT_TRUE(n->IsContiguous());
  EXPECT_EQ(n->StorageOffset(), 4);
  EXPECT_EQ(
      ReadFloatTensor(*n),
      (std::vector<float>{4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f}));
}

TEST_P(ViewAutogradTest, FullSliceZeroCopyBackward) {
  auto x = MakeArangeTensor({2, 3}, GetDevice(), 1.0f);
  x->RequiresGrad();

  auto full = x->Slice(1, 0, 3, 1);
  EXPECT_TRUE(full->SharesStorageWith(*x));
  EXPECT_TRUE(full->IsContiguous());

  auto grad = MakeArangeTensor({2, 3}, GetDevice(), 5.0f);
  full->Backward(grad);
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_EQ(ReadFloatTensor(*x->grad()),
            (std::vector<float>{5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f}));
}

TEST_P(ViewAutogradTest, TransposeAndPermuteZeroCopyAndBackward) {
  auto x = MakeArangeTensor({2, 3, 4}, GetDevice(), 0.0f);
  x->RequiresGrad();

  auto t = x->Transpose(1, 2);
  EXPECT_TRUE(t->SharesStorageWith(*x));
  EXPECT_FALSE(t->IsContiguous());
  EXPECT_EQ(t->Dims(), (std::vector<int64_t>{2, 4, 3}));
  EXPECT_EQ(t->Strides(), (std::vector<int64_t>{12, 1, 4}));

  auto p = t->Permute({2, 0, 1});
  EXPECT_TRUE(p->SharesStorageWith(*x));
  EXPECT_FALSE(p->IsContiguous());
  EXPECT_EQ(p->Dims(), (std::vector<int64_t>{3, 2, 4}));
  EXPECT_EQ(p->Strides(), (std::vector<int64_t>{4, 12, 1}));

  // Backprop through Permute -> Transpose into leaf AccumulateGrad.
  auto grad_p = MakeArangeTensor({3, 2, 4}, GetDevice(), 1.0f);
  p->Backward(grad_p);
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_TRUE(x->grad()->IsContiguous());
  // grad_p[c, b, d] maps back to x[b, c, d].
  const auto got = ReadFloatTensor(*x->grad());
  ASSERT_EQ(got.size(), 24U);
  for (int64_t b = 0; b < 2; ++b) {
    for (int64_t c = 0; c < 3; ++c) {
      for (int64_t d = 0; d < 4; ++d) {
        const float expected = static_cast<float>(1 + (c * 2 + b) * 4 + d);
        EXPECT_FLOAT_EQ(got[static_cast<size_t>((b * 3 + c) * 4 + d)],
                        expected);
      }
    }
  }
}

TEST_P(ViewAutogradTest, QkvSliceThenViewZeroCopyAndReshapeFallback) {
  // Mirrors CausalSelfAttention: (B=2, T=3, QKV=6) -> Slice(2, 0, 4) ->
  // View({2, 3, 2, 2}) must stay zero-copy despite non-contiguous outer
  // strides.
  auto qkv = MakeArangeTensor({2, 3, 6}, GetDevice(), 0.0f);
  qkv->RequiresGrad();

  auto q_slice = qkv->Slice(2, 0, 4, 1);
  EXPECT_TRUE(q_slice->SharesStorageWith(*qkv));
  EXPECT_FALSE(q_slice->IsContiguous());
  EXPECT_EQ(q_slice->Strides(), (std::vector<int64_t>{18, 6, 1}));

  auto q_view = q_slice->View({2, 3, 2, 2});
  EXPECT_TRUE(q_view->SharesStorageWith(*qkv));
  EXPECT_FALSE(q_view->IsContiguous());
  EXPECT_EQ(q_view->Dims(), (std::vector<int64_t>{2, 3, 2, 2}));
  EXPECT_EQ(q_view->Strides(), (std::vector<int64_t>{18, 6, 2, 1}));

  // Incompatible View on transposed tensor must fail; Reshape materializes.
  auto t = q_view->Transpose(1, 2);  // (2, 2, 3, 2), strides (18, 2, 6, 1)
  EXPECT_FALSE(
      ComputeViewStrides(t->Dims(), t->Strides(), {2, 12}).has_value());
  if (GetDevice().type() == Device::DeviceType::kCPU) {
    EXPECT_DEATH((void)t->View({2, 12}), "not compatible with input tensor");
  }

  auto reshaped = t->Reshape({2, 12});
  EXPECT_FALSE(reshaped->SharesStorageWith(*qkv));
  EXPECT_TRUE(reshaped->IsContiguous());
  EXPECT_EQ(reshaped->Dims(), (std::vector<int64_t>{2, 12}));
  EXPECT_EQ(ReadFloatTensor(*reshaped), ReadFloatTensor(*t));
}

TEST_P(ViewAutogradTest, SqueezeUnsqueezeFlattenZeroCopy) {
  auto x = MakeArangeTensor({2, 1, 3}, GetDevice(), 0.0f);
  auto sq = x->Squeeze(1);
  EXPECT_TRUE(sq->SharesStorageWith(*x));
  EXPECT_EQ(sq->Dims(), (std::vector<int64_t>{2, 3}));
  EXPECT_EQ(sq->Strides(), (std::vector<int64_t>{3, 1}));

  auto unsq = sq->Unsqueeze(2);
  EXPECT_TRUE(unsq->SharesStorageWith(*x));
  EXPECT_EQ(unsq->Dims(), (std::vector<int64_t>{2, 3, 1}));
  EXPECT_EQ(unsq->Strides(), (std::vector<int64_t>{3, 1, 1}));

  auto flat = unsq->Flatten(0, -1);
  EXPECT_TRUE(flat->SharesStorageWith(*x));
  EXPECT_EQ(flat->Dims(), (std::vector<int64_t>{6}));
  EXPECT_EQ(flat->Strides(), (std::vector<int64_t>{1}));
}

TEST_P(ViewAutogradTest, ExpandZeroCopyAndBackwardReduction) {
  // Input shape (1, 3) expanded to (2, 4, 3): leading dim 2 + size-1 dim 4.
  auto x = MakeArangeTensor({1, 3}, GetDevice(), 1.0f);
  x->RequiresGrad();

  auto expanded = x->Expand({2, 4, 3});
  EXPECT_TRUE(expanded->SharesStorageWith(*x));
  EXPECT_EQ(expanded->Dims(), (std::vector<int64_t>{2, 4, 3}));
  EXPECT_EQ(expanded->Strides(), (std::vector<int64_t>{0, 0, 1}));

  const auto vals = ReadFloatTensor(*expanded);
  ASSERT_EQ(vals.size(), 24U);
  for (int64_t i = 0; i < 8; ++i) {
    EXPECT_FLOAT_EQ(vals[static_cast<size_t>(i * 3 + 0)], 1.0f);
    EXPECT_FLOAT_EQ(vals[static_cast<size_t>(i * 3 + 1)], 2.0f);
    EXPECT_FLOAT_EQ(vals[static_cast<size_t>(i * 3 + 2)], 3.0f);
  }

  // Backward with all-ones grad_output should sum over 2*4 = 8 copies.
  auto grad_out = std::make_shared<Tensor>(std::vector<int64_t>{2, 4, 3},
                                           DataType::kFLOAT32, GetDevice());
  grad_out->Fill(1.0f);
  expanded->Backward(grad_out);

  ASSERT_NE(x->grad(), nullptr);
  EXPECT_EQ(x->grad()->Dims(), (std::vector<int64_t>{1, 3}));
  EXPECT_EQ(ReadFloatTensor(*x->grad()),
            (std::vector<float>{8.0f, 8.0f, 8.0f}));
}

TEST_P(ViewAutogradTest, SplitAndChunkZeroCopyAndBackward) {
  auto x = MakeArangeTensor({2, 5}, GetDevice(), 1.0f);
  x->RequiresGrad();

  // Chunk into 2 along dim 1 -> sizes 3 and 2.
  auto chunks = x->Chunk(2, 1);
  ASSERT_EQ(chunks.size(), 2U);
  EXPECT_TRUE(chunks[0]->SharesStorageWith(*x));
  EXPECT_TRUE(chunks[1]->SharesStorageWith(*x));
  EXPECT_EQ(chunks[0]->Dims(), (std::vector<int64_t>{2, 3}));
  EXPECT_EQ(chunks[1]->Dims(), (std::vector<int64_t>{2, 2}));
  EXPECT_EQ(ReadFloatTensor(*chunks[0]),
            (std::vector<float>{1.0f, 2.0f, 3.0f, 6.0f, 7.0f, 8.0f}));
  EXPECT_EQ(ReadFloatTensor(*chunks[1]),
            (std::vector<float>{4.0f, 5.0f, 9.0f, 10.0f}));

  // Backprop through chunks directly so x's grad_accumulator dependency count
  // matches the active backward graph.
  auto s0 = chunks[0]->Contiguous();
  auto s1 = chunks[1]->Contiguous();
  auto loss = s0->Sum(1, false)->Sum(0, false) +
              (s1->Sum(1, false)->Sum(0, false) * 2.0f);
  loss->Backward();

  ASSERT_NE(x->grad(), nullptr);
  EXPECT_EQ(ReadFloatTensor(*x->grad()),
            (std::vector<float>{1.0f, 1.0f, 1.0f, 2.0f, 2.0f, 1.0f, 1.0f, 1.0f,
                                2.0f, 2.0f}));
}

TEST_P(ViewAutogradTest, UnequalSplitQkvZeroCopyAndBackward) {
  auto qkv = MakeArangeTensor({2, 3, 8}, GetDevice(), 1.0f);
  qkv->RequiresGrad();

  auto parts = qkv->Split({4, 2, 2}, 2);
  ASSERT_EQ(parts.size(), 3U);
  EXPECT_TRUE(parts[0]->SharesStorageWith(*qkv));
  EXPECT_TRUE(parts[1]->SharesStorageWith(*qkv));
  EXPECT_TRUE(parts[2]->SharesStorageWith(*qkv));
  EXPECT_EQ(parts[0]->Dims(), (std::vector<int64_t>{2, 3, 4}));
  EXPECT_EQ(parts[1]->Dims(), (std::vector<int64_t>{2, 3, 2}));
  EXPECT_EQ(parts[2]->Dims(), (std::vector<int64_t>{2, 3, 2}));
  EXPECT_EQ(parts[0]->StorageOffset(), 0);
  EXPECT_EQ(parts[1]->StorageOffset(), 4);
  EXPECT_EQ(parts[2]->StorageOffset(), 6);

  auto q = parts[0]->View({2, 3, 2, 2});
  auto k = parts[1]->View({2, 3, 1, 2});
  auto v = parts[2]->View({2, 3, 1, 2});
  EXPECT_TRUE(q->SharesStorageWith(*qkv));
  EXPECT_TRUE(k->SharesStorageWith(*qkv));
  EXPECT_TRUE(v->SharesStorageWith(*qkv));

  auto q_loss = q->Sum(3, false)->Sum(2, false)->Sum(1, false)->Sum(0, false);
  auto k_loss =
      k->Sum(3, false)->Sum(2, false)->Sum(1, false)->Sum(0, false) * 2.0f;
  auto v_loss =
      v->Sum(3, false)->Sum(2, false)->Sum(1, false)->Sum(0, false) * 3.0f;
  auto loss = q_loss + k_loss + v_loss;
  loss->Backward();

  ASSERT_NE(qkv->grad(), nullptr);
  const auto got = ReadFloatTensor(*qkv->grad());
  ASSERT_EQ(got.size(), 48U);
  for (size_t row = 0; row < 6; ++row) {
    for (size_t col = 0; col < 8; ++col) {
      const float expected = col < 4 ? 1.0f : (col < 6 ? 2.0f : 3.0f);
      EXPECT_FLOAT_EQ(got[row * 8 + col], expected);
    }
  }
}

TEST_P(ViewAutogradTest, FanOutNonContiguousGradAccumulationAndSgdStep) {
  auto x = MakeArangeTensor({2, 3}, GetDevice(), 1.0f);
  x->RequiresGrad();

  // Two transposed branches fan out from x, producing two non-contiguous
  // gradients that must accumulate cleanly in both BackwardPartial and
  // AccumulateGrad.
  auto mid = x->Contiguous();
  auto y1 = mid->Transpose(0, 1)->Contiguous();
  auto y2 = mid->Transpose(0, 1)->Contiguous();
  auto out = y1 + y2;

  auto grad_out = MakeArangeTensor({3, 2}, GetDevice(), 1.0f);
  out->Backward(grad_out);

  ASSERT_NE(x->grad(), nullptr);
  EXPECT_TRUE(x->grad()->IsContiguous());
  // grad_out = [[1, 2], [3, 4], [5, 6]]; transposed = [[1, 3, 5], [2, 4, 6]];
  // two branches -> 2 * transposed = [[2, 6, 10], [4, 8, 12]].
  EXPECT_EQ(ReadFloatTensor(*x->grad()),
            (std::vector<float>{2.0f, 6.0f, 10.0f, 4.0f, 8.0f, 12.0f}));

  optimizers::SGD opt({x}, 0.5f);
  opt.Step();
  EXPECT_EQ(ReadFloatTensor(*x),
            (std::vector<float>{0.0f, -1.0f, -2.0f, 2.0f, 1.0f, 0.0f}));
}

TEST_P(ViewAutogradTest, FanOutNonContiguousGradAndAdamStep) {
  auto x = MakeArangeTensor({2, 3}, GetDevice(), 1.0f);
  x->RequiresGrad();

  auto v1 = x->Transpose(0, 1);
  auto v2 = x->Transpose(0, 1);
  auto out = v1 + v2;

  auto grad_out = MakeArangeTensor({3, 2}, GetDevice(), 1.0f);
  out->Backward(grad_out);
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_TRUE(x->grad()->IsContiguous());

  const auto before = ReadFloatTensor(*x);
  optimizers::Adam opt({x}, 0.1f);
  opt.Step();
  const auto after = ReadFloatTensor(*x);
  ASSERT_EQ(before.size(), after.size());
  for (size_t i = 0; i < before.size(); ++i) {
    EXPECT_LT(after[i], before[i]);
  }
}

TEST_P(ViewAutogradTest, StackAndConcatStridedForwardBackward) {
  auto &fb = StrideFeedback::Instance();
  const bool prev_enabled = fb.Enabled();
  fb.Reset();
  fb.SetEnabled(true);

  auto a = MakeArangeTensor({3, 2}, GetDevice(), 1.0f);
  auto b = MakeArangeTensor({3, 2}, GetDevice(), 10.0f);
  a->RequiresGrad();
  b->RequiresGrad();

  auto at = a->Transpose(0, 1);
  auto bt = b->Transpose(0, 1);
  auto stacked = nn::function::Stack({at, bt}, 1);

  auto g_stack = MakeArangeTensor({2, 2, 3}, GetDevice(), 0.5f);
  stacked->Backward(g_stack);
  ASSERT_NE(a->grad(), nullptr);
  ASSERT_NE(b->grad(), nullptr);

  auto ref_a = MakeArangeTensor({3, 2}, GetDevice(), 1.0f)->Transpose(0, 1);
  auto ref_b = MakeArangeTensor({3, 2}, GetDevice(), 10.0f)->Transpose(0, 1);
  auto ref_stacked =
      nn::function::Stack({ref_a->Contiguous(), ref_b->Contiguous()}, 1);
  EXPECT_EQ(ReadFloatTensor(*stacked), ReadFloatTensor(*ref_stacked));

  auto c = MakeArangeTensor({4, 2}, GetDevice(), 1.0f);
  auto d = MakeArangeTensor({2, 2}, GetDevice(), 20.0f);
  c->RequiresGrad();
  d->RequiresGrad();
  auto ct = c->Transpose(0, 1);
  auto dt = d->Transpose(0, 1);
  auto concated = nn::function::Concat({ct, dt}, 1);

  auto g_cat = MakeArangeTensor({2, 6}, GetDevice(), 1.0f);
  concated->Backward(g_cat);
  ASSERT_NE(c->grad(), nullptr);
  ASSERT_NE(d->grad(), nullptr);

  auto ref_c = MakeArangeTensor({4, 2}, GetDevice(), 1.0f)->Transpose(0, 1);
  auto ref_d = MakeArangeTensor({2, 2}, GetDevice(), 20.0f)->Transpose(0, 1);
  auto ref_concated =
      nn::function::Concat({ref_c->Contiguous(), ref_d->Contiguous()}, 1);
  EXPECT_EQ(ReadFloatTensor(*concated), ReadFloatTensor(*ref_concated));

  const auto stats = fb.GetStats();
  fb.SetEnabled(prev_enabled);
  fb.Reset();

  ASSERT_TRUE(stats.contains("StackForward"));
  ASSERT_TRUE(stats.contains("ConcatForward"));
  if (GetDevice().IsCPU() || GetDevice().IsCUDA()) {
    EXPECT_EQ(stats.at("StackForward").fallback_copies, 0U);
    EXPECT_GE(stats.at("StackForward").zero_copy_hits, 1U);
    EXPECT_EQ(stats.at("ConcatForward").fallback_copies, 0U);
    EXPECT_GE(stats.at("ConcatForward").zero_copy_hits, 1U);
  } else {
    EXPECT_GE(stats.at("StackForward").fallback_copies, 1U);
    EXPECT_EQ(stats.at("StackForward").zero_copy_hits, 0U);
    EXPECT_GE(stats.at("ConcatForward").fallback_copies, 1U);
    EXPECT_EQ(stats.at("ConcatForward").zero_copy_hits, 0U);
  }
}

TEST_P(ViewAutogradTest, Concat2InterleaveFp32AndBf16AndTailSizes) {
  auto verify_concat2 = [&](const std::vector<int64_t> &dims, DataType dtype) {
    auto a_f32 = MakeArangeTensor(dims, GetDevice(), 1.0f);
    auto b_f32 = MakeArangeTensor(dims, GetDevice(), -10.0f);
    auto a = dtype == DataType::kFLOAT32
                 ? a_f32
                 : std::make_shared<Tensor>(a_f32->To(dtype));
    auto b = dtype == DataType::kFLOAT32
                 ? b_f32
                 : std::make_shared<Tensor>(b_f32->To(dtype));
    const auto a_vals = dtype == DataType::kFLOAT32
                            ? ReadFloatTensor(*a)
                            : ReadFloatTensor(a->To(DataType::kFLOAT32));
    const auto b_vals = dtype == DataType::kFLOAT32
                            ? ReadFloatTensor(*b)
                            : ReadFloatTensor(b->To(DataType::kFLOAT32));

    const int64_t last_dim = static_cast<int64_t>(dims.size()) - 1;
    auto out = nn::function::Concat({a, b}, last_dim);
    const auto got = dtype == DataType::kFLOAT32
                         ? ReadFloatTensor(*out)
                         : ReadFloatTensor(out->To(DataType::kFLOAT32));
    ASSERT_EQ(got.size(), a_vals.size() * 2U);
    for (size_t i = 0; i < a_vals.size(); ++i) {
      EXPECT_FLOAT_EQ(got[i * 2], a_vals[i]);
      EXPECT_FLOAT_EQ(got[i * 2 + 1], b_vals[i]);
    }
  };

  // Vectorized aligned and tail sizes for FP32 (vec4) and BF16 (vec8).
  verify_concat2({2, 4, 8, 1}, DataType::kFLOAT32);
  verify_concat2({3, 5, 1}, DataType::kFLOAT32);
  verify_concat2({2, 8, 16, 1}, DataType::kBFLOAT16);
  verify_concat2({3, 7, 1}, DataType::kBFLOAT16);

  // RoPE SplitBackward path: Split(1, -1) backward fuses into 2-input Concat.
  auto x = MakeArangeTensor({2, 4, 8, 2}, GetDevice(), 0.5f);
  x->RequiresGrad();
  auto parts = x->Split(1, -1);
  ASSERT_EQ(parts.size(), 2U);
  auto loss =
      parts[0]->Sum(3, false)->Sum(2, false)->Sum(1, false)->Sum(0, false) +
      parts[1]->Sum(3, false)->Sum(2, false)->Sum(1, false)->Sum(0, false) *
          3.0f;
  loss->Backward();
  ASSERT_NE(x->grad(), nullptr);
  const auto gx = ReadFloatTensor(*x->grad());
  ASSERT_EQ(gx.size(), 128U);
  for (size_t i = 0; i < gx.size(); i += 2) {
    EXPECT_FLOAT_EQ(gx[i], 1.0f);
    EXPECT_FLOAT_EQ(gx[i + 1], 3.0f);
  }
}

TEST_P(ViewAutogradTest, BinaryAutogradSingleSidedNeedsInputGrad) {
  auto verify_ops = [&](bool lhs_req, bool rhs_req,
                        const std::vector<int64_t> &lhs_dims,
                        const std::vector<int64_t> &rhs_dims) {
    for (int op = 0; op < 4; ++op) {
      auto lhs = MakeArangeTensor(lhs_dims, GetDevice(), 1.5f);
      auto rhs = MakeArangeTensor(rhs_dims, GetDevice(), 2.0f);
      if (lhs_req) {
        lhs->RequiresGrad();
      }
      if (rhs_req) {
        rhs->RequiresGrad();
      }

      auto ref_lhs = MakeArangeTensor(lhs_dims, GetDevice(), 1.5f);
      auto ref_rhs = MakeArangeTensor(rhs_dims, GetDevice(), 2.0f);
      ref_lhs->RequiresGrad();
      ref_rhs->RequiresGrad();

      auto apply = [&](const std::shared_ptr<Tensor> &a,
                       const std::shared_ptr<Tensor> &b) {
        switch (op) {
          case 0:
            return a + b;
          case 1:
            return a - b;
          case 2:
            return a * b;
          default:
            return a / b;
        }
      };

      auto out = apply(lhs, rhs);
      auto ref_out = apply(ref_lhs, ref_rhs);
      auto grad = MakeArangeTensor(out->Dims(), GetDevice(), 0.25f);
      out->Backward(grad);
      ref_out->Backward(grad);

      if (lhs_req) {
        ASSERT_NE(lhs->grad(), nullptr);
        const auto got = ReadFloatTensor(*lhs->grad());
        const auto exp = ReadFloatTensor(*ref_lhs->grad());
        ASSERT_EQ(got.size(), exp.size());
        for (size_t i = 0; i < got.size(); ++i) {
          EXPECT_NEAR(got[i], exp[i], 1e-4f + 1e-5f * std::fabs(exp[i]));
        }
      } else {
        EXPECT_EQ(lhs->grad(), nullptr);
      }

      if (rhs_req) {
        ASSERT_NE(rhs->grad(), nullptr);
        const auto got = ReadFloatTensor(*rhs->grad());
        const auto exp = ReadFloatTensor(*ref_rhs->grad());
        ASSERT_EQ(got.size(), exp.size());
        for (size_t i = 0; i < got.size(); ++i) {
          EXPECT_NEAR(got[i], exp[i], 1e-4f + 1e-5f * std::fabs(exp[i]));
        }
      } else {
        EXPECT_EQ(rhs->grad(), nullptr);
      }
    }
  };

  // Mirrors RoPE: x (requires_grad) op cos/sin (no grad, broadcasted).
  verify_ops(/*lhs_req=*/true, /*rhs_req=*/false, {2, 4, 8}, {1, 1, 8});
  // Reversed single-sided: lhs (no grad) op rhs (requires_grad, broadcasted).
  verify_ops(/*lhs_req=*/false, /*rhs_req=*/true, {2, 4, 8}, {1, 4, 1});
  // Same-shape reversed single-sided: lhs (no grad) op rhs (requires_grad).
  verify_ops(/*lhs_req=*/false, /*rhs_req=*/true, {2, 4, 8}, {2, 4, 8});
}

TEST_P(ViewAutogradTest, ExpandBackwardLargeBroadcastBF16NoSaturation) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "BF16/FP16 saturation reduction test runs on CUDA";
  }
  // 1. BF16 {1} -> {131072} with all-1.0 grad: direct BF16 sum saturates at 256
  // whereas FP32 accumulation produces exact 131072.0 (representable in BF16).
  auto x_bf16 = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                         DataType::kBFLOAT16, GetDevice());
  x_bf16->Fill(1.0f);
  x_bf16->RequiresGrad();
  auto expanded = x_bf16->Expand({131072});
  auto grad_out = std::make_shared<Tensor>(std::vector<int64_t>{131072},
                                           DataType::kBFLOAT16, GetDevice());
  grad_out->Fill(1.0f);
  expanded->Backward(grad_out);
  ASSERT_NE(x_bf16->grad(), nullptr);
  EXPECT_EQ(x_bf16->grad()->Dtype(), DataType::kBFLOAT16);
  const auto got_bf16 = ReadFloatTensor(x_bf16->grad()->To(DataType::kFLOAT32));
  ASSERT_EQ(got_bf16.size(), 1U);
  EXPECT_FLOAT_EQ(got_bf16[0], 131072.0f);

  // 2. FP16 multi-axis broadcast {1, 2, 1} -> {4, 32, 2, 16}:
  // reduction factor = 4 * 32 * 16 = 2048; with grad=1.0 -> exact 2048.0.
  auto x_fp16 = std::make_shared<Tensor>(std::vector<int64_t>{1, 2, 1},
                                         DataType::kFLOAT16, GetDevice());
  x_fp16->Fill(1.0f);
  x_fp16->RequiresGrad();
  auto exp_fp16 = x_fp16->Expand({4, 32, 2, 16});
  auto grad_fp16 = std::make_shared<Tensor>(std::vector<int64_t>{4, 32, 2, 16},
                                            DataType::kFLOAT16, GetDevice());
  grad_fp16->Fill(1.0f);
  exp_fp16->Backward(grad_fp16);
  ASSERT_NE(x_fp16->grad(), nullptr);
  EXPECT_EQ(x_fp16->grad()->Dtype(), DataType::kFLOAT16);
  const auto got_fp16 = ReadFloatTensor(x_fp16->grad()->To(DataType::kFLOAT32));
  ASSERT_EQ(got_fp16.size(), 2U);
  EXPECT_FLOAT_EQ(got_fp16[0], 2048.0f);
  EXPECT_FLOAT_EQ(got_fp16[1], 2048.0f);
}

TEST_P(ViewAutogradTest, SavedTensorInplaceModifiedThrows) {
  auto x = MakeArangeTensor({2, 3}, GetDevice(), 1.0f);
  x->RequiresGrad();
  auto y = x * x;  // Mul saves x for backward.
  auto v = x->Transpose(0, 1);
  v->Fill(0.0f);  // Inplace mutation on a view sharing x's storage.
  auto grad = MakeArangeTensor({2, 3}, GetDevice(), 1.0f);
  EXPECT_THROW(y->Backward(grad), std::runtime_error);
}

TEST_P(ViewAutogradTest, RecomputeViewDoesNotClobberInputGradFn) {
  auto x = MakeArangeTensor({2, 3}, GetDevice(), 1.0f);
  x->RequiresGrad();
  auto h = x * 2.0f;
  auto orig_grad_fn = h->grad_fn();
  ASSERT_NE(orig_grad_fn, nullptr);

  // Simulate non-reentrant checkpoint recomputation under NoGrad +
  // PropagateRequiresGrad: a view op must not clobber h's grad_fn.
  {
    autograd::NoGradGuard no_grad;
    autograd::PropagateRequiresGradGuard prop(true);
    auto v = h->Transpose(0, 1)->View({3, 2});
    EXPECT_TRUE(v->requires_grad());
    EXPECT_EQ(v->grad_fn(), nullptr);
  }
  EXPECT_EQ(h->grad_fn(), orig_grad_fn);
  EXPECT_TRUE(h->requires_grad());

  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, GetDevice());
  grad->Fill(1.0f);
  h->Backward(grad);
  ASSERT_NE(x->grad(), nullptr);
  const auto got = ReadFloatTensor(*x->grad());
  for (float val : got) {
    EXPECT_FLOAT_EQ(val, 2.0f);
  }
}

INFINI_TRAIN_REGISTER_TEST(ViewAutogradTest);

}  // namespace
