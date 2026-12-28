#include <stddef.h>

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/softmax.h"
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

std::shared_ptr<Tensor> MakePatternMask(const std::vector<int64_t> &dims,
                                        Device device, int mod = 3) {
  int64_t numel = 1;
  for (int64_t d : dims) {
    numel *= d;
  }
  std::vector<float> host(static_cast<size_t>(numel));
  for (int64_t i = 0; i < numel; ++i) {
    host[static_cast<size_t>(i)] = (i % mod == 0) ? 1.0f : 0.0f;
  }
  return std::make_shared<Tensor>(host.data(), dims, DataType::kFLOAT32,
                                  device);
}

class StridedBonusOpsTest : public infini_train::test::InfiniTrainTest {};

TEST_P(StridedBonusOpsTest, SoftmaxTransposedAndSlicedForwardBackward) {
  StrideFeedback::Instance().Reset();

  for (int64_t dim : {int64_t{0}, int64_t{1}, int64_t{-1}}) {
    auto base = MakeArangeTensor({2, 5, 6}, GetDevice(), -0.8f, 0.07f);
    auto ref_base = MakeArangeTensor({2, 5, 6}, GetDevice(), -0.8f, 0.07f);
    base->RequiresGrad();
    ref_base->RequiresGrad();

    // Non-contiguous via Slice + Transpose: shape (2, 4, 3)
    auto x = base->Slice(1, 1, 4)->Slice(2, 0, 4)->Transpose(1, 2);
    auto ref_x =
        ref_base->Slice(1, 1, 4)->Slice(2, 0, 4)->Transpose(1, 2)->Contiguous();
    EXPECT_FALSE(x->IsContiguous());

    auto y = std::make_shared<autograd::Softmax>(dim)->Apply({x})[0];
    auto ref_y = std::make_shared<autograd::Softmax>(dim)->Apply({ref_x})[0];

    const auto got_y = ReadFloatTensor(*y);
    const auto exp_y = ReadFloatTensor(*ref_y);
    ASSERT_EQ(got_y.size(), exp_y.size());
    for (size_t i = 0; i < got_y.size(); ++i) {
      EXPECT_NEAR(got_y[i], exp_y[i], 1e-4f);
    }

    // Use a non-contiguous grad_output as well to exercise strided backward.
    auto g_base = MakeArangeTensor({2, 3, 4}, GetDevice(), 0.2f, -0.05f);
    auto grad_nc = g_base->Transpose(1, 2);  // shape (2, 4, 3), non-contiguous
    auto grad_c = grad_nc->Contiguous();
    EXPECT_FALSE(grad_nc->IsContiguous());

    y->Backward(grad_nc);
    ref_y->Backward(grad_c);

    const auto got_g = ReadFloatTensor(*base->grad());
    const auto exp_g = ReadFloatTensor(*ref_base->grad());
    ASSERT_EQ(got_g.size(), exp_g.size());
    for (size_t i = 0; i < got_g.size(); ++i) {
      EXPECT_NEAR(got_g[i], exp_g[i], 1e-4f);
    }
  }

  if (GetDevice().IsCPU() || GetDevice().IsCUDA()) {
    EXPECT_EQ(TotalOpFallbackCopies(), 0U);
  }
}

TEST_P(StridedBonusOpsTest, MaskedFillStridedInputAndStridedMask) {
  StrideFeedback::Instance().Reset();

  // Case 1: 4D attention-style non-contiguous input + non-contiguous tail mask
  auto base = MakeArangeTensor({2, 4, 3, 4}, GetDevice(), -0.5f, 0.1f);
  auto ref_base = MakeArangeTensor({2, 4, 3, 4}, GetDevice(), -0.5f, 0.1f);
  base->RequiresGrad();
  ref_base->RequiresGrad();

  auto x = base->Transpose(1, 2);  // (2, 3, 4, 4), non-contiguous
  auto ref_x = ref_base->Transpose(1, 2)->Contiguous();
  EXPECT_FALSE(x->IsContiguous());

  auto mask_base = MakePatternMask({4, 4}, GetDevice(), 3);
  auto mask_nc = mask_base->Transpose(0, 1);  // (4, 4), non-contiguous
  auto mask_c = mask_nc->Contiguous();
  EXPECT_FALSE(mask_nc->IsContiguous());

  auto y = x->MaskedFill(mask_nc, -1e4f);
  auto ref_y = ref_x->MaskedFill(mask_c, -1e4f);

  const auto got_y = ReadFloatTensor(*y);
  const auto exp_y = ReadFloatTensor(*ref_y);
  ASSERT_EQ(got_y.size(), exp_y.size());
  for (size_t i = 0; i < got_y.size(); ++i) {
    EXPECT_NEAR(got_y[i], exp_y[i], 1e-4f);
  }

  auto g_base = MakeArangeTensor({2, 4, 3, 4}, GetDevice(), 0.3f, -0.02f);
  auto grad_nc = g_base->Transpose(1, 2);  // (2, 3, 4, 4), non-contiguous
  auto grad_c = grad_nc->Contiguous();
  y->Backward(grad_nc);
  ref_y->Backward(grad_c);

  const auto got_g = ReadFloatTensor(*base->grad());
  const auto exp_g = ReadFloatTensor(*ref_base->grad());
  ASSERT_EQ(got_g.size(), exp_g.size());
  for (size_t i = 0; i < got_g.size(); ++i) {
    EXPECT_NEAR(got_g[i], exp_g[i], 1e-4f);
  }

  // Case 2: leading-axis broadcast mask (input: [2, 3, 4], mask: [2, 3])
  auto base2 = MakeArangeTensor({3, 2, 4}, GetDevice(), 0.1f, 0.2f);
  auto ref_base2 = MakeArangeTensor({3, 2, 4}, GetDevice(), 0.1f, 0.2f);
  base2->RequiresGrad();
  ref_base2->RequiresGrad();

  auto x2 = base2->Transpose(0, 1);  // (2, 3, 4)
  auto ref_x2 = ref_base2->Transpose(0, 1)->Contiguous();
  auto lead_mask_base = MakePatternMask({3, 2}, GetDevice(), 2);
  auto lead_mask_nc = lead_mask_base->Transpose(0, 1);  // (2, 3)
  auto lead_mask_c = lead_mask_nc->Contiguous();

  auto y2 = x2->MaskedFill(lead_mask_nc, -9.0f);
  auto ref_y2 = ref_x2->MaskedFill(lead_mask_c, -9.0f);

  const auto got_y2 = ReadFloatTensor(*y2);
  const auto exp_y2 = ReadFloatTensor(*ref_y2);
  ASSERT_EQ(got_y2.size(), exp_y2.size());
  for (size_t i = 0; i < got_y2.size(); ++i) {
    EXPECT_NEAR(got_y2[i], exp_y2[i], 1e-4f);
  }

  auto g2 = MakeArangeTensor({2, 3, 4}, GetDevice(), -0.5f, 0.1f);
  y2->Backward(g2);
  ref_y2->Backward(g2);

  const auto got_g2 = ReadFloatTensor(*base2->grad());
  const auto exp_g2 = ReadFloatTensor(*ref_base2->grad());
  ASSERT_EQ(got_g2.size(), exp_g2.size());
  for (size_t i = 0; i < got_g2.size(); ++i) {
    EXPECT_NEAR(got_g2[i], exp_g2[i], 1e-4f);
  }

  if (GetDevice().IsCPU() || GetDevice().IsCUDA()) {
    EXPECT_EQ(TotalOpFallbackCopies(), 0U);
  }
}

TEST_P(StridedBonusOpsTest, ReductionSumMeanMaxMinStridedForwardBackward) {
  StrideFeedback::Instance().Reset();

  for (int64_t dim : {int64_t{0}, int64_t{1}, int64_t{-1}}) {
    for (bool keep_dim : {false, true}) {
      // Distinct values so Max/Min argmax masks are unambiguous.
      auto run_check = [&](int op_kind) {
        auto base = MakeArangeTensor({2, 5, 4}, GetDevice(), -1.7f, 0.13f);
        auto ref_base = MakeArangeTensor({2, 5, 4}, GetDevice(), -1.7f, 0.13f);
        base->RequiresGrad();
        ref_base->RequiresGrad();

        // Non-contiguous via Slice + Transpose: shape (2, 4, 3)
        auto x = base->Slice(1, 1, 4)->Transpose(1, 2);
        auto ref_x = ref_base->Slice(1, 1, 4)->Transpose(1, 2)->Contiguous();
        EXPECT_FALSE(x->IsContiguous());

        std::shared_ptr<Tensor> y;
        std::shared_ptr<Tensor> ref_y;
        if (op_kind == 0) {
          y = x->Sum(dim, keep_dim);
          ref_y = ref_x->Sum(dim, keep_dim);
        } else if (op_kind == 1) {
          y = x->Mean(dim, keep_dim);
          ref_y = ref_x->Mean(dim, keep_dim);
        } else if (op_kind == 2) {
          y = x->Max(dim, keep_dim);
          ref_y = ref_x->Max(dim, keep_dim);
        } else {
          y = x->Min(dim, keep_dim);
          ref_y = ref_x->Min(dim, keep_dim);
        }

        const auto got_y = ReadFloatTensor(*y);
        const auto exp_y = ReadFloatTensor(*ref_y);
        ASSERT_EQ(got_y.size(), exp_y.size());
        for (size_t i = 0; i < got_y.size(); ++i) {
          EXPECT_NEAR(got_y[i], exp_y[i], 1e-4f);
        }

        // Build a non-contiguous grad_output matching y->Dims() when rank >= 2.
        const auto &out_dims = y->Dims();
        std::shared_ptr<Tensor> grad_nc;
        if (out_dims.size() >= 2) {
          std::vector<int64_t> swapped = out_dims;
          std::swap(swapped[0], swapped[1]);
          grad_nc = MakeArangeTensor(swapped, GetDevice(), 0.25f, 0.07f)
                        ->Transpose(0, 1);
        } else {
          grad_nc = MakeArangeTensor(out_dims, GetDevice(), 0.25f, 0.07f);
        }
        auto grad_c = grad_nc->Contiguous();

        y->Backward(grad_nc);
        ref_y->Backward(grad_c);

        const auto got_g = ReadFloatTensor(*base->grad());
        const auto exp_g = ReadFloatTensor(*ref_base->grad());
        ASSERT_EQ(got_g.size(), exp_g.size());
        for (size_t i = 0; i < got_g.size(); ++i) {
          EXPECT_NEAR(got_g[i], exp_g[i], 1e-4f);
        }
      };

      for (int op_kind = 0; op_kind < 4; ++op_kind) {
        run_check(op_kind);
      }
    }
  }

  if (GetDevice().IsCPU() || GetDevice().IsCUDA()) {
    EXPECT_EQ(TotalOpFallbackCopies(), 0U);
  }
}

INFINI_TRAIN_REGISTER_TEST(StridedBonusOpsTest);

}  // namespace
