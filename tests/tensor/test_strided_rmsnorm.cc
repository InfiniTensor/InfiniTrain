#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "tests/common/layout_test_support.h"
#include "tests/common/test_utils.h"
#include "tests/tensor/strided_ops_test_common.h"

using namespace infini_train;
using namespace infini_train::test;

namespace {
constexpr std::initializer_list<LayoutKernel> kCompositeKernels{
    "Fill",         "MulForward",       "MulBackward",
    "PowForward",   "PowBackward",      "MeanForward",
    "MeanBackward", "AddScalarForward", "AddScalarBackward",
    "RsqrtForward", "RsqrtBackward"};
}  // namespace

TEST_P(StridedOpsTest, RmsNormSplitQKMatchesFlattenedRows) {
  const Device device = GetDevice();
  if (MissingLayoutSupport(device, {"RMSNormForward", "RMSNormBackward"})
          .empty()) {
    REQUIRE_LAYOUT_SUPPORT({"Fill", "RMSNormForward", "RMSNormBackward"});
  } else {
    REQUIRE_LAYOUT_SUPPORT(kCompositeKernels);
  }
  auto norm = std::make_shared<nn::RMSNorm>(16, 1e-5f, device);
  auto weight = norm->parameter(nn::RMSNorm::kParamWeightName);
  const auto dtype = DataType::kFLOAT32;
  auto qkv = LinearOperand({2, 5, 8, 16}, device, dtype, false);
  auto x = qkv->Narrow(2, 4, 2)->Detach()->RequiresGrad();
  ASSERT_FALSE(x->IsContiguous());
  auto dy = LinearOperand(x->Dims(), device, dtype, true);
  auto y = (*norm)({x})[0];
  y->Backward(dy);
  auto dw = weight->grad();
  weight->ZeroGrad(true);

  auto rows = x->Detach()->View({10, 2, 16})->RequiresGrad();
  auto ref = (*norm)({rows})[0];
  ref->Backward(dy->View(rows->Dims()));
  ExpectSameBits(y, ref->View(x->Dims()));
  ExpectSameBits(x->grad(), rows->grad()->View(x->Dims()));
  ExpectSameBits(dw, weight->grad());
}

TEST_P(StridedOpsTest, RmsNormRetainsOnlyOneStatisticPerRow) {
  const Device device = GetDevice();
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT({"Fill", "RMSNormForward", "RMSNormBackward",
                          "SumForward", "SumBackward"});
  const auto x = LinearOperand({2, 13, 2048}, device, DataType::kFLOAT32, false)
                     ->RequiresGrad();
  auto module = std::make_shared<nn::RMSNorm>(2048, 1e-5f, device);
  const auto weight = module->parameter(nn::RMSNorm::kParamWeightName);
  size_t retained = 0;
  autograd::FunctionCtx::SavedTensorHooksGuard hooks(
      {.pack = [&](const TensorPtr &t) -> std::shared_ptr<void> {
         if (t->Storage() != x->Storage() && t->Storage() != weight->Storage())
           retained += t->SizeInBytes();
         return t;
       },
       .unpack =
           [](const std::shared_ptr<void> &data) {
             return std::static_pointer_cast<Tensor>(data);
           }});
  const auto before = TensorBuffer::AllocationCount();
  const auto y = (*module)({x})[0];
  EXPECT_EQ(TensorBuffer::AllocationCount() - before, 2u);
  EXPECT_EQ(retained, 2 * 13 * sizeof(float));
  RecordProperty("retained_bytes", std::to_string(retained));
  y->Sum(-1)->Sum(-1)->Sum(-1)->Backward();
  EXPECT_NE(x->grad(), nullptr);
  EXPECT_NE(weight->grad(), nullptr);
}

TEST_P(StridedOpsTest, RmsNormReadsStridedRowsAndUpstreamGradients) {
  const Device device = GetDevice();
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT(
      {StridedRead("RMSNormForward"), StridedRead("RMSNormBackward")});
  REQUIRE_LAYOUT_SUPPORT(kCompositeKernels);
  for (int64_t cols : {1, 3, 64, 513, 2048}) {
    SCOPED_TRACE(cols);
    auto module = std::make_shared<nn::RMSNorm>(cols, 1e-5f, device);
    auto weight = module->parameter(nn::RMSNorm::kParamWeightName);
    weight->CopyFrom(*LinearOperand({cols}, device, DataType::kFLOAT32, false));
    auto input = LinearOperand({2, cols, 19}, device, DataType::kFLOAT32, false)
                     ->Transpose(1, 2)
                     ->Narrow(1, 1, 17);
    auto dy = LinearOperand({2, 17, cols}, device, DataType::kFLOAT32, true);
    for (bool expand : {false, true}) {
      auto x = (expand ? input->Narrow(0, 0, 1)->Expand(input->Dims()) : input)
                   ->Detach()
                   ->RequiresGrad();
      LayoutConfig::SetForceContiguous(false);
      StrideFeedback::Enable(true);
      StrideFeedback::Reset();
      auto y = (*module)({x})[0];
      y->Backward(dy);
      ExpectDirectStrideEvents();
      StrideFeedback::Enable(false);
      auto dx = x->grad();
      auto dw = weight->grad();
      weight->ZeroGrad();
      x->ZeroGrad();
      LayoutConfig::SetForceContiguous(true);
      auto ref = (*module)({x})[0];
      ref->Backward(dy);
      LayoutConfig::SetForceContiguous(false);
      const auto check = [](const TensorPtr &actual,
                            const TensorPtr &expected) {
        ASSERT_EQ(actual->Dims(), expected->Dims());
        const auto a = HostFloatGradient(actual);
        const auto b = HostFloatGradient(expected);
        for (size_t i = 0; i < a.NumElements(); ++i) {
          const float v =
              static_cast<const float *>(b.DataPtr())[b.ElementOffset(i)];
          ASSERT_NEAR(
              static_cast<const float *>(a.DataPtr())[a.ElementOffset(i)], v,
              3e-4f + 2e-4f * std::abs(v))
              << i;
        }
      };
      check(y, ref);
      check(dx, x->grad());
      check(dw, weight->grad());
      weight->ZeroGrad();
    }
  }
}
