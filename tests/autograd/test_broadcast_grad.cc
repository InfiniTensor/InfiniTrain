#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

namespace {

class LowPrecisionGradient final : public autograd::Function {
 public:
  LowPrecisionGradient() : Function("LowPrecisionGradient") {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    return {std::make_shared<Tensor>(inputs[0]->To(DataType::kFLOAT32))};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &gradients) override {
    return {std::make_shared<Tensor>(gradients[0]->To(DataType::kBFLOAT16))};
  }
};

size_t Elements(const std::vector<int64_t> &dims) {
  size_t result = 1;
  for (const auto dim : dims) {
    result *= dim;
  }
  return result;
}

size_t BroadcastOffset(size_t flat, const std::vector<int64_t> &output,
                       const std::vector<int64_t> &input) {
  size_t offset = 0;
  size_t stride = 1;
  for (size_t axis = output.size(); axis-- > 0;) {
    const auto coordinate = flat % output[axis];
    flat /= output[axis];
    if (axis + input.size() >= output.size()) {
      const auto dim = input[axis + input.size() - output.size()];
      offset += (dim == 1 ? 0 : coordinate) * stride;
      stride *= dim;
    }
  }
  return offset;
}

std::vector<float> Values(size_t size, int phase) {
  std::vector<float> result(size);
  for (size_t i = 0; i < size; ++i) {
    result[i] = (static_cast<int>(i % 7) - 3 + phase) * 0.125f;
  }
  return result;
}

std::shared_ptr<Tensor> AsFloat(const std::shared_ptr<Tensor> &input) {
  return input->Dtype() == DataType::kFLOAT32
             ? input
             : std::make_shared<Tensor>(input->To(DataType::kFLOAT32));
}

std::shared_ptr<Tensor> MakeTensor(const std::vector<float> &values,
                                   std::vector<int64_t> dims, DataType dtype,
                                   Device device, bool strided = false) {
  const auto logical_dims = dims;
  std::vector<float> data = values;
  if (strided && !dims.empty()) {
    dims.back() *= 2;
    data.assign(values.size() * 2, 99.0f);
    for (size_t i = 0; i < values.size(); ++i) {
      data[i * 2] = values[i];
    }
  }
  auto result =
      std::make_shared<Tensor>(data.data(), dims, DataType::kFLOAT32, device);
  if (dtype != DataType::kFLOAT32) {
    result = std::make_shared<Tensor>(result->To(dtype));
  }
  if (strided && !dims.empty()) {
    result =
        result->Slice(static_cast<int64_t>(dims.size() - 1), 0, dims.back(), 2);
  }
  EXPECT_EQ(result->Dims(), logical_dims);
  return result;
}

void CheckGradient(const std::shared_ptr<Tensor> &input,
                   const std::vector<float> &expected) {
  ASSERT_NE(input->grad(), nullptr);
  EXPECT_EQ(input->grad()->Dims(), input->Dims());
  EXPECT_EQ(input->grad()->Dtype(), input->Dtype());
  // Inputs are exact binary fractions. Allow the final BF16 leaf rounding.
  float scale = 1.0f;
  for (const auto value : expected) {
    scale = std::max(scale, value < 0 ? -value : value);
  }
  const float tolerance =
      input->Dtype() == DataType::kBFLOAT16 ? scale / 256.0f : 1e-6f;
  test::ExpectTensorNear(AsFloat(input->grad()), expected, tolerance);
}

void CheckCase(Device device, const std::vector<int64_t> &a_dims,
               const std::vector<int64_t> &b_dims,
               const std::vector<int64_t> &output_dims, bool multiply,
               DataType a_dtype, DataType b_dtype, bool strided,
               bool low_seed = false) {
  const auto av = Values(Elements(a_dims), 1);
  const auto bv = Values(Elements(b_dims), -1);
  const auto gv = Values(Elements(output_dims), 2);
  auto a = MakeTensor(av, a_dims, a_dtype, device, strided)->RequiresGrad();
  auto b = MakeTensor(bv, b_dims, b_dtype, device, strided)->RequiresGrad();
  const auto seed_dtype =
      low_seed ? DataType::kFLOAT32 : PromoteDataTypes(a_dtype, b_dtype);
  auto seed = MakeTensor(gv, output_dims, seed_dtype, device, strided);
  auto result = multiply ? a * b : a + b;
  EXPECT_EQ(result->Dims(), output_dims);
  if (low_seed) {
    std::make_shared<LowPrecisionGradient>()->Apply({result})[0]->Backward(
        seed);
  } else {
    result->Backward(seed);
  }
  std::vector<float> da(av.size(), 0.0f);
  std::vector<float> db(bv.size(), 0.0f);
  for (size_t i = 0; i < gv.size(); ++i) {
    const auto ai = BroadcastOffset(i, output_dims, a_dims);
    const auto bi = BroadcastOffset(i, output_dims, b_dims);
    da[ai] += gv[i] * (multiply ? bv[bi] : 1.0f);
    db[bi] += gv[i] * (multiply ? av[ai] : 1.0f);
  }
  CheckGradient(a, da);
  CheckGradient(b, db);
  test::ExpectTensorFloatEqual(AsFloat(seed), gv);
  test::ExpectTensorFloatEqual(AsFloat(a), av);
  test::ExpectTensorFloatEqual(AsFloat(b), bv);
}

void CheckFrozenInput(Device device, bool train_a, DataType a_dtype,
                      DataType b_dtype, bool strided, bool low_seed = false) {
  const auto av = Values(24, 1);
  const auto bv = Values(4, -1);
  const auto gv = Values(24, 2);
  auto a = MakeTensor(av, {2, 3, 4}, a_dtype, device, strided);
  auto b = MakeTensor(bv, {4}, b_dtype, device, strided);
  (train_a ? a : b)->RequiresGrad();
  const auto dtype = PromoteDataTypes(a_dtype, b_dtype);
  auto seed = MakeTensor(gv, {2, 3, 4}, low_seed ? DataType::kFLOAT32 : dtype,
                         device, strided);
  auto &feedback = feedback::StrideFeedback::Instance();
  const bool enabled = feedback.enabled();
  feedback.SetEnabled(true);
  feedback.Reset();
  auto result = a * b;
  if (low_seed) {
    std::make_shared<LowPrecisionGradient>()->Apply({result})[0]->Backward(
        seed);
  } else {
    result->Backward(seed);
  }
  std::vector<float> expected(train_a ? 24 : 4, 0.0f);
  for (size_t i = 0; i < gv.size(); ++i) {
    expected[train_a ? i : i % 4] += gv[i] * (train_a ? bv[i % 4] : av[i]);
  }
  CheckGradient(train_a ? a : b, expected);
  EXPECT_EQ((train_a ? b : a)->grad(), nullptr);
  EXPECT_FALSE((train_a ? b : a)->requires_grad());
  test::ExpectTensorFloatEqual(AsFloat(a), av);
  test::ExpectTensorFloatEqual(AsFloat(b), bv);
  test::ExpectTensorFloatEqual(AsFloat(seed), gv);
  const bool external =
      device.IsPrivateUse1() &&
      !Dispatcher::Instance().HasKernel({device.type(), "StridedCopy"});
  if (external) {
    uint64_t sums = 0;
    for (const auto &record : feedback.Snapshot()) {
      if (record.op == "SumForward") {
        sums += record.calls;
      }
    }
    EXPECT_EQ(sums, train_a ? 0u : 1u);
    EXPECT_EQ(feedback.Decisions()
                  ["MulBackward: external broadcast skip constant gradient"],
              1);
  }
  feedback.SetEnabled(enabled);
}

}  // namespace

class BroadcastAutogradTest : public infini_train::test::InfiniTrainTest {};

TEST_P(BroadcastAutogradTest, OneSidedFloat32AndStridedSeed) {
  for (bool mul : {false, true}) {
    for (bool strided : {false, true}) {
      for (const auto &b : std::vector<std::vector<int64_t>>{
               {2, 3, 4}, {4}, {1, 3, 1}, {1}, {}}) {
        CheckCase(GetDevice(), {2, 3, 4}, b, {2, 3, 4}, mul, DataType::kFLOAT32,
                  DataType::kFLOAT32, strided);
      }
    }
  }
}

TEST_P(BroadcastAutogradTest, AcceleratorMixedPrecisionAndLowSeed) {
  SKIP_CPU();
  for (auto a_type : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    for (auto b_type : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
      for (bool mul : {false, true}) {
        for (bool strided : {false, true}) {
          CheckCase(GetDevice(), {2, 3, 4}, {1, 3, 1}, {2, 3, 4}, mul, a_type,
                    b_type, strided);
          CheckCase(GetDevice(), {2, 3, 4}, {4}, {2, 3, 4}, mul, a_type, b_type,
                    strided, true);
        }
      }
    }
  }
}

TEST_P(BroadcastAutogradTest, LegacyExternalBilateralAndLeadingAxes) {
  if (!GetDevice().IsPrivateUse1() ||
      Dispatcher::Instance().HasKernel({GetDevice().type(), "StridedCopy"})) {
    GTEST_SKIP()
        << "The new left-broadcast compatibility path is external-only";
  }
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    for (bool mul : {false, true}) {
      for (bool strided : {false, true}) {
        CheckCase(GetDevice(), {2, 1, 4}, {1, 3, 1}, {2, 3, 4}, mul, dtype,
                  dtype, strided);
        CheckCase(GetDevice(), {4}, {2, 3, 4}, {2, 3, 4}, mul, dtype, dtype,
                  strided);
        CheckCase(GetDevice(), {}, {2, 3, 4}, {2, 3, 4}, mul, dtype, dtype,
                  strided);
      }
    }
  }
}

TEST_P(BroadcastAutogradTest, BranchesAccumulateAndOptimizerUpdatesOnce) {
  const auto av = Values(24, 1);
  const std::vector<float> bv{0.25f, -0.5f, 0.75f, -1.0f};
  for (bool mul : {false, true}) {
    auto a = MakeTensor(av, {2, 3, 4}, DataType::kFLOAT32, GetDevice(), true)
                 ->RequiresGrad();
    auto b =
        MakeTensor(bv, {4}, DataType::kFLOAT32, GetDevice())->RequiresGrad();
    auto seed = MakeTensor(std::vector<float>(24, 0.25f), {2, 3, 4},
                           DataType::kFLOAT32, GetDevice(), true);
    for (int iteration = 0; iteration < 2; ++iteration) {
      auto branch = mul ? a * b : a + b;
      (branch + branch)->Backward(seed);
    }
    std::vector<float> da(24);
    std::vector<float> db(4, 0.0f);
    std::vector<float> updated(4);
    for (size_t i = 0; i < 24; ++i) {
      da[i] = mul ? bv[i % 4] : 1.0f;
      db[i % 4] += mul ? av[i] : 1.0f;
    }
    CheckGradient(a, da);
    CheckGradient(b, db);
    optimizers::SGD optimizer({b}, 0.125f);
    optimizer.Step();
    for (size_t i = 0; i < 4; ++i) {
      updated[i] = bv[i] - 0.125f * db[i];
    }
    test::ExpectTensorFloatEqual(b, updated);
    test::ExpectTensorFloatEqual(seed, std::vector<float>(24, 0.25f));
  }
}

TEST_P(BroadcastAutogradTest, AcceleratorAutocastPreservesFloat32Leaves) {
  SKIP_CPU();
  AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
  CheckCase(GetDevice(), {2, 3, 4}, {4}, {2, 3, 4}, false, DataType::kFLOAT32,
            DataType::kFLOAT32, true);
  CheckCase(GetDevice(), {2, 3, 4}, {4}, {2, 3, 4}, true, DataType::kFLOAT32,
            DataType::kFLOAT32, true);
}

TEST_P(BroadcastAutogradTest, PathSelectionPreservesCpuAndCuda) {
  auto &feedback = feedback::StrideFeedback::Instance();
  const bool enabled = feedback.enabled();
  feedback.SetEnabled(true);
  feedback.Reset();
  CheckCase(GetDevice(), {2, 3, 4}, {4}, {2, 3, 4}, false, DataType::kFLOAT32,
            DataType::kFLOAT32, false);
  CheckCase(GetDevice(), {2, 3, 4}, {4}, {2, 3, 4}, true, DataType::kFLOAT32,
            DataType::kFLOAT32, false);
  const bool external =
      GetDevice().IsPrivateUse1() &&
      !Dispatcher::Instance().HasKernel({GetDevice().type(), "StridedCopy"});
  auto decisions = feedback.Decisions();
  EXPECT_EQ(decisions["AddBackward: external broadcast device reduction"],
            external ? 1 : 0);
  EXPECT_EQ(decisions["MulBackward: external broadcast device reduction"],
            external ? 1 : 0);
  feedback.SetEnabled(enabled);
}

TEST_P(BroadcastAutogradTest, FrozenInputsFloat32) {
  for (bool train_a : {false, true}) {
    for (bool strided : {false, true}) {
      CheckFrozenInput(GetDevice(), train_a, DataType::kFLOAT32,
                       DataType::kFLOAT32, strided);
    }
  }
}

TEST_P(BroadcastAutogradTest, AcceleratorFrozenInputsMixedPrecision) {
  SKIP_CPU();
  for (auto a_dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    for (auto b_dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
      for (bool train_a : {false, true}) {
        for (bool strided : {false, true}) {
          CheckFrozenInput(GetDevice(), train_a, a_dtype, b_dtype, strided);
          CheckFrozenInput(GetDevice(), train_a, a_dtype, b_dtype, strided,
                           true);
        }
      }
    }
  }
}

TEST_P(BroadcastAutogradTest, DirectBackwardWithoutTrainableInputs) {
  const auto av = Values(24, 1);
  const auto bv = Values(4, -1);
  const auto gv = Values(24, 2);
  auto a = MakeTensor(av, {2, 3, 4}, DataType::kFLOAT32, GetDevice());
  auto b = MakeTensor(bv, {4}, DataType::kFLOAT32, GetDevice());
  auto seed = MakeTensor(gv, {2, 3, 4}, DataType::kFLOAT32, GetDevice());
  auto operation = std::make_shared<autograd::Mul>();
  auto outputs = operation->Apply({a, b});
  auto gradients = operation->Backward({seed});
  ASSERT_EQ(gradients.size(), 2);
  ASSERT_NE(gradients[0], nullptr);
  ASSERT_NE(gradients[1], nullptr);
  std::vector<float> da(24), db(4, 0.0f);
  for (size_t i = 0; i < gv.size(); ++i) {
    da[i] = gv[i] * bv[i % 4];
    db[i % 4] += gv[i] * av[i];
  }
  test::ExpectTensorFloatEqual(gradients[0], da);
  test::ExpectTensorFloatEqual(gradients[1], db);
  EXPECT_EQ(a->grad(), nullptr);
  EXPECT_EQ(b->grad(), nullptr);
}

INFINI_TRAIN_REGISTER_TEST(BroadcastAutogradTest);
