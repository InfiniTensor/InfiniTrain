#include <stdint.h>

#include <cmath>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train::test {
namespace {
using optimizers::Adam;
using Parameters = std::vector<std::shared_ptr<Tensor>>;

class ViewTrainingTest : public InfiniTrainTest {};

std::shared_ptr<Tensor> ParameterView(const std::shared_ptr<Tensor> &storage) {
  // Only odd columns are writable. The other columns are sentinels.
  return storage->Slice(1, 1, 4, 2)->Detach()->RequiresGrad();
}

void TrainStep(Adam &adam, const std::shared_ptr<Tensor> &param,
               const std::vector<float> &seed,
               const std::vector<float> &expected_output,
               const std::vector<float> &expected_gradient) {
  adam.ZeroGrad(false);
  auto bias = param->Narrow(0, 0, 1)->Expand({2, 2});
  auto output = param->Transpose(0, 1)->Add(bias);
  ExpectTensorFloatEqual(output, expected_output);
  auto upstream = std::make_shared<Tensor>(
      seed.data(), output->Dims(), DataType::kFLOAT32, param->GetDevice());
  output->Backward(upstream);
  ASSERT_NE(param->grad(), nullptr);
  EXPECT_EQ(param->grad()->Dims(), param->Dims());
  ExpectTensorFloatEqual(param->grad(), expected_gradient);
  adam.Step();
  ExpectTensorFloatEqual(upstream, seed);
}

TEST_P(ViewTrainingTest, AdamResumesOnAViewWithoutChangingOtherColumns) {
  const float values[]{99, 2, 88, 4, 77, 6, 66, 8};
  auto storage = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 4},
                                          DataType::kFLOAT32, GetDevice());
  auto param = ParameterView(storage);
  ASSERT_FALSE(param->IsContiguous());
  ASSERT_EQ(param->StorageOffset(), 1);
  Adam uninterrupted(Parameters{param}, .25f, .5f, .5f);

  // y[i,j] = p[j,i] + p[0,j]. The first row receives both gradients.
  const std::vector<float> first{1, 5, 2, 4}, second{-1, 0, 1, -4};
  TrainStep(uninterrupted, param, {1, 2, -1, 4}, {4, 10, 6, 12}, first);
  ExpectTensorFloatEqual(storage, {99, 1.75, 88, 3.75, 77, 5.75, 66, 7.75});

  auto checkpoint = storage->DenseCopy();
  auto restored = ParameterView(checkpoint);
  Adam resumed(Parameters{restored}, .25f, .5f, .5f);
  resumed.LoadStateDict(uninterrupted.StateDict());
  const std::vector<float> upstream{-2, 1, 3, -4}, output{3.5, 9.5, 5.5, 11.5};
  TrainStep(uninterrupted, param, upstream, output, second);
  TrainStep(resumed, restored, upstream, output, second);

  // Independent scalar recurrence with both decay factors equal to 1/2.
  std::vector<float> expected(values, values + 8), m(4), v(4);
  for (int i = 0; i < 4; ++i) {
    m[i] = .25f * first[i] + .5f * second[i];
    v[i] = .25f * first[i] * first[i] + .5f * second[i] * second[i];
    const auto update = (m[i] / .75f) / (std::sqrt(v[i] / .75f) + 1e-8f);
    expected[2 * i + 1] -= .25f + .25f * update;
  }
  ExpectTensorNear(storage, expected, 1e-6f);
  ExpectTensorNear(checkpoint, expected, 1e-6f);
  for (auto *optimizer : {&uninterrupted, &resumed}) {
    const auto state = optimizer->StateDict();
    ExpectTensorFloatEqual(state.at("adam.m.0"), m);
    ExpectTensorFloatEqual(state.at("adam.v.0"), v);
    auto step = state.at("adam.t");
    ASSERT_EQ(step->Dtype(), DataType::kINT64);
    EXPECT_EQ(*static_cast<const int64_t *>(step->DataPtr()), 2);
  }
}

TEST_P(ViewTrainingTest, RejectsBroadcastBeforeMutatingAnyParameterOrMoment) {
  auto first = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                        DataType::kFLOAT32, GetDevice());
  auto scalar = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                         DataType::kFLOAT32, GetDevice());
  first->Fill(3.f);
  scalar->Fill(7.f);
  auto repeated = scalar->Expand({2});
  auto grad = first->DenseCopy();
  first->set_grad(grad);
  repeated->set_grad(grad);
  Adam adam(Parameters{first, repeated}, .25f);
  EXPECT_THROW(adam.Step(), std::invalid_argument);
  const auto state = adam.StateDict();
  EXPECT_EQ(*static_cast<const int64_t *>(state.at("adam.t")->DataPtr()), 0);
  for (const auto &[name, value] : state) {
    if (value->Dtype() == DataType::kFLOAT32)
      ExpectTensorFloatEqual(value, 0.f);
  }
  optimizers::SGD sgd(Parameters{first, repeated}, .25f);
  EXPECT_THROW(sgd.Step(), std::invalid_argument);
  ExpectTensorFloatEqual(first, 3.f);
  ExpectTensorFloatEqual(scalar, 7.f);
}

INFINI_TRAIN_REGISTER_TEST(ViewTrainingTest);
}  // namespace
}  // namespace infini_train::test
