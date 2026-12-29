#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/conv2d.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;
namespace {
class Conv2dValidationTest : public test::InfiniTrainTest {};
TEST_P(Conv2dValidationTest, CentralDifference) {
  auto device = GetDevice();
  auto conv = std::make_shared<nn::Conv2d>(1, 1, 2, 1, 0, 1, true, device);
  std::vector<float> xv{0.3f, -0.2f, 0.7f, 0.9f, -0.8f, 0.1f},
      wv{0.4f, 0.6f, -0.1f, 0.2f}, bv{0.05f}, gv{0.25f, -0.7f};
  auto tensor = [&](const std::vector<float>& v, std::vector<int64_t> dims) {
    return std::make_shared<Tensor>(v.data(), dims, DataType::kFLOAT32, device);
  };
  auto weight = conv->parameter("weight"), bias = conv->parameter("bias");
  auto set_params = [&]() {
    weight->CopyFrom(tensor(wv, weight->Dims()));
    bias->CopyFrom(tensor(bv, {1}));
  };
  set_params();
  auto x = tensor(xv, {1, 1, 2, 3})->RequiresGrad();
  (*conv)({x})[0]->Backward(tensor(gv, {1, 1, 1, 2}));
  autograd::NoGradGuard guard;
  auto objective = [&]() {
    set_params();
    auto y = (*conv)({tensor(xv, x->Dims())})[0]->To(Device());
    auto data = static_cast<const float*>(y.DataPtr());
    return double(data[0]) * gv[0] + double(data[1]) * gv[1];
  };
  auto verify = [&](std::vector<float>& values,
                    const std::shared_ptr<Tensor>& grad) {
    auto host = grad->To(Device());
    auto data = static_cast<const float*>(host.DataPtr());
    for (size_t i = 0; i < values.size(); ++i) {
      float saved = values[i], h = 1e-3f;
      values[i] = saved + h;
      double plus = objective();
      values[i] = saved - h;
      double minus = objective();
      values[i] = saved;
      EXPECT_NEAR(data[i], (plus - minus) / (2 * h), 1e-4) << i;
    }
  };
  verify(xv, x->grad());
  verify(wv, weight->grad());
  verify(bv, bias->grad());
}
TEST_P(Conv2dValidationTest, RejectsInvalidGroupsAndInput) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  auto d = GetDevice();
  EXPECT_DEATH_IF_SUPPORTED((nn::Conv2d(3, 4, 3, 1, 0, 2, true, d)), "groups");
  auto conv = std::make_shared<nn::Conv2d>(2, 3, 3, 1, 0, 1, false, d);
  auto small = std::make_shared<Tensor>(std::vector<int64_t>{1, 2, 1, 1},
                                        DataType::kFLOAT32, d);
  EXPECT_DEATH_IF_SUPPORTED((*conv)({small}), "dims");
}
INFINI_TRAIN_REGISTER_TEST(Conv2dValidationTest);
}  // namespace
