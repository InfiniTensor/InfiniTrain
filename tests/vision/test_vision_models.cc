#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
namespace {

class TinyResNetBlock : public nn::CloneableModule<TinyResNetBlock> {
 public:
  static constexpr char kType[] = "TinyResNetBlock";
  TinyResNetBlock(int64_t in_c, int64_t out_c, int64_t stride, Device dev)
      : CloneableModule(kType) {
    modules_["conv1"] = std::make_shared<nn::Conv2d>(in_c, out_c, 3, stride, 1,
                                                     1, 1, false, dev);
    modules_["bn1"] =
        std::make_shared<nn::BatchNorm2d>(out_c, 1e-5f, 0.1f, true, dev);
    modules_["relu"] = std::make_shared<nn::ReLU>();
    modules_["conv2"] =
        std::make_shared<nn::Conv2d>(out_c, out_c, 3, 1, 1, 1, 1, false, dev);
    modules_["bn2"] =
        std::make_shared<nn::BatchNorm2d>(out_c, 1e-5f, 0.1f, true, dev);
    if (stride != 1 || in_c != out_c) {
      modules_["proj"] = std::make_shared<nn::Conv2d>(in_c, out_c, 1, stride, 0,
                                                      1, 1, false, dev);
      modules_["proj_bn"] =
          std::make_shared<nn::BatchNorm2d>(out_c, 1e-5f, 0.1f, true, dev);
    }
    modules_["gap"] = std::make_shared<nn::AdaptiveAvgPool2d>(1);
    modules_["flatten"] = std::make_shared<nn::Flatten>(1, -1);
    modules_["fc"] = std::make_shared<nn::Linear>(out_c, 10, true, dev);
  }

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    auto x = inputs[0];
    auto id = x;
    auto out =
        (*modules_["relu"])((*modules_["bn1"])((*modules_["conv1"])({x})));
    out = (*modules_["bn2"])((*modules_["conv2"])(out));
    if (modules_.contains("proj")) {
      id = (*modules_["proj_bn"])((*modules_["proj"])({x}))[0];
    }
    auto res = (*modules_["relu"])({out[0] + id});
    auto pooled = (*modules_["gap"])(res);
    auto flat = (*modules_["flatten"])(pooled);
    return (*modules_["fc"])(flat);
  }
};

class VisionModelSmokeTest : public test::InfiniTrainTest {};

TEST_P(VisionModelSmokeTest, ResidualConvBNTrainEvalStep) {
  const Device dev = GetDevice();
  auto model = std::make_shared<TinyResNetBlock>(3, 8, 2, dev);
  auto loss_fn = std::make_shared<nn::CrossEntropyLoss>();
  loss_fn->To(dev);

  optimizers::SGD opt(model->NamedParameters(), 0.05f, 0.9f, 5e-4f);

  auto x = std::make_shared<Tensor>(std::vector<int64_t>{4, 3, 16, 16},
                                    DataType::kFLOAT32, dev);
  x->Uniform(-1.0f, 1.0f, std::mt19937(7));
  auto y_cpu = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                        DataType::kINT64, Device());
  auto *yp = static_cast<int64_t *>(y_cpu->DataPtr());
  for (int i = 0; i < 4; ++i) {
    yp[i] = i % 10;
  }
  auto y = std::make_shared<Tensor>(y_cpu->To(dev));

  model->train();
  opt.ZeroGrad();
  auto logits = (*model)({x})[0];
  ASSERT_EQ(logits->Dims(), (std::vector<int64_t>{4, 10}));
  auto loss = loss_fn->Forward({logits, y})[0];
  loss->Backward();
  for (const auto &[name, p] : model->NamedParameters()) {
    ASSERT_NE(p->grad(), nullptr) << "Missing gradient for " << name;
  }
  opt.Step();

  // Recursive eval mode check
  model->eval();
  EXPECT_FALSE(model->is_training());
  EXPECT_FALSE(model->module("bn1").is_training());
  EXPECT_FALSE(model->module("bn2").is_training());
  auto eval_logits = (*model)({x})[0];
  ASSERT_EQ(eval_logits->Dims(), (std::vector<int64_t>{4, 10}));
}

TEST_P(VisionModelSmokeTest, DepthwiseSeparableEndToEnd) {
  const Device dev = GetDevice();
  auto expand = std::make_shared<nn::Conv2d>(4, 12, 1, 1, 0, 1, 1, false, dev);
  auto bn1 = std::make_shared<nn::BatchNorm2d>(12, 1e-5f, 0.1f, true, dev);
  auto act = std::make_shared<nn::ReLU6>();
  auto dw = std::make_shared<nn::Conv2d>(12, 12, 3, 2, 1, 1, 12, false, dev);
  auto bn2 = std::make_shared<nn::BatchNorm2d>(12, 1e-5f, 0.1f, true, dev);
  auto proj = std::make_shared<nn::Conv2d>(12, 6, 1, 1, 0, 1, 1, false, dev);

  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 4, 8, 8},
                                    DataType::kFLOAT32, dev, true);
  x->Uniform(-1.0f, 1.0f, std::mt19937(11));

  auto h = (*act)((*bn1)((*expand)({x})));
  h = (*act)((*bn2)((*dw)(h)));
  auto out = (*proj)(h)[0];
  ASSERT_EQ(out->Dims(), (std::vector<int64_t>{2, 6, 4, 4}));

  auto loss = out->Sum(0)->Sum(0)->Sum(0)->Sum(0);
  loss->Backward();
  ASSERT_NE(x->grad(), nullptr);
  ASSERT_NE(dw->parameter("weight")->grad(), nullptr);
  ASSERT_NE(expand->parameter("weight")->grad(), nullptr);
  ASSERT_NE(proj->parameter("weight")->grad(), nullptr);
}

INFINI_TRAIN_REGISTER_TEST(VisionModelSmokeTest);

}  // namespace
}  // namespace infini_train
