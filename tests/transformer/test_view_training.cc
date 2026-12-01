#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>

#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/transformer/transformer.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/stride_feedback.h"

#include "example/gpt2/config.h"
#include "tests/common/test_utils.h"

namespace infini_train::test {
namespace {
class ViewTrainingTest : public InfiniTrainTest {};
TEST_P(ViewTrainingTest, TinyGPT2) {
  ONLY_CPU();
  auto config = gpt2::GPT2Config();
  config.n_layer = 1;
  config.n_head = config.n_kv_head = 2;
  config.n_embd = 8;
  config.block_size = 4;
  config.vocab_size = config.original_vocab_size = 16;
  auto model = std::make_shared<nn::TransformerModel>(config);
  std::mt19937 engine(1729);
  std::normal_distribution<float> random(0, 0.02);
  for (const auto& [name, param] : model->NamedParameters()) {
    auto* values = static_cast<float*>(param->DataPtr());
    for (size_t index = 0; index < param->NumElements(); ++index)
      values[index] =
          random(engine) +
          (param->Dims().size() == 1 && name.ends_with("weight") ? 1 : 0);
  }
  auto tokens =
      std::make_shared<Tensor>(std::vector<int64_t>{2, 4}, DataType::kINT64);
  auto targets = std::make_shared<Tensor>(tokens->Dims(), tokens->Dtype());
  auto criterion = std::make_shared<nn::CrossEntropyLoss>();
  optimizers::Adam optimizer(model->Parameters(), 0.002f);
  auto& feedback = StrideFeedback::Instance();
  feedback.Reset();
  for (int step = 0; step < 20; ++step) {
    for (size_t index = 0; index < tokens->NumElements(); ++index) {
      static_cast<int64_t*>(tokens->DataPtr())[index] = (index + step) % 16;
      static_cast<int64_t*>(targets->DataPtr())[index] =
          (index + step + 1) % 16;
    }
    optimizer.ZeroGrad();
    auto logits = (*model)({tokens, targets})[0];
    auto loss = (*criterion)({logits, targets})[0];
    auto value = *static_cast<float*>(loss->DataPtr());
    ASSERT_TRUE(std::isfinite(value));
    loss->Backward();
    auto params = model->Parameters();
    float* tracked = nullptr;
    float before = 0;
    if (step == 0) {
      for (const auto& param : params) {
        if (!param->grad()) continue;
        for (size_t index = 0; index < param->NumElements(); ++index) {
          const auto grad =
              static_cast<float*>(param->grad()->DataPtr())[index];
          if (std::isfinite(grad) && std::abs(grad) > 1e-5f) {
            tracked = static_cast<float*>(param->DataPtr()) + index;
            before = *tracked;
            break;
          }
        }
        if (tracked) break;
      }
      ASSERT_NE(tracked, nullptr);
    }
    optimizer.Step();
    if (tracked) EXPECT_NE(*tracked, before);
    std::cout << "step_loss " << step + 1 << ' ' << std::setprecision(9)
              << value << '\n';
  }
  std::cout << "fallbacks\n" << feedback.Summary();
}
INFINI_TRAIN_REGISTER_TEST(ViewTrainingTest);
}  // namespace
}  // namespace infini_train::test
