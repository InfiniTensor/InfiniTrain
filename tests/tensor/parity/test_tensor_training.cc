#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/transformer/transformer.h"
#include "infini_train/include/nn/modules/transformer/transformer_config.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "tests/common/layout_test_support.h"
#include "tests/common/test_utils.h"
#include "tests/tensor/parity/parity_test_utils.h"
#include "tests/tensor/tensor_test_utils.h"

namespace infini_train::test {
namespace {

std::shared_ptr<nn::TransformerModel> TinyTransformer(Device device,
                                                      bool qk_norm,
                                                      bool interleaved) {
  nn::TransformerConfig config;
  config.block_size = 8;
  config.vocab_size = config.original_vocab_size = 32;
  config.n_layer = 2;
  config.n_head = 4;
  config.n_kv_head = 2;
  config.n_embd = 16;
  config.ffn_hidden_size = 24;
  config.position_embedding_type = nn::PositionEmbeddingType::kRoPE;
  config.activation_type = nn::MLPType::kSwiGLU;
  config.norm_type = nn::NormType::kRMSNorm;
  config.add_bias_linear = false;
  config.tie_weights = false;
  config.qk_layernorm = qk_norm;
  config.rotary_interleaved = interleaved;
  auto model = std::make_shared<nn::TransformerModel>(config);
  for (const auto& [name, param] : model->NamedParameters()) {
    size_t phase = 0;
    for (const auto ch : name) phase += static_cast<unsigned char>(ch);
    auto* data = static_cast<float*>(param->DataPtr());
    for (size_t i = 0; i < param->NumElements(); ++i) {
      data[i] = param->Dims().size() == 1
                    ? 1.0f
                    : 0.04f * std::sin(static_cast<float>(i + phase));
    }
  }
  model->To(device);
  return model;
}

void Compare(const std::shared_ptr<Tensor>& actual,
             const std::shared_ptr<Tensor>& expected, DataType dtype) {
  ASSERT_NE(actual, nullptr);
  ASSERT_NE(expected, nullptr);
  const bool bf16 = dtype == DataType::kBFLOAT16;
  CompareWithTolerance(actual, expected, bf16 ? 2e-2f : 1e-5f,
                       bf16 ? 2e-2f : 1e-4f);
}

void RunTransformerTraining(Device device, DataType dtype, bool qk_norm,
                            bool interleaved) {
  auto direct = TinyTransformer(device, qk_norm, interleaved);
  auto fallback = TinyTransformer(device, qk_norm, interleaved);
  auto tokens_storage =
      std::make_shared<Tensor>(std::vector<int64_t>{2, 10}, DataType::kINT64);
  auto targets_storage =
      std::make_shared<Tensor>(std::vector<int64_t>{2, 10}, DataType::kINT64);
  for (size_t i = 0; i < 20; ++i) {
    static_cast<int64_t*>(tokens_storage->DataPtr())[i] =
        static_cast<int64_t>(i % 32);
    static_cast<int64_t*>(targets_storage->DataPtr())[i] =
        static_cast<int64_t>((i + 1) % 32);
  }
  tokens_storage = std::make_shared<Tensor>(tokens_storage->To(device));
  targets_storage = std::make_shared<Tensor>(targets_storage->To(device));
  auto tokens = tokens_storage->Slice(1, 0, 10, 2);
  auto targets = targets_storage->Slice(1, 0, 10, 2);
  auto direct_params = direct->NamedParameters(),
       fallback_params = fallback->NamedParameters();
  ASSERT_EQ(direct_params.size(), fallback_params.size());
  ASSERT_FALSE(direct_params.empty());
  ASSERT_EQ(direct_params[0].second->GetDevice(), device);
  ASSERT_EQ(fallback_params[0].second->GetDevice(), device);
  optimizers::Adam direct_optimizer(direct_params, 0.001f),
      fallback_optimizer(fallback_params, 0.001f);
  auto loss_fn = std::make_shared<nn::CrossEntropyLoss>();
  float initial_loss = 0, last_loss = 0;
  for (size_t step = 0; step < 5; ++step) {
    SCOPED_TRACE("step=" + std::to_string(step));
    direct_optimizer.ZeroGrad();
    fallback_optimizer.ZeroGrad();
    StrideFeedback::ForceContiguous(false);
    StrideFeedback::SetLegacyViews(false);
    const bool check_gqa =
        step == 0 && dtype == DataType::kBFLOAT16 &&
        Dispatcher::Instance().HasKernel({device.type(), "GroupedGemm"});
    if (check_gqa) {
      StrideFeedback::Enable(true);
      StrideFeedback::Reset();
    }
    std::optional<AutocastGuard> autocast;
    if (dtype == DataType::kBFLOAT16) {
      autocast.emplace(device.type(), dtype);
    }
    auto logits = (*direct)({tokens})[0];
    ASSERT_EQ(logits->Dtype(), dtype);
    auto loss = (*loss_fn)({logits, targets})[0];
    loss->Backward();
    if (check_gqa) {
      // The autocast of transposed queries makes the rows foldable. Both
      // products can share KV heads without materializing per-replica grads.
      size_t folded_products = 0;
      for (const auto& event : StrideFeedback::Events()) {
        if (event.op == "MatmulForward" && event.arg_index == 0 &&
            event.sizes.size() == 4 && event.sizes[1] == 2 &&
            event.sizes[2] == 10)
          ++folded_products;
        if (event.op == "ExpandBackward") EXPECT_NE(event.sizes.size(), 5u);
      }
      EXPECT_EQ(folded_products, 4u);
      StrideFeedback::Enable(false);
    }
    direct_optimizer.Step();
    StrideFeedback::SetLegacyViews(!device.IsCPU());
    StrideFeedback::ForceContiguous(true);
    auto legacy_logits = (*fallback)({tokens})[0];
    ASSERT_EQ(legacy_logits->Dtype(), dtype);
    auto legacy_loss = (*loss_fn)({legacy_logits, targets})[0];
    legacy_loss->Backward();
    fallback_optimizer.Step();
    StrideFeedback::ForceContiguous(false);
    StrideFeedback::SetLegacyViews(false);
    Compare(logits, legacy_logits, dtype);
    Compare(loss, legacy_loss, dtype);
    for (size_t i = 0; i < direct_params.size(); ++i) {
      SCOPED_TRACE(direct_params[i].first);
      ASSERT_EQ(direct_params[i].first, fallback_params[i].first);
      Compare(direct_params[i].second->grad(),
              fallback_params[i].second->grad(), dtype);
      Compare(direct_params[i].second, fallback_params[i].second, dtype);
    }
    last_loss = ToHostFloats(loss)[0];
    if (!step) initial_loss = last_loss;
  }
  EXPECT_LT(last_loss, initial_loss);
}

constexpr std::initializer_list<LayoutKernel> kModelKernels{
    "Cast",
    "Fill",
    "EmbeddingForward",
    "EmbeddingBackward",
    "LinearForward",
    "LinearBackwardInput",
    "LinearBackwardWeight",
    "MatmulForward",
    "MatmulBackwardInput",
    "MatmulBackwardOther",
    "SwiGLUForward",
    "SwiGLUBackward",
    "SoftmaxForward",
    "SoftmaxBackward",
    "MaskForward",
    "MaskBackward",
    "MulForward",
    "MulBackward",
    "MulScalarForward",
    "MulScalarBackward",
    "AddForward",
    "AddBackward",
    "SubForward",
    "SubBackward",
    "ConcatForward",
    "ConcatBackward",
    "StackForward",
    "StackBackward",
    "PowForward",
    "PowBackward",
    "MeanForward",
    "MeanBackward",
    "AddScalarForward",
    "AddScalarBackward",
    "RsqrtForward",
    "RsqrtBackward",
    "CrossEntropyForward",
    "CrossEntropyBackward",
    Writes("AccumulateGrad", 2),
    Writes("AdamAccumulateGrad", 1),
    Writes("AdamAccumulateGrad", 2),
    Writes("AdamAccumulateGrad", 3)};
constexpr std::initializer_list<LayoutKernel> kLegacyKernels{
    "SliceForward",
    "SliceBackward",
    "TransposeForward",
    "TransposeBackward",
    "SplitForward",
    "SplitBackward",
    "RepeatInterleaveForward",
    "RepeatInterleaveBackward"};
}  // namespace

class TensorTraining : public InfiniTrainTest {
 private:
  StrideFeedbackGuard feedback_;

 protected:
  void SetUp() override {
    REQUIRE_LAYOUT_SUPPORT(kModelKernels);
    REQUIRE_LAYOUT_SUPPORT({"EmbeddingForward", "EmbeddingBackward",
                            "CrossEntropyForward", "CrossEntropyBackward"},
                           DataType::kINT64);
    REQUIRE_LAYOUT_SUPPORT({"CosForward", "SinForward", "OuterForward",
                            "TriuForward", "ReciprocalForward"});
    if (IsAccelerator()) {
      REQUIRE_LAYOUT_SUPPORT(kLegacyKernels);
      REQUIRE_LAYOUT_SUPPORT({"SliceForward", "SliceBackward"},
                             DataType::kINT64);
    }
  }
};

TEST_P(TensorTraining, RepositoryLlamaGqaRopeAdam) {
  const Device device = GetDevice();
  RecordProperty("actual_device", device.ToString());
  for (const DataType dtype :
       SupportedParityDtypes(device, kModelKernels, kLegacyKernels)) {
    SCOPED_TRACE(device.ToString() + " " + ParityDtypeName(dtype));
    RunTransformerTraining(device, dtype, false, false);
  }
}

TEST_P(TensorTraining, RepositoryQkNormGqaInterleavedRopeAdam) {
  const Device device = GetDevice();
  RecordProperty("actual_device", device.ToString());
  for (const DataType dtype :
       SupportedParityDtypes(device, kModelKernels, kLegacyKernels)) {
    SCOPED_TRACE(device.ToString() + " " + ParityDtypeName(dtype));
    RunTransformerTraining(device, dtype, true, true);
  }
}

INFINI_TRAIN_REGISTER_TEST(TensorTraining);

}  // namespace infini_train::test
