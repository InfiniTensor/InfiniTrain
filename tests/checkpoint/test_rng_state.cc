#include <stddef.h>
#include <stdint.h>

#include <locale>
#include <memory>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/rng.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/checkpoint.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

namespace {

// A forward that consumes the CPU global mt19937 stream and saves tensors for
// backward, so recomputation must replay the exact same RNG state.
std::vector<std::shared_ptr<Tensor>> RandomScaleForward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  auto noise = std::make_shared<Tensor>(inputs[0]->Dims(), DataType::kFLOAT32,
                                        Device());
  noise->Uniform(0.5f, 1.5f);
  return {inputs[0] * noise};
}

std::vector<float> ToFloatVector(const std::shared_ptr<Tensor> &tensor) {
  const auto cpu = tensor->To(Device());
  const auto *data = static_cast<const float *>(cpu.DataPtr());
  return std::vector<float>(data, data + cpu.NumElements());
}

}  // namespace

TEST(RNGStateTest, Mt19937SerializeRoundTrip) {
  std::mt19937 rng(42);
  for (int i = 0; i < 10; ++i) {
    rng();
  }
  std::ostringstream oss;
  oss.imbue(std::locale::classic());
  oss << rng;
  const std::string text = oss.str();

  std::istringstream iss(text);
  iss.imbue(std::locale::classic());
  std::mt19937 restored;
  iss >> restored;
  ASSERT_FALSE(iss.fail());
  for (int i = 0; i < 100; ++i) {
    EXPECT_EQ(rng(), restored()) << "RNG stream diverged at draw " << i;
  }
}

TEST(RNGStateTest, GlobalGeneratorStateCaptureAndRestore) {
  const auto state = rng::GetGlobalRNGState();
  std::vector<uint32_t> draws(20);
  for (auto &draw : draws) {
    draw = rng::GlobalGenerator()();
  }
  rng::SetGlobalRNGState(state);
  for (const auto draw : draws) {
    EXPECT_EQ(rng::GlobalGenerator()(), draw);
  }
}

TEST(RNGStateTest, RNGStateGuardRestoresStateAfterScope) {
  const auto state = rng::GetGlobalRNGState();
  {
    rng::RNGStateGuard guard;
    for (int i = 0; i < 5; ++i) {
      rng::GlobalGenerator()();
    }
  }
  EXPECT_EQ(rng::GetGlobalRNGState(), state);
}

class RNGStateCheckpointTest : public test::InfiniTrainTest {};

TEST_P(RNGStateCheckpointTest, PreserveRNGStateReplaysRandomForward) {
  // Only the CPU global mt19937 state is covered (see include/rng.h).
  ONLY_CPU();
  for (bool reentrant : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "reentrant=" << reentrant);
    const auto state = rng::GetGlobalRNGState();
    auto expected_noise =
        std::make_shared<Tensor>(std::vector<int64_t>{8}, DataType::kFLOAT32,
                                 Device());
    expected_noise->Uniform(0.5f, 1.5f);
    const auto expected = ToFloatVector(expected_noise);
    rng::SetGlobalRNGState(state);

    auto input = std::make_shared<Tensor>(
        std::vector<int64_t>{8}, DataType::kFLOAT32, GetDevice(), true);
    input->Fill(1.0f);
    auto ones = std::make_shared<Tensor>(std::vector<int64_t>{8},
                                         DataType::kFLOAT32, GetDevice());
    ones->Fill(1.0f);

    auto outputs = utils::checkpoint::Checkpoint(
        RandomScaleForward, {input}, reentrant,
        /*preserve_rng_state=*/true);
    ASSERT_EQ(outputs.size(), 1u);
    // The entry-level guard restores the surrounding RNG stream.
    EXPECT_EQ(rng::GetGlobalRNGState(), state);
    outputs[0]->Backward(ones);
    // d(x * noise)/dx == noise from the original forward.
    test::ExpectTensorFloatEqual(input->grad(), expected);
  }
}

INFINI_TRAIN_REGISTER_TEST(RNGStateCheckpointTest);
