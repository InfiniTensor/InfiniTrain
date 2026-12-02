#include <stdint.h>

#include <cstring>
#include <initializer_list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/sparse.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class OptimizerStepTest : public infini_train::test::InfiniTrainTest {};

TEST_P(OptimizerStepTest, SGDStep) {
  auto param = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice());
  param->set_requires_grad(true);
  param->Fill(1.0f);
  auto optimizer = std::make_shared<optimizers::SGD>(
      std::vector<std::shared_ptr<Tensor>>{param}, 0.01);
  optimizer->ZeroGrad();
  optimizer->Step();
}

TEST_P(OptimizerStepTest, AdamStep) {
  auto param = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice());
  param->set_requires_grad(true);
  param->Fill(1.0f);
  auto optimizer = std::make_shared<optimizers::Adam>(
      std::vector<std::shared_ptr<Tensor>>{param}, 0.001);
  optimizer->ZeroGrad();
  optimizer->Step();
}

TEST_P(OptimizerStepTest, ZeroGrad) {
  auto param = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice());
  param->set_requires_grad(true);
  auto optimizer = std::make_shared<optimizers::SGD>(
      std::vector<std::shared_ptr<Tensor>>{param}, 0.01);
  optimizer->ZeroGrad();
}

TEST_P(OptimizerStepTest, ZeroGradWithNone) {
  auto param = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice());
  param->set_requires_grad(true);
  auto optimizer = std::make_shared<optimizers::SGD>(
      std::vector<std::shared_ptr<Tensor>>{param}, 0.01);
  optimizer->ZeroGrad(false);
}

TEST_P(OptimizerStepTest, SGDMultiParams) {
  std::vector<std::shared_ptr<Tensor>> params;
  for (int i = 0; i < 3; ++i) {
    auto param = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                          DataType::kFLOAT32, GetDevice());
    param->set_requires_grad(true);
    params.push_back(param);
  }
  auto optimizer = std::make_shared<optimizers::SGD>(params, 0.01);
  EXPECT_NE(optimizer, nullptr);
  optimizer->ZeroGrad();
}

TEST_P(OptimizerStepTest,
       IndexedEmbeddingMatchesDenseAdamAcrossMissingRowsAndAliasWrites) {
  const auto device = GetDevice();
  if (!Dispatcher::Instance().HasKernel(
          {device.type(), "AdamAccumulateIndexedRows"}))
    GTEST_SKIP();
  constexpr int64_t vocab = 37, width = 7, tokens = 6;
  const std::vector<int64_t> shape{vocab, width};
  auto param = std::make_shared<Tensor>(shape, DataType::kFLOAT32, device)
                   ->RequiresGrad();
  auto reference = std::make_shared<Tensor>(shape, DataType::kFLOAT32, device)
                       ->RequiresGrad();
  param->Fill(.5f);
  reference->Fill(.5f);
  optimizers::Adam indexed(std::vector<std::shared_ptr<Tensor>>{param}, .01f);
  optimizers::Adam dense(std::vector<std::shared_ptr<Tensor>>{reference}, .01f);
  auto compare = [](const std::shared_ptr<Tensor> &a,
                    const std::shared_ptr<Tensor> &b) {
    ASSERT_EQ(a->Dims(), b->Dims());
    auto left = a->To(Device()), right = b->To(Device());
    EXPECT_EQ(std::memcmp(left.DataPtr(), right.DataPtr(), a->SizeInBytes()),
              0);
  };
  // Give even rows absent from the current batch nonzero moment history.
  for (auto *opt : {&indexed, &dense}) {
    for (const auto &[name, state] : opt->StateDict()) {
      if (state->Dtype() == DataType::kFLOAT32) state->Fill(.25f);
    }
  }
  for (int step = 0; step < 3; ++step) {
    indexed.ZeroGrad();
    dense.ZeroGrad();
    const std::vector<int64_t> ids{1 + step, 13,        1 + step,
                                   13,       20 + step, 1 + step};
    Tensor host_ids({tokens}, DataType::kINT64);
    std::memcpy(host_ids.DataPtr(), ids.data(), ids.size() * sizeof(int64_t));
    auto indices = std::make_shared<Tensor>(host_ids.To(device));
    std::vector<float> values(tokens * width), oracle(vocab * width);
    for (int i = 0; i < tokens * width; ++i) {
      values[i] = (i % 17 - 8) * .013f;
      oracle[ids[i / width] * width + i % width] += values[i];
    }
    auto dy = std::make_shared<Tensor>(values.data(),
                                       std::vector<int64_t>{tokens, width},
                                       DataType::kFLOAT32, device);
    if (step == 1) {
      Tensor padded({tokens, 2}, DataType::kINT64);
      auto *id_data = static_cast<int64_t *>(padded.DataPtr());
      for (int i = 0; i < tokens; ++i) {
        id_data[2 * i] = ids[i];
        id_data[2 * i + 1] = 0;
      }
      indices = std::make_shared<Tensor>(padded.To(device))
                    ->Slice(1, 0, 1)
                    ->Squeeze(1);
      std::vector<float> transposed(width * tokens);
      for (int i = 0; i < tokens; ++i)
        for (int j = 0; j < width; ++j)
          transposed[j * tokens + i] = values[i * width + j];
      dy = std::make_shared<Tensor>(transposed.data(),
                                    std::vector<int64_t>{width, tokens},
                                    DataType::kFLOAT32, device)
               ->Transpose(0, 1);
      ASSERT_FALSE(indices->IsContiguous());
      ASSERT_FALSE(dy->IsContiguous());
    }
    auto output =
        std::make_shared<autograd::Embedding>()->Apply({indices, param})[0];
    output->Backward(dy);
    auto ref_grad = std::make_shared<Tensor>(oracle.data(), shape,
                                             DataType::kFLOAT32, device);
    reference->set_grad(ref_grad);
    indices->Fill(0);
    dy->Fill(4.f);
    if (step == 2) {
      // Writing a dense alias makes that allocation authoritative for Adam.
      auto alias = param->grad()->View({vocab * width});
      ASSERT_TRUE(alias->SharesStorage(*param->grad()));
      alias->Fill(-.125f);
      ref_grad->Fill(-.125f);
    }
    indexed.Step();
    dense.Step();
    compare(param, reference);
    compare(param->grad(), ref_grad);
    auto a = indexed.StateDict(), b = dense.StateDict();
    for (const auto &[name, state] : a) compare(state, b.at(name));
  }
}

INFINI_TRAIN_REGISTER_TEST(OptimizerStepTest);
