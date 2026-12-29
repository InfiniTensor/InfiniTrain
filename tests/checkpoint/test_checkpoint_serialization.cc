#include <stddef.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/checkpoint/constants.h"
#include "infini_train/include/checkpoint/load_planner.h"
#include "infini_train/include/checkpoint/load_strategy.h"
#include "infini_train/include/checkpoint/save_planner.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/nn/lora/lora_config.h"
#include "infini_train/include/nn/lora/lora_parallel_linear.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/transformer/mlp.h"
#include "infini_train/include/nn/modules/transformer/transformer_config.h"
#include "infini_train/include/nn/parallel/tensor_parallel.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/shard_spec.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;
namespace nn = infini_train::nn;

namespace {

class NamedParameterModule : public nn::Module {
 public:
  void AddParameter(const std::string &name,
                    const std::shared_ptr<Tensor> &parameter) {
    parameters_[name] = parameter;
  }

  void AddModule(const std::string &name,
                 const std::shared_ptr<nn::Module> &module) {
    modules_[name] = module;
  }
};

class CheckpointWrapper final : public NamedParameterModule {
 public:
  explicit CheckpointWrapper(const std::shared_ptr<nn::Module> &module) {
    AddModule("module", module);
  }

  using Module::BuildShardedStateDict;
  ShardedStateDict BuildShardedStateDict(
      const nn::ShardedStateDictBuildContext &context) const override {
    const auto local_prefix = context.local_prefix.empty()
                                  ? std::string("module")
                                  : context.local_prefix + ".module";
    return modules_.at("module")->BuildShardedStateDict(
        {.logical_prefix = context.logical_prefix,
         .local_prefix = local_prefix});
  }
};

}  // namespace

TEST(ModuleNamedParametersTest,
     SupportsTorchStyleArgumentsAndSharedParameterDeduplication) {
  auto root = std::make_shared<NamedParameterModule>();
  auto child = std::make_shared<NamedParameterModule>();
  auto shared = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                         DataType::kFLOAT32, Device());
  auto child_weight = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                               DataType::kFLOAT32, Device());
  root->AddParameter("root_weight", shared);
  child->AddParameter("alias", shared);
  child->AddParameter("weight", child_weight);
  root->AddModule("child", child);

  const auto local = root->NamedParameters("model", false);
  ASSERT_EQ(local.size(), 1);
  EXPECT_EQ(local[0].first, "model.root_weight");
  EXPECT_EQ(local[0].second, shared);

  const auto deduplicated = root->NamedParameters("model");
  ASSERT_EQ(deduplicated.size(), 2);
  EXPECT_EQ(deduplicated[0].first, "model.root_weight");
  EXPECT_EQ(deduplicated[1].first, "model.child.weight");

  const auto aliases = root->NamedParameters("model", true, false);
  ASSERT_EQ(aliases.size(), 3);
  EXPECT_EQ(aliases[0].first, "model.root_weight");
  EXPECT_EQ(aliases[1].first, "model.child.alias");
  EXPECT_EQ(aliases[1].second, shared);
  EXPECT_EQ(aliases[2].first, "model.child.weight");
}

TEST(ShardedStateDictTest,
     WrapperKeepsOrdinaryModulePathsButOmitsThemFromLogicalKeys) {
  auto model = std::make_shared<NamedParameterModule>();
  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                         DataType::kFLOAT32, Device());
  model->AddParameter("weight", weight);
  auto wrapped = std::make_shared<CheckpointWrapper>(
      std::make_shared<CheckpointWrapper>(model));

  const auto state_dict = wrapped->StateDict();
  ASSERT_TRUE(state_dict.contains("module.module.weight"));
  const auto named = wrapped->NamedParameters();
  ASSERT_EQ(named.size(), 1);
  EXPECT_EQ(named[0].first, "module.module.weight");
  EXPECT_TRUE(wrapped->NamedParameters("", false).empty());

  const auto sharded = wrapped->BuildShardedStateDict();
  ASSERT_EQ(sharded.tensors.size(), 1);
  const auto &info = sharded.tensors.at("weight");
  EXPECT_EQ(info.local_key, "module.module.weight");
  EXPECT_EQ(info.local_tensor, weight.get());
}

TEST(ShardedStateDictTest, ParentAndRealModuleNamesRemainInBothNamespaces) {
  auto leaf = std::make_shared<NamedParameterModule>();
  leaf->AddParameter("weight",
                     std::make_shared<Tensor>(std::vector<int64_t>{1},
                                              DataType::kFLOAT32, Device()));
  auto real_module = std::make_shared<NamedParameterModule>();
  real_module->AddModule("module", leaf);
  auto root = std::make_shared<NamedParameterModule>();
  root->AddModule("child", std::make_shared<CheckpointWrapper>(real_module));

  const auto sharded = root->BuildShardedStateDict();
  const auto &info = sharded.tensors.at("child.module.weight");
  EXPECT_EQ(info.local_key, "child.module.module.weight");
  EXPECT_TRUE(root->StateDict().contains(info.local_key));
}

class CheckpointSerializationTest : public test::InfiniTrainTest {};

TEST(ShardedStateDictTest, RejectsDuplicateKeysWhenMerging) {
  ShardedStateDict destination;
  destination.tensors["weight"] = {.key = "weight"};
  ShardedStateDict source;
  source.tensors["weight"] = {.key = "weight"};

  EXPECT_DEATH(destination.Merge(std::move(source)),
               "Duplicate sharded state-dict key: weight");
}

TEST(ShardedStateDictTest, PackedSwiGLUUsesGateAndUpSegments) {
  nn::TransformerConfig config;
  config.n_embd = 4;
  config.activation_type = nn::MLPType::kSwiGLU;
  config.ffn_hidden_size = 8;

  const auto state = nn::MLP(config).BuildShardedStateDict("mlp");
  const auto &weight = state.tensors.at("mlp.c_fc.weight");
  ASSERT_EQ(weight.segments.size(), 2);
  EXPECT_EQ(weight.segments[0],
            (ShardSegment{.global_offset = 0, .local_offset = 0, .length = 8}));
  EXPECT_EQ(weight.segments[1],
            (ShardSegment{.global_offset = 8, .local_offset = 8, .length = 8}));

  const auto &bias = state.tensors.at("mlp.c_fc.bias");
  EXPECT_EQ(bias.segments, weight.segments);
}

TEST(ShardedStateDictTest, PackedSwiGLUDoesNotClassifyLoRAAByShape) {
  nn::TransformerConfig config;
  config.n_embd = 4;
  config.activation_type = nn::MLPType::kSwiGLU;
  config.ffn_hidden_size = 8;

  auto mlp = std::make_shared<nn::MLP>(config);
  auto base = std::dynamic_pointer_cast<nn::parallel::ColumnParallelLinear>(
      mlp->mutable_module(nn::MLP::kCFcLayerName));
  ASSERT_NE(base, nullptr);

  nn::lora::LoRAConfig lora_config;
  lora_config.rank =
      base->parameter(nn::parallel::ColumnParallelLinear::kParamWeightName)
          ->Dims()[0];
  mlp->mutable_module(nn::MLP::kCFcLayerName) =
      std::make_shared<nn::lora::LoRAColumnParallelLinear>(base, lora_config);

  const auto state = mlp->BuildShardedStateDict("mlp");
  const auto &weight = state.tensors.at("mlp.c_fc.weight");
  const auto &lora_a = state.tensors.at("mlp.c_fc.lora_A");
  const auto &lora_b = state.tensors.at("mlp.c_fc.lora_B");
  ASSERT_EQ(lora_a.global_shape[0], weight.global_shape[0]);
  EXPECT_TRUE(lora_a.segments.empty());
  EXPECT_EQ(lora_b.segments, weight.segments);
}

TEST_P(CheckpointSerializationTest, SaveAndLoadModelFP32) {
  auto dir = std::filesystem::temp_directory_path() / "test_ckpt_fp32";
  std::filesystem::remove_all(dir);

  auto model1 = std::make_shared<nn::Linear>(3, 2, true, GetDevice());
  auto p1 = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                     DataType::kFLOAT32, GetDevice());
  p1->Fill(0.42f);
  *model1->mutable_parameter("weight") = p1;
  auto p2 = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                     DataType::kFLOAT32, GetDevice());
  p2->Fill(-1.5f);
  *model1->mutable_parameter("bias") = p2;

  auto opt1 = optimizers::Adam::CreateNamed(0.01)(model1->NamedParameters());
  TrainerState saved{.global_step = 42, .consumed_train_samples = 100};
  Checkpoint::Save(dir, *model1, opt1.get(), saved, nullptr);

  auto model2 = std::make_shared<nn::Linear>(3, 2, true, GetDevice());
  auto q1 = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                     DataType::kFLOAT32, GetDevice());
  q1->Fill(0.0f);
  *model2->mutable_parameter("weight") = q1;
  auto q2 = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                     DataType::kFLOAT32, GetDevice());
  q2->Fill(0.0f);
  *model2->mutable_parameter("bias") = q2;
  auto opt2 = optimizers::Adam::CreateNamed(0.01)(model2->NamedParameters());

  TrainerState loaded;
  Checkpoint::Load(dir, *model2, opt2.get(), loaded, nullptr);

  EXPECT_EQ(loaded.global_step, 42);
  EXPECT_EQ(loaded.consumed_train_samples, 100);

  test::ExpectTensorNear(model2->parameter("weight"), 0.42f, 1e-6f);

  std::filesystem::remove_all(dir);
}

TEST_P(CheckpointSerializationTest, ReviewAdamRestoresSkippedParameterStep) {
  const auto dir =
      std::filesystem::temp_directory_path() /
      (IsAccelerator() ? "test_adam_skip_gpu" : "test_adam_skip_cpu");
  std::filesystem::remove_all(dir);
  auto model = std::make_shared<NamedParameterModule>();
  auto make = [&] {
    auto t = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                      DataType::kFLOAT32, GetDevice());
    t->Fill(1.0f);
    return t;
  };
  auto p = make();
  auto q = make();
  model->AddParameter("p", p);
  model->AddParameter("q", q);
  auto wrapped = std::make_shared<CheckpointWrapper>(model);
  auto adam = optimizers::Adam::CreateNamed(0.1)(wrapped->NamedParameters());
  p->set_grad(make());
  adam->Step();
  adam->ZeroGrad();
  TrainerState state{.global_step = 1};
  Checkpoint::Save(dir, *wrapped, adam.get(), state, nullptr);

  auto restored = optimizers::Adam::CreateNamed(0.1)(model->NamedParameters());
  Checkpoint::Load(dir, *model, restored.get(), state, nullptr);
  q->set_grad(make());
  restored->Step();
  test::ExpectTensorFloatEqual(q, 0.9f);
  std::filesystem::remove_all(dir);
}

TEST_P(CheckpointSerializationTest, ReviewAdamStepMetadataRejectsFloat) {
  const auto dir =
      std::filesystem::temp_directory_path() /
      (IsAccelerator() ? "test_adam_type_gpu" : "test_adam_type_cpu");
  std::filesystem::remove_all(dir);
  auto make = [&](float value) {
    auto t = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                      DataType::kFLOAT32, GetDevice());
    t->Fill(value);
    return t;
  };
  auto p = make(1.0f);
  auto model = std::make_shared<NamedParameterModule>();
  model->AddParameter("p", p);
  auto adam = optimizers::Adam::CreateNamed(0.1)(model->NamedParameters());
  adam->Step();  // no grad: global adam.t=1, per-parameter adam.t.p=0
  TrainerState state{.global_step = 1};
  Checkpoint::Save(dir, *model, adam.get(), state, nullptr);
  const auto metadata = Checkpoint::LoadMetadata(dir);

  auto check_rejected = [&](const Checkpoint::CheckpointMetadata &invalid) {
    Checkpoint::SaveMetadataFile(dir / checkpoint::kMetadataFilename, invalid);
    auto p2 = make(2.0f);
    auto model2 = std::make_shared<NamedParameterModule>();
    model2->AddParameter("p", p2);
    auto restored =
        optimizers::Adam::CreateNamed(0.1)(model2->NamedParameters());
    p2->set_grad(make(1.0f));
    restored->Step();
    restored->ZeroGrad();
    const auto before = restored->StateDict();
    const auto first = before.at("adam.m.p");
    const auto version = first->StorageVersion();
    TrainerState loaded{};
    EXPECT_THROW(
        Checkpoint::Load(dir, *model2, restored.get(), loaded, nullptr),
        std::invalid_argument);
    const auto after = restored->StateDict();
    const auto t_cpu = after.at("adam.t")->To(Device());
    EXPECT_EQ(*static_cast<const int64_t *>(t_cpu.DataPtr()), 1);
    EXPECT_FALSE(after.contains("adam.t.p"));
    EXPECT_EQ(after.at("adam.m.p"), first);
    EXPECT_EQ(first->StorageVersion(), version);
    test::ExpectTensorFloatEqual(first, 0.1f);
  };

  for (const auto &key : {"adam.t", "adam.t.p"}) {
    // Same 8-byte payload as INT64: must not silently cast FP64 -> INT64.
    {
      auto invalid = metadata;
      size_t changed = 0;
      for (auto &entry : invalid.tensors) {
        if (entry.key == key) {
          entry.dtype_str = kDataTypeToDesc.at(DataType::kFLOAT64);
          ++changed;
        }
      }
      ASSERT_EQ(changed, 1);
      check_rejected(invalid);
    }
    // 4-byte FP32 with matching byte_size: must not silently cast FP32 ->
    // INT64.
    {
      auto invalid = metadata;
      size_t changed = 0;
      for (auto &entry : invalid.tensors) {
        if (entry.key == key) {
          entry.dtype_str = kDataTypeToDesc.at(DataType::kFLOAT32);
          entry.byte_size = sizeof(float);
          ++changed;
        }
      }
      ASSERT_EQ(changed, 1);
      check_rejected(invalid);
    }
  }
  std::filesystem::remove_all(dir);
}

TEST_P(CheckpointSerializationTest,
       ReviewAdamStepMetadataRejectsShapeSizeAndMissing) {
  const auto dir = std::filesystem::temp_directory_path() /
                   (IsAccelerator() ? "test_adam_meta_shape_gpu"
                                    : "test_adam_meta_shape_cpu");
  std::filesystem::remove_all(dir);
  auto make = [&](float value) {
    auto t = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                      DataType::kFLOAT32, GetDevice());
    t->Fill(value);
    return t;
  };
  auto p = make(1.0f);
  auto model = std::make_shared<NamedParameterModule>();
  model->AddParameter("p", p);
  auto adam = optimizers::Adam::CreateNamed(0.1)(model->NamedParameters());
  adam->Step();  // global adam.t=1, per-parameter adam.t.p=0
  TrainerState state{.global_step = 1};
  Checkpoint::Save(dir, *model, adam.get(), state, nullptr);
  const auto metadata = Checkpoint::LoadMetadata(dir);

  auto check_rejected = [&](const Checkpoint::CheckpointMetadata &invalid) {
    Checkpoint::SaveMetadataFile(dir / checkpoint::kMetadataFilename, invalid);
    auto p2 = make(2.0f);
    auto model2 = std::make_shared<NamedParameterModule>();
    model2->AddParameter("p", p2);
    auto restored =
        optimizers::Adam::CreateNamed(0.1)(model2->NamedParameters());
    p2->set_grad(make(1.0f));
    restored->Step();
    restored->ZeroGrad();
    const auto first = restored->StateDict().at("adam.m.p");
    const auto version = first->StorageVersion();
    TrainerState loaded{};
    EXPECT_THROW(
        Checkpoint::Load(dir, *model2, restored.get(), loaded, nullptr),
        std::invalid_argument);
    const auto after = restored->StateDict();
    const auto t_cpu = after.at("adam.t")->To(Device());
    EXPECT_EQ(*static_cast<const int64_t *>(t_cpu.DataPtr()), 1);
    EXPECT_EQ(after.at("adam.m.p"), first);
    EXPECT_EQ(first->StorageVersion(), version);
    test::ExpectTensorFloatEqual(first, 0.1f);
  };

  for (const auto &key : {"adam.t", "adam.t.p"}) {
    // Mismatched dtype/byte_size (fp32 with 8 bytes).
    {
      auto invalid = metadata;
      for (auto &entry : invalid.tensors) {
        if (entry.key == key) {
          entry.dtype_str = kDataTypeToDesc.at(DataType::kFLOAT32);
          entry.byte_size = sizeof(int64_t);
        }
      }
      check_rejected(invalid);
    }
    // Wrong byte_size for INT64 scalar.
    {
      auto invalid = metadata;
      for (auto &entry : invalid.tensors) {
        if (entry.key == key) {
          entry.byte_size = sizeof(float);
        }
      }
      check_rejected(invalid);
    }
    // Non-scalar global_shape / local_shape.
    {
      auto invalid = metadata;
      for (auto &entry : invalid.tensors) {
        if (entry.key == key) {
          entry.global_shape = {1};
          entry.local_shape = {1};
          entry.global_offset = {0};
          entry.axis_fragmentations = {1};
        }
      }
      check_rejected(invalid);
    }
  }
  // Missing global adam.t entry.
  {
    auto invalid = metadata;
    std::erase_if(invalid.tensors, [](const auto &entry) {
      return entry.key == optimizers::kAdamStepKey;
    });
    check_rejected(invalid);
  }
  std::filesystem::remove_all(dir);
}

TEST_P(CheckpointSerializationTest,
       ReviewAdamCheckpointResetsStaleSkippedHistoryAndAllowsSGD) {
  const auto dir =
      std::filesystem::temp_directory_path() /
      (IsAccelerator() ? "test_adam_reset_sgd_gpu" : "test_adam_reset_sgd_cpu");
  std::filesystem::remove_all(dir);
  auto make = [&](float value) {
    auto t = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                      DataType::kFLOAT32, GetDevice());
    t->Fill(value);
    return t;
  };
  // Save dense Adam checkpoint with adam.t=1 and no adam.t.p.
  {
    auto p = make(1.0f);
    auto model = std::make_shared<NamedParameterModule>();
    model->AddParameter("p", p);
    auto adam = optimizers::Adam::CreateNamed(0.1)(model->NamedParameters());
    p->set_grad(make(1.0f));
    adam->Step();
    adam->ZeroGrad();
    ASSERT_FALSE(adam->StateDict().contains("adam.t.p"));
    TrainerState state{.global_step = 1};
    Checkpoint::Save(dir, *model, adam.get(), state, nullptr);
  }
  // Load into an Adam instance that previously skipped p twice (t=2, t.p=0).
  {
    auto p = make(0.0f);
    auto model = std::make_shared<NamedParameterModule>();
    model->AddParameter("p", p);
    auto restored =
        optimizers::Adam::CreateNamed(0.1)(model->NamedParameters());
    restored->Step();
    restored->Step();
    ASSERT_TRUE(restored->StateDict().contains("adam.t.p"));
    TrainerState loaded{};
    Checkpoint::Load(dir, *model, restored.get(), loaded, nullptr);
    const auto state = restored->StateDict();
    const auto t_cpu = state.at("adam.t")->To(Device());
    EXPECT_EQ(*static_cast<const int64_t *>(t_cpu.DataPtr()), 1);
    EXPECT_FALSE(state.contains("adam.t.p"));
    p->set_grad(make(0.0f));
    restored->Step();
    // p must advance from step 1 to step 2 (not step 1 from stale skipped
    // history).
    const double expected =
        0.9 - 0.1 * (0.9 / 1.9) / (std::sqrt(0.999 / 1.999) + 1e-8);
    test::ExpectTensorFloatEqual(p, static_cast<float>(expected));
  }
  // SGD (empty StateDict) save/load must still succeed.
  {
    std::filesystem::remove_all(dir);
    auto p = make(3.5f);
    auto model = std::make_shared<NamedParameterModule>();
    model->AddParameter("p", p);
    auto sgd = optimizers::SGD::CreateNamed(0.1f)(model->NamedParameters());
    TrainerState state{.global_step = 5};
    Checkpoint::Save(dir, *model, sgd.get(), state, nullptr);

    auto p2 = make(0.0f);
    auto model2 = std::make_shared<NamedParameterModule>();
    model2->AddParameter("p", p2);
    auto sgd2 = optimizers::SGD::CreateNamed(0.1f)(model2->NamedParameters());
    TrainerState loaded{};
    EXPECT_NO_THROW(
        Checkpoint::Load(dir, *model2, sgd2.get(), loaded, nullptr));
    EXPECT_EQ(loaded.global_step, 5);
    test::ExpectTensorFloatEqual(p2, 3.5f);
  }
  std::filesystem::remove_all(dir);
}

TEST_P(CheckpointSerializationTest,
       ReviewCheckpointPreservesSharedViewTracking) {
  const auto dir =
      std::filesystem::temp_directory_path() /
      (IsAccelerator() ? "test_ckpt_shared_gpu" : "test_ckpt_shared_cpu");
  std::filesystem::remove_all(dir);
  auto make = [&](float value) {
    auto t = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                      DataType::kFLOAT32, GetDevice());
    t->Fill(value);
    return t;
  };
  auto p = make(2.0f)->RequiresGrad();
  auto model = std::make_shared<NamedParameterModule>();
  model->AddParameter("p", p);
  auto adam = optimizers::Adam::CreateNamed(0.1)(model->NamedParameters());
  TrainerState state{.global_step = 1};
  Checkpoint::Save(dir, *model, adam.get(), state, nullptr);
  EXPECT_FALSE(p->HasExternalWriter());
  {
    LayoutGuard guard({true, false, nullptr, true});
    auto view = p->Slice(0, 0, 2);
    auto y = view->Mul(view);
    y->Backward(make(1.0f));
    test::ExpectTensorFloatEqual(p->grad(), 4.0f);
  }

  auto p2 = make(0.0f)->RequiresGrad();
  auto model2 = std::make_shared<NamedParameterModule>();
  model2->AddParameter("p", p2);
  auto adam2 = optimizers::Adam::CreateNamed(0.1)(model2->NamedParameters());
  TrainerState loaded{};
  Checkpoint::Load(dir, *model2, adam2.get(), loaded, nullptr);
  EXPECT_FALSE(p2->HasExternalWriter());
  EXPECT_FALSE(adam2->StateDict().at("adam.m.p")->HasExternalWriter());
  {
    LayoutGuard guard({true, false, nullptr, true});
    auto view = p2->Slice(0, 0, 2);
    auto y = view->Mul(view);
    y->Backward(make(1.0f));
    test::ExpectTensorFloatEqual(p2->grad(), 4.0f);
  }

  const auto state_path = dir / "single_state.ckpt";
  Checkpoint::SaveStateDictFile(state_path, {{"p", p}});
  EXPECT_FALSE(p->HasExternalWriter());
  const auto loaded_dict = Checkpoint::LoadStateDictFile(state_path);
  const auto loaded_p = loaded_dict.at("p");
  EXPECT_FALSE(loaded_p->HasExternalWriter());
  if (!IsAccelerator()) {
    LayoutGuard guard({true, false, nullptr, true});
    loaded_p->RequiresGrad();
    auto view = loaded_p->Slice(0, 0, 2);
    auto y = view->Mul(view);
    y->Backward(make(1.0f));
    test::ExpectTensorFloatEqual(loaded_p->grad(), 4.0f);
  }
  std::filesystem::remove_all(dir);
}

TEST_P(CheckpointSerializationTest, DirectMetadataOffsetSupportsColumnSlices) {
  auto dir = std::filesystem::temp_directory_path() / "test_ckpt_region";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  auto matrix = std::make_shared<Tensor>(std::vector<int64_t>{4, 4},
                                         DataType::kFLOAT32, Device());
  auto *values = static_cast<float *>(matrix->DataPtr());
  for (int row = 0; row < 4; ++row) {
    for (int column = 0; column < 4; ++column) {
      values[row * 4 + column] = row * 10.0f + column;
    }
  }
  auto path = dir / checkpoint::kModelCheckpointFilename;
  Checkpoint::SaveStateDictFile(path, {{"matrix", matrix}});
  constexpr uint64_t data_offset = sizeof(uint32_t) * 3 + sizeof(uint32_t) +
                                   sizeof("matrix") - 1 + sizeof(int8_t) +
                                   sizeof(uint32_t) + sizeof(int64_t) * 2 +
                                   sizeof(uint64_t);
  checkpoint::LoadPlan plan;
  plan.tensors["matrix"] = {
      .key = "matrix",
      .dtype = DataType::kFLOAT32,
      .global_shape = {4, 4},
      .target_shape = {4, 2},
      .shard_dim = 1,
      .reads = {{.key = "matrix",
                 .filename = checkpoint::kModelCheckpointFilename,
                 .dtype = DataType::kFLOAT32,
                 .global_shape = {4, 4},
                 .byte_size = sizeof(float) * 16,
                 .data_offset = data_offset,
                 .shard_dim = 1,
                 .source_offset = 1,
                 .target_offset = 0,
                 .length = 2,
                 .source_shape = {4, 4}}}};
  checkpoint::IndexedRegionLoadStrategy strategy;
  const auto planned = strategy.Execute(dir, plan);
  const auto *planned_data =
      static_cast<const float *>(planned.at("matrix")->DataPtr());
  for (int row = 0; row < 4; ++row) {
    for (int column = 0; column < 2; ++column) {
      EXPECT_FLOAT_EQ(planned_data[row * 2 + column], row * 10.0f + column + 1);
    }
  }

  std::filesystem::remove_all(dir);
}

TEST_P(CheckpointSerializationTest, ConvertsSavedBF16TensorToFP32Target) {
  auto dir = std::filesystem::temp_directory_path() / "test_ckpt_bf16_to_fp32";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);

  auto source_fp32 = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                              DataType::kFLOAT32, Device());
  auto *source_data = static_cast<float *>(source_fp32->DataPtr());
  source_data[0] = 1.0f;
  source_data[1] = 2.0f;
  source_data[2] = 3.0f;
  source_data[3] = 4.0f;
  auto source_bf16 =
      std::make_shared<Tensor>(source_fp32->To(DataType::kBFLOAT16));
  Checkpoint::SaveStateDictFile(dir / checkpoint::kModelCheckpointFilename,
                                {{"weight", source_bf16}});
  constexpr uint64_t data_offset = sizeof(uint32_t) * 3 + sizeof(uint32_t) +
                                   sizeof("weight") - 1 + sizeof(int8_t) +
                                   sizeof(uint32_t) + sizeof(int64_t) * 2 +
                                   sizeof(uint64_t);

  checkpoint::LoadPlan plan;
  plan.tensors["weight"] = {
      .key = "weight",
      .dtype = DataType::kFLOAT32,
      .global_shape = {2, 2},
      .target_shape = {2, 2},
      .reads = {{.key = "weight",
                 .filename = checkpoint::kModelCheckpointFilename,
                 .dtype = DataType::kBFLOAT16,
                 .global_shape = {2, 2},
                 .byte_size = source_bf16->SizeInBytes(),
                 .data_offset = data_offset,
                 .shard_dim = -1,
                 .source_shape = {2, 2}}}};

  checkpoint::IndexedRegionLoadStrategy strategy;
  const auto loaded = strategy.Execute(dir, plan).at("weight");
  ASSERT_EQ(loaded->Dtype(), DataType::kFLOAT32);
  const auto *loaded_data = static_cast<const float *>(loaded->DataPtr());
  for (int i = 0; i < 4; ++i) {
    EXPECT_FLOAT_EQ(loaded_data[i], source_data[i]);
  }

  std::filesystem::remove_all(dir);
}

TEST(CheckpointLoadPlannerTest, PadsVocabularyTailWhenTargetTpUsesPaddedVocab) {
  const auto dir =
      std::filesystem::temp_directory_path() / "test_vocab_padding_reshard";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);

  auto source = std::make_shared<Tensor>(std::vector<int64_t>{5, 2},
                                         DataType::kFLOAT32, Device());
  auto *source_data = static_cast<float *>(source->DataPtr());
  for (int i = 0; i < 10; ++i) {
    source_data[i] = static_cast<float>(i);
  }
  Checkpoint::SaveStateDictFile(dir / checkpoint::kModelCheckpointFilename,
                                {{"lm_head.weight", source}});
  constexpr uint64_t data_offset = sizeof(uint32_t) * 3 + sizeof(uint32_t) +
                                   sizeof("lm_head.weight") - 1 +
                                   sizeof(int8_t) + sizeof(uint32_t) +
                                   sizeof(int64_t) * 2 + sizeof(uint64_t);

  Checkpoint::CheckpointMetadata metadata;
  metadata.tensors.push_back({.key = "lm_head.weight",
                              .dtype_str = "float32",
                              .global_shape = {5, 2},
                              .local_shape = {5, 2},
                              .global_offset = {0, 0},
                              .axis_fragmentations = {1, 1},
                              .file = checkpoint::kModelCheckpointFilename,
                              .offset = data_offset,
                              .byte_size = sizeof(float) * 10});

  ShardedStateDict target;
  target.tensors["lm_head.weight"] = {.key = "lm_head.weight",
                                      .dtype = DataType::kFLOAT32,
                                      .global_shape = {8, 2},
                                      .local_shape = {4, 2},
                                      .global_offset = {4, 0},
                                      .axis_fragmentations = {2, 1},
                                      .allow_shape_mismatch = true};

  const auto plan = checkpoint::LoadPlanner::PlanReshard(metadata, target);
  ASSERT_EQ(plan.tensors.at("lm_head.weight").trailing_zero_fill, 3);
  checkpoint::IndexedRegionLoadStrategy strategy;
  const auto loaded = strategy.Execute(dir, plan);
  const auto *values =
      static_cast<const float *>(loaded.at("lm_head.weight")->DataPtr());
  EXPECT_FLOAT_EQ(values[0], 8.0f);
  EXPECT_FLOAT_EQ(values[1], 9.0f);
  for (int i = 2; i < 8; ++i) {
    EXPECT_FLOAT_EQ(values[i], 0.0f);
  }

  std::filesystem::remove_all(dir);
}

TEST(CheckpointMetadataTest, RejectsMalformedIntegerArrays) {
  const auto dir = std::filesystem::temp_directory_path() /
                   "test_malformed_checkpoint_metadata";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  {
    std::ofstream metadata_file(dir / checkpoint::kMetadataFilename);
    metadata_file << R"({
  "version": 3,
  "format": "infinitrain_sharded",
  "tensors": [
    {
      "key": "weight",
      "dtype": "float32",
      "global_shape": [8, invalid]
    }
  ]
})";
  }

  EXPECT_DEATH(Checkpoint::LoadMetadata(dir),
               "Invalid integer in checkpoint metadata field global_shape");
  std::filesystem::remove_all(dir);
}

TEST_P(CheckpointSerializationTest, GlobalMetadataRoundTrip) {
  auto dir = std::filesystem::temp_directory_path() / "test_global_metadata";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  Checkpoint::CheckpointMetadata metadata;
  metadata.version = checkpoint::kDistributedCheckpointVersion;
  metadata.has_metadata = true;
  metadata.tensors.push_back(
      {.key = "layer.0.weight",
       .dtype_str = "float32",
       .global_shape = {8, 4},
       .local_shape = {4, 4},
       .global_offset = {0, 0},
       .axis_fragmentations = {2, 1},
       .segments = {{.global_offset = 0, .local_offset = 0, .length = 4}},
       .file = "rank_000000/model.ckpt",
       .byte_size = 64,
       .stored_on_ranks = {0},
       .pp_rank = 0});
  Checkpoint::SaveMetadataFile(dir / checkpoint::kMetadataFilename, metadata);
  std::ifstream metadata_file(dir / checkpoint::kMetadataFilename);
  const std::string metadata_json(
      (std::istreambuf_iterator<char>(metadata_file)),
      std::istreambuf_iterator<char>());
  EXPECT_EQ(metadata_json.find("\"iteration\""), std::string::npos);
  EXPECT_EQ(metadata_json.find("\"parallel_config\""), std::string::npos);
  EXPECT_EQ(metadata_json.find("\"model_config\""), std::string::npos);

  auto loaded = Checkpoint::LoadMetadata(dir);
  ASSERT_TRUE(loaded.has_metadata);
  ASSERT_EQ(loaded.tensors.size(), 1);
  EXPECT_EQ(loaded.tensors[0].file, "rank_000000/model.ckpt");
  EXPECT_EQ(loaded.tensors[0].global_offset, std::vector<int64_t>({0, 0}));
  EXPECT_EQ(loaded.tensors[0].axis_fragmentations, std::vector<int>({2, 1}));
  ASSERT_EQ(loaded.tensors[0].segments.size(), 1);
  EXPECT_EQ(loaded.tensors[0].segments[0],
            (ShardSegment{.global_offset = 0, .local_offset = 0, .length = 4}));
  std::filesystem::remove_all(dir);
}

INFINI_TRAIN_REGISTER_TEST(CheckpointSerializationTest);

namespace {
Checkpoint::CheckpointMetadata::TensorEntry MakeSavedShard(
    const std::string &key, int count, int index, int64_t global_size,
    const std::string &file) {
  return {.key = key,
          .dtype_str = "float32",
          .global_shape = {global_size, 4},
          .local_shape = {global_size / count, 4},
          .global_offset = {global_size / count * index, 0},
          .axis_fragmentations = {count, 1},
          .file = file};
}

ShardedStateDict MakeTarget(const std::string &key, int count, int index,
                            int64_t global_size) {
  ShardedStateDict target;
  target.tensors[key] = {.key = key,
                         .dtype = DataType::kFLOAT32,
                         .global_shape = {global_size, 4},
                         .local_shape = {global_size / count, 4},
                         .global_offset = {global_size / count * index, 0},
                         .axis_fragmentations = {count, 1}};
  return target;
}

std::shared_ptr<Tensor> MakeColumnTensor(const std::vector<float> &values) {
  auto tensor = std::make_shared<Tensor>(
      std::vector<int64_t>{static_cast<int64_t>(values.size()), 1},
      DataType::kFLOAT32, Device());
  std::copy(values.begin(), values.end(),
            static_cast<float *>(tensor->DataPtr()));
  return tensor;
}

uint64_t SingleTensorDataOffset(const std::string &key, size_t dimensions) {
  return sizeof(uint32_t) * 3 + sizeof(uint32_t) + key.size() + sizeof(int8_t) +
         sizeof(uint32_t) + sizeof(int64_t) * dimensions + sizeof(uint64_t);
}
}  // namespace

TEST(CheckpointOptimizerShardingTest, AdamMomentsReuseModelShardMetadata) {
  ShardedStateDict model;
  model.tensors["c_attn.weight"] = {
      .key = "c_attn.weight",
      .dtype = DataType::kFLOAT32,
      .global_shape = {24, 4},
      .local_shape = {6, 4},
      .global_offset = {0, 0},
      .axis_fragmentations = {4, 1},
      .segments =
          {
              {.global_offset = 0, .local_offset = 0, .length = 4},
              {.global_offset = 16, .local_offset = 4, .length = 1},
              {.global_offset = 20, .local_offset = 5, .length = 1},
          },
  };

  auto moment = std::make_shared<Tensor>(std::vector<int64_t>{6, 4},
                                         DataType::kFLOAT32, Device());
  auto step = std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kINT64,
                                       Device());
  std::unordered_map<std::string, std::shared_ptr<Tensor>> optimizer_state = {
      {"adam.m.c_attn.weight", moment},
      {"adam.v.c_attn.weight", moment},
      {"adam.t", step},
  };

  const auto optimizer =
      checkpoint::BuildOptimizerShardedStateDict(model, optimizer_state);
  ASSERT_EQ(optimizer.tensors.size(), 3);
  const auto &m = optimizer.tensors.at("adam.m.c_attn.weight");
  EXPECT_EQ(m.global_shape, model.tensors.at("c_attn.weight").global_shape);
  EXPECT_EQ(m.local_shape, model.tensors.at("c_attn.weight").local_shape);
  EXPECT_EQ(m.segments, model.tensors.at("c_attn.weight").segments);
  EXPECT_EQ(m.local_key, "adam.m.c_attn.weight");
  EXPECT_EQ(m.dtype, moment->Dtype());
  EXPECT_EQ(m.allow_shape_mismatch,
            model.tensors.at("c_attn.weight").allow_shape_mismatch);
  const auto &t = optimizer.tensors.at("adam.t");
  EXPECT_TRUE(t.global_shape.empty());
  EXPECT_TRUE(t.local_shape.empty());
}

TEST(CheckpointOptimizerShardingTest,
     UsesTensorIdentityToRemoveOnlyWrapperPathComponents) {
  auto parameter = std::make_shared<Tensor>(std::vector<int64_t>{4, 4},
                                            DataType::kFLOAT32, Device());
  auto moment = std::make_shared<Tensor>(std::vector<int64_t>{4, 4},
                                         DataType::kFLOAT32, Device());
  ShardedStateDict model;
  model.tensors["weight"] = {.key = "weight",
                             .local_key = "module.weight",
                             .local_tensor = parameter.get(),
                             .dtype = DataType::kFLOAT32,
                             .global_shape = {4, 4},
                             .local_shape = {4, 4},
                             .global_offset = {0, 0},
                             .axis_fragmentations = {1, 1}};

  const auto optimizer = checkpoint::BuildOptimizerShardedStateDict(
      model,
      {{"adam.m.module.weight", moment}, {"adam.v.module.weight", moment}},
      {{"module.weight", parameter}});
  EXPECT_TRUE(optimizer.tensors.contains("adam.m.weight"));
  EXPECT_EQ(optimizer.tensors.at("adam.m.weight").local_key,
            "adam.m.module.weight");
  EXPECT_TRUE(optimizer.tensors.contains("adam.v.weight"));
  EXPECT_EQ(optimizer.tensors.at("adam.v.weight").local_key,
            "adam.v.module.weight");
}

TEST(CheckpointOptimizerShardingTest, AdamMomentUsesOptimizerStateDtype) {
  ShardedStateDict model;
  model.tensors["weight"] = {.key = "weight",
                             .dtype = DataType::kBFLOAT16,
                             .global_shape = {4, 4},
                             .local_shape = {4, 4},
                             .global_offset = {0, 0},
                             .axis_fragmentations = {1, 1}};
  auto moment = std::make_shared<Tensor>(std::vector<int64_t>{4, 4},
                                         DataType::kFLOAT32, Device());

  const auto optimizer = checkpoint::BuildOptimizerShardedStateDict(
      model, {{"adam.m.weight", moment}, {"adam.v.weight", moment}});
  EXPECT_EQ(optimizer.tensors.at("adam.m.weight").dtype, DataType::kFLOAT32);
  EXPECT_EQ(optimizer.tensors.at("adam.v.weight").dtype, DataType::kFLOAT32);
}

TEST(CheckpointLoadPlannerTest, RejectsUnknownCheckpointDtype) {
  auto metadata = Checkpoint::CheckpointMetadata{};
  metadata.tensors = {MakeSavedShard("weight", 1, 0, 16, "rank_0/model.ckpt")};
  metadata.tensors.front().dtype_str = "unknown_dtype";

  EXPECT_DEATH(checkpoint::LoadPlanner::PlanReshard(
                   metadata, MakeTarget("weight", 1, 0, 16)),
               "Unsupported checkpoint tensor dtype: unknown_dtype");
}

TEST(CheckpointLoadPlannerTest, TensorParallelTwoToFourReadsOnlyOverlap) {
  Checkpoint::CheckpointMetadata metadata;
  metadata.tensors = {MakeSavedShard("weight", 2, 0, 16, "rank_0/model.ckpt"),
                      MakeSavedShard("weight", 2, 1, 16, "rank_1/model.ckpt")};

  auto plan = checkpoint::LoadPlanner::PlanReshard(
      metadata, MakeTarget("weight", 4, 1, 16));
  const auto &reads = plan.tensors.at("weight").reads;
  ASSERT_EQ(reads.size(), 1);
  EXPECT_EQ(reads[0].filename, "rank_0/model.ckpt");
  EXPECT_EQ(reads[0].source_offset, 4);
  EXPECT_EQ(reads[0].target_offset, 0);
  EXPECT_EQ(reads[0].length, 4);
}

TEST(CheckpointLoadPlannerTest, TensorParallelFourToTwoReadsTwoOverlaps) {
  Checkpoint::CheckpointMetadata metadata;
  for (int index = 0; index < 4; ++index) {
    metadata.tensors.push_back(
        MakeSavedShard("weight", 4, index, 16,
                       "rank_" + std::to_string(index) + "/model.ckpt"));
  }

  auto plan = checkpoint::LoadPlanner::PlanReshard(
      metadata, MakeTarget("weight", 2, 1, 16));
  const auto &reads = plan.tensors.at("weight").reads;
  ASSERT_EQ(reads.size(), 2);
  EXPECT_EQ(reads[0].filename, "rank_2/model.ckpt");
  EXPECT_EQ(reads[0].target_offset, 0);
  EXPECT_EQ(reads[1].filename, "rank_3/model.ckpt");
  EXPECT_EQ(reads[1].target_offset, 4);
}

TEST(CheckpointLoadPlannerTest, UsesExplicitGlobalOffsetsForUnevenShards) {
  Checkpoint::CheckpointMetadata metadata;
  metadata.tensors = {{.key = "weight",
                       .dtype_str = "float32",
                       .global_shape = {8, 4},
                       .local_shape = {3, 4},
                       .global_offset = {0, 0},
                       .axis_fragmentations = {2, 1},
                       .file = "rank_0/model.ckpt"},
                      {.key = "weight",
                       .dtype_str = "float32",
                       .global_shape = {8, 4},
                       .local_shape = {5, 4},
                       .global_offset = {3, 0},
                       .axis_fragmentations = {2, 1},
                       .file = "rank_1/model.ckpt"}};
  ShardedStateDict target;
  target.tensors["weight"] = {.key = "weight",
                              .dtype = DataType::kFLOAT32,
                              .global_shape = {8, 4},
                              .local_shape = {4, 4},
                              .global_offset = {2, 0},
                              .axis_fragmentations = {2, 1}};

  auto plan = checkpoint::LoadPlanner::PlanReshard(metadata, target);
  const auto &reads = plan.tensors.at("weight").reads;
  ASSERT_EQ(reads.size(), 2);
  EXPECT_EQ(reads[0].source_offset, 2);
  EXPECT_EQ(reads[0].target_offset, 0);
  EXPECT_EQ(reads[0].length, 1);
  EXPECT_EQ(reads[1].source_offset, 0);
  EXPECT_EQ(reads[1].target_offset, 1);
  EXPECT_EQ(reads[1].length, 3);
}

TEST(CheckpointLoadPlannerTest, QkvSegmentsUseDimZeroWhenTpIsOne) {
  Checkpoint::CheckpointMetadata metadata;
  auto saved = MakeSavedShard("c_attn.weight", 1, 0, 12, "old_pp/model.ckpt");
  saved.local_shape = {12, 4};
  saved.axis_fragmentations = {1, 1};
  saved.segments = {
      {.global_offset = 0, .local_offset = 0, .length = 8},
      {.global_offset = 8, .local_offset = 8, .length = 2},
      {.global_offset = 10, .local_offset = 10, .length = 2},
  };
  metadata.tensors.push_back(std::move(saved));

  ShardedStateDict target;
  target.tensors["c_attn.weight"] = {
      .key = "c_attn.weight",
      .dtype = DataType::kFLOAT32,
      .global_shape = {12, 4},
      .local_shape = {12, 4},
      .global_offset = {0, 0},
      .axis_fragmentations = {1, 1},
      .segments =
          {
              {.global_offset = 0, .local_offset = 0, .length = 8},
              {.global_offset = 8, .local_offset = 8, .length = 2},
              {.global_offset = 10, .local_offset = 10, .length = 2},
          },
  };

  const auto plan = checkpoint::LoadPlanner::PlanReshard(metadata, target);
  const auto &tensor_plan = plan.tensors.at("c_attn.weight");
  EXPECT_EQ(tensor_plan.shard_dim, 0);
  ASSERT_EQ(tensor_plan.reads.size(), 3);
  EXPECT_EQ(tensor_plan.reads[0].target_offset, 0);
  EXPECT_EQ(tensor_plan.reads[1].target_offset, 8);
  EXPECT_EQ(tensor_plan.reads[2].target_offset, 10);
}

TEST(CheckpointLoadPlannerTest,
     QkvSegmentsPreserveTargetLocalLayoutAcrossTpChange) {
  Checkpoint::CheckpointMetadata metadata;
  for (int rank = 0; rank < 4; ++rank) {
    auto shard = MakeSavedShard("c_attn.weight", 4, rank, 24,
                                "rank_" + std::to_string(rank) + "/model.ckpt");
    shard.local_shape = {6, 4};
    shard.global_offset = {0, 0};
    shard.segments = {
        {.global_offset = rank * 4, .local_offset = 0, .length = 4},
        {.global_offset = 16 + rank, .local_offset = 4, .length = 1},
        {.global_offset = 20 + rank, .local_offset = 5, .length = 1},
    };
    metadata.tensors.push_back(std::move(shard));
  }

  ShardedStateDict target;
  target.tensors["c_attn.weight"] = {
      .key = "c_attn.weight",
      .dtype = DataType::kFLOAT32,
      .global_shape = {24, 4},
      .local_shape = {12, 4},
      .global_offset = {0, 0},
      .axis_fragmentations = {2, 1},
      .segments =
          {
              {.global_offset = 0, .local_offset = 0, .length = 8},
              {.global_offset = 16, .local_offset = 8, .length = 2},
              {.global_offset = 20, .local_offset = 10, .length = 2},
          },
  };

  const auto plan = checkpoint::LoadPlanner::PlanReshard(metadata, target);
  const auto &reads = plan.tensors.at("c_attn.weight").reads;
  ASSERT_EQ(reads.size(), 6);
  const std::vector<std::string> files = {
      "rank_0/model.ckpt", "rank_1/model.ckpt", "rank_0/model.ckpt",
      "rank_1/model.ckpt", "rank_0/model.ckpt", "rank_1/model.ckpt"};
  const std::vector<int64_t> source_offsets = {0, 0, 4, 4, 5, 5};
  const std::vector<int64_t> target_offsets = {0, 4, 8, 9, 10, 11};
  for (size_t i = 0; i < reads.size(); ++i) {
    EXPECT_EQ(reads[i].filename, files[i]);
    EXPECT_EQ(reads[i].source_offset, source_offsets[i]);
    EXPECT_EQ(reads[i].target_offset, target_offsets[i]);
  }
}

TEST(CheckpointLoadPlannerTest, PackedSwiGLUExecutesTensorParallelTwoToOne) {
  const auto dir =
      std::filesystem::temp_directory_path() / "test_swiglu_tp2_to_tp1";
  std::filesystem::remove_all(dir);
  const std::string key = "c_fc.weight";
  const auto data_offset = SingleTensorDataOffset(key, 2);

  Checkpoint::CheckpointMetadata metadata;
  for (int rank = 0; rank < 2; ++rank) {
    const auto rank_dir = dir / ("rank_" + std::to_string(rank));
    std::filesystem::create_directories(rank_dir);
    const std::vector<float> values = rank == 0
                                          ? std::vector<float>{0, 1, 4, 5}
                                          : std::vector<float>{2, 3, 6, 7};
    const auto tensor = MakeColumnTensor(values);
    Checkpoint::SaveStateDictFile(
        rank_dir / checkpoint::kModelCheckpointFilename, {{key, tensor}});

    metadata.tensors.push_back({
        .key = key,
        .dtype_str = "fp32",
        .global_shape = {8, 1},
        .local_shape = {4, 1},
        .global_offset = {0, 0},
        .axis_fragmentations = {2, 1},
        .segments =
            {
                {.global_offset = rank * 2, .local_offset = 0, .length = 2},
                {.global_offset = 4 + rank * 2, .local_offset = 2, .length = 2},
            },
        .file = "rank_" + std::to_string(rank) + "/" +
                checkpoint::kModelCheckpointFilename,
        .offset = data_offset,
        .byte_size = tensor->SizeInBytes(),
    });
  }

  ShardedStateDict target;
  target.tensors[key] = {
      .key = key,
      .dtype = DataType::kFLOAT32,
      .global_shape = {8, 1},
      .local_shape = {8, 1},
      .global_offset = {0, 0},
      .axis_fragmentations = {1, 1},
      .segments =
          {
              {.global_offset = 0, .local_offset = 0, .length = 4},
              {.global_offset = 4, .local_offset = 4, .length = 4},
          },
  };

  const auto plan = checkpoint::LoadPlanner::PlanReshard(metadata, target);
  const auto loaded =
      checkpoint::IndexedRegionLoadStrategy().Execute(dir, plan).at(key);
  const auto *data = static_cast<const float *>(loaded->DataPtr());
  for (int row = 0; row < 8; ++row) {
    EXPECT_FLOAT_EQ(data[row], static_cast<float>(row));
  }
  std::filesystem::remove_all(dir);
}

TEST(CheckpointLoadPlannerTest, PackedSwiGLUExecutesTensorParallelOneToTwo) {
  const auto dir =
      std::filesystem::temp_directory_path() / "test_swiglu_tp1_to_tp2";
  const auto rank_dir = dir / "rank_0";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(rank_dir);
  const std::string key = "c_fc.weight";
  const auto tensor = MakeColumnTensor({0, 1, 2, 3, 4, 5, 6, 7});
  Checkpoint::SaveStateDictFile(rank_dir / checkpoint::kModelCheckpointFilename,
                                {{key, tensor}});

  Checkpoint::CheckpointMetadata metadata;
  metadata.tensors.push_back({
      .key = key,
      .dtype_str = "fp32",
      .global_shape = {8, 1},
      .local_shape = {8, 1},
      .global_offset = {0, 0},
      .axis_fragmentations = {1, 1},
      .segments =
          {
              {.global_offset = 0, .local_offset = 0, .length = 4},
              {.global_offset = 4, .local_offset = 4, .length = 4},
          },
      .file = "rank_0/" + std::string(checkpoint::kModelCheckpointFilename),
      .offset = SingleTensorDataOffset(key, 2),
      .byte_size = tensor->SizeInBytes(),
  });

  ShardedStateDict target;
  target.tensors[key] = {
      .key = key,
      .dtype = DataType::kFLOAT32,
      .global_shape = {8, 1},
      .local_shape = {4, 1},
      .global_offset = {0, 0},
      .axis_fragmentations = {2, 1},
      .segments =
          {
              {.global_offset = 2, .local_offset = 0, .length = 2},
              {.global_offset = 6, .local_offset = 2, .length = 2},
          },
  };

  const auto plan = checkpoint::LoadPlanner::PlanReshard(metadata, target);
  const auto loaded =
      checkpoint::IndexedRegionLoadStrategy().Execute(dir, plan).at(key);
  const auto *data = static_cast<const float *>(loaded->DataPtr());
  const std::vector<float> expected = {2, 3, 6, 7};
  for (size_t row = 0; row < expected.size(); ++row) {
    EXPECT_FLOAT_EQ(data[row], expected[row]);
  }
  std::filesystem::remove_all(dir);
}

TEST(CheckpointLoadPlannerTest, PipelineReshardPlansOnlyTargetStageKeys) {
  Checkpoint::CheckpointMetadata metadata;
  metadata.tensors = {
      MakeSavedShard("layer.0.weight", 1, 0, 8, "old_pp0/model.ckpt"),
      MakeSavedShard("layer.1.weight", 1, 0, 8, "old_pp1/model.ckpt")};

  auto plan = checkpoint::LoadPlanner::PlanReshard(
      metadata, MakeTarget("layer.1.weight", 1, 0, 8));
  ASSERT_EQ(plan.tensors.size(), 1);
  ASSERT_EQ(plan.tensors.at("layer.1.weight").reads.size(), 1);
  EXPECT_EQ(plan.tensors.at("layer.1.weight").reads[0].filename,
            "old_pp1/model.ckpt");
}

TEST(CheckpointLoadPlannerTest, VirtualPipelineReshardUsesGlobalLayerKeys) {
  Checkpoint::CheckpointMetadata metadata;
  for (int layer = 0; layer < 4; ++layer) {
    const auto key = "transformer.h." + std::to_string(layer) + ".weight";
    metadata.tensors.push_back(MakeSavedShard(
        key, 1, 0, 8, "saved_layer_" + std::to_string(layer) + "/model.ckpt"));
  }

  auto target = MakeTarget("transformer.h.0.weight", 1, 0, 8);
  target.Merge(MakeTarget("transformer.h.2.weight", 1, 0, 8));
  const auto plan = checkpoint::LoadPlanner::PlanReshard(metadata, target);

  ASSERT_EQ(plan.tensors.size(), 2);
  EXPECT_EQ(plan.tensors.at("transformer.h.0.weight").reads[0].filename,
            "saved_layer_0/model.ckpt");
  EXPECT_EQ(plan.tensors.at("transformer.h.2.weight").reads[0].filename,
            "saved_layer_2/model.ckpt");
}
