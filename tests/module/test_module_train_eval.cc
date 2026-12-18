#include <stdint.h>

#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

namespace {

class BufferTestModule : public nn::Module {
 public:
  void AddParameter(const std::string &name,
                    const std::shared_ptr<Tensor> &param) {
    parameters_[name] = param;
  }

  void AddBuffer(const std::string &name,
                 const std::shared_ptr<Tensor> &buffer) {
    buffers_[name] = buffer;
  }

  void AddSubmodule(const std::string &name,
                    const std::shared_ptr<nn::Module> &module) {
    modules_[name] = module;
  }
};

}  // namespace

class ModuleTrainEvalAndBuffersTest : public test::InfiniTrainTest {};

TEST_P(ModuleTrainEvalAndBuffersTest, DefaultsToTrainingAndRecursesContainers) {
  auto leaf_a = std::make_shared<nn::Linear>(2, 3, /*bias=*/true, GetDevice());
  auto leaf_b = std::make_shared<nn::Linear>(3, 4, /*bias=*/false, GetDevice());
  auto leaf_c = std::make_shared<BufferTestModule>();
  auto seq = std::make_shared<nn::Sequential>(
      std::vector<std::shared_ptr<nn::Module>>{leaf_a, nullptr, leaf_b});
  auto list = std::make_shared<nn::ModuleList>(
      std::vector<std::shared_ptr<nn::Module>>{seq, leaf_c});

  EXPECT_TRUE(list->training());
  EXPECT_TRUE(seq->training());
  EXPECT_TRUE(leaf_a->training());
  EXPECT_TRUE(leaf_b->training());
  EXPECT_TRUE(leaf_c->training());

  list->Eval();
  EXPECT_FALSE(list->training());
  EXPECT_FALSE(seq->training());
  EXPECT_FALSE(leaf_a->training());
  EXPECT_FALSE(leaf_b->training());
  EXPECT_FALSE(leaf_c->training());

  list->Train();
  EXPECT_TRUE(list->training());
  EXPECT_TRUE(seq->training());
  EXPECT_TRUE(leaf_a->training());
  EXPECT_TRUE(leaf_b->training());
  EXPECT_TRUE(leaf_c->training());

  list->Train(false);
  EXPECT_FALSE(list->training());
  EXPECT_FALSE(leaf_a->training());
  EXPECT_FALSE(leaf_c->training());

  // Submodule mode can be toggled independently after parent call.
  leaf_b->Train(true);
  EXPECT_FALSE(seq->training());
  EXPECT_TRUE(leaf_b->training());
}

TEST_P(ModuleTrainEvalAndBuffersTest,
       NamedBuffersSortedDeduplicatedAndAccessors) {
  auto root = std::make_shared<BufferTestModule>();
  auto child_a = std::make_shared<BufferTestModule>();
  auto child_b = std::make_shared<BufferTestModule>();

  auto buf_z = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                        DataType::kFLOAT32, GetDevice());
  auto buf_a = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                        DataType::kFLOAT32, GetDevice());
  auto shared_buf = std::make_shared<Tensor>(std::vector<int64_t>{3},
                                             DataType::kFLOAT32, GetDevice());
  auto child_b_buf = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                              DataType::kINT64, GetDevice());

  root->AddBuffer("z_buf", buf_z);
  root->AddBuffer("a_buf", buf_a);
  child_a->AddBuffer("running_var", shared_buf);
  child_a->AddBuffer("running_mean", buf_a);  // Alias of root.a_buf
  child_b->AddBuffer("num_batches_tracked", child_b_buf);
  child_b->AddBuffer("alias_var", shared_buf);  // Alias of child_a.running_var

  root->AddSubmodule("b_layer", child_b);
  root->AddSubmodule("a_layer", child_a);
  root->AddSubmodule("null_layer", nullptr);

  // Buffer accessor methods.
  EXPECT_TRUE(root->has_buffer("a_buf"));
  EXPECT_FALSE(root->has_buffer("missing"));
  EXPECT_EQ(root->buffer("a_buf").get(), buf_a.get());
  auto replacement = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                              DataType::kFLOAT32, GetDevice());
  *root->mutable_buffer("z_buf") = replacement;
  EXPECT_EQ(root->buffer("z_buf").get(), replacement.get());

  // Non-recursive lookup with prefix.
  const auto local = root->NamedBuffers("net", /*recurse=*/false);
  ASSERT_EQ(local.size(), 2);
  EXPECT_EQ(local[0].first, "net.a_buf");
  EXPECT_EQ(local[0].second.get(), buf_a.get());
  EXPECT_EQ(local[1].first, "net.z_buf");
  EXPECT_EQ(local[1].second.get(), replacement.get());

  // Recursive lookup with deduplication: sorted children & local names.
  const auto dedup = root->NamedBuffers("net");
  ASSERT_EQ(dedup.size(), 4);
  EXPECT_EQ(dedup[0].first, "net.a_buf");
  EXPECT_EQ(dedup[1].first, "net.z_buf");
  EXPECT_EQ(dedup[2].first, "net.a_layer.running_var");
  EXPECT_EQ(dedup[3].first, "net.b_layer.num_batches_tracked");

  // Buffers() delegates to NamedBuffers() and preserves the same order.
  const auto buffers = root->Buffers();
  ASSERT_EQ(buffers.size(), dedup.size());
  for (size_t i = 0; i < dedup.size(); ++i) {
    EXPECT_EQ(buffers[i].get(), dedup[i].second.get());
  }

  // Recursive lookup without deduplication keeps aliases.
  const auto with_dups =
      root->NamedBuffers("net", /*recurse=*/true, /*remove_duplicate=*/false);
  ASSERT_EQ(with_dups.size(), 6);
  EXPECT_EQ(with_dups[2].first, "net.a_layer.running_mean");
  EXPECT_EQ(with_dups[2].second.get(), buf_a.get());
  EXPECT_EQ(with_dups[4].first, "net.b_layer.alias_var");
  EXPECT_EQ(with_dups[4].second.get(), shared_buf.get());
}

TEST_P(ModuleTrainEvalAndBuffersTest, ToDataTypePreservesIntegerBuffers) {
  auto root = std::make_shared<BufferTestModule>();
  auto child = std::make_shared<BufferTestModule>();

  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                         DataType::kFLOAT32, GetDevice());
  weight->Fill(1.5f);
  auto running_mean = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                               DataType::kFLOAT32, GetDevice());
  running_mean->Fill(0.25f);
  auto num_batches_cpu = std::make_shared<Tensor>(std::vector<int64_t>{},
                                                  DataType::kINT64, Device());
  *static_cast<int64_t *>(num_batches_cpu->DataPtr()) = 42;
  auto num_batches = std::make_shared<Tensor>(num_batches_cpu->To(GetDevice()));

  child->AddParameter("weight", weight);
  child->AddBuffer("running_mean", running_mean);
  child->AddBuffer("num_batches_tracked", num_batches);
  root->AddSubmodule("bn", child);

  root->To(DataType::kBFLOAT16);

  EXPECT_EQ(child->parameter("weight")->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(child->buffer("running_mean")->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(child->buffer("num_batches_tracked")->Dtype(), DataType::kINT64);

  auto restored_cpu = child->buffer("num_batches_tracked")->To(Device());
  EXPECT_EQ(*static_cast<const int64_t *>(restored_cpu.DataPtr()), 42);
}

INFINI_TRAIN_REGISTER_TEST(ModuleTrainEvalAndBuffersTest);
