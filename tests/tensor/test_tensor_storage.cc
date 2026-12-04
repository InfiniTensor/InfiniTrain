#include <stddef.h>

#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
namespace {

class TensorStorageTest : public test::InfiniTrainTest {};

TEST_P(TensorStorageTest, DenseAllocationExposesElementMetadata) {
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    const Tensor tensor({2, 3, 4}, dtype, GetDevice());
    EXPECT_EQ(tensor.Strides(), (std::vector<int64_t>{12, 4, 1}));
    EXPECT_EQ(tensor.StorageOffset(), 0);
    EXPECT_EQ(tensor.Storage().Size(), tensor.SizeInBytes());
    EXPECT_EQ(tensor.Storage().GetDevice(), GetDevice());
    EXPECT_TRUE(tensor.IsContiguous());
  }
}

TEST_P(TensorStorageTest, NestedAliasesShareStorageAndAccumulateOffsets) {
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    const auto item_size = kDataTypeToSize.at(dtype);
    const Tensor storage({16}, dtype, GetDevice());
    const Tensor first(storage, 2 * item_size, {8});
    const Tensor second(first, 3 * item_size, {1, 3});
    EXPECT_EQ(&storage.Storage(), &first.Storage());
    EXPECT_EQ(&storage.Storage(), &second.Storage());
    EXPECT_EQ(first.StorageOffset(), 2);
    EXPECT_EQ(second.StorageOffset(), 5);
    EXPECT_EQ(second.Strides(), (std::vector<int64_t>{3, 1}));
    EXPECT_EQ(second.DataPtr(),
              static_cast<const uint8_t *>(storage.DataPtr()) + 5 * item_size);
    EXPECT_TRUE(second.IsContiguous());
  }
}

TEST_P(TensorStorageTest, AliasKeepsStorageAliveAfterBaseDestruction) {
  auto storage = std::make_shared<Tensor>(std::vector<int64_t>{8},
                                          DataType::kFLOAT32, GetDevice());
  auto alias = std::make_shared<Tensor>(*storage, sizeof(float),
                                        std::vector<int64_t>{4});
  const auto *buffer = &storage->Storage();
  storage.reset();
  EXPECT_EQ(&alias->Storage(), buffer);
  EXPECT_EQ(alias->Storage().Size(), 8 * sizeof(float));
  alias->Fill(3.0f);
  auto cpu = alias->To(Device());
  core::GetDeviceGuardImpl(GetDevice().type())->SynchronizeDevice(GetDevice());
  for (size_t i = 0; i < cpu.NumElements(); ++i) {
    EXPECT_FLOAT_EQ(static_cast<const float *>(cpu.DataPtr())[i], 3.0f);
  }
}

TEST_P(TensorStorageTest, RebaseAndDetachRetainMetadata) {
  auto storage = std::make_shared<Tensor>(std::vector<int64_t>{12},
                                          DataType::kFLOAT32, GetDevice());
  auto source = std::make_shared<Tensor>(*storage, 2 * sizeof(float),
                                         std::vector<int64_t>{6});
  auto parameter = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                            DataType::kFLOAT32, GetDevice());
  parameter->Fill(7.0f);
  parameter->SetData(*source, sizeof(float), true);
  EXPECT_EQ(parameter->StorageOffset(), 3);
  EXPECT_EQ(parameter->Strides(), (std::vector<int64_t>{2, 1}));
  const auto detached = parameter->Detach();
  EXPECT_EQ(&detached->Storage(), &storage->Storage());
  EXPECT_EQ(detached->StorageOffset(), 3);
  auto cpu = detached->To(Device());
  core::GetDeviceGuardImpl(GetDevice().type())->SynchronizeDevice(GetDevice());
  for (size_t i = 0; i < cpu.NumElements(); ++i) {
    EXPECT_FLOAT_EQ(static_cast<const float *>(cpu.DataPtr())[i], 7.0f);
  }
}

TEST_P(TensorStorageTest, RejectsMisalignedAndOutOfBoundsAliases) {
  const Tensor storage({8}, DataType::kFLOAT32, GetDevice());
  EXPECT_THROW(Tensor(storage, 1, {2}), std::invalid_argument);
  EXPECT_THROW(Tensor(storage, 7 * sizeof(float), {2}), std::out_of_range);
  EXPECT_THROW(Tensor(storage, 9 * sizeof(float), {0}), std::out_of_range);
  const Tensor empty(storage, 8 * sizeof(float), {0});
  EXPECT_EQ(empty.StorageOffset(), 8);
  EXPECT_EQ(empty.NumElements(), 0);
  EXPECT_TRUE(empty.IsContiguous());
}

TEST_P(TensorStorageTest, FailedRebasePreservesExistingMetadata) {
  Tensor storage({8}, DataType::kFLOAT32, GetDevice());
  Tensor tensor({4}, DataType::kFLOAT32, GetDevice());
  const auto *original = &tensor.Storage();
  EXPECT_THROW(tensor.SetData(storage, 7 * sizeof(float)), std::out_of_range);
  EXPECT_EQ(&tensor.Storage(), original);
  EXPECT_EQ(tensor.StorageOffset(), 0);
  EXPECT_EQ(tensor.Dims(), (std::vector<int64_t>{4}));
}

TEST_P(TensorStorageTest, RejectsInvalidAllocationBeforeCallingBackend) {
  EXPECT_THROW(Tensor({-1, 3}, DataType::kFLOAT32, GetDevice()),
               std::invalid_argument);
  EXPECT_THROW(Tensor({std::numeric_limits<int64_t>::max()}, DataType::kFLOAT32,
                      GetDevice()),
               std::overflow_error);
}

INFINI_TRAIN_REGISTER_TEST(TensorStorageTest);

}  // namespace
}  // namespace infini_train
