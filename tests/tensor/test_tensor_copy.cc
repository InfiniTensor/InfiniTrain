#include <stdint.h>

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class TensorCopyTest : public infini_train::test::InfiniTrainTest {};

TEST_P(TensorCopyTest, CopiesBetweenSameShape) {
  auto source = std::make_shared<Tensor>(std::vector<int64_t>{4, 5, 6},
                                         DataType::kFLOAT32, GetDevice());
  auto target = std::make_shared<Tensor>(std::vector<int64_t>{4, 5, 6},
                                         DataType::kFLOAT32, GetDevice());
  source->Fill(0.0f);
  target->CopyFrom(source);
  EXPECT_EQ(source->Dims(), target->Dims());
}

TEST_P(TensorCopyTest, CopiesPreservesDataType) {
  auto source = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                         DataType::kFLOAT32, GetDevice());
  auto target = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                         DataType::kFLOAT32, GetDevice());
  EXPECT_EQ(source->Dtype(), target->Dtype());
  target->CopyFrom(source);
  EXPECT_EQ(target->Dtype(), DataType::kFLOAT32);
}

TEST_P(TensorCopyTest, StridedCopyPreservesElementBitsAndDestinationGaps) {
  for (auto dtype : {DataType::kBFLOAT16, DataType::kFLOAT32, DataType::kUINT8,
                     DataType::kINT64}) {
    SCOPED_TRACE(static_cast<int>(dtype));
    Tensor host_src({9}, dtype);
    Tensor host_dst({9}, dtype);
    const size_t width = host_src.SizeInBytes() / host_src.NumElements();
    auto *src_bytes = static_cast<uint8_t *>(host_src.DataPtr());
    auto *dst_bytes = static_cast<uint8_t *>(host_dst.DataPtr());
    std::iota(src_bytes, src_bytes + host_src.SizeInBytes(), 1);
    std::fill_n(src_bytes + width, width, 0xff);  // NaN bits for BF16 and FP32.
    std::fill_n(dst_bytes, host_dst.SizeInBytes(), 0xa5);
    std::vector<uint8_t> expected(dst_bytes,
                                  dst_bytes + host_dst.SizeInBytes());
    for (size_t i = 0; i < 3; ++i) {
      std::copy_n(src_bytes + (1 + 2 * i) * width, width,
                  expected.data() + (2 + 3 * i) * width);
    }

    auto src = std::make_shared<Tensor>(host_src.To(GetDevice()));
    auto dst = std::make_shared<Tensor>(host_dst.To(GetDevice()));
    auto from = src->Slice(0, 1, 7, 2);
    auto to = dst->Slice(0, 2, 9, 3);
    ASSERT_EQ(from->StorageOffset(), 1);
    ASSERT_EQ(to->StorageOffset(), 2);
    ASSERT_EQ(reinterpret_cast<uintptr_t>(from->DataPtr()) % width, 0u);
    ASSERT_EQ(reinterpret_cast<uintptr_t>(to->DataPtr()) % width, 0u);
    to->CopyFrom(*from);
    auto result = dst->To(Device());
    const auto *actual = static_cast<const uint8_t *>(result.DataPtr());
    EXPECT_EQ(std::vector<uint8_t>(actual, actual + result.SizeInBytes()),
              expected);
  }
}

TEST_P(TensorCopyTest, NoOpConversionsPreserveParameterMetadataAndViews) {
  auto storage = std::make_shared<Tensor>(std::vector<int64_t>{12},
                                          DataType::kFLOAT32, GetDevice());
  auto grad_storage = std::make_shared<Tensor>(std::vector<int64_t>{12},
                                               DataType::kFLOAT32, GetDevice());
  auto parameter = std::make_shared<Tensor>(*storage, 4 * sizeof(float),
                                            std::vector<int64_t>{4});
  auto grad = std::make_shared<Tensor>(*grad_storage, 4 * sizeof(float),
                                       std::vector<int64_t>{4});
  parameter->RequiresGrad();
  parameter->set_sequence_parallel(true);
  parameter->set_grad(grad);

  for (auto converted :
       {parameter->To(GetDevice()), parameter->To(parameter->Dtype())}) {
    EXPECT_TRUE(converted.requires_grad());
    EXPECT_TRUE(converted.sequence_parallel());
    EXPECT_EQ(converted.DataPtr(), parameter->DataPtr());
    EXPECT_EQ(converted.Dims(), parameter->Dims());
    ASSERT_NE(converted.grad(), nullptr);
    EXPECT_EQ(converted.grad()->DataPtr(), grad->DataPtr());
    EXPECT_EQ(converted.grad()->Dims(), grad->Dims());
  }
}

TEST_P(TensorCopyTest, NoOpConversionsPreserveFrozenTensorMetadata) {
  auto tensor = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                         DataType::kFLOAT32, GetDevice());
  for (auto converted :
       {tensor->To(GetDevice()), tensor->To(tensor->Dtype())}) {
    EXPECT_FALSE(converted.requires_grad());
    EXPECT_FALSE(converted.sequence_parallel());
    EXPECT_EQ(converted.grad(), nullptr);
    EXPECT_EQ(converted.DataPtr(), tensor->DataPtr());
  }
}

INFINI_TRAIN_REGISTER_TEST(TensorCopyTest);
