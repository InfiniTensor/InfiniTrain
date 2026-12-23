#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
namespace {
TEST(CpuSlice, Int64LabelShards) {
  const std::vector<int64_t> labels{7, 5, 6, 0, 8, 5, 3, 4};
  auto input =
      std::make_shared<Tensor>(std::vector<int64_t>{8}, DataType::kINT64);
  std::copy(labels.begin(), labels.end(),
            static_cast<int64_t *>(input->DataPtr()));
  for (int start : {0, 4}) {
    auto shard = input->Slice(0, start, start + 4, 1);
    ASSERT_EQ(shard->Dims(), std::vector<int64_t>{4});
    ASSERT_EQ(shard->Dtype(), DataType::kINT64);
    auto data = static_cast<const int64_t *>(shard->DataPtr());
    EXPECT_EQ(std::vector<int64_t>(data, data + 4),
              std::vector<int64_t>(labels.begin() + start,
                                   labels.begin() + start + 4));
  }
}

TEST(CpuSlice, StridedFloat64Backward) {
  auto input =
      std::make_shared<Tensor>(std::vector<int64_t>{5}, DataType::kFLOAT64);
  input->RequiresGrad();
  input->Fill(0.0);
  auto shard = input->Slice(0, 1, 5, 2);
  auto gradient = std::make_shared<Tensor>(shard->Dims(), DataType::kFLOAT64);
  auto values = static_cast<double *>(gradient->DataPtr());
  values[0] = 1.5;
  values[1] = -2.25;
  shard->Backward(gradient);
  ASSERT_NE(input->grad(), nullptr);
  auto data = static_cast<const double *>(input->grad()->DataPtr());
  EXPECT_EQ(std::vector<double>(data, data + 5),
            (std::vector<double>{0, 1.5, 0, -2.25, 0}));
}
}  // namespace
}  // namespace infini_train
