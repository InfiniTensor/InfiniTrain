#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/stride_feedback.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train::test {

class TensorSplitChunkTest : public InfiniTrainTest {};

namespace {

std::vector<float> ReadFloatValues(const std::shared_ptr<Tensor> &t) {
  auto dev = t->GetDevice();
  core::GetDeviceGuardImpl(dev.type())->SynchronizeDevice(dev);
  Tensor host = (dev.type() == Device::DeviceType::kCPU)
                    ? t->ContiguousCopy()
                    : t->To(Device()).ContiguousCopy();
  if (host.Dtype() != DataType::kFLOAT32) {
    host = host.To(DataType::kFLOAT32);
  }
  const int64_t n = host.NumElements();
  const auto *ptr = static_cast<const float *>(host.DataPtr());
  return std::vector<float>(ptr, ptr + n);
}

std::shared_ptr<Tensor> MakeTensorFromFloat(const std::vector<int64_t> &dims,
                                            const std::vector<float> &vals,
                                            DataType dtype,
                                            const Device &device,
                                            bool requires_grad = false) {
  auto cpu = std::make_shared<Tensor>(dims, DataType::kFLOAT32, Device());
  if (!vals.empty()) {
    std::copy(vals.begin(), vals.end(), static_cast<float *>(cpu->DataPtr()));
  }
  Tensor tmp = (dtype == DataType::kFLOAT32) ? *cpu : cpu->To(dtype);
  if (device.type() != Device::DeviceType::kCPU) {
    tmp = tmp.To(device);
  }
  auto out = std::make_shared<Tensor>(std::move(tmp));
  if (requires_grad) {
    out->RequiresGrad();
  }
  return out;
}

}  // namespace

TEST_P(TensorSplitChunkTest, ZeroCopySplitAndSectionsAndChunkMetadata) {
  const auto device = GetDevice();
  const bool legacy = core::ForceLegacyView();

  // [4, 6] tensor with values 0..23
  std::vector<float> vals(24);
  for (int i = 0; i < 24; ++i) {
    vals[i] = static_cast<float>(i);
  }
  auto x = MakeTensorFromFloat({4, 6}, vals, DataType::kFLOAT32, device);

  // 1. Fixed split_size on dim=1 (non-divisible: 6 -> 4, 2)
  core::StrideFeedback::Instance().Reset();
  auto splits = x->Split(4, /*dim=*/1);
  ASSERT_EQ(splits.size(), 2u);
  EXPECT_EQ(splits[0]->Dims(), (std::vector<int64_t>{4, 4}));
  EXPECT_EQ(splits[1]->Dims(), (std::vector<int64_t>{4, 2}));
  if (!legacy) {
    EXPECT_EQ(core::StrideFeedback::Instance().GetStats().materialized_events,
              0u);
    EXPECT_TRUE(splits[0]->SharesStorage(*x));
    EXPECT_TRUE(splits[1]->SharesStorage(*x));
    EXPECT_EQ(splits[0]->StorageOffset(), 0);
    EXPECT_EQ(splits[1]->StorageOffset(), 4);
    EXPECT_EQ(splits[0]->Strides(), (std::vector<int64_t>{6, 1}));
    EXPECT_EQ(splits[1]->Strides(), (std::vector<int64_t>{6, 1}));
    EXPECT_FALSE(splits[0]->IsContiguous());
    EXPECT_FALSE(splits[1]->IsContiguous());
  }
  auto s0_vals = ReadFloatValues(splits[0]);
  auto s1_vals = ReadFloatValues(splits[1]);
  EXPECT_EQ(s0_vals, (std::vector<float>{0, 1, 2, 3, 6, 7, 8, 9, 12, 13, 14, 15,
                                         18, 19, 20, 21}));
  EXPECT_EQ(s1_vals, (std::vector<float>{4, 5, 10, 11, 16, 17, 22, 23}));

  // 2. Custom sections including a 0-sized section on negative dim (-1)
  core::StrideFeedback::Instance().Reset();
  auto sec_outs = x->Split(std::vector<int64_t>{2, 0, 1, 3}, /*dim=*/-1);
  ASSERT_EQ(sec_outs.size(), 4u);
  EXPECT_EQ(sec_outs[0]->Dims(), (std::vector<int64_t>{4, 2}));
  EXPECT_EQ(sec_outs[1]->Dims(), (std::vector<int64_t>{4, 0}));
  EXPECT_EQ(sec_outs[2]->Dims(), (std::vector<int64_t>{4, 1}));
  EXPECT_EQ(sec_outs[3]->Dims(), (std::vector<int64_t>{4, 3}));
  if (!legacy) {
    EXPECT_EQ(core::StrideFeedback::Instance().GetStats().materialized_events,
              0u);
    for (const auto &o : sec_outs) {
      EXPECT_TRUE(o->SharesStorage(*x));
    }
    EXPECT_EQ(sec_outs[0]->StorageOffset(), 0);
    EXPECT_EQ(sec_outs[2]->StorageOffset(), 2);
    EXPECT_EQ(sec_outs[3]->StorageOffset(), 3);
  }
  EXPECT_EQ(ReadFloatValues(sec_outs[0]),
            (std::vector<float>{0, 1, 6, 7, 12, 13, 18, 19}));
  EXPECT_TRUE(ReadFloatValues(sec_outs[1]).empty());
  EXPECT_EQ(ReadFloatValues(sec_outs[2]), (std::vector<float>{2, 8, 14, 20}));
  EXPECT_EQ(ReadFloatValues(sec_outs[3]),
            (std::vector<float>{3, 4, 5, 9, 10, 11, 15, 16, 17, 21, 22, 23}));

  // 3. Chunk PyTorch semantics: non-divisible returns FEWER than `chunks`
  //    5 elements split into 4 chunks -> split_size=2 -> [2, 2, 1] (3 outputs)
  auto v5 = MakeTensorFromFloat({5}, {10, 20, 30, 40, 50}, DataType::kFLOAT32,
                                device);
  auto c54 = v5->Chunk(4, 0);
  ASSERT_EQ(c54.size(), 3u);
  EXPECT_EQ(c54[0]->Dims(), (std::vector<int64_t>{2}));
  EXPECT_EQ(c54[1]->Dims(), (std::vector<int64_t>{2}));
  EXPECT_EQ(c54[2]->Dims(), (std::vector<int64_t>{1}));
  EXPECT_EQ(ReadFloatValues(c54[0]), (std::vector<float>{10, 20}));
  EXPECT_EQ(ReadFloatValues(c54[1]), (std::vector<float>{30, 40}));
  EXPECT_EQ(ReadFloatValues(c54[2]), (std::vector<float>{50}));

  //    2 elements split into 5 chunks -> split_size=1 -> [1, 1] (2 outputs)
  auto v2 = MakeTensorFromFloat({2}, {7, 9}, DataType::kFLOAT32, device);
  auto c25 = v2->Chunk(5, 0);
  ASSERT_EQ(c25.size(), 2u);
  EXPECT_EQ(ReadFloatValues(c25[0]), (std::vector<float>{7}));
  EXPECT_EQ(ReadFloatValues(c25[1]), (std::vector<float>{9}));

  // 4. Empty dimension semantics (matching PyTorch):
  //    empty(0, 3)->Split(2, 0) -> 1 empty view [0, 3]
  //    empty(0, 3)->Chunk(4, 0) -> 4 empty views [0, 3]
  auto emp = std::make_shared<Tensor>(std::vector<int64_t>{0, 3},
                                      DataType::kFLOAT32, device);
  auto emp_sp = emp->Split(2, 0);
  ASSERT_EQ(emp_sp.size(), 1u);
  EXPECT_EQ(emp_sp[0]->Dims(), (std::vector<int64_t>{0, 3}));
  auto emp_ck = emp->Chunk(4, 0);
  ASSERT_EQ(emp_ck.size(), 4u);
  for (const auto &o : emp_ck) {
    EXPECT_EQ(o->Dims(), (std::vector<int64_t>{0, 3}));
  }
}

TEST_P(TensorSplitChunkTest, NonContiguousOffsetInputAndLifetime) {
  const auto device = GetDevice();
  const bool legacy = core::ForceLegacyView();

  // Build [5, 6] -> slice rows [1:5] (offset=6) -> transpose -> [6, 4]
  // non-contiguous view, then Split & Chunk along dim 0 and dim 1.
  std::vector<float> vals(30);
  for (int i = 0; i < 30; ++i) {
    vals[i] = static_cast<float>(i);
  }

  std::shared_ptr<Tensor> kept_chunk;
  std::vector<float> expected_kept;
  {
    auto base = MakeTensorFromFloat({5, 6}, vals, DataType::kFLOAT32, device);
    auto sl = base->Slice(0, 1, 5, 1);  // [4, 6], offset=6
    auto tr = sl->Transpose(0, 1);      // [6, 4], strides={1, 6}, offset=6

    core::StrideFeedback::Instance().Reset();
    auto chunks = tr->Chunk(3, 0);  // 3 x [2, 4]
    ASSERT_EQ(chunks.size(), 3u);
    if (!legacy) {
      EXPECT_EQ(
          core::StrideFeedback::Instance().GetStats().materialized_events,
          0u);
      for (const auto &c : chunks) {
        EXPECT_TRUE(c->SharesStorage(*base));
        EXPECT_EQ(c->Strides(), (std::vector<int64_t>{1, 6}));
      }
      EXPECT_EQ(chunks[0]->StorageOffset(), 6);
      EXPECT_EQ(chunks[1]->StorageOffset(), 8);
      EXPECT_EQ(chunks[2]->StorageOffset(), 10);
    }
    // Keep only chunks[1] alive after destroying base, sl, tr, chunks[0],
    // chunks[2].
    kept_chunk = chunks[1];
    // rows 2,3 of tr -> cols 2,3 of sl (rows 1..4 of base)
    expected_kept = {8, 14, 20, 26, 9, 15, 21, 27};
  }
  // Parent and sibling chunks are now destroyed; kept_chunk must still hold
  // valid data via shared TensorBuffer.
  EXPECT_EQ(ReadFloatValues(kept_chunk), expected_kept);
}

TEST_P(TensorSplitChunkTest, MultiOutputAutogradAllPartialOrderMultiUseLifetime) {
  const auto device = GetDevice();

  std::vector<float> vals(12);
  for (int i = 0; i < 12; ++i) {
    vals[i] = static_cast<float>(i + 1) * 0.25f;
  }

  // Case A: All outputs participate in loss (custom sections [2, 1, 3])
  {
    auto x = MakeTensorFromFloat({2, 6}, vals, DataType::kFLOAT32, device,
                                 /*requires_grad=*/true);
    auto outs = x->Split(std::vector<int64_t>{2, 1, 3}, /*dim=*/1);
    auto l0 = outs[0]->Mul(2.0f)->Sum(1, false)->Sum(0, false);
    auto l1 = outs[1]->Mul(-3.0f)->Sum(1, false)->Sum(0, false);
    auto l2 = outs[2]->Mul(5.0f)->Sum(1, false)->Sum(0, false);
    auto loss = l0->Add(l1)->Add(l2);
    loss->Backward();
    ASSERT_NE(x->grad(), nullptr);
    auto g = ReadFloatValues(x->grad());
    std::vector<float> expected = {2, 2, -3, 5, 5, 5, 2, 2, -3, 5, 5, 5};
    ASSERT_EQ(g.size(), expected.size());
    for (size_t i = 0; i < g.size(); ++i) {
      EXPECT_NEAR(g[i], expected[i], 1e-5f);
    }
  }

  // Case B: Only a subset of outputs participate (outs[1] unused -> grad=0)
  //         + reverse order consumption (outs[2] before outs[0])
  //         + early destruction of unused output outs[1]
  {
    auto x = MakeTensorFromFloat({2, 6}, vals, DataType::kFLOAT32, device,
                                 /*requires_grad=*/true);
    auto outs = x->Chunk(3, /*dim=*/1);  // 3 x [2, 2]
    outs[1].reset();                     // destroy unused output early
    auto l2 = outs[2]->Mul(7.0f)->Sum(1, false)->Sum(0, false);
    auto l0 = outs[0]->Mul(1.5f)->Sum(1, false)->Sum(0, false);
    auto loss = l2->Add(l0);
    loss->Backward();
    ASSERT_NE(x->grad(), nullptr);
    auto g = ReadFloatValues(x->grad());
    std::vector<float> expected = {1.5f, 1.5f, 0.f, 0.f, 7.f, 7.f,
                                   1.5f, 1.5f, 0.f, 0.f, 7.f, 7.f};
    ASSERT_EQ(g.size(), expected.size());
    for (size_t i = 0; i < g.size(); ++i) {
      EXPECT_NEAR(g[i], expected[i], 1e-5f);
    }
  }

  // Case C: Same output used MULTIPLE times + custom 0-sized section
  {
    auto x = MakeTensorFromFloat({2, 6}, vals, DataType::kFLOAT32, device,
                                 /*requires_grad=*/true);
    auto outs = x->Split(std::vector<int64_t>{2, 0, 4}, /*dim=*/1);
    auto a = outs[0]->Mul(2.0f)->Sum(1, false)->Sum(0, false);
    auto b = outs[0]->Mul(3.5f)->Sum(1, false)->Sum(0, false);
    auto c = outs[2]->Mul(-1.0f)->Sum(1, false)->Sum(0, false);
    auto loss = a->Add(b)->Add(c);
    loss->Backward();
    ASSERT_NE(x->grad(), nullptr);
    auto g = ReadFloatValues(x->grad());
    std::vector<float> expected = {5.5f, 5.5f, -1.f, -1.f, -1.f, -1.f,
                                   5.5f, 5.5f, -1.f, -1.f, -1.f, -1.f};
    ASSERT_EQ(g.size(), expected.size());
    for (size_t i = 0; i < g.size(); ++i) {
      EXPECT_NEAR(g[i], expected[i], 1e-5f);
    }
  }

  // Case D: BF16 Split + Partial Backward + Direct Root Backward
  // On CUDA test full Mul/Sum/Add BF16 graph; on CPU test direct root
  // Backward (CPU AccumulateGrad/Add kernels are FP32-only in upstream).
  {
    auto x = MakeTensorFromFloat({2, 6}, vals, DataType::kBFLOAT16, device,
                                 /*requires_grad=*/true);
    auto outs = x->Split(std::vector<int64_t>{2, 4}, /*dim=*/1);
    if (device.type() != Device::DeviceType::kCPU) {
      auto l0 = outs[0]->Mul(2.0f)->Sum(1, false)->Sum(0, false);
      auto l1 = outs[1]->Mul(4.0f)->Sum(1, false)->Sum(0, false);
      auto loss = l0->Add(l1);
      loss->Backward();
      auto g = ReadFloatValues(x->grad());
      std::vector<float> expected = {2, 2, 4, 4, 4, 4, 2, 2, 4, 4, 4, 4};
      for (size_t i = 0; i < g.size(); ++i) {
        EXPECT_NEAR(g[i], expected[i], 1e-2f);
      }
    } else {
      // Partial direct backward on outs[1] only (outs[0] stays nullptr -> 0)
      auto go1 =
          MakeTensorFromFloat({2, 4}, std::vector<float>(8, 3.0f),
                              DataType::kBFLOAT16, device);
      outs[1]->Backward(go1);
      auto g = ReadFloatValues(x->grad());
      std::vector<float> expected = {0, 0, 3, 3, 3, 3, 0, 0, 3, 3, 3, 3};
      for (size_t i = 0; i < g.size(); ++i) {
        EXPECT_NEAR(g[i], expected[i], 1e-2f);
      }
    }
  }

  // Case E: Non-contiguous (transposed) input Split + Backward
  {
    auto x = MakeTensorFromFloat({6, 2}, vals, DataType::kFLOAT32, device,
                                 /*requires_grad=*/true);
    auto xt = x->Transpose(0, 1);  // [2, 6]
    auto outs = xt->Split(3, /*dim=*/1);  // 2 x [2, 3]
    auto l0 = outs[0]->Mul(2.0f)->Sum(1, false)->Sum(0, false);
    auto l1 = outs[1]->Mul(5.0f)->Sum(1, false)->Sum(0, false);
    l0->Add(l1)->Backward();
    auto g = ReadFloatValues(x->grad());
    // Rows 0..2 of x got grad 2.0, rows 3..5 got grad 5.0
    std::vector<float> expected = {2, 2, 2, 2, 2, 2, 5, 5, 5, 5, 5, 5};
    for (size_t i = 0; i < g.size(); ++i) {
      EXPECT_NEAR(g[i], expected[i], 1e-5f);
    }
  }
}

TEST_P(TensorSplitChunkTest, InvalidSplitChunkArgsRejected) {
  ONLY_CPU();
  auto x = MakeTensorFromFloat({4, 6}, std::vector<float>(24, 1.0f),
                               DataType::kFLOAT32, GetDevice());
  auto scalar = MakeTensorFromFloat({}, {1.0f}, DataType::kFLOAT32, GetDevice());

  EXPECT_DEATH(x->Split(0, 0), "");
  EXPECT_DEATH(x->Split(-2, 0), "");
  EXPECT_DEATH(x->Split(2, 5), "");
  EXPECT_DEATH(x->Split(2, -3), "");
  EXPECT_DEATH(x->Split(std::vector<int64_t>{2, 3}, 1), "");  // sum 5 != 6
  EXPECT_DEATH(x->Split(std::vector<int64_t>{-1, 7}, 1), "");
  EXPECT_DEATH(x->Chunk(0, 0), "");
  EXPECT_DEATH(x->Chunk(-1, 0), "");
  EXPECT_DEATH(scalar->Split(1, 0), "");
  EXPECT_DEATH(scalar->Chunk(1, 0), "");
}

INFINI_TRAIN_REGISTER_TEST(TensorSplitChunkTest);

}  // namespace infini_train::test
