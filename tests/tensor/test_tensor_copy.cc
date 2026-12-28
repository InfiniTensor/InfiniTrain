#include <stddef.h>
#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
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

TEST_P(TensorCopyTest, CopyStridedNDNonAdjacentTransposeIntoSlice) {
  auto to_f32_vec = [&](const std::shared_ptr<Tensor> &t) {
    auto f = std::make_shared<Tensor>(t->Contiguous()->To(DataType::kFLOAT32));
    auto cpu = f->To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    const auto *p = static_cast<const float *>(cpu.DataPtr());
    return std::vector<float>(p, p + cpu.NumElements());
  };

  struct Case {
    int64_t B;
    int64_t T;
    int64_t H;
    int64_t D;
  };
  for (const auto &c : std::vector<Case>{{2, 64, 3, 64}, {2, 37, 3, 35}}) {
    const size_t n = static_cast<size_t>(c.B * c.H * c.D * c.T);
    std::vector<float> vals(n);
    for (size_t i = 0; i < n; ++i) {
      vals[i] =
          static_cast<float>(static_cast<int>((i * 29) % 101) - 50) * 0.25f;
    }
    auto src_base = std::make_shared<Tensor>(
        vals.data(), std::vector<int64_t>{c.B, c.H, c.D, c.T},
        DataType::kFLOAT32, GetDevice());
    // src view: (B, T, H, D) with stride-1 on dim 1 (T), mirroring dk.
    auto src_view = src_base->Transpose(-2, -1)->Transpose(1, 2);

    std::vector<DataType> dtypes = {DataType::kFLOAT32, DataType::kINT8,
                                    DataType::kFLOAT64};
    if (GetDevice().IsCUDA()) {
      dtypes.push_back(DataType::kBFLOAT16);
    }
    for (DataType dt : dtypes) {
      auto src_dt = (dt == DataType::kFLOAT32)
                        ? src_view
                        : std::make_shared<Tensor>(src_base->To(dt))
                              ->Transpose(-2, -1)
                              ->Transpose(1, 2);
      // dst is the middle chunk of a (B, T, 3, H, D) buffer (stride-1 on D).
      auto qkv = std::make_shared<Tensor>(
          std::vector<int64_t>{c.B, c.T, 3 * c.H * c.D}, dt, GetDevice());
      qkv->Fill(0);
      auto dst_slice =
          qkv->Slice({0, 0, c.H * c.D}, {c.B, c.T, 2 * c.H * c.D}, {1, 1, 1})
              ->View({c.B, c.T, c.H, c.D});
      dst_slice->CopyFrom(src_dt);

      // Verify on CPU reference by computing expected layout.
      auto base_cpu = std::make_shared<Tensor>(
          src_dt->Contiguous()->To(DataType::kFLOAT32));
      std::vector<float> ref(n);
      auto q_cpu = std::make_shared<Tensor>(src_base->To(dt))
                       ->To(DataType::kFLOAT32)
                       .To(Device());
      core::GetDeviceGuardImpl(GetDevice().type())
          ->SynchronizeDevice(GetDevice());
      const auto *qp = static_cast<const float *>(q_cpu.DataPtr());
      for (int64_t b = 0; b < c.B; ++b) {
        for (int64_t t = 0; t < c.T; ++t) {
          for (int64_t h = 0; h < c.H; ++h) {
            for (int64_t d = 0; d < c.D; ++d) {
              const int64_t s_idx = ((b * c.H + h) * c.D + d) * c.T + t;
              const int64_t d_idx = ((b * c.T + t) * c.H + h) * c.D + d;
              ref[static_cast<size_t>(d_idx)] = qp[s_idx];
            }
          }
        }
      }
      test::ExpectTensorNear(
          std::make_shared<Tensor>(
              dst_slice->Contiguous()->To(DataType::kFLOAT32)),
          ref, 1e-5f);
      test::ExpectTensorNear(base_cpu, ref, 1e-5f);
    }
  }

  // CastStridedTranspose (f32 -> bf16/f16) on full-tile, odd-even, partial
  // tile.
  if (GetDevice().IsCUDA()) {
    for (const auto &rc : std::vector<std::pair<int64_t, int64_t>>{
             {64, 64}, {64, 34}, {37, 35}}) {
      const int64_t B = 2;
      const int64_t R = rc.first;
      const int64_t C = rc.second;
      std::vector<float> vals(static_cast<size_t>(B * C * R));
      for (size_t i = 0; i < vals.size(); ++i) {
        vals[i] =
            static_cast<float>(static_cast<int>((i * 17) % 37) - 18) * 0.125f;
      }
      auto src =
          std::make_shared<Tensor>(vals.data(), std::vector<int64_t>{B, C, R},
                                   DataType::kFLOAT32, GetDevice());
      auto src_t = src->Transpose(1, 2);  // (B, R, C) with stride[-2] == 1
      for (DataType dt : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
        auto out = std::make_shared<Tensor>(src_t->To(dt));
        auto ref = std::make_shared<Tensor>(src->To(dt))
                       ->Transpose(1, 2)
                       ->Contiguous();
        test::ExpectTensorNear(
            std::make_shared<Tensor>(out->To(DataType::kFLOAT32)),
            to_f32_vec(ref), 0.0f);
      }
    }
  }
}

INFINI_TRAIN_REGISTER_TEST(TensorCopyTest);
