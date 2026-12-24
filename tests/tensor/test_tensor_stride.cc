#include <stddef.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace {

using namespace infini_train;

std::vector<float> ReadFloatTensor(const Tensor &tensor) {
  Tensor cpu_copy(tensor.Dims(), DataType::kFLOAT32, Device());
  cpu_copy.CopyFrom(tensor);
  const float *ptr = static_cast<const float *>(cpu_copy.DataPtr());
  return std::vector<float>(ptr, ptr + cpu_copy.NumElements());
}

class TensorStrideTest : public infini_train::test::InfiniTrainTest {};

TEST_P(TensorStrideTest, DefaultStridesAndStorageOffset) {
  auto t = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 4},
                                    DataType::kFLOAT32, GetDevice());
  EXPECT_EQ(t->Strides(), (std::vector<int64_t>{12, 4, 1}));
  EXPECT_EQ(t->StorageOffset(), 0);
  EXPECT_TRUE(t->IsContiguous());
  EXPECT_TRUE(t->SharesStorageWith(*t));
}

TEST_P(TensorStrideTest, LegacyByteOffsetViewAndSetData) {
  std::vector<float> host_data(12);
  for (size_t i = 0; i < host_data.size(); ++i) {
    host_data[i] = static_cast<float>(i);
  }
  auto base =
      std::make_shared<Tensor>(host_data.data(), std::vector<int64_t>{12},
                               DataType::kFLOAT32, GetDevice());
  auto view = std::make_shared<Tensor>(*base, 4 * sizeof(float),
                                       std::vector<int64_t>{2, 3});
  EXPECT_TRUE(view->SharesStorageWith(*base));
  EXPECT_EQ(view->StorageOffset(), 4);
  EXPECT_EQ(view->Strides(), (std::vector<int64_t>{3, 1}));
  EXPECT_TRUE(view->IsContiguous());
  EXPECT_EQ(ReadFloatTensor(*view),
            (std::vector<float>{4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f}));

  auto target_buf = std::make_shared<Tensor>(std::vector<int64_t>{12},
                                             DataType::kFLOAT32, GetDevice());
  target_buf->Fill(0.0f);
  view->SetData(*target_buf, 2 * sizeof(float), /*preserve_data=*/true);
  EXPECT_TRUE(view->SharesStorageWith(*target_buf));
  EXPECT_EQ(view->StorageOffset(), 2);
  EXPECT_EQ(ReadFloatTensor(*view),
            (std::vector<float>{4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f}));
}

TEST_P(TensorStrideTest, AsStridedAndDetachPreserveLayout) {
  std::vector<float> host_data(12);
  for (size_t i = 0; i < host_data.size(); ++i) {
    host_data[i] = static_cast<float>(i);
  }
  auto base =
      std::make_shared<Tensor>(host_data.data(), std::vector<int64_t>{3, 4},
                               DataType::kFLOAT32, GetDevice());

  // Transposed sub-window starting at element offset 1: shape (2, 3), strides
  // (1, 4).
  auto view = base->AsStrided({2, 3}, {1, 4}, 1);
  EXPECT_TRUE(view->SharesStorageWith(*base));
  EXPECT_EQ(view->StorageOffset(), 1);
  EXPECT_EQ(view->Strides(), (std::vector<int64_t>{1, 4}));
  EXPECT_FALSE(view->IsContiguous());

  auto detached = view->Detach();
  EXPECT_TRUE(detached->SharesStorageWith(*base));
  EXPECT_EQ(detached->StorageOffset(), 1);
  EXPECT_EQ(detached->Strides(), (std::vector<int64_t>{1, 4}));
  EXPECT_FALSE(detached->IsContiguous());

  Tensor same_dev = view->To(GetDevice());
  EXPECT_TRUE(same_dev.SharesStorageWith(*base));
  EXPECT_EQ(same_dev.StorageOffset(), 1);
  EXPECT_EQ(same_dev.Strides(), (std::vector<int64_t>{1, 4}));
  EXPECT_FALSE(same_dev.IsContiguous());
}

TEST_P(TensorStrideTest, ContiguousAndEnsureContiguous) {
  std::vector<float> host_data(12);
  for (size_t i = 0; i < host_data.size(); ++i) {
    host_data[i] = static_cast<float>(i);
  }
  auto base =
      std::make_shared<Tensor>(host_data.data(), std::vector<int64_t>{3, 4},
                               DataType::kFLOAT32, GetDevice());

  // Contiguous fast-path returns the exact same tensor.
  auto same = base->Contiguous();
  EXPECT_EQ(same.get(), base.get());

  // Transposed view: shape (4, 3), strides (1, 4).
  auto transposed = base->AsStrided({4, 3}, {1, 4}, 0);
  EXPECT_FALSE(transposed->IsContiguous());

  auto materialized = transposed->Contiguous();
  EXPECT_TRUE(materialized->IsContiguous());
  EXPECT_FALSE(materialized->SharesStorageWith(*base));
  EXPECT_EQ(materialized->Dims(), (std::vector<int64_t>{4, 3}));
  EXPECT_EQ(materialized->Strides(), (std::vector<int64_t>{3, 1}));
  EXPECT_EQ(ReadFloatTensor(*materialized),
            (std::vector<float>{0.0f, 4.0f, 8.0f, 1.0f, 5.0f, 9.0f, 2.0f, 6.0f,
                                10.0f, 3.0f, 7.0f, 11.0f}));

  // EnsureContiguous records feedback when enabled.
  auto &fb = StrideFeedback::Instance();
  const bool prev_enabled = fb.Enabled();
  fb.Reset();
  fb.SetEnabled(true);
  auto fallback = transposed->EnsureContiguous(
      "UnitTestOp", FallbackReason::kUnadaptedOp, "test fallback");
  const auto stats = fb.GetStats();
  fb.SetEnabled(prev_enabled);

  EXPECT_TRUE(fallback->IsContiguous());
  ASSERT_TRUE(stats.contains("UnitTestOp"));
  EXPECT_EQ(stats.at("UnitTestOp").fallback_copies, 1U);
  EXPECT_EQ(
      stats.at("UnitTestOp").reason_counts.at(FallbackReason::kUnadaptedOp),
      1U);
  EXPECT_EQ(ReadFloatTensor(*fallback), ReadFloatTensor(*materialized));
}

TEST_P(TensorStrideTest, CopyFromStridedSrcAndDst) {
  std::vector<float> host_data(12);
  for (size_t i = 0; i < host_data.size(); ++i) {
    host_data[i] = static_cast<float>(i + 1);
  }
  auto base =
      std::make_shared<Tensor>(host_data.data(), std::vector<int64_t>{3, 4},
                               DataType::kFLOAT32, GetDevice());

  // Column slice: shape (3, 2), strides (4, 2), offset 1 ->
  // [[2, 4], [6, 8], [10, 12]].
  auto strided_src = base->AsStrided({3, 2}, {4, 2}, 1);

  // 1. Contiguous dst <- strided src
  auto contig_dst = std::make_shared<Tensor>(std::vector<int64_t>{3, 2},
                                             DataType::kFLOAT32, GetDevice());
  contig_dst->CopyFrom(strided_src);
  EXPECT_EQ(ReadFloatTensor(*contig_dst),
            (std::vector<float>{2.0f, 4.0f, 6.0f, 8.0f, 10.0f, 12.0f}));

  // 2. Strided dst <- contiguous src (untouched storage elements stay 0)
  auto dst_base = std::make_shared<Tensor>(std::vector<int64_t>{3, 4},
                                           DataType::kFLOAT32, GetDevice());
  dst_base->Fill(0.0f);
  auto strided_dst = dst_base->AsStrided({3, 2}, {4, 1}, 1);
  strided_dst->CopyFrom(contig_dst);
  EXPECT_EQ(ReadFloatTensor(*dst_base),
            (std::vector<float>{0.0f, 2.0f, 4.0f, 0.0f, 0.0f, 6.0f, 8.0f, 0.0f,
                                0.0f, 10.0f, 12.0f, 0.0f}));
}

TEST_P(TensorStrideTest, ContiguousBackwardFlowsGradient) {
  std::vector<float> host_data{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  auto base =
      std::make_shared<Tensor>(host_data.data(), std::vector<int64_t>{2, 3},
                               DataType::kFLOAT32, GetDevice());
  auto view = base->AsStrided({3, 2}, {1, 3}, 0);
  view->RequiresGrad();

  auto contig = view->Contiguous();
  EXPECT_TRUE(contig->IsContiguous());

  std::vector<float> grad_vals{10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f};
  auto grad_out =
      std::make_shared<Tensor>(grad_vals.data(), std::vector<int64_t>{3, 2},
                               DataType::kFLOAT32, GetDevice());
  contig->Backward(grad_out);

  ASSERT_NE(view->grad(), nullptr);
  EXPECT_EQ(ReadFloatTensor(*view->grad()), grad_vals);
}

TEST_P(TensorStrideTest, Contiguous4DVectorizedAndUnalignedContigLast) {
  std::vector<float> host(2 * 3 * 4 * 8);
  for (size_t i = 0; i < host.size(); ++i) {
    host[i] = static_cast<float>(i) * 0.25f;
  }
  auto base =
      std::make_shared<Tensor>(host.data(), std::vector<int64_t>{2, 3, 4, 8},
                               DataType::kFLOAT32, GetDevice());
  auto transposed = base->AsStrided({2, 4, 3, 8}, {96, 8, 32, 1}, 0);
  EXPECT_FALSE(transposed->IsContiguous());
  auto contig = transposed->Contiguous();
  EXPECT_TRUE(contig->IsContiguous());
  const auto got = ReadFloatTensor(*contig);
  ASSERT_EQ(got.size(), host.size());
  for (int64_t b = 0; b < 2; ++b) {
    for (int64_t t = 0; t < 4; ++t) {
      for (int64_t h = 0; h < 3; ++h) {
        for (int64_t d = 0; d < 8; ++d) {
          const size_t dst_idx =
              static_cast<size_t>(((b * 4 + t) * 3 + h) * 8 + d);
          const size_t src_idx =
              static_cast<size_t>(((b * 3 + h) * 4 + t) * 8 + d);
          EXPECT_FLOAT_EQ(got[dst_idx], host[src_idx]);
        }
      }
    }
  }

  std::vector<float> host2(2 * 3 * 4 * 5);
  for (size_t i = 0; i < host2.size(); ++i) {
    host2[i] = static_cast<float>(i);
  }
  auto base2 =
      std::make_shared<Tensor>(host2.data(), std::vector<int64_t>{2, 3, 4, 5},
                               DataType::kFLOAT32, GetDevice());
  auto transposed2 = base2->AsStrided({2, 4, 3, 5}, {60, 5, 20, 1}, 0);
  auto contig2 = transposed2->Contiguous();
  const auto got2 = ReadFloatTensor(*contig2);
  ASSERT_EQ(got2.size(), host2.size());
  for (int64_t b = 0; b < 2; ++b) {
    for (int64_t t = 0; t < 4; ++t) {
      for (int64_t h = 0; h < 3; ++h) {
        for (int64_t d = 0; d < 5; ++d) {
          const size_t dst_idx =
              static_cast<size_t>(((b * 4 + t) * 3 + h) * 5 + d);
          const size_t src_idx =
              static_cast<size_t>(((b * 3 + h) * 4 + t) * 5 + d);
          EXPECT_FLOAT_EQ(got2[dst_idx], host2[src_idx]);
        }
      }
    }
  }
}

TEST_P(TensorStrideTest, ScalarEmptyAndInvalidViewGuards) {
  auto scalar = std::make_shared<Tensor>(std::vector<int64_t>{},
                                         DataType::kFLOAT32, GetDevice());
  scalar->Fill(3.5f);
  EXPECT_TRUE(scalar->IsContiguous());
  EXPECT_TRUE(scalar->Strides().empty());
  EXPECT_EQ(ReadFloatTensor(*scalar), (std::vector<float>{3.5f}));

  auto empty = std::make_shared<Tensor>(std::vector<int64_t>{2, 0, 4},
                                        DataType::kFLOAT32, GetDevice());
  EXPECT_TRUE(empty->IsContiguous());
  EXPECT_EQ(empty->NumElements(), 0U);
  EXPECT_EQ(empty->Contiguous().get(), empty.get());

  auto base = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice());
  EXPECT_DEATH((void)base->AsStrided({4}, {2}, 0), "exceeds underlying");

  auto broadcast_dst = base->AsStrided({2, 4}, {0, 1}, 0);
  auto src = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                      DataType::kFLOAT32, GetDevice());
  EXPECT_DEATH(broadcast_dst->CopyFrom(src), "internal memory overlap");
}

TEST_P(TensorStrideTest, ContiguousMiddleDimTileTransposeFp32AndBf16) {
  auto verify_transpose = [&](int64_t b_dim, int64_t h_dim, int64_t t_dim,
                              int64_t d_dim, DataType dtype) {
    const size_t numel = static_cast<size_t>(b_dim * h_dim * t_dim * d_dim);
    std::vector<float> host(numel);
    for (size_t i = 0; i < numel; ++i) {
      host[i] = static_cast<float>((i % 97) - 48) * 0.25f;
    }
    auto base_f32 = std::make_shared<Tensor>(
        host.data(), std::vector<int64_t>{b_dim, h_dim, t_dim, d_dim},
        DataType::kFLOAT32, GetDevice());
    auto base = dtype == DataType::kFLOAT32
                    ? base_f32
                    : std::make_shared<Tensor>(base_f32->To(dtype));
    const auto expected_src =
        dtype == DataType::kFLOAT32
            ? host
            : ReadFloatTensor(base->To(DataType::kFLOAT32));

    auto transposed =
        base->AsStrided({b_dim, t_dim, h_dim, d_dim},
                        {h_dim * t_dim * d_dim, d_dim, t_dim * d_dim, 1}, 0);
    EXPECT_FALSE(transposed->IsContiguous());

    auto contig = transposed->Contiguous();
    EXPECT_TRUE(contig->IsContiguous());
    EXPECT_EQ(contig->Dims(),
              (std::vector<int64_t>{b_dim, t_dim, h_dim, d_dim}));

    const auto got = dtype == DataType::kFLOAT32
                         ? ReadFloatTensor(*contig)
                         : ReadFloatTensor(contig->To(DataType::kFLOAT32));
    ASSERT_EQ(got.size(), numel);
    for (int64_t b = 0; b < b_dim; ++b) {
      for (int64_t t = 0; t < t_dim; ++t) {
        for (int64_t h = 0; h < h_dim; ++h) {
          for (int64_t d = 0; d < d_dim; ++d) {
            const size_t dst_idx =
                static_cast<size_t>(((b * t_dim + t) * h_dim + h) * d_dim + d);
            const size_t src_idx =
                static_cast<size_t>(((b * h_dim + h) * t_dim + t) * d_dim + d);
            EXPECT_FLOAT_EQ(got[dst_idx], expected_src[src_idx]);
          }
        }
      }
    }
  };

  // Multi-tile aligned FP32 (mirrors v ViewBackward).
  verify_transpose(2, 8, 16, 64, DataType::kFLOAT32);
  // Non-multiple-of-8 M/N tile boundary tails.
  verify_transpose(2, 11, 13, 16, DataType::kFLOAT32);
  // BF16 Attention output shape (mirrors y->Transpose(1, 2)->Contiguous()).
  verify_transpose(2, 16, 12, 64, DataType::kBFLOAT16);
}

TEST_P(TensorStrideTest, CopyFromSelfOverlapAndCrossDevice) {
  // 1. Self-copy is a safe no-op.
  std::vector<float> base_vals{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  auto self =
      std::make_shared<Tensor>(base_vals.data(), std::vector<int64_t>{6},
                               DataType::kFLOAT32, GetDevice());
  self->CopyFrom(self);
  EXPECT_EQ(ReadFloatTensor(*self), base_vals);

  // 2. Overlapping contiguous slices (forward shift: dst=[1..5), src=[0..4)).
  auto dst_fwd = self->AsStrided({4}, {1}, 1);
  auto src_fwd = self->AsStrided({4}, {1}, 0);
  dst_fwd->CopyFrom(src_fwd);
  EXPECT_EQ(ReadFloatTensor(*self),
            (std::vector<float>{1.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f}));

  // 3. Overlapping non-contiguous in-place transpose on a square 4x4 tensor.
  std::vector<float> mat_vals(16);
  for (size_t i = 0; i < 16; ++i) {
    mat_vals[i] = static_cast<float>(i);
  }
  auto mat =
      std::make_shared<Tensor>(mat_vals.data(), std::vector<int64_t>{4, 4},
                               DataType::kFLOAT32, GetDevice());
  auto mat_t = mat->AsStrided({4, 4}, {1, 4}, 0);
  mat->CopyFrom(mat_t);
  std::vector<float> expected_t(16);
  for (size_t r = 0; r < 4; ++r) {
    for (size_t c = 0; c < 4; ++c) {
      expected_t[r * 4 + c] = mat_vals[c * 4 + r];
    }
  }
  EXPECT_EQ(ReadFloatTensor(*mat), expected_t);

  // 4. Cross-device copy with non-contiguous src/dst (CPU <-> GetDevice()).
  if (GetDevice().type() != Device::DeviceType::kCPU) {
    auto cpu_mat =
        std::make_shared<Tensor>(mat_vals.data(), std::vector<int64_t>{4, 4},
                                 DataType::kFLOAT32, Device());
    auto cpu_t = cpu_mat->AsStrided({4, 4}, {1, 4}, 0);
    auto dev_dst = std::make_shared<Tensor>(std::vector<int64_t>{4, 4},
                                            DataType::kFLOAT32, GetDevice());
    dev_dst->CopyFrom(cpu_t);
    EXPECT_EQ(ReadFloatTensor(*dev_dst), expected_t);

    auto dev_t = dev_dst->AsStrided({4, 4}, {1, 4}, 0);
    auto cpu_dst = std::make_shared<Tensor>(std::vector<int64_t>{4, 4},
                                            DataType::kFLOAT32, Device());
    cpu_dst->CopyFrom(dev_t);
    EXPECT_EQ(ReadFloatTensor(*cpu_dst), mat_vals);
  }
}

INFINI_TRAIN_REGISTER_TEST(TensorStrideTest);

}  // namespace
