#include <stdint.h>

#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
class Device;
}

using namespace infini_train;

// 本文件的期望值全部由 PyTorch 2.3.1（CPU）生成，作为独立于本仓库实现的
// 数值基准，专门覆盖"视图 + 非连续算子"：
//   torch.matmul(a.transpose(1, 2), b.transpose(1, 2))
//   torch.matmul(x.permute(0, 2, 1, 3), y.permute(0, 2, 1, 3).transpose(2, 3))
//   u[:, 0::2] * torch.tensor([[2., 3.]])
// 输入统一取 arange，故期望值均为整数、可逐值精确比较。
namespace {

class TorchReferenceTest : public infini_train::test::InfiniTrainTest {};

std::shared_ptr<Tensor> Arange(const std::vector<int64_t> &dims,
                               const Device &device) {
  int64_t num_elements = 1;
  for (const auto dim : dims) {
    num_elements *= dim;
  }
  std::vector<float> data(num_elements);
  for (int64_t i = 0; i < num_elements; ++i) {
    data[i] = static_cast<float>(i);
  }
  return std::make_shared<Tensor>(data.data(), dims, DataType::kFLOAT32,
                                  device);
}

// 两个操作数都是转置视图：cuBLAS 侧应直接用 leading dimension 读取，
// 等价于 torch.matmul(a.transpose(1, 2), b.transpose(1, 2))。
TEST_P(TorchReferenceTest, MatmulWithTwoTransposedViews) {
  const auto device = GetDevice();
  auto a = Arange({2, 3, 4}, device)->Transpose(1, 2);  // [2, 4, 3]
  auto b = Arange({2, 5, 3}, device)->Transpose(1, 2);  // [2, 3, 5]
  ASSERT_FALSE(a->IsContiguous());
  ASSERT_FALSE(b->IsContiguous());

  auto matmul_fn = std::make_shared<autograd::Matmul>();
  auto result = matmul_fn->Apply({a, b});

  ASSERT_EQ(result.size(), 1u);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{2, 4, 5}));
  infini_train::test::ExpectTensorFloatEqual(
      result[0],
      std::vector<float>{20.0f,   56.0f,   92.0f,   128.0f,  164.0f,  23.0f,
                         68.0f,   113.0f,  158.0f,  203.0f,  26.0f,   80.0f,
                         134.0f,  188.0f,  242.0f,  29.0f,   92.0f,   155.0f,
                         218.0f,  281.0f,  776.0f,  920.0f,  1064.0f, 1208.0f,
                         1352.0f, 824.0f,  977.0f,  1130.0f, 1283.0f, 1436.0f,
                         872.0f,  1034.0f, 1196.0f, 1358.0f, 1520.0f, 920.0f,
                         1091.0f, 1262.0f, 1433.0f, 1604.0f});
}

// head 维交错在存储里的 batch 布局（[B, S, H, D] 存储 / [B, H, S, D] 视图）：
// cuBLAS 的 strided-batched 无法一次覆盖，需按外层 batch 循环，
// 等价于 torch.matmul(x.permute(0, 2, 1, 3), y.permute(0, 2, 1, 3).transpose(2,
// 3))。
TEST_P(TorchReferenceTest, MatmulWithHeadInterleavedBatch) {
  const auto device = GetDevice();
  auto x = Arange({2, 3, 2, 4}, device)->Permute({0, 2, 1, 3});  // [2, 2, 3, 4]
  auto y = Arange({2, 3, 2, 4}, device)
               ->Permute({0, 2, 1, 3})
               ->Transpose(2, 3);  // [2, 2, 4, 3]
  ASSERT_FALSE(x->IsContiguous());
  ASSERT_FALSE(y->IsContiguous());

  auto matmul_fn = std::make_shared<autograd::Matmul>();
  auto result = matmul_fn->Apply({x, y});

  ASSERT_EQ(result.size(), 1u);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{2, 2, 3, 3}));
  infini_train::test::ExpectTensorFloatEqual(
      result[0],
      std::vector<float>{14.0f,   62.0f,   110.0f,  62.0f,   366.0f,  670.0f,
                         110.0f,  670.0f,  1230.0f, 126.0f,  302.0f,  478.0f,
                         302.0f,  734.0f,  1166.0f, 478.0f,  1166.0f, 1854.0f,
                         2606.0f, 3422.0f, 4238.0f, 3422.0f, 4494.0f, 5566.0f,
                         4238.0f, 5566.0f, 6894.0f, 3486.0f, 4430.0f, 5374.0f,
                         4430.0f, 5630.0f, 6830.0f, 5374.0f, 6830.0f, 8286.0f});
}

// 跨步切片 + 广播的逐元素乘（RoPE 的 x[..., ::2] * cos 场景），
// 等价于 torch: u[:, 0::2] * torch.tensor([[2., 3.]])。
TEST_P(TorchReferenceTest, ElementwiseMulStridedBroadcast) {
  const auto device = GetDevice();
  auto u = Arange({2, 4}, device)->Slice(1, 0, 4, 2);  // [2, 2]，跨步 2
  ASSERT_FALSE(u->IsContiguous());
  std::vector<float> v_data = {2.0f, 3.0f};
  auto v = std::make_shared<Tensor>(v_data.data(), std::vector<int64_t>{1, 2},
                                    DataType::kFLOAT32, device);

  auto mul_fn = std::make_shared<autograd::Mul>();
  auto result = mul_fn->Apply({u, v});

  ASSERT_EQ(result.size(), 1u);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{2, 2}));
  infini_train::test::ExpectTensorFloatEqual(
      result[0], std::vector<float>{0.0f, 6.0f, 8.0f, 18.0f});
}

INFINI_TRAIN_REGISTER_TEST(TorchReferenceTest);

}  // namespace
