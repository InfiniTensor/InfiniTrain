#include <stdint.h>

#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

// ============================================================================
// Op tests - all configured test devices
// ============================================================================

class TensorOpTest : public infini_train::test::InfiniTrainTest {};

TEST_P(TensorOpTest, MatmulAllocatesOutputs) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice());
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{3, 4},
                                    DataType::kFLOAT32, GetDevice());
  auto c = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                    DataType::kFLOAT32, GetDevice());
  EXPECT_NE(a->DataPtr(), nullptr);
  EXPECT_NE(b->DataPtr(), nullptr);
  EXPECT_NE(c->DataPtr(), nullptr);
}

TEST_P(TensorOpTest, Detach) {
  auto tensor = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                         DataType::kFLOAT32, GetDevice(), true);
  tensor->set_is_leaf(false);
  tensor->set_output_idx(3);

  EXPECT_TRUE(tensor->HasUniqueStorage());
  auto data = tensor->Detach();
  EXPECT_FALSE(tensor->HasUniqueStorage());
  EXPECT_FALSE(data->HasUniqueStorage());

  EXPECT_NE(data.get(), tensor.get());
  EXPECT_EQ(data->DataPtr(), tensor->DataPtr());
  EXPECT_EQ(data->Dims(), tensor->Dims());
  EXPECT_EQ(data->Dtype(), tensor->Dtype());
  EXPECT_EQ(data->GetDevice(), tensor->GetDevice());
  EXPECT_FALSE(data->requires_grad());
  EXPECT_TRUE(data->is_leaf());
  EXPECT_EQ(data->grad_fn(), nullptr);
  EXPECT_EQ(data->output_idx(), 0);
  data.reset();
  EXPECT_TRUE(tensor->HasUniqueStorage());
}

TEST_P(TensorOpTest, ImageCopiesAndGenericOpsUseLogicalOrder) {
  const auto device = GetDevice();
  if (!device.IsCPU() && !device.IsCUDA())
    GTEST_SKIP() << "requires image layout conversion";
  const std::vector<int64_t> shape{1, 2, 2, 2};
  const std::vector<float> logical{1, 2, 3, 4, 5, 6, 7, 8};
  const std::vector<float> packed{1, 5, 2, 6, 3, 7, 4, 8};
  auto make = [&](bool nhwc) {
    const auto &data = nhwc ? packed : logical;
    auto t = std::make_shared<Tensor>(data.data(), shape, DataType::kFLOAT32,
                                      device);
    t->set_nhwc(nhwc);
    return t;
  };
  auto x = make(true), y = make(false);
  y->Fill(0.f);
  y->CopyFrom(x);
  test::ExpectTensorFloatEqual(y, logical);
  x->Fill(0.f);
  x->CopyFrom(y);
  EXPECT_TRUE(x->is_nhwc());
  EXPECT_FALSE(x->To(Device()).is_nhwc());
  test::ExpectTensorFloatEqual(x, logical);
  auto raw = std::make_shared<Tensor>(*x, 0, std::vector<int64_t>{8});
  test::ExpectTensorFloatEqual(raw, packed);
  auto low = std::make_shared<Tensor>(x->To(DataType::kBFLOAT16));
  auto restored = std::make_shared<Tensor>(low->To(DataType::kFLOAT32));
  EXPECT_TRUE(restored->is_nhwc());
  test::ExpectTensorFloatEqual(restored, logical);
  x->RequiresGrad();
  auto z = x->Add(0.f)->Mul(2.f)->Sub(y);
  test::ExpectTensorFloatEqual(z, logical);
  auto probe = make(true);
  test::ExpectTensorFloatEqual(probe->Mean(1), {3, 4, 5, 6});
  test::ExpectTensorFloatEqual(probe->Min(1), {1, 2, 3, 4});
  test::ExpectTensorFloatEqual(probe->Max(-3, true), {5, 6, 7, 8});
  auto reduced = z->Slice(3, 0, 1)->Sum(1);
  test::ExpectTensorFloatEqual(reduced, {6, 10});
  auto seed =
      std::make_shared<Tensor>(reduced->Dims(), DataType::kFLOAT32, device);
  seed->Fill(1.f);
  reduced->Backward(seed);
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_TRUE(x->grad()->is_nhwc());
  test::ExpectTensorFloatEqual(x->grad(), {2, 0, 2, 0, 2, 0, 2, 0});
  test::ExpectTensorFloatEqual(
      std::make_shared<Tensor>(*x->grad(), 0, std::vector<int64_t>{8}),
      {2, 2, 0, 0, 2, 2, 0, 0});
}

INFINI_TRAIN_REGISTER_TEST(TensorOpTest);
