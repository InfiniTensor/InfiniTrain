#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/modules/conv2d.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;
namespace {
struct Case {
  const char *name;
  int64_t c, o, k, stride, pad, groups;
  bool bias;
};

std::vector<float> Read(std::ifstream &stream, size_t n) {
  std::vector<float> values(n);
  stream.read(reinterpret_cast<char *>(values.data()), n * sizeof(float));
  EXPECT_TRUE(stream.good());
  return values;
}
}  // namespace

class Conv2dTest : public test::InfiniTrainTest {};

TEST_P(Conv2dTest, MatchesTorchForwardAndAllGradients) {
  for (Case cfg : {Case{"standard", 2, 4, 3, 1, 1, 1, true},
                   Case{"grouped", 4, 6, 3, 2, 1, 2, true},
                   Case{"depthwise", 3, 6, 3, 2, 0, 3, false},
                   Case{"pointwise", 3, 2, 1, 1, 0, 1, false}}) {
    SCOPED_TRACE(cfg.name);
    const auto root = std::filesystem::path(__FILE__)
                          .parent_path()
                          .parent_path()
                          .parent_path();
    std::ifstream stream(root / "example/cifar10/weights" /
                             (std::string("conv_") + cfg.name + ".bin"),
                         std::ios::binary);
    ASSERT_TRUE(stream.is_open());
    auto layer =
        std::make_shared<nn::Conv2d>(cfg.c, cfg.o, cfg.k, cfg.stride, cfg.pad,
                                     cfg.groups, cfg.bias, GetDevice());
    std::vector<int64_t> dims{2, cfg.c, 4, 5};
    auto read_tensor = [&](const std::vector<int64_t> &shape, size_t n) {
      auto host = Read(stream, n);
      return std::make_shared<Tensor>(host.data(), shape, DataType::kFLOAT32,
                                      GetDevice());
    };
    auto x = read_tensor(dims, 40 * cfg.c)->RequiresGrad();
    auto w = layer->parameter("weight");
    w->CopyFrom(read_tensor(w->Dims(), w->NumElements()));
    if (cfg.bias) {
      auto b = layer->parameter("bias");
      b->CopyFrom(read_tensor(b->Dims(), b->NumElements()));
    }
    const int64_t oh = (4 + 2 * cfg.pad - cfg.k) / cfg.stride + 1,
                  ow = (5 + 2 * cfg.pad - cfg.k) / cfg.stride + 1;
    auto y = (*layer)({x}).at(0);
    ASSERT_EQ(y->Dims(), (std::vector<int64_t>{2, cfg.o, oh, ow}));
    auto dy = read_tensor(y->Dims(), y->NumElements());
    test::ExpectTensorNear(y, Read(stream, y->NumElements()), 0.0f);
    y->Backward(dy);
    test::ExpectTensorNear(x->grad(), Read(stream, x->NumElements()), 0.0f);
    test::ExpectTensorNear(w->grad(), Read(stream, w->NumElements()), 0.0f);
    if (cfg.bias)
      test::ExpectTensorNear(layer->parameter("bias")->grad(),
                             Read(stream, cfg.o), 0.0f);
    EXPECT_EQ(stream.peek(), std::ifstream::traits_type::eof());
  }
}
INFINI_TRAIN_REGISTER_TEST(Conv2dTest);
