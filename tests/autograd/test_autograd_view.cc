#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/accumulate.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/function_hook.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/loss.h"
#include "infini_train/include/autograd/reduction.h"
#include "infini_train/include/autograd/sparse.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/reduction_shape.h"
#include "tests/common/test_utils.h"
#include "tests/tensor/data/view_reference.h"

namespace infini_train::test {
namespace {
using Shape = std::vector<int64_t>;
using Ptr = std::shared_ptr<Tensor>;
namespace ref = view_reference;
class AutogradViewTest : public InfiniTrainTest {};

Ptr Parameter(Device device) {
  auto value = std::make_shared<Tensor>(ref::source.data(), Shape{2, 3, 4},
                                        DataType::kFLOAT32, device);
  value->set_requires_grad(true);
  return value;
}

bool HasStridedCopyInto(Device device) {
  return Dispatcher::Instance().HasKernel({device.type(), "StridedCopyInto"});
}

void Check(const Ptr& tensor, const std::vector<float>& reference) {
  ASSERT_NE(tensor, nullptr);
  auto packed = tensor->Detach()->Contiguous();
  ASSERT_EQ(packed->NumElements(), reference.size());
  auto host = packed->To(Device());
  auto* values = static_cast<const float*>(host.DataPtr());
  for (size_t index = 0; index < reference.size(); ++index)
    EXPECT_NEAR(values[index], reference[index],
                1e-6f + 1e-5f * std::abs(reference[index]))
        << index;
}

Ptr Weighted(const Ptr& tensor, const std::vector<float>& reference,
             const std::vector<float>& weights) {
  Check(tensor, reference);
  auto weight = std::make_shared<Tensor>(
      weights.data(), tensor->Dims(), DataType::kFLOAT32, tensor->GetDevice());
  return tensor->Mul(weight)->Flatten()->Sum(0);
}

void CheckDenseReference(const Ptr& actual, const Ptr& dense) {
  ASSERT_EQ(actual->Dims(), dense->Dims());
  auto host = dense->To(Device());
  const auto* values = static_cast<const float*>(host.DataPtr());
  ExpectTensorFloatEqual(
      actual, std::vector<float>(values, values + host.NumElements()));
}

TEST_P(AutogradViewTest, StridedSumBackward) {
  auto input = Parameter(GetDevice())->AsStrided({2, 4, 3}, {12, 1, 4}, 0);
  input->set_requires_grad(true);
  auto dense = input->Contiguous();
  for (bool keep : {false, true}) {
    auto view_sum = std::make_shared<autograd::Sum>(-1, keep);
    auto dense_sum = std::make_shared<autograd::Sum>(-1, keep);
    auto output = view_sum->Apply({input}).front();
    dense_sum->Apply({dense});
    auto seed = std::make_shared<Tensor>(ref::source.data(), output->Dims(),
                                         DataType::kFLOAT32, GetDevice());
    auto grad = view_sum->Backward({seed}).front();
    EXPECT_EQ(grad->SharesStorage(*seed), input->UseViewPath());
    CheckDenseReference(grad, dense_sum->Backward({seed}).front());
  }
}

TEST_P(AutogradViewTest, CudaCrossEntropyLabels) {
  if (!GetDevice().IsCUDA()) GTEST_SKIP();
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  auto logits =
      std::make_shared<Tensor>(Shape{2, 3}, DataType::kFLOAT32, GetDevice());
  auto seed =
      std::make_shared<Tensor>(Shape{}, DataType::kFLOAT32, GetDevice());
  logits->Fill(0.0f);
  seed->Fill(1.0f);
  auto compute = [&](int64_t value, DataType dtype, bool backward) {
    Tensor storage({3}, dtype);
    auto populate = [&](auto* entries) {
      entries[0] = 0;
      entries[1] = 99;
      entries[2] = value;
    };
    if (dtype == DataType::kUINT8) {
      populate(static_cast<uint8_t*>(storage.DataPtr()));
    } else {
      populate(static_cast<int64_t*>(storage.DataPtr()));
    }
    auto labels = storage.To(GetDevice()).AsStrided({2}, {2}, 0);
    auto& dispatcher = Dispatcher::Instance();
    if (backward)
      return dispatcher.Call<Ptr>({GetDevice().type(), "CrossEntropyBackward"},
                                  logits, labels, seed);
    return dispatcher.Call<Ptr>({GetDevice().type(), "CrossEntropyForward"},
                                logits, labels);
  };
  for (bool backward : {false, true}) {
    EXPECT_DEATH(compute(-1, DataType::kINT64, backward), "label out of range");
    EXPECT_DEATH(compute(1LL << 32, DataType::kINT64, backward),
                 "label out of range");
    for (auto dtype : {DataType::kUINT8, DataType::kINT64}) {
      EXPECT_DEATH(compute(3, dtype, backward), "label out of range");
      auto valid = compute(2, dtype, backward);
      if (backward) {
        Check(valid, {-1.f / 3, 1.f / 6, 1.f / 6, 1.f / 6, 1.f / 6, -1.f / 3});
      } else {
        Check(valid, {std::log(3.f)});
      }
    }
  }
}

TEST_P(AutogradViewTest, StridedCrossEntropy) {
  auto input = Parameter(GetDevice())->AsStrided({2, 3, 3}, {12, 1, 4}, 1);
  input->set_requires_grad(true);
  const std::vector<int64_t> classes{0, 2, 1, 2, 0, 1};
  auto host = std::make_shared<Tensor>(Shape{6}, DataType::kINT64);
  std::copy(classes.begin(), classes.end(),
            static_cast<int64_t*>(host->DataPtr()));
  auto labels = std::make_shared<Tensor>(host->To(GetDevice()));
  auto view_ce = std::make_shared<autograd::CrossEntropy>();
  auto dense_ce = std::make_shared<autograd::CrossEntropy>();
  auto loss = view_ce->Apply({input, labels}).front();
  CheckDenseReference(loss,
                      dense_ce->Apply({input->Contiguous(), labels}).front());
  auto seed =
      std::make_shared<Tensor>(Shape{}, DataType::kFLOAT32, GetDevice());
  seed->Fill(0.75f);
  auto& feedback = StrideFeedback::Instance();
  const auto before = feedback.Copies();
  auto actual = view_ce->Backward({seed}).front();
  const bool cuda_view =
      GetDevice().type() == Device::DeviceType::kCUDA && input->UseViewPath();
  // A strided class axis is packed once; rows read in place otherwise.
  if (cuda_view) EXPECT_EQ(feedback.Copies(), before + 1);
  auto expected = dense_ce->Backward({seed}).front();
  CheckDenseReference(actual, expected);
  if (GetDevice().type() != Device::DeviceType::kCUDA) return;
  auto padded = std::make_shared<Tensor>(Shape{12}, DataType::kINT64);
  auto* entries = static_cast<int64_t*>(padded->DataPtr());
  for (size_t index = 0; index < classes.size(); ++index) {
    entries[2 * index] = classes[index];
    entries[2 * index + 1] = -1;
  }
  auto sparse = padded->To(GetDevice()).AsStrided({6}, {2}, 0);
  auto backward = [&](const Ptr& logits, const Ptr& targets) {
    return Dispatcher::Instance().Call<Ptr>(
        {GetDevice().type(), "CrossEntropyBackward"}, logits, targets, seed);
  };
  const auto start = feedback.Copies();
  auto from_sparse = backward(input, sparse);
  if (cuda_view) EXPECT_EQ(feedback.Copies(), start + 2);
  CheckDenseReference(from_sparse, expected);
  auto mixed = Parameter(GetDevice())
                   ->To(DataType::kBFLOAT16)
                   .AsStrided({2, 3, 3}, {12, 1, 4}, 1);
  auto converted =
      std::make_shared<Tensor>(mixed->Contiguous()->To(DataType::kFLOAT32));
  CheckDenseReference(backward(mixed, labels), backward(converted, labels));
}

TEST_P(AutogradViewTest, ChainAndExpand) {
  auto param = Parameter(GetDevice());
  auto output = param->Transpose(0, 1)
                    ->Permute({2, 1, 0})
                    ->Slice(0, 0, 4, 2)
                    ->Reshape({-1});
  Weighted(output, ref::chain_out0, ref::chain_weight0)->Backward();
  Check(param->grad(), ref::chain_grad);
  param = Parameter(GetDevice());
  output = param->Slice({0, 0, 0}, {1, 1, 4}, {1, 1, 1})->Expand({3, 2, 5, -1});
  Weighted(output, ref::expand_out0, ref::expand_weight0)->Backward();
  Check(param->grad(), ref::expand_grad);
}

TEST_P(AutogradViewTest, SplitAndChunk) {
  for (bool chunk : {false, true}) {
    auto param = Parameter(GetDevice());
    auto blocks = chunk ? param->Chunk(3, -1) : param->Split(2, 1);
    ASSERT_EQ(blocks.size(), 2);
    auto first = Weighted(blocks[0], chunk ? ref::chunk_out0 : ref::split_out0,
                          chunk ? ref::chunk_weight0 : ref::split_weight0);
    auto second = Weighted(blocks[1], chunk ? ref::chunk_out1 : ref::split_out1,
                           chunk ? ref::chunk_weight1 : ref::split_weight1);
    first->Add(second)->Backward();
    Check(param->grad(), chunk ? ref::chunk_grad : ref::split_grad);
  }
}

TEST_P(AutogradViewTest, UnusedChunkHasZeroGradient) {
  auto param = Parameter(GetDevice());
  param->Chunk(3, -1).back()->Flatten()->Sum(0)->Backward();
  std::vector<float> expected(param->NumElements());
  for (size_t index = 0; index < expected.size(); ++index)
    expected[index] = index % 4 >= 2;
  Check(param->grad(), expected);
}

TEST_P(AutogradViewTest, StackRepeatedSlice) {
  auto param = Parameter(GetDevice());
  auto slice = param->Slice(0, 0, 1);
  auto& feedback = StrideFeedback::Instance();
  feedback.Reset();
  auto repeated = slice->RepeatInterleave(2, 0);
  auto stacked = nn::function::Stack({repeated, repeated}, 0);
  EXPECT_TRUE(feedback.Summary().empty());
  EXPECT_EQ(stacked->SharesStorage(*param), param->UseViewPath());
  auto ones = std::make_shared<Tensor>(stacked->Dims(), DataType::kFLOAT32,
                                       GetDevice());
  ones->Fill(1);
  stacked->Backward(ones);
  std::vector<float> expected(24, 0);
  std::fill_n(expected.begin(), 12, 4);
  Check(param->grad(), expected);
}

TEST_P(AutogradViewTest, AutocastWeightMutation) {
  auto param = Parameter(GetDevice());
  AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
  auto& feedback = StrideFeedback::Instance();
  feedback.Reset();
  auto first = AutocastTensor(param, DataType::kBFLOAT16);
  auto second = AutocastTensor(param, DataType::kBFLOAT16);
  const char* cache = std::getenv("INFINI_TRAIN_AUTOCAST_CACHE");
  const bool cache_enabled =
      Dispatcher::Instance().HasKernel({GetDevice().type(), "StridedCopy"}) &&
      (!cache || std::string_view(cache) != "0");
  EXPECT_EQ(first.get() == second.get(), cache_enabled);
  param->Detach()->Fill(3);
  auto changed = AutocastTensor(param, DataType::kBFLOAT16);
  EXPECT_NE(first.get(), changed.get());
  Check(std::make_shared<Tensor>(changed->To(DataType::kFLOAT32)),
        std::vector<float>(24, 3));
  auto unmodified = Parameter(GetDevice());
  std::weak_ptr<Tensor> cached =
      AutocastTensor(unmodified, DataType::kBFLOAT16);
  {
    AutocastGuard nested(GetDevice().type(), DataType::kBFLOAT16);
    nested.Disable();
    EXPECT_EQ(!cached.expired(), cache_enabled);
  }
  guard.Disable();
  EXPECT_TRUE(cached.expired());
  guard.Enable();
  auto enabled = AutocastTensor(param, DataType::kBFLOAT16);
  Check(std::make_shared<Tensor>(enabled->To(DataType::kFLOAT32)),
        std::vector<float>(24, 3));
  EXPECT_TRUE(feedback.Summary().empty());
}

bool CacheEnabled(Device device) {
  const char* setting = std::getenv("INFINI_TRAIN_AUTOCAST_CACHE");
  return Dispatcher::Instance().HasStridedCopy(device.type()) &&
         (!setting || std::string_view(setting) != "0");
}

void CheckDiscardedCast(Device device, bool move_result) {
  const std::vector<float> weights{1, 2, 3, 4};
  auto param = std::make_shared<Tensor>(weights.data(), Shape{4},
                                        DataType::kFLOAT32, device);
  param->set_requires_grad(true);
  AutocastGuard guard(device.type(), DataType::kBFLOAT16);
  auto cast = [&] { return AutocastTensor(param, DataType::kBFLOAT16); };
  auto first = cast();
  ASSERT_EQ(cast().get() == first.get(), CacheEnabled(device));
  if (move_result) {
    Tensor owned(std::move(*first));
    EXPECT_EQ(owned.Dims(), param->Dims());
  } else {
    *first = Tensor{};
  }
  auto next = cast();
  ASSERT_NE(next.get(), first.get());
  EXPECT_EQ(cast().get() == next.get(), CacheEnabled(device));
  Check(std::make_shared<Tensor>(next->To(DataType::kFLOAT32)), weights);
}

TEST_P(AutogradViewTest, ClearedCast) {
  CheckDiscardedCast(GetDevice(), false);
}

TEST_P(AutogradViewTest, MovedCast) { CheckDiscardedCast(GetDevice(), true); }

TEST_P(AutogradViewTest, MutatedCastIsNotReused) {
  const std::vector<float> weights{1, 2, 3, 4};
  AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
  auto replacement =
      std::make_shared<Tensor>(Shape{4}, DataType::kBFLOAT16, GetDevice());
  replacement->Fill(9);
  auto check = [&](const auto& mutate) {
    auto param = std::make_shared<Tensor>(weights.data(), Shape{4},
                                          DataType::kFLOAT32, GetDevice());
    param->set_requires_grad(true);
    auto first = AutocastTensor(param, DataType::kBFLOAT16);
    ASSERT_EQ(first.get() == AutocastTensor(param, DataType::kBFLOAT16).get(),
              CacheEnabled(GetDevice()));
    mutate(first->Detach());
    auto second = AutocastTensor(param, DataType::kBFLOAT16);
    Check(param, weights);
    EXPECT_NE(first.get(), second.get());
    Check(std::make_shared<Tensor>(second->To(DataType::kFLOAT32)), weights);
  };
  check([](const Ptr& alias) { alias->Fill(9); });
  check([&](const Ptr& alias) { alias->CopyFrom(*replacement); });
  if (HasStridedCopyInto(GetDevice()))
    check([&](const Ptr& alias) {
      Dispatcher::Instance()
          .GetKernel({GetDevice().type(), "StridedCopyInto"})
          .Call<void>(replacement, alias);
    });
  if (GetDevice().type() == Device::DeviceType::kCPU)
    check([](const Ptr& alias) {
      std::fill_n(static_cast<unsigned char*>(alias->DataPtr()),
                  alias->SizeInBytes(), 0);
    });
}

TEST_P(AutogradViewTest, SharedParameterOptimizers) {
  for (bool adam : {false, true}) {
    auto param = Parameter(GetDevice());
    auto first =
        Weighted(param->Transpose(0, 1), ref::shared_out0, ref::shared_weight0);
    auto second =
        Weighted(param->Narrow(1, 1, 2), ref::shared_out1, ref::shared_weight1);
    first->Add(second)->Backward();
    Check(param->grad(), ref::shared_grad);
    std::vector<Ptr> params{param};
    if (adam)
      optimizers::Adam(params, 0.01f).Step();
    else
      optimizers::SGD(params, 0.01f).Step();
    Check(param, adam ? ref::Adam : ref::SGD);
  }
}
Ptr Converted(const Ptr& input, DataType dtype = DataType::kFLOAT32) {
  return std::make_shared<Tensor>(input->To(dtype));
}

Ptr Samples(Device device, const std::vector<float>& values) {
  return std::make_shared<Tensor>(values.data(),
                                  Shape{static_cast<int64_t>(values.size())},
                                  DataType::kFLOAT32, device);
}

TEST_P(AutogradViewTest, CacheSameStorageRebind) {
  AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
  auto base = Samples(GetDevice(), {1, 2, 3, 4, 5, 6});
  auto input = base->AsStrided({2}, {1}, 0)->RequiresGrad();
  auto first = AutocastTensor(input, DataType::kBFLOAT16);
  *input = *base->AsStrided({2}, {2}, 1);
  input->set_requires_grad(true);
  auto second = AutocastTensor(input, DataType::kBFLOAT16);
  EXPECT_NE(first.get(), second.get());
  Check(Converted(second), {2, 4});
}

TEST_P(AutogradViewTest, CacheOutputRebind) {
  AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
  auto input = Samples(GetDevice(), {1, 2, 3, 4})
                   ->AsStrided({2, 2}, {2, 1}, 0)
                   ->RequiresGrad();
  auto cast = [&] { return AutocastTensor(input, DataType::kBFLOAT16); };
  auto first = cast();
  ASSERT_EQ(cast().get() == first.get(), CacheEnabled(GetDevice()));
  *first = *first->AsStrided({2, 2}, {1, 2}, 0);
  first->set_requires_grad(true);
  auto second = cast();
  EXPECT_NE(first.get(), second.get());
  Check(Converted(second), {1, 2, 3, 4});
  Check(input, {1, 2, 3, 4});
}

TEST_P(AutogradViewTest, CacheGradientState) {
  AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
  auto input = Samples(GetDevice(), {1})->RequiresGrad();
  auto cast = [&] { return AutocastTensor(input, DataType::kBFLOAT16); };
  auto first = cast();
  first->set_grad(Converted(Samples(GetDevice(), {7}), DataType::kBFLOAT16));
  EXPECT_FALSE(cast()->grad());
  first->set_grad(nullptr);
  input->set_grad(Samples(GetDevice(), {3}));
  auto second = cast();
  ASSERT_TRUE(second->grad());
  Check(Converted(second->grad()), {3});
  second->grad()->Fill(7);
  Check(Converted(cast()->grad()), {3});
  input->grad()->Fill(5);
  Check(Converted(cast()->grad()), {5});
}

TEST_P(AutogradViewTest, CacheMetadata) {
  AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
  auto input = Samples(GetDevice(), {1})->RequiresGrad();
  auto cast = [&] { return AutocastTensor(input, DataType::kBFLOAT16); };
  auto first = cast();
  ASSERT_EQ(cast().get() == first.get(), CacheEnabled(GetDevice()));
  input->set_sequence_parallel(true);
  EXPECT_TRUE(cast()->sequence_parallel());
  input->set_is_expert_parallel(true);
  EXPECT_TRUE(cast()->is_expert_parallel());
  auto second = cast();
  *second = *second->Detach();
  EXPECT_TRUE(cast()->requires_grad());
  cast()->set_is_leaf(false);
  EXPECT_TRUE(cast()->is_leaf());
}

TEST_P(AutogradViewTest, CacheMutableCastAlias) {
  if (!GetDevice().IsCPU()) GTEST_SKIP();
  AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
  auto input = Samples(GetDevice(), {1, 2})->RequiresGrad();
  auto first = AutocastTensor(input, DataType::kBFLOAT16);
  *static_cast<uint16_t*>(first->Detach()->DataPtr()) = 0;
  Check(Converted(AutocastTensor(input, DataType::kBFLOAT16)), {1, 2});
}

TEST_P(AutogradViewTest, ViewCastRoundTrip) {
  auto input =
      Samples(GetDevice(), {0, 1, 2, 3, 4})->AsStrided({2, 2}, {0, 2}, 1);
  for (auto dtype : {DataType::kBFLOAT16, DataType::kFLOAT16})
    Check(Converted(Converted(input, dtype)), {1, 3, 1, 3});
}

TEST_P(AutogradViewTest, DenseLeafGradientContract) {
  auto leaf = Samples(GetDevice(), {0, 0})->RequiresGrad();
  auto dense = Samples(GetDevice(), {1, 2});
  leaf->grad_accumulator()->Backward({dense});
  Check(leaf->grad(), {1, 2});
  auto wrong_shape = dense->AsStrided({1, 2}, {2, 1}, 0);
  if (GetDevice().IsCPU()) {
    EXPECT_DEATH(leaf->grad_accumulator()->Backward({wrong_shape}), "Dims");
  }
  auto mixed = Converted(Samples(GetDevice(), {3, 4}), DataType::kFLOAT16);
  leaf->grad_accumulator()->Backward({mixed});
  ASSERT_EQ(leaf->grad()->Dtype(), DataType::kFLOAT32);
  Check(leaf->grad(), {4, 6});
}

TEST_P(AutogradViewTest, MixedLeafWriteback) {
  for (auto dtype : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
    auto leaf = Samples(GetDevice(), {0, 0})->RequiresGrad();
    auto upstream = Converted(Samples(GetDevice(), {0, 3, 0, 4}), dtype)
                        ->AsStrided({2}, {2}, 1);
    leaf->grad_accumulator()->Backward({upstream});
    ASSERT_EQ(leaf->grad()->Dtype(), DataType::kFLOAT32);
    Check(leaf->grad(), {3, 4});
    auto bucket = Samples(GetDevice(), {-1, 1, -1, 2, -1});
    leaf->set_grad(bucket->AsStrided({2}, {2}, 1));
    leaf->grad_accumulator()->Backward({upstream});
    Check(bucket, {-1, 4, -1, 6, -1});
    leaf->MarkGradOverwriteOnNextAccum();
    leaf->grad_accumulator()->Backward({upstream});
    Check(bucket, {-1, 3, -1, 4, -1});
  }
}

TEST_P(AutogradViewTest, ViewSGD) {
  for (auto dtype :
       {DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kFLOAT16}) {
    auto base = Converted(Samples(GetDevice(), {-1, 4, -1, 8, -1}), dtype);
    auto param = base->AsStrided({2}, {2}, 1);
    param->set_grad(Converted(Samples(GetDevice(), {2, 4}), dtype));
    optimizers::SGD(std::vector<Ptr>{param}, 0.5f).Step();
    Check(Converted(base), {-1, 3, -1, 6, -1});
  }
}

TEST_P(AutogradViewTest, ViewAdam) {
  for (auto dtype :
       {DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kFLOAT16}) {
    auto base = Converted(Samples(GetDevice(), {-1, 4, -1, 8, -1}), dtype);
    auto param = base->AsStrided({2}, {2}, 1);
    param->set_grad(Converted(Samples(GetDevice(), {2, -4}), dtype));
    optimizers::Adam(std::vector<Ptr>{param}, 0.5f, 0.f, 0.f, 1e-8f).Step();
    Check(Converted(base), {-1, 3.5, -1, 8.5, -1});
  }
}

TEST_P(AutogradViewTest, AdamMomentsAndResume) {
  for (auto dtype :
       {DataType::kFLOAT16, DataType::kBFLOAT16, DataType::kFLOAT32}) {
    for (bool view : {false, true}) {
      for (float scale : {16384.f, 1.f / 1024.f}) {
        auto base = Converted(Samples(GetDevice(), {-1, 4, -1, 8, -1}), dtype);
        auto param = view ? base->AsStrided({2}, {2}, 1)
                          : Converted(Samples(GetDevice(), {4, 8}), dtype);
        constexpr float beta1 = .9f, beta2 = .999f;
        optimizers::Adam optimizer(std::vector<Ptr>{param}, .5f, beta1, beta2,
                                   1e-8f);
        param->set_grad(
            Converted(Samples(GetDevice(), {scale, -scale}), dtype));
        optimizer.Step();
        auto saved = optimizer.StateDict();
        auto resumed_param =
            Converted(Samples(GetDevice(), {3.5f, 8.5f}), dtype);
        optimizers::Adam resumed(NamedParameterList{{"0", resumed_param}}, .5f,
                                 beta1, beta2, 1e-8f);
        resumed.LoadStateDict(saved);
        auto check_state = [&](const optimizers::Adam& adam, float first,
                               float second) {
          const auto state = adam.StateDict();
          EXPECT_EQ(state.at("adam.m.0")->Dtype(), DataType::kFLOAT32);
          EXPECT_EQ(state.at("adam.v.0")->Dtype(), DataType::kFLOAT32);
          Check(Converted(state.at("adam.m.0")), {first, -first});
          auto variance = Converted(state.at("adam.v.0"))->To(Device());
          const auto* data = static_cast<const float*>(variance.DataPtr());
          for (int index = 0; index < 2; ++index)
            EXPECT_NEAR(data[index], second, second * 1e-5f);
        };
        const float moment = (1 - beta1) * scale;
        const float variance = (1 - beta2) * scale * scale;
        check_state(optimizer, moment, variance);
        check_state(resumed, moment, variance);
        auto grad =
            Converted(Samples(GetDevice(), {scale / 2, -scale / 2}), dtype);
        param->set_grad(grad);
        resumed_param->set_grad(grad);
        optimizer.Step();
        resumed.Step();
        const float next_moment = (beta1 + .5f) * moment;
        const float next_variance = (beta2 + .25f) * variance;
        check_state(optimizer, next_moment, next_variance);
        check_state(resumed, next_moment, next_variance);
        const float delta =
            .5f * (next_moment / (1 - beta1 * beta1)) /
            (std::sqrt(next_variance / (1 - beta2 * beta2)) + 1e-8f);
        auto expected = Converted(
            Samples(GetDevice(), {3.5f - delta, 8.5f + delta}), dtype);
        auto host = Converted(expected)->To(Device());
        const auto* data = static_cast<const float*>(host.DataPtr());
        Check(Converted(param), {data[0], data[1]});
        Check(Converted(resumed_param), {data[0], data[1]});
        if (view) Check(Converted(base), {-1, data[0], -1, data[1], -1});
        saved["adam.m.0"] = Converted(Samples(GetDevice(), {1, 2}), dtype);
        saved["adam.v.0"] = Converted(Samples(GetDevice(), {3, 4}), dtype);
        resumed.LoadStateDict(saved);
        EXPECT_EQ(resumed.StateDict().at("adam.v.0")->Dtype(),
                  DataType::kFLOAT32);
        Check(Converted(resumed.StateDict().at("adam.v.0")), {3, 4});
      }
    }
  }
}

TEST_P(AutogradViewTest, ReducedMatmul) {
  if (!GetDevice().IsCPU()) GTEST_SKIP();
  for (auto dtype : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
    auto lhs =
        Converted(Samples(GetDevice(), {4096, 0, 1, 0, -4096, 0, 0, 0, 0, 0}),
                  dtype)
            ->AsStrided({1, 3}, {6, 2}, 0)
            ->RequiresGrad();
    auto rhs = Converted(Samples(GetDevice(), {1, 1, 1, 0, 0, 0}), dtype)
                   ->AsStrided({3, 1}, {1, 1}, 0)
                   ->RequiresGrad();
    auto result = lhs->Matmul(rhs);
    ASSERT_EQ(result->Dtype(), dtype);
    Check(Converted(result), {1});
    result->Backward(Converted(Samples(GetDevice(), {1}), dtype)
                         ->AsStrided({1, 1}, {1, 1}, 0));
    Check(Converted(lhs->grad()), {1, 1, 1});
    Check(Converted(rhs->grad()), {4096, 1, -4096});
  }
}

TEST_P(AutogradViewTest, ReducedLeafAdd) {
  for (auto dtype : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
    auto leaf = Converted(Samples(GetDevice(), {0, 0}), dtype)->RequiresGrad();
    auto bucket = Converted(Samples(GetDevice(), {1, 2, 7, 8}), dtype);
    leaf->set_grad(bucket->AsStrided({2}, {1}, 0));
    auto upstream = Converted(Samples(GetDevice(), {3, 4, 0, 0}), dtype)
                        ->AsStrided({2}, {1}, 0);
    leaf->grad_accumulator()->Backward({upstream});
    Check(Converted(bucket), {4, 6, 7, 8});
    leaf->grad_accumulator()->Backward({Samples(GetDevice(), {1, 2})});
    Check(Converted(bucket), {5, 8, 7, 8});
  }
}

void CheckReducedSum(Device device) {
  for (auto dtype : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
    auto empty = std::make_shared<Tensor>(Shape{2, 0, 3}, dtype, device);
    auto zeros = empty->Sum(1);
    EXPECT_EQ(zeros->Dims(), (Shape{2, 3}));
    ASSERT_EQ(zeros->Dtype(), dtype);
    Check(Converted(zeros), std::vector<float>(6, 0));
    autograd::Sum empty_sum(-1, true);
    auto output = empty_sum.Forward({empty});
    empty_sum.SetupContext({empty}, output);
    EXPECT_EQ(output.at(0)->Dims(), (Shape{2, 0, 1}));
    auto grad = empty_sum.Backward(output).at(0);
    EXPECT_EQ(grad->Dims(), empty->Dims());
    EXPECT_EQ(grad->Dtype(), dtype);
    auto base = Converted(Samples(device, {1, 2, 3, 4, 5, 6, 7, 8}), dtype);
    for (bool view : {false, true}) {
      auto input = base->AsStrided({2, 2}, view ? Shape{4, 2} : Shape{2, 1}, 0);
      auto seed = Converted(Samples(device, {-3, 0, 5}), dtype);
      seed = seed->AsStrided({2}, {2}, 0);
      if (!view) seed = seed->Contiguous();
      autograd::Sum sum(0, false);
      auto result = sum.Forward({input});
      sum.SetupContext({input}, result);
      auto raw = sum.Backward({seed}).at(0);
      ASSERT_EQ(raw->Dtype(), dtype);
      EXPECT_EQ(raw->Dims(), input->Dims());
      Check(Converted(raw), {-3, 5, -3, 5});
    }
    for (int64_t width : {3, 8192}) {
      std::vector<float> values(width * 2, 0);
      values[0] = 4096;
      values[width == 3 ? 2 : 4096] = 1;
      values[width == 3 ? 4 : 8192] = -4096;
      auto input = Converted(Samples(device, values), dtype)
                       ->AsStrided({width}, {2}, 0)
                       ->RequiresGrad();
      auto result = input->Sum(0);
      ASSERT_EQ(result->Dtype(), dtype);
      Check(Converted(result), {1});
      result->Backward();
      Check(Converted(input->grad()), std::vector<float>(width, 1));
    }
  }
}
TEST_P(AutogradViewTest, CpuReducedSum) {
  if (!GetDevice().IsCPU()) GTEST_SKIP();
  CheckReducedSum(GetDevice());
}
TEST_P(AutogradViewTest, CudaReducedSum) {
  if (!GetDevice().IsCUDA()) GTEST_SKIP();
  CheckReducedSum(GetDevice());
}

TEST_P(AutogradViewTest, SumProductOverflow) {
  if (!GetDevice().IsCPU()) GTEST_SKIP();
  auto seed = Samples(GetDevice(), {1});
  Shape dims{0, 1, int64_t{1} << 62, 4};
  auto large = kernels::ReductionExtents({65536, 65536, 0, 2}, 2);
  EXPECT_EQ(large.outer, int64_t{1} << 32);
  EXPECT_EQ(large.inner, 2);
  EXPECT_EQ(large.width, 0);
  EXPECT_EQ(kernels::ReductionExtents({0, 32768, 65536}, 0).inner,
            int64_t{1} << 31);
  EXPECT_EQ(kernels::ReductionIndex(8388608, 256, 0), int64_t{1} << 31);
  EXPECT_EQ(kernels::ReductionBlocks((int64_t{1} << 32) + 1, 256), 16777217);
  EXPECT_DEATH(kernels::ReductionBlocks(int64_t{1} << 31, 1), "reduction grid");
  EXPECT_DEATH(kernels::ReductionExtents({int64_t{1} << 62, 0, 4}, 1),
               "reduction product overflow");
  EXPECT_DEATH(
      Dispatcher::Instance().Call<Ptr>({GetDevice().type(), "SumBackward"},
                                       seed, dims, int64_t{1}, false),
      "reduction product overflow");
}
struct CountingPostHook final : autograd::PostAccumulateGradHook {
  explicit CountingPostHook(int* count) : count_(count) {}
  void operator()(const Ptr&) override { ++(*count_); }
  int* count_;
};

TEST_P(AutogradViewTest, DirectWeightGradAccumulationLinear) {
  auto device = GetDevice();
  auto weight =
      Samples(device, {1, 2, 3, 4, 5, 6})->View({2, 3})->RequiresGrad();
  int post_hook_calls = 0;
  weight->RegisterPostAccumulateGradHook(
      std::make_shared<CountingPostHook>(&post_hook_calls));

  auto x1 = Samples(device, {1, 0, 2, 3, 1, 0})->View({2, 3});
  auto x2 = Samples(device, {0, 2, 1, 1, 3, 2})->View({2, 3});
  auto g1 = Samples(device, {1, 2, 3, 4})->View({2, 2});
  auto g2 = Samples(device, {2, 1, 0, 3})->View({2, 2});

  auto run_linear = [&](const Ptr& x, const Ptr& go) {
    auto out = std::make_shared<autograd::Linear>()->Apply({x, weight}).at(0);
    out->Backward(go);
  };

  run_linear(x1, g1);
  ASSERT_NE(weight->grad(), nullptr);
  const void* grad_ptr = weight->grad()->DataPtr();
  EXPECT_EQ(post_hook_calls, 1);
  // dW1 = g1^T * x1 = [[1,3],[2,4]] * [[1,0,2],[3,1,0]] = [[10,3,2],[14,4,4]]
  Check(weight->grad(), {10, 3, 2, 14, 4, 4});

  run_linear(x2, g2);
  EXPECT_EQ(weight->grad()->DataPtr(), grad_ptr);
  EXPECT_EQ(post_hook_calls, 2);
  // dW2 = g2^T * x2 = [[2,0],[1,3]] * [[0,2,1],[1,3,2]] = [[0,4,2],[3,11,7]]
  Check(weight->grad(), {10, 7, 4, 17, 15, 11});

  weight->MarkGradOverwriteOnNextAccum();
  run_linear(x2, g2);
  EXPECT_EQ(weight->grad()->DataPtr(), grad_ptr);
  EXPECT_EQ(post_hook_calls, 3);
  Check(weight->grad(), {0, 4, 2, 3, 11, 7});

  if (device.IsCUDA()) {
    auto w_bf =
        Samples(device, {1, 2, 3, 4, 5, 6})->View({2, 3})->RequiresGrad();
    auto g1_bf = std::make_shared<Tensor>(g1->To(DataType::kBFLOAT16));
    auto g2_bf = std::make_shared<Tensor>(g2->To(DataType::kBFLOAT16));
    Ptr out1, out2;
    {
      AutocastGuard guard(device.type(), DataType::kBFLOAT16);
      out1 = std::make_shared<autograd::Linear>()->Apply({x1, w_bf}).at(0);
    }
    out1->Backward(g1_bf);
    ASSERT_NE(w_bf->grad(), nullptr);
    const void* bf_ptr = w_bf->grad()->DataPtr();
    {
      AutocastGuard guard(device.type(), DataType::kBFLOAT16);
      out2 = std::make_shared<autograd::Linear>()->Apply({x2, w_bf}).at(0);
    }
    out2->Backward(g2_bf);
    EXPECT_EQ(w_bf->grad()->DataPtr(), bf_ptr);
    Check(w_bf->grad(), {10, 7, 4, 17, 15, 11});
  }
}

TEST_P(AutogradViewTest, StridedEmbeddingThreeDimensionalIds) {
  auto device = GetDevice();
  Tensor host({4}, DataType::kINT64);
  const int64_t values[] = {2, 0, 1, 2};
  std::memcpy(host.DataPtr(), values, sizeof(values));
  auto ids = host.To(device).AsStrided({2, 1, 2}, {1, 0, 2}, 0);
  auto weight = Samples(device, {1, 3, 5, 2, 4, 6})
                    ->AsStrided({3, 2}, {1, 3}, 0)
                    ->RequiresGrad();
  auto out =
      std::make_shared<autograd::Embedding>()->Apply({ids, weight}).at(0);
  ASSERT_EQ(out->Dims(), (Shape{2, 1, 2, 2}));
  Check(out, {5, 6, 3, 4, 1, 2, 5, 6});

  auto grad = Samples(device, {1, 3, 5, 7, 2, 4, 6, 8})
                  ->AsStrided(out->Dims(), {2, 0, 1, 4}, 0);
  out->Backward(grad);
  Check(weight->grad(), {5, 6, 3, 4, 8, 10});
}

TEST_P(AutogradViewTest, EmbeddingIgnoresInvalidIds) {
  auto device = GetDevice();
  if (device.IsPrivateUse1()) GTEST_SKIP();
  Tensor host({5}, DataType::kINT64);
  const int64_t values[] = {1, -1, 2, 1LL << 32, 0};
  std::memcpy(host.DataPtr(), values, sizeof(values));
  auto ids = std::make_shared<Tensor>(host.To(device));
  auto weight = Samples(device, {1, 2, 3, 4})->View({2, 2})->RequiresGrad();
  auto out =
      std::make_shared<autograd::Embedding>()->Apply({ids, weight}).at(0);
  Check(out, {3, 4, 0, 0, 0, 0, 0, 0, 1, 2});
  out->Backward(Samples(device, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10})->View({5, 2}));
  Check(weight->grad(), {9, 10, 1, 2});
}

TEST_P(AutogradViewTest, BroadcastEmbeddingAccumulatesInFloat) {
  auto device = GetDevice();
  if (!device.IsCUDA() || StrideFeedback::ForceContiguous()) GTEST_SKIP();
  Tensor host({2}, DataType::kINT64);
  const int64_t values[] = {-1, 1};
  std::memcpy(host.DataPtr(), values, sizeof(values));
  auto ids = host.To(device).AsStrided({64, 1, 64}, {0, 1, 0}, 1);
  for (auto type : {DataType::kFLOAT16, DataType::kBFLOAT16}) {
    auto grad = Converted(Samples(device, {1, -0.5f}), type)
                    ->AsStrided({64, 1, 64, 2}, {0, 0, 0, 1}, 0);
    auto target =
        Converted(Samples(device, {5, 6, 32, 16}), type)->View({2, 2});
    for (bool overwrite : {false, true}) {
      Dispatcher::Instance().Call<void>(
          {device.type(), "EmbeddingBackwardInto"}, ids, grad, target,
          overwrite);
      if (overwrite)
        Check(Converted(target), {0, 0, 4096, -2048});
      else
        Check(Converted(target), {5, 6, 4128, -2032});
    }
  }
}

TEST_P(AutogradViewTest, PartialBroadcastEmbeddingCancellation) {
  auto device = GetDevice();
  if (!device.IsCUDA() || StrideFeedback::ForceContiguous()) GTEST_SKIP();
  Tensor host({5}, DataType::kINT64);
  const int64_t values[] = {-1, 1, 1, 1, 2};
  std::memcpy(host.DataPtr(), values, sizeof(values));
  auto ids = host.To(device).AsStrided({4, 512}, {1, 0}, 1);
  for (auto type : {DataType::kFLOAT16, DataType::kBFLOAT16}) {
    auto grad =
        Converted(Samples(device, {16384, 1.f / 1024, -16384, -2}), type)
            ->AsStrided({4, 512, 1}, {1, 0, 1}, 0);
    auto target = Converted(Samples(device, {1, 2, 4}), type)->View({3, 1});
    auto& dispatch = Dispatcher::Instance();
    dispatch.Call<void>({device.type(), "EmbeddingBackwardInto"}, ids, grad,
                        target, false);
    Check(Converted(target), {1, 2.5f, -1020});
    dispatch.Call<void>({device.type(), "EmbeddingBackwardInto"}, ids, grad,
                        target, true);
    Check(Converted(target), {0, 0.5f, -1024});
  }
}

TEST_P(AutogradViewTest, EmbeddingRejectsMixedDevices) {
  if (!GetDevice().IsCUDA()) GTEST_SKIP();
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  auto& dispatch = Dispatcher::Instance();
  for (auto device : {Device(), GetDevice()}) {
    auto other = device.IsCPU() ? GetDevice() : Device();
    auto input = std::make_shared<Tensor>(Shape{1}, DataType::kINT64, device);
    input->Fill(0);
    auto local = Samples(device, {1, 2})->View({1, 2});
    auto remote = Samples(other, {3, 4})->View({1, 2});
    EXPECT_DEATH(
        dispatch.Call<Ptr>({device.type(), "EmbeddingForward"}, input, remote),
        "GetDevice");
    EXPECT_DEATH(dispatch.Call<Ptr>({device.type(), "EmbeddingBackward"}, input,
                                    Shape{1, 2}, remote),
                 "GetDevice");
    EXPECT_DEATH(dispatch.Call<void>({device.type(), "EmbeddingBackwardInto"},
                                     input, local, remote, true),
                 "GetDevice");
  }
}

TEST_P(AutogradViewTest, DirectWeightGradAccumulationEmbeddingAndTied) {
  auto device = GetDevice();
  auto weight =
      Samples(device, {1, 2, 3, 4, 5, 6})->View({3, 2})->RequiresGrad();
  int post_hook_calls = 0;
  weight->RegisterPostAccumulateGradHook(
      std::make_shared<CountingPostHook>(&post_hook_calls));

  auto make_ids = [&](std::initializer_list<int64_t> vals) {
    Tensor host({static_cast<int64_t>(vals.size())}, DataType::kINT64);
    std::memcpy(host.DataPtr(), vals.begin(), vals.size() * sizeof(int64_t));
    return std::make_shared<Tensor>(host.To(device));
  };
  auto ids1 = make_ids({0, 2});
  auto ids2 = make_ids({2, 1});
  auto g1 = Samples(device, {1, 2, 3, 4})->View({2, 2});
  auto g2 = Samples(device, {5, 6, 7, 8})->View({2, 2});

  std::make_shared<autograd::Embedding>()
      ->Apply({ids1, weight})
      .at(0)
      ->Backward(g1);
  ASSERT_NE(weight->grad(), nullptr);
  const void* grad_ptr = weight->grad()->DataPtr();
  EXPECT_EQ(post_hook_calls, 1);
  Check(weight->grad(), {1, 2, 0, 0, 3, 4});

  std::make_shared<autograd::Embedding>()
      ->Apply({ids2, weight})
      .at(0)
      ->Backward(g2);
  EXPECT_EQ(weight->grad()->DataPtr(), grad_ptr);
  EXPECT_EQ(post_hook_calls, 2);
  Check(weight->grad(), {1, 2, 7, 8, 8, 10});

  weight->MarkGradOverwriteOnNextAccum();
  std::make_shared<autograd::Embedding>()
      ->Apply({ids2, weight})
      .at(0)
      ->Backward(g2);
  EXPECT_EQ(weight->grad()->DataPtr(), grad_ptr);
  EXPECT_EQ(post_hook_calls, 3);
  Check(weight->grad(), {0, 0, 7, 8, 5, 6});

  // Tied embedding + linear sharing a single leaf weight across two microsteps.
  auto tied = Samples(device, {1, 2, 3, 4, 5, 6})->View({3, 2})->RequiresGrad();
  auto run_tied = [&](const Ptr& ids, const Ptr& go) {
    auto emb =
        std::make_shared<autograd::Embedding>()->Apply({ids, tied}).at(0);
    auto logits =
        std::make_shared<autograd::Linear>()->Apply({emb, tied}).at(0);
    logits->Backward(go);
  };
  auto go_tied = Samples(device, {1, 0, 0, 0, 1, 0})->View({2, 3});
  run_tied(ids1, go_tied);
  ASSERT_NE(tied->grad(), nullptr);
  const void* tied_ptr = tied->grad()->DataPtr();
  Check(tied->grad(), {2, 4, 5, 6, 3, 4});
  run_tied(ids1, go_tied);
  EXPECT_EQ(tied->grad()->DataPtr(), tied_ptr);
  Check(tied->grad(), {4, 8, 10, 12, 6, 8});
}

TEST_P(AutogradViewTest, SavedTransposedViewInplaceWriteRejected) {
  auto device = GetDevice();
  GTEST_FLAG_SET(death_test_style, "threadsafe");

  // 1. Unmodified baseline control: transpose of constant 2s multiplied by w.
  {
    auto x = std::make_shared<Tensor>(Shape{2, 2}, DataType::kFLOAT32, device);
    x->Fill(2.0f);
    auto w = Samples(device, {1, 2, 3, 4})->View({2, 2})->RequiresGrad();
    auto loss = x->Transpose(0, 1)->Mul(w)->Sum(0)->Sum(0);
    loss->Backward();
    Check(w->grad(), {2, 2, 2, 2});
  }

  // 2. Write original tensor x after Transpose before Backward.
  {
    auto x = std::make_shared<Tensor>(Shape{2, 2}, DataType::kFLOAT32, device);
    x->Fill(2.0f);
    auto w = Samples(device, {1, 2, 3, 4})->View({2, 2})->RequiresGrad();
    auto x_t = x->Transpose(0, 1);
    auto loss = x_t->Mul(w)->Sum(0)->Sum(0);
    x->Fill(0.0f);
    if (x->UseViewPath()) {
      EXPECT_DEATH(loss->Backward(), "modified by an inplace operation");
    } else {
      loss->Backward();
      Check(w->grad(), {2, 2, 2, 2});
    }
  }

  // 3. Write a separate view alias of x after Transpose before Backward.
  {
    auto x = std::make_shared<Tensor>(Shape{2, 2}, DataType::kFLOAT32, device);
    x->Fill(2.0f);
    auto alias = x->Slice(0, 0, 2);
    auto w = Samples(device, {1, 2, 3, 4})->View({2, 2})->RequiresGrad();
    auto x_t = x->Transpose(0, 1);
    auto loss = x_t->Mul(w)->Sum(0)->Sum(0);
    alias->Fill(0.0f);
    if (x->UseViewPath()) {
      EXPECT_DEATH(loss->Backward(), "modified by an inplace operation");
    } else {
      loss->Backward();
      Check(w->grad(), {2, 2, 2, 2});
    }
  }

  // 4. Write directly to the saved transposed view x_t (fails in both modes).
  {
    auto x = std::make_shared<Tensor>(Shape{2, 2}, DataType::kFLOAT32, device);
    x->Fill(2.0f);
    auto w = Samples(device, {1, 2, 3, 4})->View({2, 2})->RequiresGrad();
    auto x_t = x->Transpose(0, 1);
    auto loss = x_t->Mul(w)->Sum(0)->Sum(0);
    if (x_t->IsContiguous() ||
        StrideFeedback::Instance().IsStrideAware({device.type(), "Fill"})) {
      x_t->Fill(0.0f);
    } else {
      auto zeros =
          std::make_shared<Tensor>(Shape{2, 2}, DataType::kFLOAT32, device);
      zeros->Fill(0.0f);
      stride::WriteBack(zeros, x_t);
    }
    EXPECT_DEATH(loss->Backward(), "modified by an inplace operation");
  }

  // 5. Storage swap via SetData on a directly saved tensor even when versions
  // coincide (original version 1 -> replacement buffer bumped from 0 to 1).
  {
    auto a = std::make_shared<Tensor>(Shape{2, 2}, DataType::kFLOAT32, device);
    a->Fill(2.0f);
    ASSERT_EQ(a->Version(), 1U);
    auto w = Samples(device, {1, 2, 3, 4})->View({2, 2})->RequiresGrad();
    auto loss = a->Mul(w)->Sum(0)->Sum(0);
    auto replacement =
        std::make_shared<Tensor>(Shape{2, 2}, DataType::kFLOAT32, device);
    a->SetData(*replacement, 0);
    ASSERT_EQ(a->Version(), 1U);
    EXPECT_DEATH(loss->Backward(), "modified by an inplace operation");
  }

  // 6. Saved output modified inplace before Backward, and passthrough hooks.
  {
    auto w = Samples(device, {0, 0, 0, 0})->View({2, 2})->RequiresGrad();
    auto exp_out = w->Exp();
    auto loss = exp_out->Sum(0)->Sum(0);
    exp_out->Fill(0.0f);
    EXPECT_DEATH(loss->Backward(), "modified by an inplace operation");
  }
  {
    auto x = std::make_shared<Tensor>(Shape{2, 2}, DataType::kFLOAT32, device);
    x->Fill(2.0f);
    auto w = Samples(device, {1, 2, 3, 4})->View({2, 2})->RequiresGrad();
    autograd::FunctionCtx::SavedTensorHooks hooks;
    hooks.pack = [](const Ptr& tensor) -> std::shared_ptr<void> {
      return std::static_pointer_cast<void>(tensor);
    };
    hooks.unpack = [](const std::shared_ptr<void>& state) -> Ptr {
      return std::static_pointer_cast<Tensor>(state);
    };
    Ptr loss;
    {
      autograd::FunctionCtx::SavedTensorHooksGuard guard(std::move(hooks));
      loss = x->Transpose(0, 1)->Mul(w)->Sum(0)->Sum(0);
    }
    x->Fill(0.0f);
    if (x->UseViewPath()) {
      EXPECT_DEATH(loss->Backward(), "modified by an inplace operation");
    } else {
      loss->Backward();
      Check(w->grad(), {2, 2, 2, 2});
    }
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradViewTest);
}  // namespace
}  // namespace infini_train::test
