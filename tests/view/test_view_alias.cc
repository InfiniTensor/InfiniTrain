#include <stddef.h>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Eigen/Dense"
#include "gtest/gtest.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/dataloader.h"
#include "infini_train/include/dataset.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/kernel_layout_guard.h"
#include "infini_train/include/layout_feedback.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/checkpoint.h"
#include "infini_train/include/utils/precision_check_config.h"
#include "infini_train/include/view_mode.h"

#include "tests/common/test_utils.h"
#include "tests/view/view_test_utils.h"

using namespace infini_train;
using infini_train::test::ExpectValues;
using infini_train::test::HostValues;
using infini_train::test::Iota;
using infini_train::test::MakeTensor;

namespace {
using Shape = std::vector<int64_t>;
}

class ViewAliasTest : public infini_train::test::InfiniTrainTest {
 protected:
  void SetUp() override { LayoutFeedback::Instance().Reset(); }
  ViewModeGuard mode_{ViewMode::kStrided};
};

TEST_P(ViewAliasTest, FillThroughStridedViewWritesBase) {
  auto x = MakeTensor(std::vector<float>(16, 0.0f), {4, 4}, GetDevice());
  // Rows 1..2 of x^T are columns 1..2 of x.
  auto v = x->Transpose(0, 1)->Narrow(0, 1, 2);
  EXPECT_FALSE(v->IsContiguous());
  const auto version = x->Version();
  v->Fill(7.0f);
  EXPECT_GT(x->Version(), version);
  std::vector<float> expected(16, 0.0f);
  for (int r = 0; r < 4; ++r) {
    expected[r * 4 + 1] = 7.0f;
    expected[r * 4 + 2] = 7.0f;
  }
  ExpectValues(x, expected);
}

TEST_P(ViewAliasTest, CudaFillWritesOnlyTheSelectedStridedElements) {
  const auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Direct strided Fill requires CUDA";
  }
  auto &feedback = LayoutFeedback::Instance();
  auto x = MakeTensor(std::vector<float>(3 * 5 * 7, -5.f), {3, 5, 7}, device);
  auto v = x->Slice(2, 1, 7, 2)->Transpose(0, 1);
  ASSERT_FALSE(v->IsContiguous());
  const auto version = x->Version();
  feedback.Reset();
  v->Fill(3.5f);
  EXPECT_EQ(x->Version(), version + 1);
  EXPECT_EQ(feedback.TotalCount(), 0);
  std::vector<float> expected(3 * 5 * 7, -5.f);
  for (size_t i = 0; i < expected.size(); ++i) {
    if (i % 7 % 2) {
      expected[i] = 3.5f;
    }
  }
  ExpectValues(x, expected);
  feedback.Reset();
  v->Fill(0.f);
  EXPECT_EQ(x->Version(), version + 2);
  EXPECT_EQ(feedback.TotalCount(), 0);
  for (float &value : expected) {
    if (value == 3.5f) {
      value = 0.f;
    }
  }
  ExpectValues(x, expected);
  ViewModeGuard legacy(ViewMode::kLegacy);
  feedback.Reset();
  v->Fill(2.f);
  EXPECT_EQ(x->Version(), version + 3);
  EXPECT_EQ(feedback.Count(LayoutEvent::kViewWrite), 1);
}

TEST_P(ViewAliasTest, FillDensePermutationUsesItsPhysicalSpanOnly) {
  auto x = MakeTensor(std::vector<float>(24, -5.f), {4, 2, 3}, GetDevice());
  auto v = x->Narrow(0, 1, 2)->Permute({2, 0, 1});
  ASSERT_FALSE(v->IsContiguous());
  ASSERT_EQ(v->StorageOffset(), 6);
  const auto version = x->Version();
  v->Fill(7.f);
  EXPECT_EQ(x->Version(), version + 1);
  EXPECT_EQ(LayoutFeedback::Instance().TotalCount(), 0);
  std::vector<float> expected(24, -5.f);
  for (int i = 6; i < 18; ++i) {
    expected[i] = 7.f;
  }
  ExpectValues(x, expected);
}

TEST_P(ViewAliasTest, CopyDisjointViewsWithoutContiguousStaging) {
  const auto device = GetDevice();
  auto a = MakeTensor(Iota(12, 1.f), {4, 3}, device);
  auto src = a->Narrow(0, 1, 2)->Transpose(0, 1);
  auto b = MakeTensor(std::vector<float>(12, -1.f), {4, 3}, device);
  auto same = b->Narrow(0, 1, 2)->Transpose(0, 1);
  auto &fb = LayoutFeedback::Instance();
  auto version = b->Version();
  same->CopyFrom(src);
  EXPECT_EQ(b->Version(), version + 1);
  EXPECT_EQ(fb.Count(LayoutEvent::kContiguousCopy), 0);
  EXPECT_EQ(fb.Count(LayoutEvent::kViewWrite), 1);
  ExpectValues(b, {-1, -1, -1, 4, 5, 6, 7, 8, 9, -1, -1, -1});

  auto dst = b->View({3, 4})->Slice(1, 1, 4, 2);
  for (bool broadcast : {false, true}) {
    auto from = broadcast ? src->Narrow(0, 0, 1)->Expand({3, 2}) : src;
    b->Fill(0.f);
    version = b->Version();
    fb.Reset();
    dst->CopyFrom(from);
    EXPECT_EQ(b->Version(), version + 1);
    if (device.IsCPU() || device.type() == Device::DeviceType::kCUDA) {
      EXPECT_EQ(fb.Count(LayoutEvent::kContiguousCopy), 0);
      EXPECT_EQ(fb.Count(LayoutEvent::kViewWrite), 1);
      EXPECT_EQ(fb.Dispatches(LayoutEvent::kViewWrite), device.IsCPU() ? 0 : 1);
    }
    if (broadcast) {
      ExpectValues(b, {0, 4, 0, 7, 0, 4, 0, 7, 0, 4, 0, 7});
    } else {
      ExpectValues(b, {0, 4, 0, 7, 0, 5, 0, 8, 0, 6, 0, 9});
    }
  }
  auto dense = MakeTensor(std::vector<float>(6, 0.f), {3, 2}, device);
  dense->CopyFrom(src);
  ExpectValues(dense, {4, 7, 5, 8, 6, 9});
  ExpectValues(a, Iota(12, 1.f));
}

TEST_P(ViewAliasTest, CopyFromIntoStridedView) {
  auto x = MakeTensor(std::vector<float>(6, 0.0f), {2, 3}, GetDevice());
  auto src = MakeTensor({1, 2, 3, 4, 5, 6}, {3, 2}, GetDevice());
  auto dst = x->Transpose(0, 1);  // [3,2] view of x
  dst->CopyFrom(src);
  EXPECT_EQ(LayoutFeedback::Instance().Count(LayoutEvent::kViewWrite), 1);
  EXPECT_EQ(LayoutFeedback::Instance().Count(LayoutEvent::kGateWriteBack), 0);
  ExpectValues(x, {1, 3, 5, 2, 4, 6});
}

TEST_P(ViewAliasTest, OverlappingCopyIsStaged) {
  auto x = MakeTensor(Iota(8), {8}, GetDevice());
  x->Narrow(0, 1, 7)->CopyFrom(x->Narrow(0, 0, 7));
  ExpectValues(x, {0, 0, 1, 2, 3, 4, 5, 6});
  EXPECT_GE(LayoutFeedback::Instance().Count(LayoutEvent::kOverlapStaged), 1);
}

TEST_P(ViewAliasTest, AliasesShareOneVersionCounter) {
  auto x = MakeTensor(Iota(6), {2, 3}, GetDevice());
  auto t = x->Transpose(0, 1);
  auto d = t->Detach();
  const auto v0 = x->Version();
  EXPECT_EQ(t->Version(), v0);
  d->Fill(1.0f);
  EXPECT_GT(x->Version(), v0);
  EXPECT_EQ(t->Version(), x->Version());
  // A materialized copy owns new storage and an independent counter.
  auto c = t->Contiguous();
  const auto vc = c->Version();
  x->Fill(2.0f);
  EXPECT_EQ(c->Version(), vc);
  ExpectValues(c, std::vector<float>(6, 1.0f));
}

TEST_P(ViewAliasTest, BucketAliasWritesBumpBoundParameterVersion) {
  // Regression for the partial bucket-alias counterexample:
  // a parameter rebound into a flat bucket gets its own VersionCounter while
  // registering its byte interval on the shared Storage, so writes through an
  // overlapping bucket view propagate to the parameter, while writes to a
  // disjoint parameter in the same bucket stay independent.
  auto bucket = MakeTensor(Iota(8), {8}, GetDevice());
  auto p1 = MakeTensor({10, 11, 12, 13}, {4}, GetDevice());
  auto p2 = MakeTensor({20, 21, 22, 23}, {4}, GetDevice());
  p1->SetData(*bucket, 0, /*preserve_data=*/true);
  p2->SetData(*bucket, 4 * sizeof(float), /*preserve_data=*/true);
  ExpectValues(bucket, {10, 11, 12, 13, 20, 21, 22, 23});

  // Disjoint write to p2 must NOT bump p1's version.
  const auto p1_v0 = p1->Version();
  {
    autograd::NoGradGuard ng;
    p2->Fill(9.0f);
  }
  EXPECT_EQ(p1->Version(), p1_v0);

  // Overlapping write through bucket.Narrow(0, 0, 4) MUST bump p1's version.
  auto v = bucket->Narrow(0, 0, 4);
  {
    autograd::NoGradGuard ng;
    v->Fill(0.0f);
  }
  EXPECT_GT(p1->Version(), p1_v0);
  ExpectValues(p1, {0, 0, 0, 0});
}

TEST_P(ViewAliasTest, DisjointBucketParametersKeepIndependentAutogradVersions) {
  auto bucket = MakeTensor(Iota(8), {8}, GetDevice());
  auto p1 = MakeTensor({1, 2, 3, 4}, {4}, GetDevice());
  auto p2 = MakeTensor({5, 6, 7, 8}, {4}, GetDevice());
  p1->SetData(*bucket, 0, /*preserve_data=*/true);
  p2->SetData(*bucket, 4 * sizeof(float), /*preserve_data=*/true);
  p1->RequiresGrad();
  auto loss = p1->Mul(p1)->Sum(0);
  {
    autograd::NoGradGuard ng;
    p2->Fill(0.0f);  // disjoint slice of the same bucket
  }
  loss->Backward();
  ASSERT_NE(p1->grad(), nullptr);
  ExpectValues(p1->grad(), {2, 4, 6, 8});
}

TEST_P(ViewAliasTest, SavedTensorVersionCheckCatchesPartialBucketAliasWrite) {
  ONLY_CPU();
  auto bucket = MakeTensor(Iota(8), {8}, GetDevice());
  auto p = MakeTensor({1, 2, 3, 4}, {4}, GetDevice());
  p->SetData(*bucket, 0, /*preserve_data=*/true);
  p->RequiresGrad();
  auto v = bucket->Narrow(0, 0, 4);
  auto loss = p->Mul(p)->Sum(0);
  {
    autograd::NoGradGuard ng;
    v->Fill(0.0f);
  }
  EXPECT_DEATH(loss->Backward(), "modified by an inplace operation");
}

TEST_P(ViewAliasTest, AliasStateRejectsInplaceWriteOnViewInAutogradGraph) {
  ONLY_CPU();
  auto x = MakeTensor({1, 2, 3, 4}, {4}, GetDevice());
  x->RequiresGrad();
  auto b = x->Mul(2.0f);
  auto v = b->Narrow(0, 0, 2);
  EXPECT_DEATH(v->Fill(0.0f), "active autograd graph");
}

TEST_P(ViewAliasTest, KernelGuardMaterializesStridedInputs) {
  auto x = MakeTensor(Iota(6), {2, 3}, GetDevice());
  auto y = x->Transpose(0, 1)->Mul(2.0f);
  EXPECT_TRUE(y->IsContiguous());
  ExpectValues(y, {0, 6, 2, 8, 4, 10});
  EXPECT_GE(LayoutFeedback::Instance().Count(LayoutEvent::kGateMaterialize), 1);
}

TEST_P(ViewAliasTest, KernelGuardWritesBackInPlaceKernels) {
  // AccumulateGrad(grad, rate, dst) is an in-place (void) kernel. Passing a
  // strided destination must update the underlying storage.
  auto base = MakeTensor(std::vector<float>(6, 1.0f), {2, 3}, GetDevice());
  auto dst = base->Transpose(0, 1);  // [3,2]
  auto grad = MakeTensor({1, 2, 3, 4, 5, 6}, {3, 2}, GetDevice());
  auto kernel =
      Dispatcher::Instance().GetKernel({GetDevice().type(), "AccumulateGrad"});
  kernel.Call<void>(grad, 1.0f, dst);
  ExpectValues(base, {2, 4, 6, 3, 5, 7});
  EXPECT_EQ(LayoutFeedback::Instance().Count(LayoutEvent::kGateWriteBack), 1);
  EXPECT_EQ(LayoutFeedback::Instance().Bytes(LayoutEvent::kGateWriteBack),
            dst->SizeInBytes());
  EXPECT_EQ(LayoutFeedback::Instance().Count(LayoutEvent::kViewWrite), 0);
  EXPECT_EQ(LayoutFeedback::Instance().TotalCount(), 2);
}

TEST_P(ViewAliasTest, MixedDtypeStackIsRejected) {
  ONLY_CPU();
  auto a = MakeTensor({1, 2}, {2}, GetDevice());
  auto b = std::make_shared<Tensor>(a->To(DataType::kBFLOAT16));
  std::vector<std::shared_ptr<Tensor>> inputs{a, b};
  EXPECT_DEATH(Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                   {GetDevice().type(), "StackForward"}, inputs, int64_t{0}),
               "all tensor arguments must share one dtype");
  // Uniform BF16 on float*-only CPU StackForward must also be rejected
  // cleanly before pointer access.
  std::vector<std::shared_ptr<Tensor>> bf16_inputs{b, b};
  EXPECT_DEATH(
      Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {GetDevice().type(), "StackForward"}, bf16_inputs, int64_t{0}),
      "CPU kernel supports FLOAT32 only");
}

TEST_P(ViewAliasTest, WritingIntoExpandedViewIsRejected) {
  ONLY_CPU();
  auto x = MakeTensor({1, 2}, {2, 1}, GetDevice());
  auto e = x->Expand({2, 3});
  EXPECT_DEATH(e->Fill(0.0f), "more than one element");
  // Initializers must also reject expanded views (even in legacy mode).
  {
    ViewModeGuard legacy(ViewMode::kLegacy);
    EXPECT_DEATH(e->Uniform(0.0f, 1.0f), "more than one element");
    EXPECT_DEATH(nn::init::Ones(e), "more than one element");
    EXPECT_DEATH(nn::init::Zeros(e), "more than one element");
  }
}

TEST_P(ViewAliasTest, InitializersWorkSafelyOnStridedViews) {
  auto x = MakeTensor(std::vector<float>(12, -1.0f), {3, 4}, GetDevice());
  auto view = x->Transpose(0, 1)->Narrow(0, 1, 2);  // columns 1..2 of x
  const auto v0 = x->Version();
  nn::init::Ones(view);
  EXPECT_GT(x->Version(), v0);
  std::vector<float> expected(12, -1.0f);
  for (int r = 0; r < 3; ++r) {
    expected[r * 4 + 1] = 1.0f;
    expected[r * 4 + 2] = 1.0f;
  }
  ExpectValues(x, expected);
}

TEST_P(ViewAliasTest, SetDataVersionZeroRebindAndReverseBucketWriteDetected) {
  ONLY_CPU();
  // Rebinding a fresh version-0 tensor to a new version-0 storage must
  // still fail SavedTensor verification via counter identity mismatch.
  auto p = MakeTensor({1, 2, 3, 4}, {4}, GetDevice());
  auto replacement = MakeTensor({9, 9, 9, 9}, {4}, GetDevice());
  p->RequiresGrad();
  auto loss = p->Mul(p)->Sum(0);
  {
    autograd::NoGradGuard ng;
    p->SetData(*replacement, 0, /*preserve_data=*/false);
  }
  EXPECT_DEATH(loss->Backward(), "modified by an inplace operation");

  // Reverse-direction write through bound parameter bumps root bucket.
  auto bucket = MakeTensor(Iota(8), {8}, GetDevice());
  auto q = MakeTensor({1, 2, 3, 4}, {4}, GetDevice());
  q->SetData(*bucket, 0, /*preserve_data=*/true);
  auto bucket_view = bucket->Narrow(0, 0, 4);
  const auto bv0 = bucket_view->Version();
  {
    autograd::NoGradGuard ng;
    q->Fill(5.0f);
  }
  EXPECT_GT(bucket_view->Version(), bv0);
}

TEST_P(ViewAliasTest, CheckpointRejectsAliasWritesAndReboundInputs) {
  ONLY_CPU();
  for (bool reentrant : {false, true}) {
    for (bool rebind : {false, true}) {
      SCOPED_TRACE(reentrant);
      SCOPED_TRACE(rebind);
      auto x = MakeTensor({1, 2}, {2}, GetDevice())->RequiresGrad();
      auto scale = MakeTensor({3, 4}, {2}, GetDevice());
      auto forward = [](const std::vector<std::shared_ptr<Tensor>> &inputs) {
        return std::vector<std::shared_ptr<Tensor>>{
            inputs[0]->Mul(inputs[2])->Sum(0)};
      };
      auto loss = utils::checkpoint::Checkpoint(forward, {x, nullptr, scale},
                                                reentrant)[0];
      {
        autograd::NoGradGuard no_grad;
        if (rebind) {
          scale->SetData(*MakeTensor({5, 6}, {2}, GetDevice()), 0, false);
        } else {
          scale->Narrow(0, 1, 1)->Fill(9.f);
        }
      }
      EXPECT_DEATH(loss->Backward(), "Checkpoint input was modified");
    }
  }
}

TEST_P(ViewAliasTest, CheckpointRejectsMutatedOrReboundCapturedParameters) {
  ONLY_CPU();
  for (bool reentrant : {false, true}) {
    for (int mode = 0; mode < 3; ++mode) {
      SCOPED_TRACE(reentrant);
      SCOPED_TRACE(mode);
      auto x = MakeTensor({1, 2}, {2}, GetDevice())->RequiresGrad();
      auto w = MakeTensor({3, 4}, {2}, GetDevice());
      auto mask = MakeTensor({0, 1}, {2}, GetDevice());
      auto forward = [w, mask, mode](
                         const std::vector<std::shared_ptr<Tensor>> &inputs) {
        if (mode == 2) {
          return std::vector<std::shared_ptr<Tensor>>{
              inputs[0]->MaskedFill(mask, 0.f)->Sum(0)};
        }
        return std::vector<std::shared_ptr<Tensor>>{inputs[0]->Mul(w)->Sum(0)};
      };
      auto loss = utils::checkpoint::Checkpoint(forward, {x}, reentrant)[0];
      {
        autograd::NoGradGuard no_grad;
        if (mode == 0) {
          w->Narrow(0, 1, 1)->Fill(9.f);
        } else if (mode == 1) {
          w->SetData(*MakeTensor({5, 6}, {2}, GetDevice()), 0, false);
        } else {
          mask->Narrow(0, 0, 1)->Fill(1.f);
        }
      }
      EXPECT_DEATH(loss->Backward(), "Checkpoint captured dependency");
    }
  }
}

TEST_P(ViewAliasTest, RawConsumersHandleExpandedStridedOffsetAndBf16Views) {
  const auto device = GetDevice();
  auto base3 = MakeTensor({1, 2, 3}, {3, 1}, device);
  auto expanded = base3->Expand({2, 3, 4});
  auto base_mat = MakeTensor(Iota(12), {3, 4}, device);
  auto transposed = base_mat->Transpose(0, 1);
  auto stepped = MakeTensor(Iota(8), {8}, device)->Slice(0, 1, 8, 2);
  auto offset = MakeTensor(Iota(6), {6}, device)->Narrow(0, 2, 3);
  auto bf16_expanded = std::make_shared<Tensor>(base3->To(DataType::kBFLOAT16))
                           ->Expand({2, 3, 4});

  // 1. Checkpoint SaveStateDictFile / LoadStateDictFile round-trip.
  const auto tmp_dir = std::filesystem::temp_directory_path() /
                       ("infinitrain_raw_consumer_" +
                        std::to_string(static_cast<int>(device.type())));
  std::filesystem::create_directories(tmp_dir);
  const auto ckpt_path = tmp_dir / "views.ckpt";
  std::unordered_map<std::string, std::shared_ptr<Tensor>> sd{
      {"expanded", expanded},
      {"transposed", transposed},
      {"stepped", stepped},
      {"offset", offset},
      {"bf16_expanded", bf16_expanded},
  };
  Checkpoint::SaveStateDictFile(ckpt_path, sd);
  auto loaded = Checkpoint::LoadStateDictFile(ckpt_path);
  ExpectValues(loaded.at("expanded"), HostValues(expanded));
  ExpectValues(loaded.at("transposed"), HostValues(transposed));
  ExpectValues(loaded.at("stepped"), HostValues(stepped));
  ExpectValues(loaded.at("offset"), HostValues(offset));
  ExpectValues(std::make_shared<Tensor>(
                   loaded.at("bf16_expanded")->To(DataType::kFLOAT32)),
               HostValues(expanded));

  // 2. DataLoader batching of expanded / transposed / stepped views.
  class ViewDataset : public Dataset {
   public:
    ViewDataset(std::vector<std::shared_ptr<Tensor>> items,
                std::vector<std::shared_ptr<Tensor>> labels)
        : items_(std::move(items)), labels_(std::move(labels)) {}
    std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> operator[](
        size_t idx) const override {
      return {items_.at(idx), labels_.at(idx)};
    }
    size_t Size() const override { return items_.size(); }

   private:
    std::vector<std::shared_ptr<Tensor>> items_;
    std::vector<std::shared_ptr<Tensor>> labels_;
  };
  auto dataset = std::make_shared<ViewDataset>(
      std::vector<std::shared_ptr<Tensor>>{expanded, expanded},
      std::vector<std::shared_ptr<Tensor>>{stepped, stepped});
  DataLoader loader(dataset, /*batch_size=*/2);
  auto it = loader.begin();
  auto [batch_x, batch_y] = *it;
  auto exp_vals = HostValues(expanded);
  std::vector<float> expected_batch_x;
  expected_batch_x.insert(expected_batch_x.end(), exp_vals.begin(),
                          exp_vals.end());
  expected_batch_x.insert(expected_batch_x.end(), exp_vals.begin(),
                          exp_vals.end());
  ExpectValues(batch_x, expected_batch_x);
  ExpectValues(batch_y, {1, 3, 5, 7, 1, 3, 5, 7});

  // 3. PrecisionChecker simple & md5 paths on expanded + BF16 views.
  class IdentityModule : public nn::Module {
   public:
    IdentityModule() : nn::Module("IdentityModule") {}
    std::vector<std::shared_ptr<Tensor>> Forward(
        const std::vector<std::shared_ptr<Tensor>> &inputs) override {
      return inputs;
    }
  };
  for (const std::string &fmt : {"simple", "md5"}) {
    utils::PrecisionCheckConfig cfg;
    cfg.level = utils::PrecisionCheckLevel::kModule;
    cfg.output_path = (tmp_dir / ("pc_" + fmt)).string();
    cfg.format = fmt;
    cfg.md5_tolerance = fmt == "md5" ? 1e-3 : 0.0;
    utils::PrecisionCheckEnv::Instance().Init(cfg);
    IdentityModule mod;
    auto outs = mod({expanded, transposed, stepped, offset, bf16_expanded});
    EXPECT_EQ(outs.size(), 5u);
    utils::PrecisionCheckConfig off;
    off.level = utils::PrecisionCheckLevel::kOff;
    utils::PrecisionCheckEnv::Instance().Init(off);
  }
  std::filesystem::remove_all(tmp_dir);
}

TEST_P(ViewAliasTest, ViewModeGuardIsThreadLocal) {
  ONLY_CPU();
  SetViewMode(ViewMode::kStrided);
  std::atomic<bool> t1_entered{false};
  std::atomic<bool> t2_checked{false};
  std::thread t1([&] {
    ViewModeGuard legacy(ViewMode::kLegacy);
    EXPECT_EQ(GetViewMode(), ViewMode::kLegacy);
    t1_entered.store(true);
    while (!t2_checked.load()) {
    }
    EXPECT_EQ(GetViewMode(), ViewMode::kLegacy);
  });
  while (!t1_entered.load()) {
  }
  EXPECT_EQ(GetViewMode(), ViewMode::kStrided);
  t2_checked.store(true);
  t1.join();
  EXPECT_EQ(GetViewMode(), ViewMode::kStrided);
}

TEST_P(ViewAliasTest, MaskedFillRejectsAliasWritesAndReboundMasks) {
  ONLY_CPU();
  for (bool rebind : {false, true}) {
    SCOPED_TRACE(rebind);
    auto x = MakeTensor({1, 2}, {2}, GetDevice())->RequiresGrad();
    auto mask = MakeTensor({0, 1}, {2}, GetDevice());
    auto loss = x->MaskedFill(mask, 0.f)->Sum(0);
    if (rebind) {
      mask->SetData(*MakeTensor({1, 0}, {2}, GetDevice()), 0, false);
    } else {
      mask->Narrow(0, 0, 1)->Fill(1.f);
    }
    EXPECT_DEATH(loss->Backward(), "modified by an inplace operation");
  }
}

TEST_P(ViewAliasTest, VoidKernelNeverWritesBackReadOnlyGradient) {
  // Overlap counterexample: AccumulateGrad(x^T, 1.0, x) must update x to x +
  // x^T and must NOT scatter the old materialized gradient back onto x^T!
  auto x = MakeTensor({1, 2, 3, 4}, {2, 2}, GetDevice());
  auto grad = x->Transpose(0, 1);  // [[1,3],[2,4]], aliases x
  auto kernel =
      Dispatcher::Instance().GetKernel({GetDevice().type(), "AccumulateGrad"});
  kernel.Call<void>(grad, 1.0f, x);
  // x + x^T = [[1+1, 2+3], [3+2, 4+4]] = [[2, 5], [5, 8]].
  ExpectValues(x, {2, 5, 5, 8});
  EXPECT_EQ(LayoutFeedback::Instance().Count(LayoutEvent::kGateWriteBack), 0);
}

TEST_P(ViewAliasTest, CachedKernelSignatureMismatchIsRejected) {
  ONLY_CPU();
  auto x = MakeTensor({1, 2}, {2}, GetDevice());
  auto kernel = Dispatcher::Instance().GetKernel({GetDevice().type(), "Fill"});
  EXPECT_DEATH(kernel.Call<int>(x, Scalar(1.0f)), "return type mismatch");
}

TEST_P(ViewAliasTest, SetDataRespectsSubviewAndInvalidatesSavedRoot) {
  ONLY_CPU();
  auto root = MakeTensor(Iota(4), {4}, GetDevice());
  auto param = MakeTensor({9}, {1}, GetDevice());
  auto sub = root->Narrow(0, 1, 2);
  EXPECT_DEATH(param->SetData(*root->Narrow(0, 0, 1), sizeof(float), false),
               "exceeds source extent");
  EXPECT_DEATH(param->SetData(*sub, 2 * sizeof(float), true),
               "exceeds source extent");
  const auto before = root->Version();
  param->SetData(*sub, sizeof(float), false);
  EXPECT_EQ(root->Version(), before + 1);
  EXPECT_EQ(param->StorageOffset(), 2);
  root->RequiresGrad();
  auto loss = root->Mul(root)->Sum(0);
  const auto saved = root->Version();
  {
    autograd::NoGradGuard no_grad;
    param->Fill(9.0f);
  }
  EXPECT_EQ(root->Version(), saved + 1);
  ExpectValues(root, {0, 1, 9, 3});
  EXPECT_DEATH(loss->Backward(), "modified by an inplace operation");
}

TEST_P(ViewAliasTest, PreservingSetDataRequiresWritableDestination) {
  ONLY_CPU();
  auto x = MakeTensor({1, 2}, {2}, GetDevice());
  x->RequiresGrad();
  auto destination = x->Mul(2.0f);
  auto param = MakeTensor({7, 8}, {2}, GetDevice());
  ASSERT_TRUE(autograd::GradMode::IsEnabled());
  EXPECT_DEATH(param->SetData(*destination, 0, true), "active autograd graph");
  {
    autograd::NoGradGuard no_grad;
    param->SetData(*destination, 0, true);
  }
  ExpectValues(destination, {7, 8});
}

TEST_P(ViewAliasTest, RejectsMismatchedRegisteredDeviceBeforeMaterializing) {
  // Exercise the registered-device check even in CPU-only builds.
  ONLY_CPU();
  auto x = MakeTensor(Iota(4), {2, 2}, GetDevice())->Transpose(0, 1);
  const std::string name = "Fill";
  kernel_guard::Scope scope(&name, Device::DeviceType::kPrivateUse1, true);
  EXPECT_DEATH(scope.Prepare(0, x), "does not match registered kernel device");
}

TEST_P(ViewAliasTest, CachedCpuFillRejectsAcceleratorTensor) {
  SKIP_CPU();
  auto kernel =
      Dispatcher::Instance().GetKernel({Device::DeviceType::kCPU, "Fill"});
  auto x = MakeTensor({1, 2}, {2}, GetDevice());
  EXPECT_DEATH(kernel.Call<void>(x, Scalar(1.0f)),
               "does not match registered kernel device");
}

TEST_P(ViewAliasTest, AdamRejectsEveryOverlappingWritablePair) {
  ONLY_CPU();
  auto kernel = Dispatcher::Instance().GetKernel(
      {GetDevice().type(), "AdamAccumulateGrad"});
  auto storage = MakeTensor(Iota(8), {8}, GetDevice());
  auto left = storage->Narrow(0, 0, 3);
  auto right = storage->Narrow(0, 1, 3);
  auto disjoint = storage->Narrow(0, 5, 3);
  auto grad = MakeTensor({1, 1, 1}, {3}, GetDevice());
  auto step = [&](const auto &param, const auto &m, const auto &v) {
    kernel.Call<void>(grad, param, m, v, 0.01f, 0.9f, 0.999f, 1e-8f,
                      int64_t{1});
  };
  EXPECT_DEATH(step(left, right, disjoint),
               "writable tensor arguments overlap");
  EXPECT_DEATH(step(left, disjoint, right),
               "writable tensor arguments overlap");
  EXPECT_DEATH(step(disjoint, left, right),
               "writable tensor arguments overlap");
  EXPECT_DEATH(step(disjoint, left, left), "writable tensor arguments overlap");
  auto strided = storage->Slice(0, 0, 6, 2);
  EXPECT_DEATH(step(strided, right, disjoint),
               "writable tensor arguments overlap");
  step(left, disjoint, MakeTensor({0, 0, 0}, {3}, GetDevice()));
}

TEST_P(ViewAliasTest, PreservingSetDataAllowsDisjointProtectedBucketRegion) {
  auto bucket = MakeTensor({0, 0, 0, 0}, {4}, GetDevice());
  auto p0 = MakeTensor({1, 2}, {2}, GetDevice())->RequiresGrad();
  p0->SetData(*bucket, 0, /*preserve_data=*/true);
  // Put p0's interval [0, 8) into an active autograd graph via a view.
  auto active_out = p0->Narrow(0, 0, 2)->Mul(2.0f);
  (void)active_out;
  // Binding p1 into the disjoint interval [8, 16) with preserve_data=true
  // must succeed even while GradMode is enabled.
  auto p1 = MakeTensor({5, 6}, {2}, GetDevice());
  ASSERT_TRUE(autograd::GradMode::IsEnabled());
  p1->SetData(*bucket, 2 * sizeof(float), /*preserve_data=*/true);
  ExpectValues(bucket, {1, 2, 5, 6});
}

TEST_P(ViewAliasTest, DirectAcceleratorEmptyBinaryRejectedInStageA) {
  SKIP_CPU();
  auto a =
      std::make_shared<Tensor>(Shape{2, 0}, DataType::kFLOAT32, GetDevice());
  auto b =
      std::make_shared<Tensor>(Shape{1, 0}, DataType::kFLOAT32, GetDevice());
  auto kernel =
      Dispatcher::Instance().GetKernel({GetDevice().type(), "AddForward"});
  EXPECT_DEATH(kernel.Call<std::shared_ptr<Tensor>>(a, b),
               "empty tensor cannot be dispatched directly");
}

TEST_P(ViewAliasTest, UnknownVoidKernelWithTensorArgumentFailsClosed) {
  ONLY_CPU();
  auto x = MakeTensor(Iota(4), {2, 2}, GetDevice())->Transpose(0, 1);
  const std::string unknown_name = "CustomUnregisteredMutatingKernel";
  kernel_guard::Scope unknown_scope(&unknown_name, GetDevice().type(),
                                    /*returns_void=*/true);
  EXPECT_DEATH(unknown_scope.Prepare(0, x),
               "must register a writable-argument contract");

  const std::string registered_name = "CustomRegisteredMutatingKernel";
  kernel_guard::RegisterVoidKernelWritableArgs(registered_name,
                                               uint64_t{1} << 0);
  kernel_guard::Scope registered_scope(&registered_name, GetDevice().type(),
                                       /*returns_void=*/true);
  auto y = MakeTensor(Iota(4), {2, 2}, GetDevice())->Transpose(0, 1);
  registered_scope.Prepare(0, y);
  EXPECT_TRUE(registered_scope.materialized());
  registered_scope.Finish();

  // A custom registration preserves the built-in read/write contract.
  auto grad = MakeTensor(Iota(4), {4}, GetDevice());
  auto dst = MakeTensor(Iota(4), {4}, GetDevice());
  const auto before = dst->Version();
  const auto grad_before = grad->Version();
  Dispatcher::Instance().Call<void>({GetDevice().type(), "AccumulateGrad"},
                                    grad, 1.f, dst);
  EXPECT_EQ(dst->Version(), before + 1);
  EXPECT_EQ(grad->Version(), grad_before);
}

TEST_P(ViewAliasTest, EigenMatrixAndVectorGuardReadOnlyActiveGraphAndVersion) {
  ONLY_CPU();
  // Read-only tensors allow const Eigen reads but reject mutable Eigen maps.
  auto ro_mat = MakeTensor(Iota(6), {2, 3}, GetDevice());
  ro_mat->MarkReadOnly();
  EXPECT_FLOAT_EQ(std::as_const(*ro_mat).EigenMatrix().sum(), 15.0f);
  EXPECT_DEATH((void)ro_mat->EigenMatrix(), "read-only");

  auto ro_vec = MakeTensor(Iota(4), {4}, GetDevice());
  ro_vec->MarkReadOnly();
  EXPECT_FLOAT_EQ(std::as_const(*ro_vec).EigenVector().sum(), 6.0f);
  EXPECT_DEATH((void)ro_vec->EigenVector(), "read-only");

  // Active autograd graph tensors allow const Eigen reads, reject mutable
  // access under GradMode, and catch NoGradGuard Eigen writes via Version().
  auto leaf =
      MakeTensor({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2}, GetDevice())->RequiresGrad();
  auto y = leaf->Mul(leaf);
  EXPECT_FLOAT_EQ(std::as_const(*y).EigenMatrix().sum(), 30.0f);
  EXPECT_DEATH((void)y->EigenMatrix(), "active autograd graph");

  const uint64_t v0 = leaf->Version();
  {
    autograd::NoGradGuard no_grad;
    leaf->EigenMatrix()(0, 0) = 99.0f;
  }
  EXPECT_GT(leaf->Version(), v0);
  auto loss = y->Sum(0)->Sum(0);
  EXPECT_DEATH(loss->Backward(), "modified by an inplace operation");

  // Mutable EigenVector writes also bump version and propagate to overlapping
  // storage bucket aliases.
  auto bucket = MakeTensor(Iota(4), {4}, GetDevice());
  auto p0 = MakeTensor({0.0f, 0.0f}, {2}, GetDevice());
  p0->SetData(*bucket, 0, /*preserve_data=*/true);
  const uint64_t bv0 = bucket->Version();
  {
    autograd::NoGradGuard no_grad;
    p0->EigenVector()(0, 1) = 42.0f;
  }
  EXPECT_GT(bucket->Version(), bv0);
  EXPECT_FLOAT_EQ(std::as_const(*bucket).EigenVector()(0, 1), 42.0f);
}

INFINI_TRAIN_REGISTER_TEST(ViewAliasTest);
