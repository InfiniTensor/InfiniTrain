#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/amp/grad_scaler.h"
#include "infini_train/include/autocast.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/flatten.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;
namespace nn = infini_train::nn;

namespace {

std::vector<float> CopyToHostFloat(const std::shared_ptr<Tensor> &tensor) {
  auto fp32 = tensor->Dtype() == DataType::kFLOAT32
                  ? tensor
                  : std::make_shared<Tensor>(tensor->To(DataType::kFLOAT32));
  auto cpu = fp32->To(Device());
  core::GetDeviceGuardImpl(tensor->GetDevice().type())
      ->SynchronizeDevice(tensor->GetDevice());
  const auto *ptr = static_cast<const float *>(cpu.DataPtr());
  return std::vector<float>(ptr, ptr + cpu.NumElements());
}

void FillRandomNormal(const std::shared_ptr<Tensor> &tensor, uint32_t seed,
                      float stddev = 0.25f) {
  std::mt19937 gen(seed);
  std::normal_distribution<float> dist(0.0f, stddev);
  std::vector<float> vals(tensor->NumElements());
  for (float &v : vals) {
    v = dist(gen);
  }
  auto host = std::make_shared<Tensor>(vals.data(), tensor->Dims(),
                                       DataType::kFLOAT32, Device());
  if (tensor->Dtype() != DataType::kFLOAT32) {
    auto cast_host = std::make_shared<Tensor>(host->To(tensor->Dtype()));
    tensor->CopyFrom(cast_host->To(tensor->GetDevice()));
  } else {
    tensor->CopyFrom(host->To(tensor->GetDevice()));
  }
}

void RunVisionBlockAmpCheck(Device device, DataType amp_dtype) {
  core::DeviceGuard guard(device);

  nn::Conv2d conv1(3, 8, /*kernel_size=*/3, /*stride=*/1, /*padding=*/1,
                   /*dilation=*/1, /*groups=*/1, /*bias=*/false, device);
  nn::BatchNorm2d bn1(8, 1e-5f, 0.1f, /*affine=*/true,
                      /*track_running_stats=*/true, device);
  nn::ReLU relu;
  nn::Conv2d conv2(8, 8, /*kernel_size=*/3, /*stride=*/1, /*padding=*/1,
                   /*dilation=*/1, /*groups=*/1, /*bias=*/true, device);
  nn::BatchNorm2d bn2(8, 1e-5f, 0.1f, /*affine=*/true,
                      /*track_running_stats=*/true, device);
  nn::ReLU6 relu6;
  nn::MaxPool2d maxpool(/*kernel_size=*/2, /*stride=*/2, /*padding=*/0);
  nn::AdaptiveAvgPool2d avgpool(1);
  nn::Flatten flatten(1);
  nn::Linear fc(8, 4, /*bias=*/true, device);
  nn::CrossEntropyLoss loss_fn;
  loss_fn.To(device);

  conv1.Train();
  bn1.Train();
  conv2.Train();
  bn2.Train();

  std::vector<std::shared_ptr<Tensor>> params;
  for (auto *mod :
       {static_cast<nn::Module *>(&conv1), static_cast<nn::Module *>(&bn1),
        static_cast<nn::Module *>(&conv2), static_cast<nn::Module *>(&bn2),
        static_cast<nn::Module *>(&fc)}) {
    for (const auto &p : mod->Parameters()) {
      params.push_back(p);
    }
  }
  ASSERT_FALSE(params.empty());

  std::vector<std::vector<float>> initial_params;
  initial_params.reserve(params.size());
  for (const auto &p : params) {
    ASSERT_EQ(p->Dtype(), DataType::kFLOAT32);
    initial_params.push_back(CopyToHostFloat(p));
  }

  optimizers::SGD optimizer(params, /*learning_rate=*/0.05f, /*momentum=*/0.9f,
                            /*weight_decay=*/1e-4f);

  auto x = std::make_shared<Tensor>(std::vector<int64_t>{4, 3, 8, 8},
                                    DataType::kFLOAT32, device,
                                    /*requires_grad=*/true);
  FillRandomNormal(x, /*seed=*/123, 0.5f);

  auto labels_cpu = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                             DataType::kINT64, Device());
  auto *lbl_ptr = static_cast<int64_t *>(labels_cpu->DataPtr());
  lbl_ptr[0] = 0;
  lbl_ptr[1] = 1;
  lbl_ptr[2] = 2;
  lbl_ptr[3] = 3;
  auto labels = std::make_shared<Tensor>(labels_cpu->To(device));

  optimizer.ZeroGrad();
  std::shared_ptr<Tensor> loss;
  {
    AutocastGuard autocast_guard(device.type(), amp_dtype);
    auto h1 = conv1({x})[0];
    EXPECT_EQ(h1->Dtype(), amp_dtype);
    auto b1 = bn1({h1})[0];
    EXPECT_EQ(b1->Dtype(), amp_dtype);
    auto r1 = relu({b1})[0];
    EXPECT_EQ(r1->Dtype(), amp_dtype);
    auto h2 = conv2({r1})[0];
    EXPECT_EQ(h2->Dtype(), amp_dtype);
    auto b2 = bn2({h2})[0];
    EXPECT_EQ(b2->Dtype(), amp_dtype);
    auto res = b2 + r1;
    EXPECT_EQ(res->Dtype(), amp_dtype);
    auto r6 = relu6({res})[0];
    EXPECT_EQ(r6->Dtype(), amp_dtype);
    auto mp = maxpool({r6})[0];
    EXPECT_EQ(mp->Dtype(), amp_dtype);
    auto ap = avgpool({mp})[0];
    EXPECT_EQ(ap->Dtype(), amp_dtype);
    auto fl = flatten({ap})[0];
    EXPECT_EQ(fl->Dtype(), amp_dtype);
    auto logits = fc({fl})[0];
    EXPECT_EQ(logits->Dtype(), amp_dtype);
    loss = loss_fn({logits, labels})[0];
    EXPECT_EQ(loss->Dtype(), DataType::kFLOAT32);
  }

  const auto loss_vals = CopyToHostFloat(loss);
  ASSERT_EQ(loss_vals.size(), 1u);
  EXPECT_TRUE(std::isfinite(loss_vals[0]));

  loss->Backward();

  // Master parameters and their accumulated gradients must remain FP32.
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_EQ(x->grad()->Dtype(), DataType::kFLOAT32);

  for (const auto &p : params) {
    EXPECT_EQ(p->Dtype(), DataType::kFLOAT32);
    ASSERT_NE(p->grad(), nullptr);
    EXPECT_EQ(p->grad()->Dtype(), DataType::kFLOAT32);
    const auto g_vals = CopyToHostFloat(p->grad());
    for (float v : g_vals) {
      ASSERT_TRUE(std::isfinite(v));
    }
  }

  // BatchNorm running stats stay FP32 and num_batches_tracked advances.
  for (const auto *bn : {&bn1, &bn2}) {
    auto rm = bn->buffer(nn::BatchNorm2d::kBufferRunningMeanName);
    auto rv = bn->buffer(nn::BatchNorm2d::kBufferRunningVarName);
    auto nbt = bn->buffer(nn::BatchNorm2d::kBufferNumBatchesTrackedName);
    EXPECT_EQ(rm->Dtype(), DataType::kFLOAT32);
    EXPECT_EQ(rv->Dtype(), DataType::kFLOAT32);
    EXPECT_EQ(nbt->Dtype(), DataType::kINT64);
    auto nbt_cpu = nbt->To(Device());
    EXPECT_EQ(*static_cast<const int64_t *>(nbt_cpu.DataPtr()), 1);
  }

  optimizer.Step();

  bool any_weight_changed = false;
  for (size_t i = 0; i < params.size(); ++i) {
    EXPECT_EQ(params[i]->Dtype(), DataType::kFLOAT32);
    const auto updated = CopyToHostFloat(params[i]);
    for (size_t j = 0; j < updated.size(); ++j) {
      ASSERT_TRUE(std::isfinite(updated[j]));
      if (std::fabs(updated[j] - initial_params[i][j]) > 1e-7f) {
        any_weight_changed = true;
      }
    }
  }
  EXPECT_TRUE(any_weight_changed);
}

void RunMixedDtypeResidualFanOutCheck(Device device, DataType amp_dtype) {
  core::DeviceGuard guard(device);
  nn::Conv2d conv(4, 4, /*kernel_size=*/3, /*stride=*/1, /*padding=*/1,
                  /*dilation=*/1, /*groups=*/1, /*bias=*/false, device);
  nn::AdaptiveAvgPool2d avgpool(1);
  nn::Flatten flatten(1);
  nn::CrossEntropyLoss loss_fn;
  loss_fn.To(device);

  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 4, 6, 6},
                                    DataType::kFLOAT32, device,
                                    /*requires_grad=*/true);
  FillRandomNormal(x, /*seed=*/321, 0.5f);

  auto labels_cpu = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                             DataType::kINT64, Device());
  auto *lbl_ptr = static_cast<int64_t *>(labels_cpu->DataPtr());
  lbl_ptr[0] = 1;
  lbl_ptr[1] = 3;
  auto labels = std::make_shared<Tensor>(labels_cpu->To(device));

  // Non-leaf FP32 stem feeds both an autocast Conv2d branch (amp_dtype) and an
  // identity Add branch (FP32), exercising Function::BackwardPartial dtype
  // restoration before AccumulateGrad merges both branches.
  auto stem = x * 1.0f;
  EXPECT_EQ(stem->Dtype(), DataType::kFLOAT32);

  std::shared_ptr<Tensor> loss;
  {
    AutocastGuard autocast_guard(device.type(), amp_dtype);
    auto branch = conv({stem})[0];
    EXPECT_EQ(branch->Dtype(), amp_dtype);
    auto merged = branch + stem;
    EXPECT_EQ(merged->Dtype(), DataType::kFLOAT32);
    auto logits = flatten(avgpool({merged}))[0];
    loss = loss_fn({logits, labels})[0];
  }

  loss->Backward();
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_EQ(x->grad()->Dtype(), DataType::kFLOAT32);
  const auto gx = CopyToHostFloat(x->grad());
  bool any_nonzero = false;
  for (float v : gx) {
    ASSERT_TRUE(std::isfinite(v));
    if (std::fabs(v) > 1e-7f) {
      any_nonzero = true;
    }
  }
  EXPECT_TRUE(any_nonzero);
}

}  // namespace

class AmpAutocastTest : public infini_train::test::InfiniTrainTest {};

TEST_P(AmpAutocastTest, ParseDtypeSupportsFP32BF16FP16) {
  EXPECT_EQ(ParseDtype("float32"), DataType::kFLOAT32);
  EXPECT_EQ(ParseDtype("bfloat16"), DataType::kBFLOAT16);
  EXPECT_EQ(ParseDtype("float16"), DataType::kFLOAT16);
  EXPECT_EQ(ParseDtype(kDtypeFP16), DataType::kFLOAT16);
}

TEST_P(AmpAutocastTest, VisionBlockEndToEndBF16) {
  RunVisionBlockAmpCheck(GetDevice(), DataType::kBFLOAT16);
}

TEST_P(AmpAutocastTest, VisionBlockEndToEndFP16) {
  RunVisionBlockAmpCheck(GetDevice(), DataType::kFLOAT16);
}

TEST_P(AmpAutocastTest, MixedDtypeResidualFanOutBackward) {
  RunMixedDtypeResidualFanOutCheck(GetDevice(), DataType::kBFLOAT16);
  RunMixedDtypeResidualFanOutCheck(GetDevice(), DataType::kFLOAT16);
}

TEST_P(AmpAutocastTest, GradScalerFiniteStepAndGrowth) {
  const Device device = GetDevice();
  core::DeviceGuard guard(device);

  auto p0 = std::make_shared<Tensor>(std::vector<int64_t>{32},
                                     DataType::kFLOAT32, device, true);
  auto p1 = std::make_shared<Tensor>(std::vector<int64_t>{17},
                                     DataType::kFLOAT32, device, true);
  p0->Fill(10.0f);
  p1->Fill(-5.0f);

  optimizers::SGD sgd({p0, p1}, /*learning_rate=*/0.1f, /*momentum=*/0.0f,
                      /*weight_decay=*/0.0f);

  amp::GradScalerOptions opts;
  opts.enabled = true;
  opts.init_scale = 8.0f;
  opts.growth_factor = 2.0f;
  opts.backoff_factor = 0.5f;
  opts.growth_interval = 2;
  amp::GradScaler scaler(opts);

  EXPECT_TRUE(scaler.enabled());
  EXPECT_FLOAT_EQ(scaler.scale(), 8.0f);
  EXPECT_EQ(scaler.growth_tracker(), 0);
  EXPECT_EQ(scaler.skipped_steps(), 0);

  // Verify Scale() multiplies scalar loss by current scale.
  auto loss = std::make_shared<Tensor>(std::vector<int64_t>{},
                                       DataType::kFLOAT32, device, true);
  loss->Fill(1.5f);
  auto scaled_loss = scaler.Scale(loss);
  const auto sl = CopyToHostFloat(scaled_loss);
  ASSERT_EQ(sl.size(), 1u);
  EXPECT_FLOAT_EQ(sl[0], 12.0f);

  // Step 1: scaled grad = 32.0 -> unscaled = 4.0 -> param -= 0.4.
  auto g0 = std::make_shared<Tensor>(std::vector<int64_t>{32},
                                     DataType::kFLOAT32, device);
  auto g1 = std::make_shared<Tensor>(std::vector<int64_t>{17},
                                     DataType::kFLOAT32, device);
  g0->Fill(32.0f);
  g1->Fill(-16.0f);
  p0->set_grad(g0);
  p1->set_grad(g1);

  EXPECT_TRUE(scaler.Step(&sgd));
  scaler.Update();
  EXPECT_FLOAT_EQ(scaler.scale(), 8.0f);
  EXPECT_EQ(scaler.growth_tracker(), 1);
  EXPECT_EQ(scaler.skipped_steps(), 0);

  for (float v : CopyToHostFloat(p0)) {
    EXPECT_NEAR(v, 9.6f, 1e-5f);
  }
  for (float v : CopyToHostFloat(p1)) {
    EXPECT_NEAR(v, -4.8f, 1e-5f);
  }

  // Step 2: triggers growth_interval == 2 -> scale doubles to 16.0.
  g0->Fill(32.0f);
  g1->Fill(-16.0f);
  p0->set_grad(g0);
  p1->set_grad(g1);

  EXPECT_TRUE(scaler.Step(&sgd));
  scaler.Update();
  EXPECT_FLOAT_EQ(scaler.scale(), 16.0f);
  EXPECT_EQ(scaler.growth_tracker(), 0);
  EXPECT_EQ(scaler.skipped_steps(), 0);

  for (float v : CopyToHostFloat(p0)) {
    EXPECT_NEAR(v, 9.2f, 1e-5f);
  }
  for (float v : CopyToHostFloat(p1)) {
    EXPECT_NEAR(v, -4.6f, 1e-5f);
  }
}

TEST_P(AmpAutocastTest, GradScalerSkipsInfAndNaNAndBacksOff) {
  const Device device = GetDevice();
  core::DeviceGuard guard(device);

  auto p0 = std::make_shared<Tensor>(std::vector<int64_t>{64},
                                     DataType::kFLOAT32, device, true);
  auto p1 = std::make_shared<Tensor>(std::vector<int64_t>{19},
                                     DataType::kFLOAT32, device, true);
  p0->Fill(3.0f);
  p1->Fill(-2.0f);

  optimizers::SGD sgd({p0, p1}, /*learning_rate=*/0.1f, /*momentum=*/0.0f,
                      /*weight_decay=*/0.0f);

  amp::GradScalerOptions opts;
  opts.enabled = true;
  opts.init_scale = 1024.0f;
  opts.backoff_factor = 0.5f;
  opts.growth_interval = 4;
  amp::GradScaler scaler(opts);

  // One finite step to advance growth_tracker to 1.
  auto g0 = std::make_shared<Tensor>(std::vector<int64_t>{64},
                                     DataType::kFLOAT32, device);
  auto g1 = std::make_shared<Tensor>(std::vector<int64_t>{19},
                                     DataType::kFLOAT32, device);
  g0->Fill(1024.0f);
  g1->Fill(1024.0f);
  p0->set_grad(g0);
  p1->set_grad(g1);
  EXPECT_TRUE(scaler.Step(&sgd));
  scaler.Update();
  EXPECT_EQ(scaler.growth_tracker(), 1);
  const auto p0_before_inf = CopyToHostFloat(p0);
  const auto p1_before_inf = CopyToHostFloat(p1);

  // Inject +Inf into p0's gradient -> must skip step, keep weights unchanged,
  // halve scale, and reset growth_tracker to 0.
  std::vector<float> inf_vals(64, 1.0f);
  inf_vals[37] = std::numeric_limits<float>::infinity();
  auto g0_inf = std::make_shared<Tensor>(
      inf_vals.data(), std::vector<int64_t>{64}, DataType::kFLOAT32, device);
  g1->Fill(1.0f);
  p0->set_grad(g0_inf);
  p1->set_grad(g1);

  EXPECT_FALSE(scaler.Step(&sgd));
  scaler.Update();
  EXPECT_EQ(scaler.skipped_steps(), 1);
  EXPECT_FLOAT_EQ(scaler.scale(), 512.0f);
  EXPECT_EQ(scaler.growth_tracker(), 0);
  EXPECT_EQ(CopyToHostFloat(p0), p0_before_inf);
  EXPECT_EQ(CopyToHostFloat(p1), p1_before_inf);

  // Inject NaN into p1's unaligned tail element -> must skip and halve again.
  std::vector<float> nan_vals(19, 1.0f);
  nan_vals[18] = std::numeric_limits<float>::quiet_NaN();
  g0->Fill(1.0f);
  auto g1_nan = std::make_shared<Tensor>(
      nan_vals.data(), std::vector<int64_t>{19}, DataType::kFLOAT32, device);
  p0->set_grad(g0);
  p1->set_grad(g1_nan);

  EXPECT_FALSE(scaler.Step(&sgd));
  scaler.Update();
  EXPECT_EQ(scaler.skipped_steps(), 2);
  EXPECT_FLOAT_EQ(scaler.scale(), 256.0f);
  EXPECT_EQ(scaler.growth_tracker(), 0);
  EXPECT_EQ(CopyToHostFloat(p0), p0_before_inf);
  EXPECT_EQ(CopyToHostFloat(p1), p1_before_inf);

  // Disabled GradScaler must be a transparent passthrough.
  amp::GradScalerOptions disabled_opts;
  disabled_opts.enabled = false;
  amp::GradScaler disabled_scaler(disabled_opts);
  auto loss = std::make_shared<Tensor>(std::vector<int64_t>{},
                                       DataType::kFLOAT32, device);
  loss->Fill(2.0f);
  EXPECT_EQ(disabled_scaler.Scale(loss).get(), loss.get());
  g0->Fill(1.0f);
  g1->Fill(1.0f);
  p0->set_grad(g0);
  p1->set_grad(g1);
  EXPECT_TRUE(disabled_scaler.Step(&sgd));
  disabled_scaler.Update();
  EXPECT_EQ(disabled_scaler.skipped_steps(), 0);
}

TEST_P(AmpAutocastTest, GradScalerMultiBatchAndLargeTensorPaths) {
  const Device device = GetDevice();
  core::DeviceGuard guard(device);

  // 170 tensors exceeds the CUDA kMaxMultiTensorAmp=160 batch limit (forces 2
  // multi-tensor kernel launches and exercises all 3 aligned_mask words), and
  // tensor 0 has 20,000 elements (> 16,384) to cover multi-block grid-stride +
  // 16-byte aligned vectorized unscaling.
  constexpr size_t kNumParams = 170;
  constexpr int64_t kLargeElems = 20000;
  std::vector<std::shared_ptr<Tensor>> params;
  params.reserve(kNumParams);
  for (size_t i = 0; i < kNumParams; ++i) {
    const int64_t n = (i == 0) ? kLargeElems : (16 + static_cast<int64_t>(i));
    auto p = std::make_shared<Tensor>(std::vector<int64_t>{n},
                                      DataType::kFLOAT32, device, true);
    p->Fill(5.0f);
    params.push_back(std::move(p));
  }

  optimizers::SGD sgd(params, /*learning_rate=*/0.1f, /*momentum=*/0.0f,
                      /*weight_decay=*/0.0f);

  amp::GradScalerOptions opts;
  opts.enabled = true;
  opts.init_scale = 16.0f;
  opts.growth_interval = 4;
  amp::GradScaler scaler(opts);

  // 1. All 170 finite grads: every tensor across both launch chunks must
  //    unscale from 32.0 -> 2.0 and update param from 5.0 -> 4.8.
  for (size_t i = 0; i < kNumParams; ++i) {
    auto g =
        std::make_shared<Tensor>(params[i]->Dims(), DataType::kFLOAT32, device);
    g->Fill(32.0f);
    params[i]->set_grad(std::move(g));
  }
  EXPECT_TRUE(scaler.Step(&sgd));
  scaler.Update();
  EXPECT_EQ(scaler.skipped_steps(), 0);
  EXPECT_EQ(scaler.growth_tracker(), 1);
  for (size_t idx : {size_t{0}, size_t{63}, size_t{64}, size_t{159},
                     size_t{160}, size_t{169}}) {
    const auto vals = CopyToHostFloat(params[idx]);
    EXPECT_NEAR(vals.front(), 4.8f, 1e-5f);
    EXPECT_NEAR(vals[vals.size() / 2], 4.8f, 1e-5f);
    EXPECT_NEAR(vals.back(), 4.8f, 1e-5f);
  }

  // 2. Inject +Inf in the middle of the 20,000-element tensor (chunk 0) -> must
  //    skip the step, keep all 170 weights unchanged, and halve the scale.
  std::vector<float> large_inf(static_cast<size_t>(kLargeElems), 16.0f);
  large_inf[10003] = std::numeric_limits<float>::infinity();
  params[0]->set_grad(std::make_shared<Tensor>(
      large_inf.data(), std::vector<int64_t>{kLargeElems}, DataType::kFLOAT32,
      device));
  for (size_t i = 1; i < kNumParams; ++i) {
    auto g =
        std::make_shared<Tensor>(params[i]->Dims(), DataType::kFLOAT32, device);
    g->Fill(16.0f);
    params[i]->set_grad(std::move(g));
  }
  EXPECT_FALSE(scaler.Step(&sgd));
  scaler.Update();
  EXPECT_EQ(scaler.skipped_steps(), 1);
  EXPECT_FLOAT_EQ(scaler.scale(), 8.0f);
  EXPECT_EQ(scaler.growth_tracker(), 0);
  for (size_t idx : {size_t{0}, size_t{160}, size_t{169}}) {
    const auto vals = CopyToHostFloat(params[idx]);
    EXPECT_NEAR(vals.front(), 4.8f, 1e-5f);
    EXPECT_NEAR(vals.back(), 4.8f, 1e-5f);
  }

  // 3. Inject NaN in tensor #165 (second multi-tensor launch batch >= 160) ->
  //    must also skip and back off scale to 4.0.
  for (size_t i = 0; i < kNumParams; ++i) {
    if (i == 165) {
      std::vector<float> nan_buf(params[i]->NumElements(), 8.0f);
      nan_buf[nan_buf.size() / 2] = std::numeric_limits<float>::quiet_NaN();
      params[i]->set_grad(std::make_shared<Tensor>(
          nan_buf.data(), params[i]->Dims(), DataType::kFLOAT32, device));
    } else {
      auto g = std::make_shared<Tensor>(params[i]->Dims(), DataType::kFLOAT32,
                                        device);
      g->Fill(8.0f);
      params[i]->set_grad(std::move(g));
    }
  }
  EXPECT_FALSE(scaler.Step(&sgd));
  scaler.Update();
  EXPECT_EQ(scaler.skipped_steps(), 2);
  EXPECT_FLOAT_EQ(scaler.scale(), 4.0f);
  EXPECT_EQ(scaler.growth_tracker(), 0);
  EXPECT_NEAR(CopyToHostFloat(params[165]).front(), 4.8f, 1e-5f);
}

TEST_P(AmpAutocastTest,
       GradScalerDetectsFP16DowncastOverflowWhenScaleBelowOne) {
  const Device device = GetDevice();
  core::DeviceGuard guard(device);

  auto p_fp32 = std::make_shared<Tensor>(std::vector<int64_t>{16},
                                         DataType::kFLOAT32, device);
  p_fp32->Fill(4.0f);
  auto p = std::make_shared<Tensor>(p_fp32->To(DataType::kFLOAT16));
  p->RequiresGrad();

  auto g_fp32 = std::make_shared<Tensor>(std::vector<int64_t>{16},
                                         DataType::kFLOAT32, device);
  g_fp32->Fill(1000.0f);
  auto g = std::make_shared<Tensor>(g_fp32->To(DataType::kFLOAT16));
  p->set_grad(g);

  optimizers::SGD sgd({p}, /*learning_rate=*/0.1f, 0.0f, 0.0f);

  // scale = 0.01 < 1.0 -> inv_scale = 100.0 -> unscaled = 100000.0 (finite in
  // FP32, overflows to +Inf when stored back into FP16).
  amp::GradScalerOptions opts;
  opts.enabled = true;
  opts.init_scale = 0.01f;
  opts.backoff_factor = 0.5f;
  opts.growth_interval = 4;
  amp::GradScaler scaler(opts);

  EXPECT_FALSE(scaler.Step(&sgd));
  scaler.Update();
  EXPECT_EQ(scaler.skipped_steps(), 1);
  EXPECT_FLOAT_EQ(scaler.scale(), 0.005f);
  for (float v : CopyToHostFloat(p)) {
    EXPECT_FLOAT_EQ(v, 4.0f);
  }
}

TEST_P(AmpAutocastTest, GradScalerRejectsMismatchedOptimizerOnStep) {
  ONLY_CPU();
  auto p0 = std::make_shared<Tensor>(std::vector<int64_t>{8},
                                     DataType::kFLOAT32, GetDevice(), true);
  auto p1 = std::make_shared<Tensor>(std::vector<int64_t>{8},
                                     DataType::kFLOAT32, GetDevice(), true);
  p0->Fill(1.0f);
  p1->Fill(1.0f);
  auto g0 = std::make_shared<Tensor>(std::vector<int64_t>{8},
                                     DataType::kFLOAT32, GetDevice());
  auto g1 = std::make_shared<Tensor>(std::vector<int64_t>{8},
                                     DataType::kFLOAT32, GetDevice());
  g0->Fill(2.0f);
  g1->Fill(2.0f);
  p0->set_grad(g0);
  p1->set_grad(g1);

  optimizers::SGD opt_a({p0}, 0.1f);
  optimizers::SGD opt_b({p1}, 0.1f);

  amp::GradScalerOptions opts;
  opts.enabled = true;
  opts.init_scale = 4.0f;
  amp::GradScaler scaler(opts);

  scaler.UnscaleGrads(&opt_a);
  EXPECT_DEATH(scaler.Step(&opt_b), "different optimizer");
}

TEST_P(AmpAutocastTest, AutocastGuardDisabledDeviceCheckAndNoGradClone) {
  const Device device = GetDevice();
  core::DeviceGuard guard(device);

  nn::Conv2d conv(3, 4, /*kernel_size=*/3, /*stride=*/1, /*padding=*/1,
                  /*dilation=*/1, /*groups=*/1, /*bias=*/false, device);
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 4, 4},
                                    DataType::kFLOAT32, device, true);
  x->Fill(0.5f);

  // 1. Disabled AutocastGuard constructor is a no-op.
  {
    AutocastGuard disabled_guard(device.type(), DataType::kBFLOAT16,
                                 /*enabled=*/false);
    EXPECT_FALSE(disabled_guard.IsEnabled());
    auto y = conv({x})[0];
    EXPECT_EQ(y->Dtype(), DataType::kFLOAT32);
  }

  // 2. AutocastGuard targeting a different device type leaves tensors
  // untouched.
  const Device::DeviceType other_device_type =
      device.type() == Device::DeviceType::kCPU ? Device::DeviceType::kCUDA
                                                : Device::DeviceType::kCPU;
  {
    AutocastGuard mismatched_guard(other_device_type, DataType::kBFLOAT16);
    auto y = conv({x})[0];
    EXPECT_EQ(y->Dtype(), DataType::kFLOAT32);
  }

  // 3. AutocastContext::Autocast casts compute inputs without cloning/casting
  //    an existing parameter grad_ tensor.
  auto weight = conv.parameter(nn::Conv2d::kParamWeightName);
  auto existing_grad =
      std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32, device);
  existing_grad->Fill(42.0f);
  weight->set_grad(existing_grad);

  {
    AutocastGuard active_guard(device.type(), DataType::kBFLOAT16);
    auto weight_arg = weight;
    tls_autocast_context.Autocast("Conv2d", weight_arg);
    EXPECT_EQ(weight_arg->Dtype(), DataType::kBFLOAT16);
    EXPECT_TRUE(weight_arg->requires_grad());
    EXPECT_EQ(weight_arg->grad(), nullptr);
    ASSERT_NE(weight->grad(), nullptr);
    EXPECT_EQ(weight->grad().get(), existing_grad.get());
    EXPECT_EQ(weight->grad()->Dtype(), DataType::kFLOAT32);
    EXPECT_FLOAT_EQ(CopyToHostFloat(weight->grad())[0], 42.0f);
  }
}

TEST_P(AmpAutocastTest, GradScalerStateDictRoundTrip) {
  const Device device = GetDevice();
  core::DeviceGuard guard(device);

  auto p = std::make_shared<Tensor>(std::vector<int64_t>{8}, DataType::kFLOAT32,
                                    device, true);
  p->Fill(1.0f);
  optimizers::SGD sgd({p}, /*learning_rate=*/0.1f, 0.0f, 0.0f);

  amp::GradScalerOptions opts;
  opts.enabled = true;
  opts.init_scale = 256.0f;
  opts.growth_interval = 3;
  amp::GradScaler scaler(opts);

  // One overflow (scale 256 -> 128, skipped=1) then two finite steps
  // (growth_tracker=2).
  std::vector<float> inf_buf(8, 1.0f);
  inf_buf[2] = std::numeric_limits<float>::infinity();
  p->set_grad(std::make_shared<Tensor>(inf_buf.data(), std::vector<int64_t>{8},
                                       DataType::kFLOAT32, device));
  EXPECT_FALSE(scaler.Step(&sgd));
  scaler.Update();

  for (int s = 0; s < 2; ++s) {
    auto g = std::make_shared<Tensor>(std::vector<int64_t>{8},
                                      DataType::kFLOAT32, device);
    g->Fill(128.0f);
    p->set_grad(std::move(g));
    EXPECT_TRUE(scaler.Step(&sgd));
    scaler.Update();
  }
  const amp::GradScalerState saved = scaler.StateDict();
  EXPECT_FLOAT_EQ(saved.scale, 128.0f);
  EXPECT_EQ(saved.growth_tracker, 2);
  EXPECT_EQ(saved.skipped_steps, 1);

  amp::GradScaler restored(opts);
  restored.LoadStateDict(saved);
  EXPECT_FLOAT_EQ(restored.scale(), 128.0f);
  EXPECT_EQ(restored.growth_tracker(), 2);
  EXPECT_EQ(restored.skipped_steps(), 1);

  // Next finite step on restored scaler triggers growth_interval == 3 -> 256.0.
  auto g = std::make_shared<Tensor>(std::vector<int64_t>{8}, DataType::kFLOAT32,
                                    device);
  g->Fill(128.0f);
  p->set_grad(std::move(g));
  EXPECT_TRUE(restored.Step(&sgd));
  restored.Update();
  EXPECT_FLOAT_EQ(restored.scale(), 256.0f);
  EXPECT_EQ(restored.growth_tracker(), 0);
  EXPECT_EQ(restored.skipped_steps(), 1);
}

INFINI_TRAIN_REGISTER_TEST(AmpAutocastTest);
