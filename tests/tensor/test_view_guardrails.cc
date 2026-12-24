#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/stride_feedback.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"
#include "tests/common/test_utils.h"

namespace infini_train::test {

class TensorViewGuardrailsTest : public InfiniTrainTest {};

namespace {

std::vector<float> ReadFloatValues(const std::shared_ptr<Tensor> &t) {
  auto dev = t->GetDevice();
  core::GetDeviceGuardImpl(dev.type())->SynchronizeDevice(dev);
  Tensor cpu = t->To(Device()).ContiguousCopy();
  if (cpu.Dtype() != DataType::kFLOAT32) {
    cpu = cpu.To(DataType::kFLOAT32);
  }
  const auto *ptr = static_cast<const float *>(cpu.DataPtr());
  return std::vector<float>(ptr, ptr + cpu.NumElements());
}

std::shared_ptr<Tensor> MakeSequentialFloat(const std::vector<int64_t> &dims,
                                            Device device,
                                            bool requires_grad = false) {
  size_t numel = 1;
  for (auto d : dims) {
    numel *= static_cast<size_t>(d);
  }
  std::vector<float> host(numel);
  for (size_t i = 0; i < numel; ++i) {
    host[i] = static_cast<float>(i + 1);
  }
  auto t = std::make_shared<Tensor>(host.data(), dims, DataType::kFLOAT32,
                                    device);
  if (requires_grad) {
    t->RequiresGrad();
  }
  return t;
}

struct FeedbackScopeGuard {
  core::StrideFeedbackMode prev_mode;
  explicit FeedbackScopeGuard(core::StrideFeedbackMode mode)
      : prev_mode(core::StrideFeedback::Instance().GetMode()) {
    core::StrideFeedback::Instance().Reset();
    core::StrideFeedback::Instance().SetMode(mode);
  }
  ~FeedbackScopeGuard() {
    core::StrideFeedback::Instance().SetMode(prev_mode);
    core::StrideFeedback::Instance().Reset();
  }
};

}  // namespace

TEST_P(TensorViewGuardrailsTest, ViewZeroCopyOffsetChainAndLifetime) {
  const auto dev = GetDevice();
  auto base = MakeSequentialFloat({2, 3, 4}, dev);
  const auto orig_storage = base->storage();
  const auto base_use_count_before = orig_storage.use_count();

  // Contiguous slice at storage_offset=4 with shape [2, 4] -> values 5..12.
  auto offset_view = Tensor::MakeStridedView(base, {2, 4}, {4, 1}, 4);
  EXPECT_TRUE(offset_view->IsContiguous());
  EXPECT_EQ(offset_view->StorageOffset(), 4);

  // Chained View with -1 inference, Unsqueeze, Squeeze, Flatten.
  auto v1 = offset_view->View({-1, 2});
  EXPECT_EQ(v1->Dims(), (std::vector<int64_t>{4, 2}));
  EXPECT_EQ(v1->Strides(), (std::vector<int64_t>{2, 1}));
  EXPECT_EQ(v1->StorageOffset(), 4);
  EXPECT_TRUE(v1->SharesStorage(*base));
  EXPECT_EQ(v1->DataPtr(), offset_view->DataPtr());

  auto v2 = v1->View({2, 2, 2});
  auto v3 = v2->Unsqueeze(1)->Squeeze(1);
  auto v4 = v3->Flatten(1, 2);
  EXPECT_EQ(v4->Dims(), (std::vector<int64_t>{2, 4}));
  EXPECT_TRUE(v4->SharesStorage(*base));
  EXPECT_EQ(v4->StorageOffset(), 4);
  EXPECT_EQ(v4->DataPtr(), offset_view->DataPtr());

  // No new storage allocated: all views share `orig_storage`.
  EXPECT_GT(orig_storage.use_count(), base_use_count_before);

  // Destroy base and intermediate views; final view must remain valid.
  base.reset();
  offset_view.reset();
  v1.reset();
  v2.reset();
  v3.reset();

  const auto vals = ReadFloatValues(v4);
  ASSERT_EQ(vals.size(), 8U);
  for (size_t i = 0; i < 8; ++i) {
    EXPECT_FLOAT_EQ(vals[i], static_cast<float>(5 + i));
  }
}

TEST_P(TensorViewGuardrailsTest, ViewAndReshapeNonContiguousAndFeedback) {
  FeedbackScopeGuard fb_guard(core::StrideFeedbackMode::kSummary);
  const auto dev = GetDevice();

  // Base [1..12], transposed view at offset=1 with dims=[3, 2], strides=[1, 3]:
  // Logical rows: [2, 5], [3, 6], [4, 7]
  auto base = MakeSequentialFloat({12}, dev);
  auto transposed = Tensor::MakeStridedView(base, {3, 2}, {1, 3}, 1);
  EXPECT_FALSE(transposed->IsContiguous());

  // Compatible non-contiguous View -> zero-copy, zero materialization!
  auto compat_view = transposed->View({3, 1, 2});
  EXPECT_TRUE(compat_view->SharesStorage(*base));
  EXPECT_EQ(compat_view->StorageOffset(), 1);
  EXPECT_EQ(compat_view->Strides(), (std::vector<int64_t>{1, 6, 3}));
  EXPECT_EQ(core::StrideFeedback::Instance().GetStats().materialized_events,
            0U);

  // Compatible Reshape -> also zero-copy!
  auto compat_reshape = transposed->Reshape({1, 3, 2});
  EXPECT_TRUE(compat_reshape->SharesStorage(*base));
  EXPECT_EQ(compat_reshape->StorageOffset(), 1);
  EXPECT_EQ(core::StrideFeedback::Instance().GetStats().materialized_events,
            0U);

  // Expanded zero-stride compatible View -> zero-copy!
  auto expanded = Tensor::MakeStridedView(base, {2, 3}, {0, 1}, 2);
  auto exp_view = expanded->View({2, 1, 3});
  EXPECT_TRUE(exp_view->SharesStorage(*base));
  EXPECT_EQ(exp_view->Strides(), (std::vector<int64_t>{0, 3, 1}));
  EXPECT_EQ(core::StrideFeedback::Instance().GetStats().materialized_events,
            0U);

  // Incompatible Reshape -> explicit materialization + Feedback recorded!
  auto reshaped = transposed->Reshape({-1});
  EXPECT_EQ(reshaped->Dims(), (std::vector<int64_t>{6}));
  EXPECT_TRUE(reshaped->IsContiguous());
  EXPECT_FALSE(reshaped->SharesStorage(*base));
  EXPECT_EQ(ReadFloatValues(reshaped),
            (std::vector<float>{2, 5, 3, 6, 4, 7}));

  const auto stats = core::StrideFeedback::Instance().GetStats();
  EXPECT_EQ(stats.materialized_events, 1U);
  EXPECT_EQ(stats.total_copied_bytes, 6U * sizeof(float));
  EXPECT_EQ(stats.op_materializations.at("Reshape"), 1U);

  // BF16 incompatible Reshape parity.
  auto base_bf16 = std::make_shared<Tensor>(base->To(DataType::kBFLOAT16));
  auto t_bf16 = Tensor::MakeStridedView(base_bf16, {3, 2}, {1, 3}, 1);
  auto r_bf16 = t_bf16->Reshape({2, 3});
  EXPECT_TRUE(r_bf16->IsContiguous());
  EXPECT_EQ(ReadFloatValues(r_bf16), (std::vector<float>{2, 5, 3, 6, 4, 7}));
}

TEST_P(TensorViewGuardrailsTest, ViewAndReshapeAutogradForwardBackward) {
  const auto dev = GetDevice();

  // 1. Contiguous View chain forward + backward (FP32)
  auto x = MakeSequentialFloat({2, 3}, dev, /*requires_grad=*/true);
  auto w = MakeSequentialFloat({3, 2}, dev, /*requires_grad=*/false);
  auto y = x->View({3, 2})->Mul(w)->View({6})->Sum(0);
  y->Backward();
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_EQ(x->grad()->Dims(), (std::vector<int64_t>{2, 3}));
  EXPECT_EQ(ReadFloatValues(x->grad()), (std::vector<float>{1, 2, 3, 4, 5, 6}));

  // 2. Non-contiguous leaf -> Reshape({6}) -> Mul(w6) -> Sum -> Backward
  auto base = MakeSequentialFloat({12}, dev);
  auto nc_leaf = Tensor::MakeStridedView(base, {3, 2}, {1, 3}, 1);
  nc_leaf->RequiresGrad();
  auto w6 = MakeSequentialFloat({6}, dev);
  auto loss = nc_leaf->Reshape({6})->Mul(w6)->Sum(0);
  loss->Backward();
  ASSERT_NE(nc_leaf->grad(), nullptr);
  EXPECT_EQ(nc_leaf->grad()->Dims(), (std::vector<int64_t>{3, 2}));
  EXPECT_TRUE(nc_leaf->grad()->IsContiguous());
  EXPECT_EQ(ReadFloatValues(nc_leaf->grad()),
            (std::vector<float>{1, 2, 3, 4, 5, 6}));

  // 3. BF16 View & Reshape backward (CPU & CUDA: dtype-agnostic via explicit
  //    BF16 grad_output; CUDA also exercises BF16 Mul/Sum kernels).
  auto x_bf16 = std::make_shared<Tensor>(
      MakeSequentialFloat({2, 3}, dev)->To(DataType::kBFLOAT16));
  x_bf16->RequiresGrad();
  auto g_bf16 = std::make_shared<Tensor>(
      MakeSequentialFloat({6}, dev)->To(DataType::kBFLOAT16));
  auto y_bf16 = x_bf16->View({3, 2})->View({6});
  y_bf16->Backward(g_bf16);
  ASSERT_NE(x_bf16->grad(), nullptr);
  EXPECT_EQ(x_bf16->grad()->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(x_bf16->grad()->Dims(), (std::vector<int64_t>{2, 3}));
  EXPECT_EQ(ReadFloatValues(x_bf16->grad()),
            (std::vector<float>{1, 2, 3, 4, 5, 6}));

  // Non-contiguous BF16 Reshape backward on both CPU & CUDA.
  auto base_bf16 = std::make_shared<Tensor>(base->To(DataType::kBFLOAT16));
  auto nc_bf16 = Tensor::MakeStridedView(base_bf16, {3, 2}, {1, 3}, 1);
  nc_bf16->RequiresGrad();
  auto r_bf16 = nc_bf16->Reshape({6});
  r_bf16->Backward(g_bf16);
  ASSERT_NE(nc_bf16->grad(), nullptr);
  EXPECT_EQ(nc_bf16->grad()->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(nc_bf16->grad()->Dims(), (std::vector<int64_t>{3, 2}));
  EXPECT_EQ(ReadFloatValues(nc_bf16->grad()),
            (std::vector<float>{1, 2, 3, 4, 5, 6}));

  if (dev.IsCUDA()) {
    auto x_gpu_bf16 = std::make_shared<Tensor>(
        MakeSequentialFloat({2, 3}, dev)->To(DataType::kBFLOAT16));
    x_gpu_bf16->RequiresGrad();
    auto w_gpu_bf16 = std::make_shared<Tensor>(
        MakeSequentialFloat({3, 2}, dev)->To(DataType::kBFLOAT16));
    auto y_gpu_bf16 = x_gpu_bf16->View({3, 2})->Mul(w_gpu_bf16)->View({6})->Sum(0);
    y_gpu_bf16->Backward();
    ASSERT_NE(x_gpu_bf16->grad(), nullptr);
    EXPECT_EQ(x_gpu_bf16->grad()->Dtype(), DataType::kBFLOAT16);
    EXPECT_EQ(x_gpu_bf16->grad()->Dims(), (std::vector<int64_t>{2, 3}));
    EXPECT_EQ(ReadFloatValues(x_gpu_bf16->grad()),
              (std::vector<float>{1, 2, 3, 4, 5, 6}));
  }
}

TEST_P(TensorViewGuardrailsTest, GlobalGuardrailsPreserveValuesGradsAndCkpt) {
  FeedbackScopeGuard fb_guard(core::StrideFeedbackMode::kSummary);
  const auto dev = GetDevice();

  // Logical A (3x2): [[2, 5], [3, 6], [4, 7]] via strided view (offset=1)
  auto base = MakeSequentialFloat({12}, dev);
  auto a_nc = Tensor::MakeStridedView(base, {3, 2}, {1, 3}, 1);
  a_nc->RequiresGrad();

  // Logical B (3x2): [[1, 2], [1, 2], [1, 2]] via zero-stride expand
  auto b_base = MakeSequentialFloat({2}, dev);
  auto b_exp = Tensor::MakeStridedView(b_base, {3, 2}, {0, 1}, 0);

  // Add guardrail: logical sum = [[3, 7], [4, 8], [5, 9]]
  auto sum_t = a_nc->Add(b_exp);
  EXPECT_EQ(ReadFloatValues(sum_t), (std::vector<float>{3, 7, 4, 8, 5, 9}));

  // Matmul guardrail: A [3,2] @ C [2,2] where C=[[1,2],[3,4]]
  // Row0: [2*1+5*3, 2*2+5*4] = [17, 24]
  // Row1: [3*1+6*3, 3*2+6*4] = [21, 30]
  // Row2: [4*1+7*3, 4*2+7*4] = [25, 36]
  auto c = MakeSequentialFloat({2, 2}, dev, /*requires_grad=*/true);
  auto mm = a_nc->Matmul(c);
  EXPECT_EQ(ReadFloatValues(mm),
            (std::vector<float>{17, 24, 21, 30, 25, 36}));

  // Backward through BOTH guarded Add and Matmul must preserve autograd graph
  // and accumulate both branches cleanly into a_nc->grad()!
  // d(sum(A + B))/dA = [[1, 1], [1, 1], [1, 1]]
  // d(sum(A @ C))/dA = ones(3,2) @ C^T = [[3, 7], [3, 7], [3, 7]]
  // Total dA = [[4, 8], [4, 8], [4, 8]]
  auto total_loss = sum_t->View({6})->Sum(0) + mm->View({6})->Sum(0);
  total_loss->Backward();
  ASSERT_NE(a_nc->grad(), nullptr);
  EXPECT_EQ(a_nc->grad()->Dims(), (std::vector<int64_t>{3, 2}));
  EXPECT_EQ(ReadFloatValues(a_nc->grad()),
            (std::vector<float>{4, 8, 4, 8, 4, 8}));

  // Checkpoint serialization of non-contiguous tensor (CPU & CUDA).
  class DummyParamModule : public nn::Module {
   public:
    explicit DummyParamModule(std::shared_ptr<Tensor> p) : nn::Module("Dummy") {
      parameters_["nc_param"] = std::move(p);
    }
  };
  const auto tmp_dir = std::filesystem::temp_directory_path() /
                       ("infinitrain_p53_ckpt_" +
                        std::to_string(static_cast<int>(dev.type())));
  std::filesystem::remove_all(tmp_dir);
  DummyParamModule save_mod(a_nc);
  TrainerState save_state;
  save_state.global_step = 7;
  Checkpoint::Save(tmp_dir, save_mod, nullptr, save_state, nullptr);

  auto dst_param = std::make_shared<Tensor>(
      std::vector<int64_t>{3, 2}, DataType::kFLOAT32, dev);
  dst_param->Fill(0.0f);
  DummyParamModule load_mod(dst_param);
  TrainerState load_state;
  Checkpoint::Load(tmp_dir, load_mod, nullptr, load_state, nullptr);
  std::filesystem::remove_all(tmp_dir);
  EXPECT_EQ(load_state.global_step, 7);
  EXPECT_EQ(ReadFloatValues(dst_param),
            (std::vector<float>{2, 5, 3, 6, 4, 7}));

  // Verify Feedback accurately distinguishes native strided execution from
  // fallback materializations (including Checkpoint::Save).
  const auto stats = core::StrideFeedback::Instance().GetStats();
  EXPECT_GE(stats.materialized_events, 1U);
  EXPECT_GT(stats.total_copied_bytes, 0U);
  if (core::BackendSupportsStridedOp(dev.type(),
                                     core::StridedOp::kElementwiseBinary)) {
    EXPECT_EQ(stats.op_materializations.count("AddFunction"), 0U);
    EXPECT_GE(stats.total_events - stats.materialized_events, 2U);
  } else {
    EXPECT_GE(stats.op_materializations.at("AddFunction"), 2U);
  }
  if (core::BackendSupportsStridedOp(dev.type(), core::StridedOp::kMatmul)) {
    EXPECT_EQ(stats.op_materializations.count("MatmulFunction"), 0U);
  } else {
    EXPECT_GE(stats.op_materializations.at("MatmulFunction"), 1U);
  }
}

TEST_P(TensorViewGuardrailsTest, OptimizerGuardsNonContiguousGrad) {
  FeedbackScopeGuard fb_guard(core::StrideFeedbackMode::kSummary);
  const auto dev = GetDevice();

  auto p_sgd = MakeSequentialFloat({3, 2}, dev, /*requires_grad=*/true);
  auto g_base = MakeSequentialFloat({12}, dev);
  auto g_nc = Tensor::MakeStridedView(g_base, {3, 2}, {1, 3}, 1);
  // Logical g_nc = [2, 5, 3, 6, 4, 7]
  p_sgd->set_grad(g_nc);

  optimizers::SGD sgd({p_sgd}, /*learning_rate=*/0.5f);
  sgd.Step();
  // p_sgd_new = [1,2,3,4,5,6] - 0.5 * [2,5,3,6,4,7] = [0,-0.5,1.5,1,3,2.5]
  const auto vals = ReadFloatValues(p_sgd);
  const std::vector<float> expected = {0.0f, -0.5f, 1.5f, 1.0f, 3.0f, 2.5f};
  ASSERT_EQ(vals.size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(vals[i], expected[i], 1e-5f);
  }
  EXPECT_EQ(core::StrideFeedback::Instance()
                .GetStats()
                .op_materializations.at("SGD::Step"),
            1U);

  auto p_adam = MakeSequentialFloat({3, 2}, dev, /*requires_grad=*/true);
  p_adam->set_grad(g_nc);
  optimizers::Adam adam({p_adam}, /*learning_rate=*/0.1f);
  adam.Step();
  EXPECT_EQ(core::StrideFeedback::Instance()
                .GetStats()
                .op_materializations.at("Adam::Step"),
            1U);
}

TEST_P(TensorViewGuardrailsTest, RejectsIncompatibleViewAndInvalidGuards) {
  // EXPECT_DEATH uses fork(), which is unsafe after GPU runtime thread init.
  ONLY_CPU();
  const auto dev = GetDevice();
  auto base = MakeSequentialFloat({12}, dev);
  auto transposed = Tensor::MakeStridedView(base, {3, 2}, {1, 3}, 1);
  auto expanded = Tensor::MakeStridedView(base, {2, 3}, {0, 1}, 0);
  auto empty =
      std::make_shared<Tensor>(std::vector<int64_t>{0, 3}, DataType::kFLOAT32, dev);

  // Incompatible non-contiguous View must fail loudly.
  EXPECT_DEATH(transposed->View({6}), "not compatible");
  EXPECT_DEATH(expanded->View({6}), "not compatible");

  // Invalid -1 / shape arguments.
  EXPECT_DEATH(base->View({-1, -1}), "only one dimension");
  EXPECT_DEATH(base->View({-2, 6}), "invalid negative dimension");
  EXPECT_DEATH(base->View({5}), "element count mismatch");
  EXPECT_DEATH(empty->View({0, -1}), "cannot infer -1");

  // Direct init writes into non-contiguous or overlapping views must fail.
  EXPECT_DEATH(nn::init::Ones(transposed), "contiguous");
  EXPECT_DEATH(nn::init::Zeros(expanded), "contiguous");
  EXPECT_DEATH(nn::init::Uniform(transposed), "contiguous");

  // Optimizer must reject non-contiguous parameter tensor.
  auto p_nc = Tensor::MakeStridedView(base, {3, 2}, {1, 3}, 1);
  p_nc->set_grad(MakeSequentialFloat({3, 2}, dev));
  optimizers::SGD sgd({p_nc}, 0.1f);
  EXPECT_DEATH(sgd.Step(), "contiguous");

  // Differentiable non-leaf View must reject in-place mutation.
  auto leaf = MakeSequentialFloat({2, 3}, dev, /*requires_grad=*/true);
  auto diff_view = leaf->View({3, 2});
  EXPECT_DEATH(diff_view->Fill(0.0f), "non-leaf");
  EXPECT_DEATH(diff_view->CopyFrom(MakeSequentialFloat({3, 2}, dev)),
               "non-leaf");

  // Modifying a contiguous shared-Storage alias after SaveForBackward must be
  // detected via StorageVersion mismatch during Backward.
  auto x_ver = MakeSequentialFloat({2, 3}, dev, /*requires_grad=*/true);
  auto alias = x_ver->Detach();
  auto y_ver = x_ver->Mul(x_ver)->View({6})->Sum(0);
  alias->Fill(0.0f);
  EXPECT_DEATH(y_ver->Backward(), "version mismatch");
}

TEST_P(TensorViewGuardrailsTest, HighRank9DNonCollapsibleContiguousWorks) {
  const auto dev = GetDevice();
  auto base = MakeSequentialFloat({512}, dev);
  // Strictly increasing strides -> 9 non-collapsible dimensions on both CPU and
  // CUDA (exercises CUDA ContiguousHighRankKernel fallback).
  std::vector<int64_t> dims(9, 2);
  std::vector<int64_t> strides = {1, 2, 4, 8, 16, 32, 64, 128, 256};
  auto v9 = Tensor::MakeStridedView(base, dims, strides, 0);
  EXPECT_FALSE(v9->IsContiguous());
  auto c9 = v9->Contiguous();
  EXPECT_TRUE(c9->IsContiguous());
  EXPECT_EQ(c9->Dims(), dims);

  const auto vals = ReadFloatValues(c9);
  ASSERT_EQ(vals.size(), 512U);
  for (size_t idx = 0; idx < 512; ++idx) {
    // Bit-reversal of 9-bit index: coord d corresponds to bit (8 - d) of idx,
    // and stride[d] == (1 << d), so src_offset = bit_reverse_9(idx).
    size_t rev = 0;
    for (int b = 0; b < 9; ++b) {
      if ((idx >> (8 - b)) & 1U) {
        rev |= (size_t{1} << b);
      }
    }
    EXPECT_FLOAT_EQ(vals[idx], static_cast<float>(rev + 1));
  }
}

INFINI_TRAIN_REGISTER_TEST(TensorViewGuardrailsTest);

}  // namespace infini_train::test
