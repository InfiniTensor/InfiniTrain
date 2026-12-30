#include <stdint.h>

#include <memory>
#include <vector>

#include <cuda_runtime_api.h>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/local_group.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "tests/common/test_utils.h"

namespace infini_train {
namespace {
class CifarRuntimeTest : public test::InfiniTrainTest {};

TEST_P(CifarRuntimeTest, GraphReplaysPackedFlattenWithDifferentInputs) {
  const auto device = GetDevice();
  core::DeviceGuard guard(device);
  auto stream = static_cast<core::cuda::CudaStream *>(
                    core::GetDeviceGuardImpl(device.type())->GetStream(device))
                    ->cuda_stream();
  const std::vector<int64_t> dims{1, 2, 2, 2};
  auto x = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
  x->set_nhwc(true);
  auto result = std::make_shared<Tensor>(std::vector<int64_t>{1, 8},
                                         DataType::kFLOAT32, device);
  auto flatten = [&] { result->CopyFrom(x->Flatten(1)); };
  x->Fill(1.f);
  flatten();
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
  flatten();
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
            cudaSuccess);
  for (int pass = 0; pass < 4; ++pass) {
    // Reuse host allocations of the same size as a four-axis permutation.
    std::vector<std::vector<int64_t>> scratch(
        1024, std::vector<int64_t>(4, -pass - 1));
    std::vector<float> values{1, 2, 3, 4, 5, 6, 7, 8};
    for (auto &v : values) v += pass * 10;
    auto input =
        std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32);
    x->CopyFrom(input);
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    test::ExpectTensorFloatEqual(result, values);
    EXPECT_EQ(scratch.front().front(), -pass - 1);
  }
  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
}

TEST_P(CifarRuntimeTest, BlasHandleSurvivesGroupDestruction) {
  const auto device = GetDevice();
  core::DeviceGuard guard(device);
  for (bool finish : {true, false}) {
    {
      cifar10::LocalGroup group(1, device.type());
      if (finish) EXPECT_EQ(group.Finish(0), 0);
    }
    auto fc = std::make_shared<nn::Linear>(256, 256, false, device);
    fc->parameter("weight")->Fill(1.f);
    auto x = std::make_shared<Tensor>(std::vector<int64_t>{64, 256},
                                      DataType::kFLOAT32, device);
    x->Fill(1.f);
    test::ExpectTensorFloatEqual(fc->Forward({x})[0], 256.f);
  }
}

TEST_P(CifarRuntimeTest, UnalignedScaleLeavesNeighborsAlone) {
  const auto device = GetDevice();
  auto storage = std::make_shared<Tensor>(std::vector<int64_t>{19},
                                          DataType::kFLOAT32, device);
  storage->Fill(4.f);
  auto view = std::make_shared<Tensor>(*storage, sizeof(float),
                                       std::vector<int64_t>{17});
  Dispatcher::Instance().Call<void>({device.type(), "ScaleBufferInplace"}, view,
                                    .5f);
  std::vector<float> expected(19, 2.f);
  expected.front() = expected.back() = 4.f;
  test::ExpectTensorFloatEqual(storage, expected);
}
INFINI_TRAIN_REGISTER_TEST(CifarRuntimeTest);
}  // namespace
}  // namespace infini_train
