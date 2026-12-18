#include <cstdint>
#include <memory>
#include <thread>
#include <vector>
#ifdef PROFILE_MODE
#include <cstddef>
#include <sstream>
#include <string>
#include <unordered_map>
#endif

#include "gtest/gtest.h"

#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"
#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif

#include "tests/common/test_utils.h"

using namespace infini_train;

namespace {

#ifdef PROFILE_MODE
struct ParsedProfileRow {
  std::string name;
  int count = 0;
  int64_t host_total_us = 0;
  double host_pct = 0.0;
  int64_t device_total_us = 0;
  double device_pct = 0.0;
};

std::vector<ParsedProfileRow> ParseProfilerReportTable(
    const std::string &report) {
  std::vector<ParsedProfileRow> rows;
  std::istringstream iss(report);
  std::string line;
  while (std::getline(iss, line)) {
    std::istringstream ls(line);
    ParsedProfileRow row;
    int64_t avg_host = 0;
    int64_t avg_dev = 0;
    if (ls >> row.name >> row.count >> row.host_total_us >> row.host_pct >>
        row.device_total_us >> row.device_pct >> avg_host >> avg_dev) {
      rows.push_back(row);
    }
  }
  return rows;
}
#endif

}  // namespace

class ProfilerTest : public infini_train::test::InfiniTrainTest {};

TEST_P(ProfilerTest, InterleavedGetKernelAttributionAndPercentageSort) {
  const Device device = GetDevice();
  core::DeviceGuard guard(device);
  const auto &dispatcher = Dispatcher::Instance();

  auto src = std::make_shared<Tensor>(std::vector<int64_t>{4096},
                                      DataType::kFLOAT32, device);
  auto dst = std::make_shared<Tensor>(std::vector<int64_t>{4096},
                                      DataType::kFLOAT32, device);

#ifdef PROFILE_MODE
  Profiler::Instance().Reset();
  Profiler::Instance().SetTag("InterleavedAttribution");
#endif

  // Fetch all three kernels before invoking any of them so a stale global
  // profile context set only inside GetKernel would misattribute Fill and
  // AccumulateGrad to Cast.
  const auto k_fill = dispatcher.GetKernel({device.type(), "Fill"});
  const auto k_accum = dispatcher.GetKernel({device.type(), "AccumulateGrad"});
  const auto k_cast = dispatcher.GetKernel({device.type(), "Cast"});

  k_fill.Call<void, std::shared_ptr<Tensor>, Scalar>(src, Scalar(2.0f));
  k_fill.Call<void, std::shared_ptr<Tensor>, Scalar>(dst, Scalar(1.0f));
  k_accum.Call<void, const std::shared_ptr<Tensor> &, float,
               const std::shared_ptr<Tensor> &>(src, 0.5f, dst);
  auto cast_out =
      k_cast.Call<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>, DataType>(
          dst, DataType::kBFLOAT16);

  core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);

  EXPECT_EQ(cast_out->Dtype(), DataType::kBFLOAT16);
  auto dst_cpu = dst->To(Device());
  EXPECT_FLOAT_EQ(static_cast<const float *>(dst_cpu.DataPtr())[0], 2.0f);

#ifdef PROFILE_MODE
  std::ostringstream host_report;
  Profiler::Instance().Report(host_report,
                              Profiler::SortBy::kHostTimePercentage);
  const auto host_rows = ParseProfilerReportTable(host_report.str());
  std::unordered_map<std::string, ParsedProfileRow> by_name;
  for (const auto &r : host_rows) {
    by_name.emplace(r.name, r);
  }
  ASSERT_TRUE(by_name.contains("Fill")) << host_report.str();
  ASSERT_TRUE(by_name.contains("AccumulateGrad")) << host_report.str();
  ASSERT_TRUE(by_name.contains("Cast")) << host_report.str();
  EXPECT_EQ(by_name.at("Fill").count, 2);
  EXPECT_EQ(by_name.at("AccumulateGrad").count, 1);
  EXPECT_EQ(by_name.at("Cast").count, 1);

  for (size_t i = 1; i < host_rows.size(); ++i) {
    EXPECT_GE(host_rows[i - 1].host_total_us, host_rows[i].host_total_us)
        << "kHostTimePercentage must sort descending by host time:\n"
        << host_report.str();
  }

  std::ostringstream dev_report;
  Profiler::Instance().Report(dev_report,
                              Profiler::SortBy::kDeviceTimePercentage);
  const auto dev_rows = ParseProfilerReportTable(dev_report.str());
  ASSERT_EQ(dev_rows.size(), host_rows.size());
  for (size_t i = 1; i < dev_rows.size(); ++i) {
    EXPECT_GE(dev_rows[i - 1].device_total_us, dev_rows[i].device_total_us)
        << "kDeviceTimePercentage must sort descending by device time:\n"
        << dev_report.str();
  }

  Profiler::Instance().Reset();
#endif
}

TEST_P(ProfilerTest, NestedKernelPreservesOuterAttribution) {
  const Device device = GetDevice();
  core::DeviceGuard guard(device);

  auto input = std::make_shared<Tensor>(std::vector<int64_t>{8, 16},
                                        DataType::kFLOAT32, device);
  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{12, 16},
                                         DataType::kFLOAT32, device);
  input->Fill(1.0f);
  weight->Fill(0.5f);

#ifdef PROFILE_MODE
  Profiler::Instance().Reset();
  Profiler::Instance().SetTag("NestedLinear");
#endif

  auto out = autograd::linear::Forward(input, weight, /*transpose=*/true);
  core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
  EXPECT_EQ(out->Dims(), (std::vector<int64_t>{8, 12}));

#ifdef PROFILE_MODE
  std::ostringstream oss;
  Profiler::Instance().Report(oss, Profiler::SortBy::kDeviceTimeTotal);
  const auto rows = ParseProfilerReportTable(oss.str());
  std::unordered_map<std::string, int> counts;
  for (const auto &r : rows) {
    counts[r.name] = r.count;
  }
  EXPECT_EQ(counts["LinearForward"], 1) << oss.str();
  EXPECT_EQ(counts["Gemm"], 0)
      << "Nested Gemm must remain attributed to outer LinearForward:\n"
      << oss.str();
  Profiler::Instance().Reset();
#endif
}

TEST_P(ProfilerTest, EventReuseAndConcurrentSetTag) {
  const Device device = GetDevice();
  core::DeviceGuard guard(device);
  const auto &dispatcher = Dispatcher::Instance();
  const auto k_fill = dispatcher.GetKernel({device.type(), "Fill"});

  auto buf = std::make_shared<Tensor>(std::vector<int64_t>{1024},
                                      DataType::kFLOAT32, device);

#ifdef PROFILE_MODE
  Profiler::Instance().Reset();
  Profiler::Instance().SetTag("ReuseLoop");
#endif

  for (int i = 0; i < 8; ++i) {
    k_fill.Call<void, std::shared_ptr<Tensor>, Scalar>(buf, Scalar(1.0f));
  }

  // Exercise thread-local event cache recycling on thread exit and concurrent
  // SetTag locking.
  std::thread worker([device, &dispatcher]() {
    core::DeviceGuard worker_guard(device);
    auto wbuf = std::make_shared<Tensor>(std::vector<int64_t>{256},
                                         DataType::kFLOAT32, device);
#ifdef PROFILE_MODE
    Profiler::Instance().SetTag("WorkerTag");
#endif
    dispatcher.GetKernel({device.type(), "Fill"})
        .Call<void, std::shared_ptr<Tensor>, Scalar>(wbuf, Scalar(2.0f));
    core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
  });
#ifdef PROFILE_MODE
  Profiler::Instance().SetTag("MainTag");
#endif
  worker.join();
  core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);

#ifdef PROFILE_MODE
  std::ostringstream oss;
  Profiler::Instance().Report(oss, Profiler::SortBy::kDeviceTimeTotal);
  const auto rows = ParseProfilerReportTable(oss.str());
  int total_fill_calls = 0;
  for (const auto &r : rows) {
    if (r.name == "Fill") {
      total_fill_calls += r.count;
    }
  }
  EXPECT_EQ(total_fill_calls, 9) << oss.str();
  Profiler::Instance().Reset();
#endif
}

INFINI_TRAIN_REGISTER_TEST(ProfilerTest);
