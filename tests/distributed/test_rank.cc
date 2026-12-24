#include <initializer_list>
#include <sstream>
#include <string>
#include <thread>

#include "gtest/gtest.h"

#include "infini_train/include/device.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/rank.h"
#include "infini_train/include/profiler.h"

namespace infini_train::nn::parallel {
namespace {

TEST(RankTest, DetectsParallelismFromGlobalWorldSize) {
  const Rank rank(global::GetGlobalProcRank(), 0, global::GetNprocPerNode(),
                  global::GetNthreadPerProc());

  EXPECT_EQ(rank.IsParallel(), global::GetWorldSize() > 1);
}

TEST(RankTest, ProfilerAttributesCpuRecordsToOwningProcess) {
  // The test main initializes one worker per process. Before the worker
  // binds its rank, the thread-local rank and CPU device index are both 0.
  auto &profiler = Profiler::Instance();
  profiler.Reset();
  profiler.StartRecord("CpuInit", Device::DeviceType::kCPU);
  profiler.EndRecord("CpuInit", Device::DeviceType::kCPU);

  std::ostringstream report;
  std::ostringstream records;
  profiler.Report(report);
  profiler.PrintRecords(records);
  profiler.Reset();

  const auto owner =
      "Rank " + std::to_string(global::GetGlobalProcRank()) + " ===";
  for (const auto &output : {report.str(), records.str()}) {
    EXPECT_NE(output.find(owner), std::string::npos);
    EXPECT_NE(output.find("CpuInit"), std::string::npos);
  }
}

TEST(RankTest, ProfilerKeepsStepTagsLocalToWorkers) {
  auto &profiler = Profiler::Instance();
  profiler.Reset();
  profiler.SetTag("Step_0");
  std::thread worker([&profiler] {
    profiler.SetTag("Step_1");
    profiler.StartRecord("Worker", Device::DeviceType::kCPU);
    profiler.EndRecord("Worker", Device::DeviceType::kCPU);
  });
  worker.join();
  profiler.StartRecord("Main", Device::DeviceType::kCPU);
  profiler.EndRecord("Main", Device::DeviceType::kCPU);

  std::ostringstream records;
  profiler.PrintRecords(records);
  profiler.Reset();
  const auto text = records.str();
  EXPECT_LT(text.find("Tag: Step_0"), text.find("Main"));
  EXPECT_LT(text.find("Main"), text.find("Tag: Step_1"));
  EXPECT_LT(text.find("Tag: Step_1"), text.find("Worker"));
  EXPECT_NE(text.find("Worker"), std::string::npos);
}

}  // namespace
}  // namespace infini_train::nn::parallel
