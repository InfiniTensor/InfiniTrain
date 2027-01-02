#pragma once

#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace infini_train {

class Tensor;

namespace feedback {

// 算子对输入布局的支持等级。
enum class StrideSupport : int64_t {
  kNative = 0,               // Kernel 直接按 strides 读写，零拷贝
  kFallbackMaterialize = 1,  // 入口 materialize 连续副本后再执行（回退路径）
  kViolation = 2,  // 非连续输入进入了未适配的 Kernel（缺陷信号）
};

const char *StrideSupportName(StrideSupport support);

// 单个算子的 Stride 支持统计。
struct OpStrideRecord {
  std::string op;
  uint64_t calls = 0;
  uint64_t native = 0;
  uint64_t fallback = 0;
  uint64_t violation = 0;
  uint64_t copies = 0;
  uint64_t copy_bytes = 0;
  std::string last_reason;
  std::string last_layout;
};

// Stride Feedback：记录算子对输入布局的支持情况、回退原因与调试信息。
//
// 设计要点：
// 1. 默认关闭记录（只保留一次原子读），由 INFINI_TRAIN_FEEDBACK=1 或
//    SetEnabled(true) 打开，避免给训练热路径引入锁开销；
// 2. 每个算子保留累计计数与最近一次原因/布局，便于定位问题；
// 3. 接口与算子解耦：新增算子只需调用 Record()/ContiguousForOp()，
//    新增布局只需扩展 DescribeLayout()。
class StrideFeedback {
 public:
  static StrideFeedback &Instance();

  // 是否记录（默认 false，可用环境变量 INFINI_TRAIN_FEEDBACK 打开）。
  bool enabled() const;
  void SetEnabled(bool enabled);

  void Record(const std::string &op, StrideSupport support,
              const std::string &reason = std::string(),
              const std::string &layout = std::string());

  // Physical copies are independent of layout negotiation: a fallback may
  // already have a record and explicit contiguous() is not a fallback.
  void RecordCopy(const char *op, const Tensor &source, const char *reason);

  // A path choice is not a kernel call or a physical copy. Use fixed reason
  // strings so the number of counters is independent of the input shapes.
  void RecordDecision(const char *op, const char *reason);
  std::map<std::string, uint64_t> Decisions() const;

  // 按算子名排序后返回快照，便于测试与报告导出。
  std::vector<OpStrideRecord> Snapshot() const;

  // 人类可读的汇总报告（无记录时返回提示信息）。
  std::string Report() const;

  void Reset();

  // 若通过环境变量打开记录，则在进程退出时自动打印一次报告。
  static void DumpReportIfEnabled();

 private:
  StrideFeedback();

  mutable std::mutex mutex_;
  std::map<std::string, OpStrideRecord> records_;
  std::map<std::string, uint64_t> decisions_;
  std::atomic<bool> enabled_{false};
};

// 布局描述，例如 "dims=[2,3] strides=[1,2] offset=0 device=cuda contiguous=0"。
std::string DescribeLayout(const Tensor &tensor);

// 环境变量 INFINI_TRAIN_FEEDBACK 是否为打开状态。
bool FeedbackEnabledFromEnv();

}  // namespace feedback
}  // namespace infini_train
