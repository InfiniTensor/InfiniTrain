#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace infini_train {

class Optimizer;

using StateValue =
    std::variant<int64_t, float, double, std::string, std::vector<float>>;
using LRSchedulerStateDict = std::unordered_map<std::string, StateValue>;

struct TrainingLRSchedulerConfig {
  std::string lr_decay_style = "constant";
  float lr = 0.0f;
  float min_lr = 0.0f;
  int64_t lr_decay_iters = 1;
  int64_t lr_warmup_iters = 0;
  float lr_warmup_init = 0.0f;
};

class LRScheduler {
 public:
  template <typename T, typename... Args>
  static std::shared_ptr<T> Create(Args &&...args) {
    auto scheduler = std::make_shared<T>(std::forward<Args>(args)...);
    scheduler->InitialStep();
    return scheduler;
  }

  explicit LRScheduler(std::shared_ptr<Optimizer> optimizer,
                       int64_t last_step = -1);
  virtual ~LRScheduler() = default;

  LRScheduler(const LRScheduler &) = delete;
  LRScheduler &operator=(const LRScheduler &) = delete;

  virtual void Step();
  virtual void Step(int64_t epoch);
  virtual void InitialStep();

  float learning_rate() const;
  float base_lr() const;
  int64_t last_step() const;
  const std::shared_ptr<Optimizer> &optimizer() const;

  void ResetStep(int64_t step = -1);
  virtual LRSchedulerStateDict StateDict() const;
  virtual void LoadStateDict(const LRSchedulerStateDict &state);

 protected:
  virtual float GetClosedFormLR() const = 0;
  virtual float GetChainedFormLR() const;
  void ApplyLR(float lr);

  std::shared_ptr<Optimizer> optimizer_;
  int64_t last_step_ = -1;
  float recover_lr_ = 0.0f;
  float base_lr_ = 0.0f;
  bool is_initial_ = false;
};

std::shared_ptr<LRScheduler> CreateLRScheduler(
    std::shared_ptr<Optimizer> optimizer,
    const TrainingLRSchedulerConfig &config);

namespace lr_schedulers {

class ConstantLR : public LRScheduler {
 public:
  ConstantLR(std::shared_ptr<Optimizer> optimizer, float factor = 1.0f / 3.0f,
             int total_iters = 5, int64_t last_step = -1);
  ~ConstantLR() override = default;

 protected:
  float GetChainedFormLR() const override;
  float GetClosedFormLR() const override;

 private:
  const float factor_ = 1.0f / 3.0f;
  const int64_t total_iters_ = 5;
};

class StepLR : public LRScheduler {
 public:
  StepLR(std::shared_ptr<Optimizer> optimizer, int64_t step_size,
         float gamma = 0.1f, int64_t last_step = -1);
  ~StepLR() override = default;

 protected:
  float GetChainedFormLR() const override;
  float GetClosedFormLR() const override;

 private:
  const int64_t step_size_ = 1;
  const float gamma_ = 0.1f;
};

class LinearLR : public LRScheduler {
 public:
  LinearLR(std::shared_ptr<Optimizer> optimizer,
           float start_factor = 1.0f / 3.0f, float end_factor = 1.0f,
           int64_t total_iters = 5, int64_t last_step = -1);
  ~LinearLR() override = default;

 protected:
  float GetChainedFormLR() const override;
  float GetClosedFormLR() const override;

 private:
  const float start_factor_ = 1.0f / 3.0f;
  const float end_factor_ = 1.0f;
  const int64_t total_iters_ = 5;
};

class CosineAnnealingLR : public LRScheduler {
 public:
  CosineAnnealingLR(std::shared_ptr<Optimizer> optimizer, int64_t t_max,
                    float eta_min = 0.0f, int64_t last_step = -1);
  ~CosineAnnealingLR() override = default;

  int64_t t_max() const;
  float eta_min() const;

  LRSchedulerStateDict StateDict() const override;
  void LoadStateDict(const LRSchedulerStateDict &state) override;

 protected:
  float GetChainedFormLR() const override;
  float GetClosedFormLR() const override;

 private:
  int64_t t_max_ = 1;
  float eta_min_ = 0.0f;
};

class LambdaLR : public LRScheduler {
 public:
  using LambdaFunc = std::function<float(int64_t)>;

  LambdaLR(std::shared_ptr<Optimizer> optimizer, LambdaFunc lr_lambda,
           int64_t last_step = -1);
  ~LambdaLR() override = default;

 protected:
  float GetClosedFormLR() const override;

 private:
  const LambdaFunc lr_lambda_;
};

class SequentialLR : public LRScheduler {
 public:
  SequentialLR(std::shared_ptr<Optimizer> optimizer,
               std::vector<std::shared_ptr<LRScheduler>> schedulers,
               std::vector<int64_t> milestones, int64_t last_step = -1);
  ~SequentialLR() override = default;

  void Step() override;
  void InitialStep() override;

  LRSchedulerStateDict StateDict() const override;
  void LoadStateDict(const LRSchedulerStateDict &state) override;

 protected:
  float GetClosedFormLR() const override;
  void UndoChildInitialSteps();

 private:
  std::vector<std::shared_ptr<LRScheduler>> schedulers_;
  std::vector<int64_t> milestones_;
};

class ChainedScheduler : public LRScheduler {
 public:
  ChainedScheduler(std::shared_ptr<Optimizer> optimizer,
                   std::vector<std::shared_ptr<LRScheduler>> schedulers,
                   int64_t last_step = -1);
  ~ChainedScheduler() override = default;

  void Step() override;
  void InitialStep() override;

  LRSchedulerStateDict StateDict() const override;
  void LoadStateDict(const LRSchedulerStateDict &state) override;

 protected:
  float GetClosedFormLR() const override;

 private:
  std::vector<std::shared_ptr<LRScheduler>> schedulers_;
};

}  // namespace lr_schedulers
}  // namespace infini_train
