#pragma once

#include <atomic>
#include <string>
#include <string_view>

namespace infini_train {

// Process-wide, opt-in diagnostics. Counts describe individual call sites,
// not distinct copies: a Contiguous call may delegate to PackPrivateUse1.
class StrideFeedback {
 public:
  enum class Support { kNative, kFallback };

  static void SetEnabled(bool enabled);
  static bool Enabled();

  static void Record(std::string_view operation, Support support,
                     std::string_view reason);

  static std::string Summary();
  static void Reset();

 private:
  inline static std::atomic<bool> enabled_{false};
};

}  // namespace infini_train
