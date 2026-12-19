#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <string_view>

namespace infini_train::rng {

inline constexpr int kGlobalRNGSeed = 42;

// The framework uses a single CPU std::mt19937 for random initialization and
// activation-checkpoint RNG replay. CUDA generators are not covered.
std::mt19937 &GlobalGenerator();

// Text produced by std::mt19937's operator<</operator>> with the classic
// locale: 624 state words plus the current position.
std::string GetGlobalRNGState();
void SetGlobalRNGState(std::string_view state);

// RAII helper: capture on construction, restore on destruction.
class RNGStateGuard {
 public:
  RNGStateGuard();
  ~RNGStateGuard();

  RNGStateGuard(const RNGStateGuard &) = delete;
  RNGStateGuard &operator=(const RNGStateGuard &) = delete;

 private:
  std::string state_;
};

}  // namespace infini_train::rng
