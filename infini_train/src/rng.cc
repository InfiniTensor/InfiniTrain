#include "infini_train/include/rng.h"

#include <locale>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>

#include "glog/logging.h"

namespace infini_train::rng {

std::mt19937 &GlobalGenerator() {
  static std::mt19937 gen(kGlobalRNGSeed);
  return gen;
}

std::string GetGlobalRNGState() {
  std::ostringstream oss;
  oss.imbue(std::locale::classic());
  oss << GlobalGenerator();
  return oss.str();
}

void SetGlobalRNGState(std::string_view state) {
  // Brace-init avoids the most-vexing-parse (a function declaration here).
  std::istringstream iss{std::string(state)};
  iss.imbue(std::locale::classic());
  std::mt19937 restored;
  iss >> restored;
  CHECK(!iss.fail()) << "Invalid global mt19937 RNG state";
  GlobalGenerator() = restored;
}

RNGStateGuard::RNGStateGuard() : state_(GetGlobalRNGState()) {}

RNGStateGuard::~RNGStateGuard() { SetGlobalRNGState(state_); }

}  // namespace infini_train::rng
