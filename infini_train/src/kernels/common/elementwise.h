#pragma once

namespace infini_train::kernels {

// A leading singleton inserted for rank alignment does not require reduction.
struct BinaryBroadcast {
  bool a_is_broadcasted;
  bool b_is_broadcasted;
};

}  // namespace infini_train::kernels
