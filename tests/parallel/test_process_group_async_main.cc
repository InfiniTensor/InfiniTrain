#include <cstdlib>

#include "gtest/gtest.h"

#include "infini_train/include/nn/parallel/global.h"

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  setenv("WORLD_SIZE", "1", 1);
  setenv("LOCAL_WORLD_SIZE", "1", 1);
  setenv("RANK", "0", 1);
  setenv("LOCAL_RANK", "0", 1);
  infini_train::nn::parallel::global::InitAllEnv(2);
  return RUN_ALL_TESTS();
}
