#include <cstdlib>

#include "gtest/gtest.h"

#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
#ifdef _WIN32
  _putenv_s("WORLD_SIZE", "1");
  _putenv_s("LOCAL_WORLD_SIZE", "1");
  _putenv_s("RANK", "0");
  _putenv_s("LOCAL_RANK", "0");
#else
  setenv("WORLD_SIZE", "1", 1);
  setenv("LOCAL_WORLD_SIZE", "1", 1);
  setenv("RANK", "0", 1);
  setenv("LOCAL_RANK", "0", 1);
#endif
  infini_train::nn::parallel::ModelParallelConfig model_parallel_config;
  infini_train::nn::parallel::global::InitAllEnv(/*nthread_per_process=*/2,
                                                 model_parallel_config);
  return RUN_ALL_TESTS();
}
