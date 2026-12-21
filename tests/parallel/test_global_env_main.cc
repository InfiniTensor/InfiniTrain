#include <cstdlib>
#include <optional>

#include "gtest/gtest.h"

#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"

namespace {
void SetEnv(const char *name, const char *value) {
#ifdef _WIN32
  _putenv_s(name, value);
#else
  setenv(name, value, 1);
#endif
}
}  // namespace

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  SetEnv("WORLD_SIZE", "16");
  SetEnv("LOCAL_WORLD_SIZE", "1");
  SetEnv("RANK", "0");
  SetEnv("LOCAL_RANK", "0");
  infini_train::nn::parallel::ModelParallelConfig model_parallel_config;
  model_parallel_config.tensor_model_parallel_size = 4;
  model_parallel_config.pipeline_model_parallel_size = 2;
  model_parallel_config.expert_model_parallel_size = 2;
  model_parallel_config.expert_tensor_parallel_size = 1;
  infini_train::nn::parallel::global::GlobalEnv::Instance().Init(
      /*nthread_per_process=*/1, model_parallel_config);
  return RUN_ALL_TESTS();
}
