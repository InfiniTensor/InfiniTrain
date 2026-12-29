#include "gtest/gtest.h"

#if defined(INFINI_TRAIN_TEST_BACKEND_HEADER) && \
    !defined(INFINI_TRAIN_TEST_BACKEND_REGISTRAR)
#error \
    "INFINI_TRAIN_TEST_BACKEND_REGISTRAR must be defined with INFINI_TRAIN_TEST_BACKEND_HEADER"
#elif !defined(INFINI_TRAIN_TEST_BACKEND_HEADER) && \
    defined(INFINI_TRAIN_TEST_BACKEND_REGISTRAR)
#error \
    "INFINI_TRAIN_TEST_BACKEND_HEADER must be defined with INFINI_TRAIN_TEST_BACKEND_REGISTRAR"
#endif

#if defined(INFINI_TRAIN_TEST_BACKEND_HEADER)
#include INFINI_TRAIN_TEST_BACKEND_HEADER
#endif

#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"

#ifdef USE_CUDA
#include "infini_train/src/core/runtime/cuda/cuda_guard_impl.h"
#endif

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
#if defined(INFINI_TRAIN_TEST_BACKEND_REGISTRAR)
  INFINI_TRAIN_TEST_BACKEND_REGISTRAR();
#endif
  infini_train::nn::parallel::ModelParallelConfig model_parallel_config;
  infini_train::nn::parallel::global::GlobalEnv::Instance().Init(
      /*nthread_per_process=*/1, model_parallel_config);
  const int status = RUN_ALL_TESTS();
#ifdef USE_CUDA
  infini_train::core::cuda::CudaGuardImpl::ReleaseUnusedBlasHandles();
#endif
  return status;
}
