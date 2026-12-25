# ==========================================================================
# Distributed tests
# ==========================================================================

infini_train_add_test(test_rank
  SOURCES test_rank.cc
  LABELS cpu
)

add_test(
  NAME RankTest.MultiNodeSingleProcessIsParallel
  COMMAND ${CMAKE_COMMAND} -E env
    "WORLD_SIZE=2"
    "LOCAL_WORLD_SIZE=1"
    "RANK=0"
    "LOCAL_RANK=0"
    $<TARGET_FILE:test_rank>
    --gtest_filter=RankTest.DetectsParallelismFromGlobalWorldSize
)

set_tests_properties(RankTest.MultiNodeSingleProcessIsParallel
  PROPERTIES
    LABELS cpu
    TIMEOUT 10
)

infini_train_add_test(test_ddp_vision
  SOURCES test_ddp_vision.cc
  TEST_MAIN_SOURCE test_ddp_vision_main.cc
  TEST_FILTER "DdpDataShardTest.*"
  BINARY_REGISTRATION
  LABELS cpu
  TEST_TIMEOUT 30
)

if(USE_CUDA AND USE_NCCL)
  add_test(
    NAME DdpVisionCUDA.TwoGpuEquivalence
    COMMAND $<TARGET_FILE:test_ddp_vision> --gtest_filter=DdpVisionCudaTest.*
  )
  set_tests_properties(DdpVisionCUDA.TwoGpuEquivalence
    PROPERTIES
      LABELS "cuda;accelerator;hardware"
      RUN_SERIAL TRUE
      TIMEOUT 60
      SKIP_REGULAR_EXPRESSION "Requires at least 2 CUDA GPUs"
      ENVIRONMENT "NVIDIA_TF32_OVERRIDE=0"
  )
endif()
