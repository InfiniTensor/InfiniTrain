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

# 2-rank DDP gradient-sync + buffer-broadcast correctness test.
# Standalone binary (own main, initializes GlobalEnv with two threads); needs
# two CUDA devices and skips cleanly otherwise, so it is safe on single-GPU
# hosts and CPU-only CI.
if(USE_CUDA)
  add_executable(test_ddp_grad_sync test_ddp_grad_sync.cc)
  target_compile_options(test_ddp_grad_sync PRIVATE -Wno-error)
  link_infini_train_exe(test_ddp_grad_sync)
  add_test(
    NAME DdpGradSync.TwoRanksMatchSingleCard
    COMMAND $<TARGET_FILE:test_ddp_grad_sync>
  )
  set_tests_properties(DdpGradSync.TwoRanksMatchSingleCard
    PROPERTIES
      LABELS cuda
      TIMEOUT 60
  )
  add_executable(test_ddp_mobilenet_sync
    test_ddp_mobilenet_sync.cc
    ${PROJECT_SOURCE_DIR}/example/cifar10/models.cc
  )
  target_compile_options(test_ddp_mobilenet_sync PRIVATE -Wno-error)
  link_infini_train_exe(test_ddp_mobilenet_sync)
  add_test(NAME DdpMobileNetSync.TwoRanksMatchSingleCard
    COMMAND $<TARGET_FILE:test_ddp_mobilenet_sync>)
  set_tests_properties(DdpMobileNetSync.TwoRanksMatchSingleCard
    PROPERTIES LABELS cuda TIMEOUT 180)
endif()
