# ==========================================================================
# Profiler tests
# ==========================================================================

infini_train_add_test(test_profiler
  SOURCES test_profiler.cc
  LABELS cpu
)

add_test(
  NAME ProfilerTest.NonzeroProcess
  COMMAND ${CMAKE_COMMAND} -E env
    "WORLD_SIZE=2"
    "LOCAL_WORLD_SIZE=1"
    "RANK=1"
    "LOCAL_RANK=0"
    $<TARGET_FILE:test_profiler>
    --gtest_filter=ProfilerTest.AttributesCpuRecordsToOwningProcess
)
set_tests_properties(ProfilerTest.NonzeroProcess PROPERTIES LABELS cpu TIMEOUT 10)
