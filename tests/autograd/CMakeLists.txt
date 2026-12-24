# ============================================================================
# Autograd tests
# ============================================================================

file(GLOB AUTOGRAD_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/test_*.cc)
set(CPU_POOLING_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/test_autograd_pooling.cc")
list(REMOVE_ITEM AUTOGRAD_SOURCES "${CPU_POOLING_SOURCE}")

infini_train_add_test_suite(test_autograd
  SOURCES ${AUTOGRAD_SOURCES}
)

infini_train_add_test_suite(test_autograd_pooling
  SOURCES ${CPU_POOLING_SOURCE}
  LABELS cpu
)
