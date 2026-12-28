# ============================================================================
# Vision operator and model tests
# ============================================================================

file(GLOB VISION_TEST_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/test_*.cc)

infini_train_add_test_suite(test_vision
  SOURCES ${VISION_TEST_SOURCES}
)

infini_train_add_test(test_cifar10_ddp
  SOURCES
    cifar10_ddp_test.cc
    ${PROJECT_SOURCE_DIR}/example/cifar10/dataset.cc
  LABELS cpu
)
