# ============================================================================
# Vision operator and model tests
# ============================================================================

file(GLOB VISION_TEST_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/test_*.cc)

infini_train_add_test_suite(test_vision
  SOURCES ${VISION_TEST_SOURCES}
)
