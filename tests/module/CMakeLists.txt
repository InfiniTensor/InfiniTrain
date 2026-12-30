file(GLOB MODULE_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/test_*.cc)

infini_train_add_test_suite(test_module
  SOURCES ${MODULE_SOURCES}
  # CUDA runs the whole suite in one process, including cuDNN initialization.
  TEST_TIMEOUT 60
)
