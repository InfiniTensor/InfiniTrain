file(GLOB MODULE_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/test_*.cc)

infini_train_add_test_suite(test_module
  SOURCES
    ${MODULE_SOURCES}
    ${PROJECT_SOURCE_DIR}/example/cifar10/models.cc
    ${PROJECT_SOURCE_DIR}/example/cifar10/dataset.cc
  TEST_TIMEOUT 120
)
