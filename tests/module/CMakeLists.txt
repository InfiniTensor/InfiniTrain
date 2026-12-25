file(GLOB MODULE_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/test_*.cc)

infini_train_add_test_suite(test_module
  SOURCES ${MODULE_SOURCES}
)

infini_train_add_test_suite(test_vision_ops
  SOURCES vision_activations_test.cc vision_pooling_test.cc vision_conv_test.cc
          vision_batch_norm_test.cc vision_resnet_test.cc
          ${PROJECT_SOURCE_DIR}/example/cifar10/resnet.cc
  EXCLUDE_PRIVATEUSE1
)
