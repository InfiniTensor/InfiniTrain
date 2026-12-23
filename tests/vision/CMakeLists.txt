infini_train_add_test_suite(test_vision
  SOURCES test_conv2d.cc test_batch_norm2d.cc test_pooling_activations.cc
  EXCLUDE_PRIVATEUSE1
)

infini_train_add_test_suite(test_vision_state
  SOURCES
    test_cifar10_data.cc
    test_mnist_dataset.cc
    test_training_checkpoint.cc
    ${PROJECT_SOURCE_DIR}/example/cifar10/dataset.cc
    ${PROJECT_SOURCE_DIR}/example/mnist/dataset.cc
    ${PROJECT_SOURCE_DIR}/example/cifar10/training_checkpoint.cc
  LABELS cpu
  TEST_TIMEOUT 30
  EXCLUDE_PRIVATEUSE1
)
