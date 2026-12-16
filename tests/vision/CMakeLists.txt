# ============================================================================
# Vision model & CIFAR-10 data pipeline tests
# ============================================================================

infini_train_add_test_suite(test_vision
  SOURCES
    test_cifar10_models_and_loader.cc
    ${PROJECT_SOURCE_DIR}/example/cifar10/net.cc
    ${PROJECT_SOURCE_DIR}/example/cifar10/dataset.cc
    ${PROJECT_SOURCE_DIR}/example/cifar10/eval_and_align.cc
    ${PROJECT_SOURCE_DIR}/example/cifar10/grad_scaler.cc
    ${PROJECT_SOURCE_DIR}/example/cifar10/trainer.cc
    ${PROJECT_SOURCE_DIR}/example/cifar10/vision_dataloader.cc
    ${PROJECT_SOURCE_DIR}/example/mnist/dataset.cc
    ${PROJECT_SOURCE_DIR}/example/mnist/net.cc
  TEST_TIMEOUT 60
)
