# ==========================================================================
# DataLoader tests
# ==========================================================================

infini_train_add_test(test_dataloader
  SOURCES test_dataloader.cc
  LABELS cpu
)

infini_train_add_test(test_mnist_dataset
  SOURCES test_mnist_dataset.cc ${PROJECT_SOURCE_DIR}/example/mnist/dataset.cc
  LABELS cpu
)
