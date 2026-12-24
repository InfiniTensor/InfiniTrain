# ==========================================================================
# DataLoader tests
# ==========================================================================

infini_train_add_test(test_dataloader
  SOURCES test_dataloader.cc
  LABELS cpu
)

infini_train_add_test(test_cifar10_dataset
  SOURCES test_cifar10_dataset.cc
          ${PROJECT_SOURCE_DIR}/example/cifar10/dataset.cc
  LABELS cpu
)
