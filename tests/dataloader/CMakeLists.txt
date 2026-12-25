# ==========================================================================
# DataLoader tests
# ==========================================================================

infini_train_add_test(test_dataloader
  SOURCES test_dataloader.cc test_cifar_sampler.cc
          ${PROJECT_SOURCE_DIR}/example/cifar10/data.cc
  LABELS cpu
)
