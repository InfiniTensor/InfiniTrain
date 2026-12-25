# ==========================================================================
# View / stride / layout tests
# ==========================================================================
# Each file is an independent shared suite instantiated for every configured
# device (CPU, CUDA when enabled, and any PrivateUse1 provider such as MACA).

foreach(_suite
    test_attention_layout
    test_tensor_layout
    test_tensor_views
    test_view_alias
    test_strided_ops
    test_view_backward)
  infini_train_add_test_suite(${_suite} SOURCES ${_suite}.cc TEST_TIMEOUT 120)
endforeach()
