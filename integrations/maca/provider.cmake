# The parent project creates its provider target after add_subdirectory(InfiniTrain).
# Attach optional device sources to that target so standalone CPU/CUDA builds have
# no MACA dependency and whole-archive registration follows the provider's rules.
function(infini_train_attach_maca_layout_kernels)
  if(TARGET infini_train_backend_maca)
    set(sources
      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/broadcast.maca"
      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/indexed_rows.maca"
      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/loss_gradient.maca"
      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/strided.maca"
      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/rotary.maca"
      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/rmsnorm.maca"
      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/layernorm.maca")
    target_sources(infini_train_backend_maca PRIVATE ${sources})
    set_source_files_properties(${sources} TARGET_DIRECTORY infini_train_backend_maca
      PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;maca")
  endif()
  if(TARGET test_autograd_maca)
    target_sources(test_autograd_maca PRIVATE
      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/test_ordered_gradients.cc")
  endif()
endfunction()
cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL infini_train_attach_maca_layout_kernels)
