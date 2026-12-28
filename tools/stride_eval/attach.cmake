# Add the same standalone probe to either checkout, including an unmodified
# baseline. Pass the absolute path as CMAKE_PROJECT_INCLUDE.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  function(infini_train_add_stride_eval)
    if(USE_CUDA)
      add_executable(stride_train EXCLUDE_FROM_ALL
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/train.cc")
      link_infini_train_exe(stride_train)
      add_executable(stride_ops EXCLUDE_FROM_ALL
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/operators.cc")
      link_infini_train_exe(stride_ops)
    endif()
    if(EXISTS "${CMAKE_SOURCE_DIR}/infini_train/include/layout.h")
      add_executable(stride_oracle EXCLUDE_FROM_ALL
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/oracle.cc")
      link_infini_train_exe(stride_oracle)
      foreach(probe view_chain multi)
        add_executable(stride_${probe} EXCLUDE_FROM_ALL
          "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/${probe}.cc")
        link_infini_train_exe(stride_${probe})
      endforeach()
    endif()
  endfunction()
  cmake_language(DEFER CALL infini_train_add_stride_eval)
endif()
