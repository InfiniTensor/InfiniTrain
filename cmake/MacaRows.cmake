# Optional MACA row kernels. A separate switch allows the P23 rotary extension.
include_guard(GLOBAL)
if(INFINITRAIN_MACA_WITH_ROTARY)
  include("${CMAKE_CURRENT_LIST_DIR}/MacaRotary.cmake")
endif()
function(infinitrain_enable_maca_rows)
  if(NOT INFINITRAIN_BACKEND STREQUAL "maca" OR USE_CUDA
     OR NOT TARGET infini_train_backend_maca)
    message(FATAL_ERROR "The row kernels require the MACA provider")
  endif()
  set(_source "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../infini_train/src/kernels/maca/rows.maca")
  set_source_files_properties("${_source}" TARGET_DIRECTORY infini_train_backend_maca
      PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;maca;-ffp-contract=off")
  target_sources(infini_train_backend_maca PRIVATE "${_source}")
endfunction()
cmake_language(DEFER CALL infinitrain_enable_maca_rows)
