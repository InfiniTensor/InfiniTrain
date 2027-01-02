# Optional project include for an unmodified InfiniTrain-Backends MACA build.
# Pass -DCMAKE_PROJECT_InfiniTrainBackends_INCLUDE=<absolute path to this file>.
include_guard(GLOBAL)
function(infinitrain_enable_maca_rotary)
  if(NOT INFINITRAIN_BACKEND STREQUAL "maca" OR USE_CUDA
     OR NOT TARGET infini_train_backend_maca)
    message(FATAL_ERROR "The rotary extension requires the MACA provider")
  endif()
  set(_source "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../infini_train/src/kernels/maca/rotary.maca")
  set_source_files_properties("${_source}" TARGET_DIRECTORY infini_train_backend_maca
      PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;maca;-ffp-contract=off")
  target_sources(infini_train_backend_maca PRIVATE "${_source}")
endfunction()

# The provider creates its targets after the framework subdirectory.
cmake_language(DEFER CALL infinitrain_enable_maca_rotary)
