cmake_minimum_required(VERSION 3.28)
project(benchmark_normalization LANGUAGES CXX)

set(INFINITRAIN_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../.." CACHE PATH
    "InfiniTrain source tree to benchmark")
set(USE_CUDA ON CACHE BOOL "Build the CUDA backend")
set(USE_NCCL OFF CACHE BOOL "Build NCCL support")
set(BUILD_TEST OFF CACHE BOOL "Build framework tests")

set(benchmark_cuda_architectures "${CMAKE_CUDA_ARCHITECTURES}")
add_subdirectory("${INFINITRAIN_SOURCE_DIR}" infinitrain EXCLUDE_FROM_ALL)
if(benchmark_cuda_architectures)
  set_property(TARGET infini_train_cuda_kernels PROPERTY CUDA_ARCHITECTURES
    "${benchmark_cuda_architectures}")
endif()
find_package(CUDAToolkit REQUIRED)

add_executable(benchmark_normalization main.cc)
set_target_properties(benchmark_normalization PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(benchmark_normalization PRIVATE
  InfiniTrain::infini_train_executable CUDA::cudart)
