# Manual microbenchmark; deliberately excluded from CTest timing assertions.
add_executable(stride_benchmark stride_benchmark.cc)
target_compile_definitions(stride_benchmark PRIVATE STRIDE_IMPLEMENTATION=1)
link_infini_train_exe(stride_benchmark)
