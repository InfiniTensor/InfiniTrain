# T2-1：InfiniTrain View / Stride / Transpose 功能开发报告

## 摘要

本实现为 Tensor 引入完整 stride/storage-offset 视图模型，使 View、Transpose、Slice、Split、Expand 等布局操作在可表示时零拷贝，并通过按需物化保证既有算子正确。CUDA Matmul、mask 与标量比较可直接消费训练注意力中的常见非连续布局。

## 验收结果

- CPU/CUDA stride 专项测试：6/6 通过。
- Context Parallel 双卡 `zigzag.p2p_cp2`：通过。
- 全量清单：341 项中 339 项由 CTest 通过；2 个固定 10 秒超时程序独立运行均 0 失败。
- Nsight Systems `StandardAttention`：视图相关搬运 GPU 时间 16.192 μs → 1.408 μs，下降 91.3%；全部 GPU kernel 时间 33.824 μs → 19.648 μs，下降 41.9%。

## 设计要点

1. Tensor 保存逻辑形状、元素步长和字节 storage offset。
2. 视图构造共享底层 buffer，反向传播使用对应逆布局操作。
3. 不支持 stride 的算子在统一边界调用 `Contiguous()`；`GLOG_v=1` 会报告隐式物化。
4. CUDA GEMM 将逻辑矩阵布局映射为 cuBLAS transpose/leading-dimension 参数；非均匀 batch 按连续 head 分组，避免逐矩阵启动。
5. strided attention mask 直接按逻辑索引访问，避免生成临时连续副本。

## 复现

```bash
cmake -S . -B build/release -G Ninja \
  -DUSE_CUDA=ON -DUSE_NCCL=ON -DUSE_OMP=ON \
  -DBUILD_TEST=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build/release -j16

LD_PRELOAD=/data/nccl-2.27.3/nvidia/nccl/lib/libnccl.so.2 \
  ctest --test-dir build/release -j4 --output-on-failure
```

性能对比使用相同构建参数、GPU 和测试过滤器，分别 profile 主干与提交分支：

```bash
nsys profile --trace=cuda,nvtx -o attention \
  ./build/release/tests/transformer/test_transformer_cuda \
  --gtest_filter='CUDA/TransformerModuleTest.StandardAttention/0'
nsys stats --report cuda_gpu_kern_sum attention.nsys-rep
```

## 尚待最终赛题文档确认

官方 Llama3.2-1B 配置、固定 warm-up/迭代次数和最终硬件尚需按正式文档复测。本报告不以微型注意力结果替代最终 step-time 指标。
