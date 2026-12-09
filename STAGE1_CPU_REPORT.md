# 训练系统赛道（InfiniTrain）· Stage 1 纯 CPU 正确性验收报告

> **日期**：2026-12-08  
> **独立分支**：[`_src/InfiniTrain-train1`](../_src/InfiniTrain-train1) @ `2026-autumn-determine123-train-1`（与九齿赛道正式 PR [`InfiniTensor/InfiniOps#1064`](https://github.com/InfiniTensor/InfiniOps/pull/1064) `4041a036` 完全隔离）  
> **验证环境**：MoArk `无卡开机`（纯 CPU 模式，`¥0.5/h`，零 GPU 消耗），GCC 13.3.0，CMake 3.31.8，PyTorch 2.10.0

---

## 一、全量 CPU 回归与新增单测结果（**315 / 315 100% PASS，0 失败**）

- **构建命令**：
  ```bash
  cmake -S InfiniTrain -B build-cpu -G Ninja -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DUSE_OMP=ON -DBUILD_TEST=ON -DCMAKE_BUILD_TYPE=Release
  cmake --build build-cpu -j$(nproc)
  ctest --test-dir build-cpu -R ViewStrideTransposeTest --output-on-failure -V
  ctest --test-dir build-cpu -L cpu --output-on-failure
  ```
- **新增核心套件 `ViewStrideTransposeTest`（5/5 PASS，0.06s）**：
  1. `ContiguousAndNonContiguousMetadata`：**PASS**（2D `Transpose` 零拷贝 `DataPtr()` 一致、`Strides={1,4}`、`IsContiguous=false`、`StorageOffset=0`；`Contiguous()` 物化后逻辑元素与 PyTorch 逐元素一致）；
  2. `Transpose2D3D4DAndNegativeDims`：**PASS**（3D 负维 `(-3,-1)`、自转置 `(1,1)`、4D 链式 `Transpose(0,2)->Transpose(1,3)` 零拷贝 stride 传播；越界维显式抛 `std::out_of_range`）；
  3. `ViewReshapeAndInvalidViewError`：**PASS**（非连续但子空间连续可合并的 `Transpose(0,1)->View({3,2,20})` 零拷贝成功；非法非连续 `View` 显式抛 `std::runtime_error`；`Reshape` 自动回退拷贝；非法 stride / 越界 view 显式抛 `std::out_of_range` / `std::invalid_argument`）；
  4. `ZeroCopySliceStorageOffsetAndErrors`：**PASS**（`Slice({1,1},{4,5},{2,2})` 零拷贝 `Strides={10,2}`、`StorageOffset=6`；负步长显式抛 `std::invalid_argument`、越界切片显式抛 `std::out_of_range`）；
  5. `TransposeViewMatmulForwardBackward`：**PASS**（`a->Transpose(0,1)->Matmul(b)` 前向与反向 `a->grad()`、`b->grad()` 均在 `1e-5` 内精确对齐解析/PyTorch 梯度）。
- **全量既有 CPU 套件 `ctest -L cpu`**：**315 / 315 全部通过（0 failed**，18 项需加速卡的用例按框架设计 Skipped，耗时 `82.49s`），包含 `AutogradTransformForwardTest.SliceForward`、`Qwen3ArchitectureTest.RotaryEmbeddingSupportsInterleavedAndHalfSplit`、`test_context_parallel` 等全部受零拷贝 `Slice`/`Transpose` 影响的真实模型组件测试。
- **PyTorch 2.10.0 黄金对照矩阵**：已生成 [`stage1_cpu_evidence/logs/pytorch_golden_matrix.json`](./stage1_cpu_evidence/logs/pytorch_golden_matrix.json)（`unary=15, matmul=5, errors=3`）。

---

## 二、首轮实测发现并顺手修补的非连续边界问题（已验证通过）
在启用真正的零拷贝 `Transpose` 与 `Slice` 后，全量 315 项回归帮我们精准发现了 4 处框架内既有连续假设边界，均已做最小守卫修复：
1. `autograd/accumulate.cc`：`AccumulateGrad::Backward` 在累加非连续 `grad_output` 前自动 `ContiguousForward`（修复了 `Transpose -> Matmul` 反向 `a->grad()` 顺序错位）；
2. `tensor.cc`：`Tensor::CopyFrom` 与 `Tensor::To(Device)` 正确处理非连续源张量并保留同设备 `strides_`；
3. `autograd/transform.cc`（`Concat` / `Stack`）与 `kernels/cpu/elementwise.cc`（`UnaryForward` / `UnaryBackward` / `BinaryForward`）：对非连续输入自动连续化，使 `RotaryEmbedding`、`ContextParallel` 等真实模块 100% 兼容零拷贝 `Slice` / `Transpose`；
4. `tests/common/test_utils.h`：`ExpectTensorFloatEqual` / `ExpectTensorNear` 对非连续张量先 `Contiguous()` 再比对。

---

## 三、原始证据清单
- `stage1_cpu_evidence/logs/pytorch_golden_matrix.json`（PyTorch 2.10.0 20 组前向+反向 + 3 组异常黄金数据）
- `stage1_cpu_evidence/logs/ctest_view_stride_transpose_cpu.log`（5/5 verbose 日志）
- `stage1_cpu_evidence/logs/ctest_all_cpu.log`（315/315 全量 CPU 回归日志）
- `stage1_cpu_evidence/logs/stage1_cpu_build_and_test.log`

