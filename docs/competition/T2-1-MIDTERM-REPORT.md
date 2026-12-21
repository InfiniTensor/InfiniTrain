# 2026 秋季训练系统赛道 T2-1 中期报告

## 1. 报告信息

| 项目 | 内容 |
| --- | --- |
| 赛题 | T2-1 InfiniTrain View / Stride / Transpose 功能开发 |
| 参赛者 | 于鸿伟 |
| GitHub ID | `hongwei-2026` |
| 提交分支 | `2026-fall-hongwei-2026-T2-1` |
| 仓库 | <https://github.com/hongwei-2026/InfiniTrain> |
| 基线提交 | `9df8a0c` |
| 核心实现提交 | `b05ef62` |
| 报告日期 | 2026-12-21 |
| 当前阶段 | 功能开发、正确性回归和局部性能验证已完成，等待正式赛题文档给出最终模型与计时口径 |

## 2. 阶段结论

本阶段已完成 Tensor stride 与 storage offset 视图模型的主体实现，使 `View`、`Transpose`、`Permute`、`Slice`、`Narrow`、`Split`、`Chunk` 和 `Expand` 在布局可表示时共享底层存储。对于暂时不能直接消费非连续布局的算子，框架在统一边界按需调用 `Contiguous()`，从而同时保证正确性和优化收益。

当前结果已经形成完整证据链：

- CPU/CUDA stride 专项测试 **6/6 通过**。
- 低并发全量回归共 **341 项**，其中 **339 项由 CTest 通过**；两个被固定 10 秒超时截断的程序独立运行后均为 0 失败。
- `test_lora_cuda` 独立运行 **19/19 通过**，耗时 5.92 秒。
- `test_transformer_cuda` 独立运行 **19 项通过、2 项 CPU-only 跳过、0 失败**，耗时 10.95 秒。
- 双卡 Context Parallel `zigzag.p2p_cp2` 通过。
- Nsight Systems 对同一 `StandardAttention` 用例的对比显示，视图相关搬运 GPU 时间由 16.192 μs 降至 1.408 μs，下降 **91.3%**；全部 GPU kernel 时间由 33.856 μs 降至 19.648 μs，下降 **42.0%**。

上述数据证明当前实现不仅补齐了功能，还显著减少了注意力路径中由布局转换引起的冗余搬运。报告不把该微型注意力用例等同于官方大模型最终 step-time；正式评分配置发布后仍需按统一模型、batch、warm-up 和迭代次数复测。

## 3. 赛题与硬件依据

训练系统赛道当前公开页面列出两个赛题，T2-1 为 View / Stride / Transpose 功能开发，奖金 30,000 元。

![训练系统赛道赛题列表](assets/competition-task-list.png)

图 1 训练系统赛道赛题列表截图。

本阶段使用 RTX 5090 32 GB 云实例。单卡用于 Nsight Systems 性能采样，双卡用于 Context Parallel 与 NCCL 验证。

![RTX 5090 云实例配置](assets/rtx5090-cloud-instance.png)

图 2 RTX 5090 32 GB 云实例配置截图。

## 4. 验收环境

| 项目 | 配置 |
| --- | --- |
| GPU | 2 × NVIDIA GeForce RTX 5090 |
| 单卡显存 | 32 GB |
| CUDA 架构 | Blackwell SM 120 |
| 驱动 | 610.43.02 |
| CUDA Toolkit | 12.8.61 |
| cuDNN | 9.7.0 |
| NCCL | 2.27.3，隔离替换镜像自带的 2.25.1 |
| 编译器 | GCC/G++ 13.3 |
| 构建工具 | CMake 3.31.4、Ninja |
| GPU 互联 | 跨 NUMA `SYS` 路径，无 NVLink，无 CUDA peer access |

镜像原带 NCCL 2.25.1 在 RTX 5090 上出现共享内存上限兼容问题。隔离使用 NCCL 2.27.3 后，双进程 AllReduce 正常，两个 rank 均得到 `sum=3.0`。该处理没有覆盖系统文件，便于复现和回滚。

## 5. 问题分析

### 5.1 原有张量模型的限制

原有 Tensor 主要按连续内存理解逻辑形状。Transpose、Slice、Split 等操作若直接复制数据，会产生额外 kernel、显存读写和临时张量；若只改变 shape 而不记录 stride，又会让下游算子按错误的地址读取。

视图支持需要同时解决四类问题：

1. Tensor 必须记录逻辑维度、元素步长和 storage offset。
2. 视图操作必须准确判断何时可以共享 buffer，何时必须物化。
3. 自动微分必须沿视图的逆布局传播梯度。
4. 下游算子需要明确支持哪些 stride，不能支持时要在统一边界安全物化。

### 5.2 注意力路径中的性能瓶颈

标准注意力包含多次 `View -> Transpose -> Matmul -> Transpose -> View`。在连续内存假设下，布局变化容易退化为真实数据搬运。基线 profile 中，Transpose、Slice 和 Contiguous 相关搬运共出现 9 次，占用 16.192 μs GPU 时间，是该微型用例的重要额外开销。

## 6. 技术方案

```mermaid
flowchart LR
    A[Tensor logical shape] --> B[Stride and storage offset metadata]
    B --> C{Can the target layout be represented as a view}
    C -->|Yes| D[Share storage without copying]
    C -->|No| E[Materialize with Contiguous]
    D --> F[Stride-aware CUDA or CPU operator]
    D --> G[Unified materialization boundary]
    G --> H[Legacy contiguous-only operator]
    E --> H
    F --> I[Autograd inverse layout]
    H --> I
```

图 3 stride-aware 视图执行路径。

### 6.1 Tensor 布局元数据

Tensor 新增并公开以下能力：

- `Strides()`：返回每个逻辑维度的元素步长。
- `StorageOffset()`：记录视图首元素相对底层存储的字节偏移。
- `IsContiguous()`：判断逻辑布局是否满足连续内存条件。
- `ComputeViewStrides()`：判断目标 shape 是否能在不复制数据的情况下表示。
- `Contiguous()`：按逻辑索引将非连续视图物化为连续 Tensor。

连续 Tensor 默认 stride 由最后一维向前累乘。Transpose 只交换维度和 stride；Narrow 与 Slice 调整 shape、stride 和 offset；Expand 使用 stride 0 表示广播维度。

### 6.2 视图操作语义

| 操作 | 当前语义 | 关键条件 |
| --- | --- | --- |
| `View` / `Reshape` | 可表示时共享存储，否则物化 | 目标维度能按原连续块合并或拆分 |
| `Transpose` / `Permute` | 共享存储 | 重新排列 shape 与 stride |
| `Narrow` / `Slice` | 共享存储 | 通过 storage offset 指向子区域 |
| `Split` / `Chunk` | 每个结果共享源存储 | 各结果使用独立 offset 与 shape |
| `Expand` | 共享存储 | 被扩展的维度使用 stride 0 |
| `Contiguous` | 新建连续 Tensor | 仅在下游布局要求或不兼容 reshape 时触发 |

### 6.3 自动微分

视图 Function 保存前向布局信息，反向阶段执行对应的逆变换或归约。Transpose 反向再次交换维度；Slice/Narrow 将梯度写回原范围；Expand 对广播维进行归约。混合精度转换后的依赖关系也保持有效，避免 BF16 autocast 反向传播出现悬空引用。

### 6.4 CUDA 算子适配

CUDA Matmul 将常见逻辑矩阵布局映射为 cuBLAS 的 transpose 与 leading-dimension 参数，支持行主序、列主序、带 padding 以及注意力中的分组 batch。非均匀 batch 按连续 head 分组，避免逐矩阵启动。

strided attention mask 与标量比较按逻辑索引直接读取视图，避免为 mask 创建临时连续副本。暂未适配的算子通过统一的 `Contiguous()` 边界保持正确性；设置 `GLOG_v=1` 可打印隐式物化的 shape 与 stride，便于继续定位热点。

## 7. 已完成实现

本分支相对上游主要修改以下模块：

代码实现部分相对上游共修改 **17 个文件**，新增 1,115 行、删除 174 行；统计排除了报告、声明和图片资源。

| 模块 | 完成内容 |
| --- | --- |
| Tensor | stride、storage offset、连续性判断、view-stride 推导和视图构造 |
| Autograd | Transpose、Expand、Slice、Split 等视图反向传播及梯度物化边界 |
| CPU kernels | Fill、NoOp 等按逻辑 stride 访问 |
| CUDA kernels | Matmul、Fill、NoOp、Transform、mask 与比较等 stride 适配 |
| Context Parallel | 修正布局相关处理，完成双卡 zigzag 验证 |
| 测试 | 新增 `test_tensor_stride.cc` 专项覆盖 |

## 8. 正确性验证

### 8.1 stride 专项测试

| 测试 | 验证点 | 结果 |
| --- | --- | ---: |
| `TransposeIsZeroCopyAndMaterializesInLogicalOrder` | Transpose 共享 DataPtr，stride 从 `{3,1}` 变为 `{1,3}`，物化顺序正确 | 通过 |
| `NarrowSharesStorageAndFillUpdatesTheBaseTensor` | Narrow 使用 storage offset，共享写入能更新基 Tensor | 通过 |
| `ReshapeMaterializesAnIncompatibleLayout` | 非兼容布局拒绝零拷贝 reshape，并生成连续副本 | 通过 |
| `ExpandUsesZeroStrideAndOperatorsRemainCorrect` | Expand 使用 stride 0，后续算子结果正确 | 通过 |
| `SplitAndPermuteRemainViews` | Split 与 Permute 保持共享存储，offset 正确 | 通过 |
| `AutocastMatmulPropagatesThroughTransposedView` | BF16 autocast、转置视图与 Matmul 的反向梯度均存在 | 通过 |

以上 6 个测试分别在 CPU 与 CUDA 注册的统一测试体系中执行，专项结果为 **6/6 通过**。

### 8.2 全量回归

| 验证项 | 结果 |
| --- | ---: |
| CTest 清单 | 341 项 |
| CTest 直接通过 | 339 项 |
| 固定 10 秒超时 | 2 个程序 |
| `test_lora_cuda` 独立运行 | 19/19 通过，5.92 秒 |
| `test_transformer_cuda` 独立运行 | 19 通过、2 跳过、0 失败，10.95 秒 |
| Context Parallel `zigzag.p2p_cp2` | 通过 |

两个超时程序均在固定时限附近完成，独立运行无失败，因此当前没有已知正确性回归。

## 9. 性能验证

性能采样在同一 RTX 5090、同一构建类型、同一测试过滤器下分别运行上游基线和当前分支，使用 Nsight Systems 的 `cuda_gpu_kern_sum` 汇总 GPU kernel 时间。

| 指标 | 上游基线 | 当前实现 | 变化 |
| --- | ---: | ---: | ---: |
| 视图相关搬运实例数 | 9 | 1 | -88.9% |
| 视图相关搬运 GPU 时间 | 16.192 μs | 1.408 μs | **-91.3%** |
| 全部 GPU kernel 时间 | 33.856 μs | 19.648 μs | **-42.0%** |

![StandardAttention GPU kernel 时间对比](assets/attention-performance-comparison.png)

图 4 StandardAttention 基线与当前实现的 GPU kernel 时间对比。

原始证据分别来自 `/data/t2-1-upstream.nsys-rep` 与 `/data/t2-1-current-grouped.nsys-rep`，使用 Nsight Systems 2024.6.2 的 `cuda_gpu_kern_sum` 报告汇总。

![Nsight Systems 原始汇总证据](assets/t2-1-nsys-log-evidence.png)

图 5 Windows Terminal 真实截图：Nsight Systems 原始报告路径、kernel 实例数与时间汇总。

剩余 1 次物化来自注意力输出 `(B,H,T,D) -> (B,T,H,D)` 后，为线性层构造连续 `(B,T,C)`。该物化属于当前下游布局要求，是下一阶段继续优化的明确位置。

## 10. 复现步骤

### 10.1 构建

```bash
cmake -S . -B build/release -G Ninja -DUSE_CUDA=ON -DUSE_NCCL=ON -DUSE_OMP=ON -DBUILD_TEST=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build/release -j16
```

### 10.2 正确性回归

```bash
LD_PRELOAD=/data/nccl-2.27.3/nvidia/nccl/lib/libnccl.so.2 ctest --test-dir build/release -j4 --output-on-failure
./build/release/tests/lora/test_lora_cuda --gtest_brief=1
./build/release/tests/transformer/test_transformer_cuda --gtest_brief=1
```

### 10.3 Nsight Systems 性能采样

```bash
nsys profile --trace=cuda,nvtx -o attention ./build/release/tests/transformer/test_transformer_cuda --gtest_filter=CUDA/TransformerModuleTest.StandardAttention/0
nsys stats --report cuda_gpu_kern_sum attention.nsys-rep
```

## 11. 当前边界与风险

1. 当前性能结论来自 `StandardAttention` 单元用例，不能直接替代官方大模型端到端 step-time。
2. 官方 Llama3.2-1B 配置、固定 warm-up、迭代次数和最终指定硬件尚未发布，需要按正式文档复测。
3. 某些算子仍依赖连续输入；统一物化边界保证正确性，但剩余 materialization 仍可能影响更大模型。
4. 当前双卡机器无 NVLink/P2P，Context Parallel 的功能正确性可验证，但通信性能不代表 NVLink 服务器。
5. stride 0、重叠视图和原地写入需要持续遵守别名语义，后续新增原地算子时应补充冲突检测。

## 12. 下一阶段计划

1. 按正式赛题文档运行指定 Llama3.2-1B 配置，记录端到端 step time、显存占用与吞吐。
2. 用 `GLOG_v=1` 和 Nsight Systems 定位剩余隐式物化，优先处理注意力输出到线性层的布局衔接。
3. 扩展 stride-aware kernel 覆盖，减少统一边界上的连续化次数。
4. 补充更复杂的 Slice、负维度、空 Tensor、广播和别名写入测试。
5. 在最终指定硬件重新运行 CPU/CUDA、混合精度和多卡回归，并保存完整日志与截图。

## 13. 中期结论

T2-1 已从“功能补齐”推进到“正确性闭环与可量化优化”阶段。当前实现建立了可扩展的 stride/storage-offset 张量模型，保留了与既有连续算子的兼容边界，并在注意力用例中验证了显著的搬运减少。后续工作的重点不是重新设计基础模型，而是按正式评分配置补齐端到端数据，并继续消除已定位的剩余物化。
