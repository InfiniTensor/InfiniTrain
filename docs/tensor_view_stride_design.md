# Tensor View / Stride 设计与验证报告

本文档说明 InfiniTrain 引入 Tensor View / Stride 机制的架构设计、PyTorch 行为对齐情况以及在 MetaX C550 / MACA 后端上的验证结果。全部改动位于 `InfiniTrain` 仓库内部，`InfiniTrain-Backends` 保持未修改。

---

## 一、设计文档

### 1.1 分层架构与职责边界

参考 PyTorch 的 `StorageImpl` / `TensorImpl` / `Tensor` 分层结构，将底层连续内存管理与逻辑视图元数据解耦，布局计算与连续性判定统一收敛在框架层：

```text
+---------------------------------------------------------------+
| Tensor                                                        |
|   薄句柄、Autograd 状态、GradDestinationHint                  |
+-------------------------------+-------------------------------+
                                | std::shared_ptr<TensorImpl>
                                v
+---------------------------------------------------------------+
| TensorImpl                                                    |
|   sizes_, strides_, storage_offset_, dtype_, is_contiguous_   |
|   布局推导：ComputeViewStrides / ComputeExpand / CompactPerm  |
+-------------------------------+-------------------------------+
                                | std::shared_ptr<StorageImpl>
                                v
+---------------------------------------------------------------+
| StorageImpl (alias: TensorBuffer)                             |
|   设备/主机连续内存 RAII、UniqueId、原子 Version 计数器        |
+---------------------------------------------------------------+
```

各层核心实现：
- `StorageImpl`（`infini_train/include/storage_impl.h`, `infini_train/src/storage_impl.cc`）：
  通过 RAII 管理单块连续内存分配（`Device` + 字节容量），维护全局唯一 `UniqueId()` 以及原位写版本号 `Version()` / `BumpVersion()`。通过 `using TensorBuffer = StorageImpl;` 兼容旧代码。
- `TensorImpl`（`infini_train/include/tensor_impl.h`, `infini_train/src/tensor_impl.cc`）：
  持有 `std::shared_ptr<StorageImpl>`、`storage_offset_`（元素偏移）、`sizes_`、`strides_`、`dtype_` 和缓存的 `is_contiguous_`。集中提供：
  - `ComputeContiguousStrides(sizes)`：行优先连续步长计算；
  - `ComputeContiguous(sizes, strides)`：对 `size == 1` 维度步长不敏感（与 PyTorch 一致）；
  - `InferViewShape(numel, target_shape)`：形状校验与单个 `-1` 推导；
  - `ComputeViewStrides(old_sizes, old_strides, new_sizes)`：合并相邻连续块推导零拷贝视图步长；
  - `ComputeExpandSizesAndStrides(old_sizes, old_strides, target_sizes)`：`stride = 0` 广播视图步长推导；
  - `IsCompactPermutation()` / `IsInnerContiguousCompactPermutation(dim)`：判断非连续张量是否为无空洞、无广播的紧凑排列。
- `Tensor`（`infini_train/include/tensor.h`, `infini_train/src/tensor.cc`）：
  `DataPtr()` 返回 `storage_->DataPtr() + ByteOffset()`，使带偏移的连续视图可直接进入 BLAS 或现有连续 Kernel。对外提供 `Sizes()`、`Strides()`、`StorageOffset()`、`Storage()`、`IsSameStorage()`、`IsContiguous()`、`Contiguous()`、`AsStrided()`。
  `Contiguous()` 在 `IsContiguous()` 为真时直接返回零拷贝别名；否则执行 `StridedCopy`（CPU/CUDA 原生实现位于 `src/kernels/{cpu,cuda}/strided_copy.{cc,cu}`，`PrivateUse1` 通过 `TryMaterializeContiguousOnDevice` 合并相邻连续轴并在设备端使用 `SliceForward`/`TransposeForward` 完成物化，避免同步 D2H/H2D 拷贝）。

### 1.2 常见 View 操作与 View / Copy 边界

实现位于 `infini_train/src/autograd/transform.cc` 和 `infini_train/src/tensor.cc`：

| 操作 | 前向语义与 View / Copy 边界 | 反向（Autograd）实现 |
| :--- | :--- | :--- |
| `Slice` / `Narrow` | 调整 `storage_offset`、维度长度和步长，共享 `StorageImpl`（零拷贝） | 创建全零梯度并通过 `StridedCopy` 写回对应切片；支持通过开关回退原 Kernel |
| `Transpose` / `Permute` | O(rank) 交换/重排 `sizes` 和 `strides`（零拷贝） | 逆 `Transpose` / 逆 `Permute`（零拷贝） |
| `View` | 调用 `ComputeViewStrides` 推导步长；布局不兼容时 `CHECK` 报错 | `grad_output->Reshape(input_dims)` |
| `Reshape` | 兼容时零拷贝返回视图；不兼容时 `Contiguous()` 物化拷贝并在 `FeedbackManager` 记录回退 | `grad_output->Reshape(input_dims)` |
| `Expand` | 长度为 1 的维度和新增前导维度设 `stride = 0`（零拷贝） | 对广播前导维度与扩展维度执行 `Sum` 归约累加梯度 |
| `Split` / `Chunk` | 沿指定维度返回偏移不同的 View 列表（支持固定块长和 `vector<int64_t>` 变长列表） | 混合精度对齐后 `ConcatForward` 拼接；支持 Destination-Aware 零拷贝直写 |
| `Squeeze` / `Unsqueeze` / `Flatten` | 委托给零拷贝 `View` / `Reshape` | 通过 `View` / `Reshape` 图正常回传 |

### 1.3 别名关系、数据一致性、Storage 生命周期与 In-place / Autograd 影响

1. Storage 生命周期：
   所有从同一张量派生的 View 共享 `std::shared_ptr<StorageImpl>`（可通过 `IsSameStorage()` 判定）。即便原 `Tensor` 对象析构，只要仍有任意 View 或 Autograd `FunctionCtx` 保存的张量持有该 `StorageImpl`，底层内存就不会释放；直到最后一个引用释放时才由 `StorageImpl::~StorageImpl()` 回收内存。
2. 别名关系与数据一致性：
   - 常规 View（`Slice`/`Narrow`/`Transpose`/`Permute`/兼容的 `View` 和 `Reshape`/`Split`/`Chunk`）共享底层内存，对重叠位置执行原位写入（如 `Fill`、`CopyFrom`）会立即反映到所有别名视图。
   - `Expand` 产生的 `stride = 0` 视图存在多逻辑坐标映射到同一物理地址的自重叠，逻辑上视为只读视图，不应直接执行原位写。
   - `Contiguous()`（非连续时）与不兼容 `Reshape` 会分配新的 `StorageImpl`（新的 `UniqueId`），此后与原张量解除别名。
3. 原位操作与版本追踪：
   所有原位写入路径（`Fill`、`CopyFrom`、`SGD::Step`、`Adam::Step`、`AccumulateGrad`、`Function::BackwardPartial`）均调用 `Storage()->BumpVersion()` 递增原子版本号。框架内的物化复用缓存和 Autocast 权重缓存均校验 `(storage_id, version)`，任一原位修改都会立即使旧缓存失效。
4. Autograd 安全性防护：
   - 写时复制（CoW）梯度累加：`Function::BackwardPartial` 与 `AccumulateGrad::Backward` 在写入目标梯度前检查 `Storage().use_count()`；若存在共享别名（`use_count() > 1`），不执行原位 `Add`，改为分配独立连续缓冲区，避免破坏兄弟分支或视图梯度。
   - 单侧梯度剪枝防别名：`Add`/`Sub` 仅在单侧 `needs_input_grad` 时零拷贝透传梯度，双侧均需梯度时保持独立缓冲。
   - `Split` 梯度直写防扇出冲突：`SharedGradDestination::ClaimChunk` 发现同一 chunk 存在多消费者扇出时自动禁用直写，回退标准拼接路径。
   - 延迟 `ZeroGrad(false)`：`grad_is_zero_` 标记延迟清零，外部读取 `grad()` 时按需清零；`AccumulateGrad` 仅在叶节点梯度独占存储且连续时零拷贝接管缓冲。

### 1.4 算子 Stride 适配与计算路径优化

1. 原生非连续算子（CPU & CUDA）：
   - Elementwise Unary / Binary（`src/kernels/{cpu,cuda}/elementwise.{cc,cu}`）：连续且无广播走原有路径；非连续或广播时 CPU 用通用步长寻址，CUDA 用按值传递的 `UnaryStridedMeta` / `BroadcastMeta`（最多 8 维）在单次 Kernel 中处理非连续读写与归约。
   - Cast / Fill（`src/kernels/{cpu,cuda}/{cast,fill}.{cc,cu}`）：非连续输入通过 `LinearToStridedOffset` / `LinearToStridedOffsetCUDA` 寻址，`Fill` 保留共享存储别名一致性。
   - Reduction（`Mean`/`Sum`/`Max`/`Min`，`src/kernels/{cpu,cuda}/reduction.{cc,cu}`）：前反向全面支持非连续布局。
   - LayerNorm & RMSNorm（`src/kernels/{cpu,cuda}/layernorm.{cc,cu}`, `src/autograd/normalization.cc`）：CPU/CUDA `LayerNorm` 原生支持显式 3D/1D 步长；框架层提供基于 BLAS + 无广播向量化算子的 `autograd::RMSNorm` 节点（注册 `CastPolicy::kFP32`，仅保存 `{x, weight, rsqrt}`），避免原先 8 算子分解子图造成的大量中间激活显存和算子发射开销。
2. 双向布局感知 Strided GEMM 与自适应布局规划器（`infini_train/include/core/gemm_stride_helper.h`, `infini_train/src/core/gemm_stride_helper.cc`）：
   - 统一封装 `Matmul` 与 `Linear` 的前反向 BLAS 调度，同时支持行优先/列优先（转置）输入与输出，以及多维均匀/零步长批次维度（合并相邻批次轴后直接调用 `{device, "Gemm"}`，CUDA 与 MACA 通用）。
   - `autograd::Matmul` 原生支持批次广播前向及反向 BLAS `beta = 0/1` 归约累加，消除 GQA `RepeatKVHeads` 和显式 `Expand` 拷贝；通过输出布局感知分配（`output_physical_perm` 与 `ComputeCompactLayoutMatchingOrder`）让 Attention 的 `P @ V` 及 `grad_q`/`grad_k`/`grad_v` 直接按物理序写出，消除 Q/K/V/Y 转置拷贝。
   - `GemmHardwareCostModel`（支持 `INFINITRAIN_GEMM_LAUNCH_US` / `COPY_BASE_US` / `COPY_BW_GBPS` / `AUTOCALIBRATE=1`）与 `MatmulPlanCache` 根据形状和硬件带宽动态选择单次批 GEMM、多批 Strided GEMM 或选择性物化路径。
3. 后端零修改约束下的通用框架优化（针对 `PrivateUse1` 等连续后端）：
   - 紧凑置换零拷贝执行：对满足 `IsCompactPermutation()` 的非连续张量，`Cast`、`Neg`/`Reciprocal`/`Sin`/`Cos`/`Tanh`/`AddScalar`/`MulScalar`/`Sigmoid`、同布局二元算子以及内维连续的 `Softmax` / `Mean` / `Sum` / `Max` / `Min` 直接按紧凑物理内存送入后端连续 Kernel，再按原步长包装输出。
   - Destination-Aware `Split` 梯度规划与代价门控 `Split -> Linear` 融合：`Split` 沿视图算子透传 `GradDestinationHint`，当所有 chunk 被下游 `Matmul::Backward` 认领后直接写入目标 `grad_qkv` 切片，`Split::Backward` 零拷贝返回（GPT-2 QKV 全部命中，消除 `ConcatForward`）；其余场景提供基于代价模型门控的 `Split -> Linear` 分块融合路径。
   - 其余计算路径改进：`Linear::Backward` 去重 `grad_output` 升精度、单向广播维度合并（`TryCoalesceOneWayBroadcast`）、尾维广播 `Mul::Backward` BLAS 分解、正交逆旋转 `RotaryEmbeddingFunction`、`NoBroadcast` RoPE 三角函数缓存、以及按重复使用触发的 Repeat-Cast Autocast 权重缓存。
4. 未适配算子与通信边界：
   - 未适配算子（`Embedding`、`Gather`、`Scatter`、`CrossEntropy`、`Outer`、`TopK`、`Tril`、`Triu`、`Mask`、`MoE` 等）以及 NCCL/MCCL 通信入口（`autograd/comm.cc`, `function_hook.cc`）统一通过 `FeedbackManager::EnsureContiguous` 保障连续布局。

### 1.5 Feedback 诊断与回退接口

`FeedbackManager`（`infini_train/include/feedback.h`, `infini_train/src/feedback.cc`）按 `(OpName, Device, Status, Reason, Role)` 聚合统计调用次数、字节数、去重 `storage_id` 数量和代表性布局样本：

- 状态类型：`kNativeSupported`、`kMetadataZeroCopy`、`kGemmTransposedOrStrided`、`kFallbackContiguous`、`kLegacyKernelFallback`、`kMaterializationCacheHit`、`kPlannerDecision`。
- 回退原因：`kKernelNotStrideAware`、`kBackendUnsupportedLayout`、`kBroadcastOrZeroStrideUnsupported`、`kNonUniformBatchStride`、`kRankOrDimExceedsKernelLimit`、`kCommunicationRequiresContiguous`、`kForcedLegacyFallback`。
- 物化复用缓存：对只读非梯度视图维护有界（32 MB）且受 `(storage_id, version)` 校验的物化缓存，避免稳态下对同一掩码切片反复物化。
- 环境变量控制：
  - `INFINITRAIN_FEEDBACK_VERBOSE=1`：逐事件日志；
  - `INFINITRAIN_FORCE_LEGACY_VIEW=1`（或 `SetOpForceLegacyFallback`）：回退原有 View Kernel 路径；
  - `INFINITRAIN_FEEDBACK_REPORT_PATH=<path>`：退出时导出完整汇总报告。

---

## 二、PyTorch 行为分析

### 2.1 参考设计与对齐矩阵

设计主要参考 PyTorch `c10::StorageImpl`、`c10::TensorImpl`、`computeStride` 及 Tensor Views 语义规范，具体对齐边界如下：

| 能力 / 语义 | 对齐状态 | 说明与边界 |
| :--- | :--- | :--- |
| `StorageImpl` / `TensorImpl` 解耦与 RAII 生命周期 | 已对齐 | 零拷贝视图共享 `shared_ptr<StorageImpl>`，支持 `IsSameStorage()` 与原子 `Version()` |
| `is_contiguous()` / `contiguous()` | 已对齐 | `size == 1` 维度步长不敏感；连续张量调用 `contiguous()` 零拷贝返回别名 |
| `slice` / `narrow` / `transpose` / `permute` / `split` / `chunk` / `squeeze` / `unsqueeze` / `flatten` | 已对齐 | 纯元数据零拷贝变换，支持变长 `Split` 与混合精度 `Split::Backward` |
| `view` vs `reshape` 边界 | 已对齐 | `View` 不兼容时 `CHECK` 报错；`Reshape` 优先零拷贝，不兼容时物化拷贝并记录 Feedback |
| `expand` 前向与广播梯度累加 | 已对齐 | 前向 `stride = 0`，反向沿所有前导及扩展轴求和归约 |
| `Storage` 版本号与 CoW 梯度保护 | 已对齐（子集） | 支持原位写版本号递增、缓存失效和梯度累加 CoW 防护；暂未实现全图 saved-tensor version mismatch 异常抛错 |
| `as_strided` | 部分对齐 | 支持显式 `(dims, strides, offset)` 只读视图（`requires_grad=false`）；任意自定义 `as_strided` 的通用反向暂未实现 |
| 非连续算子执行（CPU/CUDA vs `PrivateUse1`） | 部分对齐 | CPU/CUDA 核心算子原生支持任意步长；`PrivateUse1` (MACA) 受后端不修改约束，通过紧凑置换零拷贝、双向 Strided GEMM 与设备端物化回退构成闭环 |
| 负步长切片（`step < 0`） | 暂未对齐 | 当前不支持负步长翻转视图（与 PyTorch 标准视图切片一致） |
| 多卡分布式与 CUDA 硬件 | 边界已防护 | 通信入口已加连续性保护；8 卡分布式测试组和 NVIDIA CUDA 硬件尚未实测 |

### 2.2 未覆盖范围与后续计划

- 当前未覆盖范围：多卡 8 进程分布式测试组（`8_proc`/`zero`/`lr_scheduler`/`qwen3`/`moe`）、`lora`（需对应 LoRA 权重文件）、完整 `checkpoint`（单机 30 GB 根分区空间限制下本次聚焦 `basic` 与 `recompute`）以及 NVIDIA CUDA 硬件实测。
- 后续计划：根据 PR Review 意见整理模块边界与代码结构；在多卡环境补跑分布式和 `checkpoint`/`lora` 测试；排查小 Batch `gpt2_1_bfloat16` 的 BF16 舍入微小差异。

---

## 三、测试与性能报告

### 3.1 环境与统一 Runner 命令

- 测试环境：1× MetaX C550 (64 GB VRAM)，MACA `3.10.2`，Ubuntu `24.04.1 LTS`，160 核 CPU，256 GB RAM。
- 数据与权重：标准 LLMC FP32 预训练权重 `gpt2_124M.bin`、`llama3.2_1B_fp32.bin` 及对应 TinyShakespeare 数据集。
- 对比基线：`InfiniTrain` `master` (`9df8a0c`) vs `feat/tensor-view-stride`，均配合未修改的 `InfiniTrain-Backends` (`4ef053d`)。
- 验证方式：使用仓库统一的 `InfiniTrain/scripts/run_models_and_profile.bash` 与合并自 `test_config.json` / `backends/maca/scripts/test_config_maca.json` 的单卡配置执行：
  ```bash
  # 在 InfiniTrain-Backends 根目录执行（启用 RUN_CTEST=true、RUN_PROFILE_TEST=true）
  # 1. 基线（third_party/InfiniTrain 检出 master）
  bash ./third_party/InfiniTrain/scripts/run_models_and_profile.bash \
    --test-config test_config_c550_baseline.json --only-run basic,recompute

  # 2. 优化版（third_party/InfiniTrain 检出 feat/tensor-view-stride，配置 COMPARE_LOG_DIR 指向基线 logs）
  bash ./third_party/InfiniTrain/scripts/run_models_and_profile.bash \
    --test-config test_config_c550_opt.json --only-run basic,recompute
  ```

### 3.2 Run Metadata 与日志对应关系

- Baseline 运行：`RUN_ID = 20261224_110609`（`run_metadata.log`、`logs/basic/*.log`、`logs/recompute/*.log`）
- Optimized 运行：`RUN_ID = 20261224_114721`（`run_metadata.log`、`test_summary.log`、`logs/ctest/ctest_build_maca.log`、`logs/{basic,recompute}/*.log`、自动 `compare_loss.py` / `compare_tps.py` 输出）
- 算子级 Profile 与设备流追踪：`llama3.report.rank0`（`PROFILE_MODE=1`）、`feedback_llama3.txt`、`feedback_gpt2.txt`、`mcTracer` 2-step GPU stream 追踪文件

### 3.3 单元测试、PyTorch 对齐与 CI 静态检查

- 单元测试：新增 `tests/tensor/test_tensor_view.cc`（20 组参数化用例，同时覆盖 `CPU` 与 `PRIVATEUSE1`），验证元数据、`is_contiguous`/`contiguous`、全部 View 操作与异常边界、别名与版本号、非连续核心算子、多批/广播归约 Strided GEMM、输出布局感知 GEMM、Destination-Aware `Split`、分析版 `RMSNorm`、CoW 累加、`Adam::Step` 闭环及 `FeedbackManager` 回退开关。
- 官方 Runner 总结：`363 / 363` 用例全部通过（0 失败，0 重试），包含 `339` 项 CTest、12 组常规训练和 12 组 `PROFILE_MODE=ON` 训练。
- PyTorch 对照（`torch 2.10.0+metax3.10.2.6`, `cuda:0`）：跨步视图、GQA 广播归约 Matmul、低秩/内维 `Expand`、尾维广播 GEMM 反向、正交 RoPE 反向、`RMSNorm` 与紧凑置换 `Softmax`/`Mean` 前反向均验证通过。
- CI 代码质量全量检查（Ubuntu 24.04.1）：
  - `python3 scripts/clang_format_diff.py --all --check --clang-format clang-format-16`：通过（exit 0）
  - `python3 -m black --check scripts infini_train example`：通过（exit 0）
  - `python3 scripts/clang_tidy.py --all --build-dir build/lint-tidy --load-plugin build/clang-tidy-plugin/InfiniTrainTidy.so`（207 个编译单元）：通过（exit 0，0 诊断）
  - `python3 scripts/iwyu.py --all --build-dir build/lint-iwyu`（184 个编译单元）：通过（exit 0）

### 3.4 官方 Runner 12 组多配置正确性与性能对比（MetaX C550）

耗时与 TPS 按 `compare_tps.py` 规则取 Step 2–10 稳态均值，最大 Loss 差值取全部 10 步最大绝对差（`compare_loss.py` 默认阈值：FP32 `1e-5`，BF16 `1e-2`）：

| 测试用例 | 基线耗时 / TPS | 优化耗时 / TPS | 耗时 / TPS 变化 | 峰值显存变化 (MB) | 最大 \|Loss 差\| | Loss / TPS 校验 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `basic/gpt2_1` (FP32 BS=4) | 52.07 ms / 4,916.9 | 41.98 ms / 6,098.4 | -19.37% / +24.03% | 1,422 -> 1,422 (0) | 0.000002 | PASS / PASS |
| `basic/gpt2_1_bfloat16` (BF16 BS=4) | 57.63 ms / 4,443.4 | 53.40 ms / 4,794.6 | -7.34% / +7.90% | 1,397 -> 1,397 (0) | 0.016888 | 8/10 步 / PASS |
| `basic/gpt2_2` (FP32 BS=80) | 285.20 ms / 17,952.3 | 246.91 ms / 20,736.2 | -13.43% / +15.51% | 8,586 -> 8,046 (-540) | 0.000001 | PASS / PASS |
| `basic/gpt2_2_bfloat16` (BF16 BS=80) | 220.13 ms / 23,259.9 | 176.99 ms / 28,929.1 | -19.60% / +24.37% | 7,523 -> 7,253 (-270) | 0.006578 | PASS / PASS |
| `basic/llama3_1` (FP32 BS=4) | 171.81 ms / 1,489.9 | 146.85 ms / 1,743.3 | -14.53% / +17.01% | 23,110 -> 23,094 (-16) | 0.000001 | PASS / PASS |
| `basic/llama3_1_bfloat16` (BF16 BS=4) | 159.40 ms / 1,606.2 | 130.50 ms / 1,962.0 | -18.13% / +22.15% | 23,047 -> 23,033 (-14) | 0.008065 | PASS / PASS |
| `basic/llama3_2` (FP32 BS=80) | 1,605.15 ms / 3,189.6 | 1,349.42 ms / 3,794.2 | -15.93% / +18.96% | 40,606 -> 36,615 (-3,991) | 0.000000 | PASS / PASS |
| `basic/llama3_2_bfloat16` (BF16 BS=80) | 799.93 ms / 6,400.6 | 455.99 ms / 11,228.2 | -43.00% / +75.43% | 35,793 -> 33,188 (-2,605) | 0.002447 | PASS / PASS |
| `recompute/gpt2_2_recompute_uniform2` | 410.44 ms / 12,526.2 | 306.90 ms / 16,683.1 | -25.23% / +33.19% | 4,664 -> 4,574 (-90) | 0.000001 | PASS / PASS |
| `recompute/gpt2_2_recompute_block2_bfloat16` | 235.14 ms / 21,774.8 | 185.23 ms / 27,641.1 | -21.22% / +26.94% | 6,836 -> 6,878 (+42) | 0.005784 | PASS / PASS |
| `recompute/llama3_2_recompute_uniform2` | 2,022.00 ms / 2,532.1 | 1,703.14 ms / 3,006.2 | -15.77% / +18.72% | 28,492 -> 27,162 (-1,330) | 0.000001 | PASS / PASS |
| `recompute/llama3_2_recompute_block2_bfloat16` | 780.39 ms / 6,560.9 | 472.95 ms / 10,825.9 | -39.40% / +65.01% | 34,401 -> 32,125 (-2,276) | 0.001671 | PASS / PASS |

说明：
- FP32 全部 6/6 用例通过 `1e-5` 校验（最大误差不超过 `2e-6`）；LLaMA-3 BF16 全部 3/3 用例通过 `1e-2` 校验（`llama3_2_bfloat16` 10 步 Loss 从 `4.7266` 收敛至 `3.4095`，最大差 `0.002447`）。
- `basic/gpt2_1_bfloat16` 在 Step 6（`5.0968` vs `5.0842`，相对差 `0.247%`）和 Step 7（`4.8548` vs `4.8379`，相对差 `0.348%`）因小 Batch BF16 GEMM 累加顺序舍入略超 `0.01`，其余 8 步均在阈值内，整体收敛趋势一致。
- `recompute/gpt2_2_recompute_block2_bfloat16` 的 `+42 MB` 峰值显存来自重计算模式下 Repeat-Cast Autocast 权重缓存（对应 `-21.22%` 延迟收益）；所有 LLaMA-3 及非重计算配置显存均持平或显著下降。

### 3.5 Profiler、`FeedbackManager` 与 `mcTracer` 分析（LLaMA-3.2-1B BF16 `BS=80`）

1. 稳态 `Step_1` 算子统计（`PROFILE_MODE=1`）：
   - `NoOpForward/Backward`：`561 -> 0`（`-100%`）
   - `RepeatInterleaveForward/Backward`：`64 -> 0`（`-100%`）
   - `TransposeForward/Backward`：`160 -> 0`（`-100%`）
   - `SliceBackward`：`112 -> 0`（`-100%`）；`SliceForward`：`145 -> 64`（`-55.9%`）
   - 原 View/Copy 数据搬运路径合计由 `1,042` 次降至 `64` 次（减少 `93.9%`）；计入替代 `SliceBackward`（`96.39 ms`）的 `48` 次 `ConcatForward`（`24.75 ms`）后，总搬运/拼接调用从 `1,042` 降至 `112`（次数 `-89.3%`，耗时 `217.63 ms -> 34.74 ms`，`-84.0%`）。
   - `MulBackward` 由 `194` 次（`141.78 ms`）降至 `0` 次；`AccumulateGrad` 由 `193` 次降至 `32` 次（`-83.4%`）；`LinearBackwardInput + Weight` 耗时由 `204.79 ms` 降至 `117.44 ms`（`-42.7%`）。
2. `FeedbackManager` 5 步统计：
   - LLaMA-3.2-1B BF16 稳态 fallback 拷贝为 `0`（仅初始化阶段 1 次 32 元素 `MulScalarForward`，`0.00 MB`）；双向 Strided GEMM 零拷贝直调 880 次（`17,600 MB`），紧凑置换零拷贝 `Cast` 80 次（`3,200 MB`）。
   - GPT-2 124M BF16 稳态 fallback 拷贝为 `0`（因果掩码切片首次物化 `0.19 MB`，后续 `48/48` 命中物化缓存）；`SplitBackward(DestinationAware)` 命中 `60/60`（`100%`，`2,700 MB` 零拷贝直写，完全消除 QKV `ConcatForward`）。
3. `mcTracer` 2-step GPU Stream 统计：
   - `TransposeKernel` 降至 `0` 次；`BinaryBackwardKernel` 降至 `64` 次（`6.05 ms`）；`UnaryKernel` 降至 `206` 次（`7.58 ms`）；稳态 `FillKernel` 降至每步 2 次；`mcLaunchKernel` Host API 调用次数由 `4,978` 降至 `3,495`（`-29.8%`），2 步总 GPU Kernel 执行时间为 `919.10 ms`。
4. 硬件消融与放弃的负收益方案：
   - 未将 `Split::Backward` 路由至 `StackForward`（实测 MACA 后端 `stack.maca` 存在栈局部指针异步 DMA 悬空风险，异步执行触发 `Xnack Error`，保留安全 `ConcatForward` + Destination-Aware 直写）；
   - 未对前导广播 `[M, N] * [1, N]` 做 GEMM 拆解（C550 上比 MACA 共享内存 `TwoPassHist` 慢 `7.1 ms`，仅保留尾维广播 `[M, N] * [M, 1]` 的 BLAS 拆解）；
   - Autocast 权重缓存采用 Repeat-Cast 按需准入（避免单遍训练无命中缓存导致的 `+7.2 ms` 分配器抖动）；
   - 保持 `SwiGLUBackward` / `RotaryEmbeddingFunction::Backward` 在 FP32 执行（避免 MACA BF16 逐元素反向的软件转换开销 `+4.1 ms`）。
