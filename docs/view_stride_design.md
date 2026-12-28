# View / Stride / Transpose Architecture & Design

本文档描述 InfiniTrain 中 `Storage ⟂ (dims, strides, storage_offset)` 元数据分层、零拷贝 View 算子、
类型安全 `KernelFunction` 分发与 Stage-A 内核布局守卫、零改动后端物化引擎、`LayoutFeedback`、
`GemmPlanner`（零拷贝 strided `Linear` / `Matmul` / `BMM`）、分布式通信边界连续性守卫以及 **Path A-Ultra**
端到端 Transformer 无搬运注意力架构的设计、PyTorch 行为对照与显式验证边界。

[复测记录与开关](view_stride_validation.md)列出了当前钩子回归、早期硬件结果、未通过的配置和可复现范围。

## 1. 整体架构一图

```
             +--------------------------------------------------------------------+
 user code → | Tensor (dims_, strides_, storage_offset, dtype, autograd metadata) |
             |   grad_accumulator_: weak_ptr<AccumulateGrad> (no ref cycle)       |
             +----------------------------------+---------------------------------+
                                                | shared_ptr (many → one)
                                                v
                                     +--------------------------------------------------+
                                     | Storage (-> TensorBuffer):                       |
                                     |  device, bytes, data, bidirectional range table  |
                                     +--------------------------------------------------+
                                     | VersionCounter (identity + monotonic count)      |
                                     | AliasState (conservative active-graph guard)     |
                                     +--------------------------------------------------+

 1) Zero-copy View Ops (Slice/Narrow/Transpose/Permute/View/Reshape/Expand/
    Split/Chunk/SplitWithSizes/Unbind/Squeeze/Unsqueeze/Flatten)
      ── metadata only ──► Tensor::AsStridedInternal

 2) Zero-copy Strided GEMM & Path A-Ultra (zero edits to InfiniTrain-Backends)
      ├─ autograd::Linear / Matmul / BMM → layout::ExecuteGemm → {device, "Gemm"}
      │    (Linear with bias pre-populates collapsed 2D output and runs beta=1.0 GEMM
      │     for exact FP32 bias accumulation and rank-independent broadcast safety)
      └─ TransformerChunk (Path A-Ultra, single eligible chunk/microbatch):
           [B,T,C] ─(ChunkLayoutTranspose: 2 fwd + 2 bwd = 4 ops/step)─► [T,B,C]
             └─ CausalSelfAttention (0 movement kernels across all layers):
                  SplitQKVLinear (FP32 dBias) → [optional Qwen3 qk_layernorm]
                  → BatchedTRoPE (FP32 exact adjoint) → InterleavedGqaQK → Mask
                  → Softmax → InterleavedGqaPV → RowParallelLinear

 3) Type-safe KernelFunction::Call + Stage-A Kernel Layout Guard + Comm Boundary Guard
      ├─ establish ProfileContext from stored registration key
      ├─ kernel_guard::Scope (Stage-A):
      │    ├─ pre-fast-path validation: device match, uniform dtype/numel,
      │    │    writable arg graph/overlap/disjointness checks, CPU FP32 guard,
      │    │    accelerator empty binary & AddBackward/SubBackward dim checks
      │    ├─ contiguous arg   → zero-overhead pass-through (stage aliasing RO inputs)
      │    ├─ strided arg      → layout::MaterializeContiguous (CPU loop / Slice+Transpose)
      │    ├─ writable args    → scatter write-back + single version bump
      │    └─ async safety     → stream sync for backend kernels staging host ptr arrays
      ├─ ProcessGroup / DDP Reducer boundary:
      │    └─ materialize non-contiguous send/input views, retain staging tensors in
      │       Work until async completion, guard writable recv/output buffers
      └─ LayoutFeedback (counts / bytes / dispatches, JSON lines on stderr)
```

## 2. 元数据分层、不变量与兼容性契约

| 项 | 规则 |
|---|---|
| 兼容性契约 | **源码兼容、需协同重编译**：`Tensor`、`KernelFunction`、`SavedTensorEntry` 的 ABI 布局已扩展，InfiniTrain 与 `InfiniTrain-Backends` 协同重编译；`TensorBuffer`、`Dims()` 与 `REGISTER_KERNEL` 宏保持源码兼容，**零字节修改 `InfiniTrain-Backends@4ef053d`** |
| `Storage` | 新增 `Storage`（`storage.h/.cc`）封装 `TensorBuffer`（保持 `TensorBuffer` 接口不变），承载设备内存、单调分配 ID、只读存储标记与按 `VersionCounter*` 去重的桶字节区间表（双向版本通知） |
| 溢出与边界校验 | `StorageSpan` 校验物理跨度，`SizeInBytes()` 用 `CheckedByteSize` 单独校验逻辑字节数（广播视图逻辑大小可超物理跨度）；`Flatten` 用 `CheckedMul` 校验折叠轴乘积；存储边界统一采用减法校验 `offset <= capacity && span <= capacity - offset`，空视图亦保持合法偏移 |
| `VersionCounter` & `AliasState` | 随张量分配、沿 View 链与 `Detach` 共享；`SavedTensorEntry`、可重入/非可重入 `Checkpoint`（同时追踪显式边界输入与闭包捕获的外部参数/掩码依赖）、`Mask::Backward` 与 `BatchedTRoPE::Backward` 均校验 **`version_counter` 对象身份与版本号**（覆盖经由别名原地写及 `SetData` 重绑）；`Storage::MarkReadOnly()` 在 `NoGradGuard` 下亦阻止对只读缓存存储的原地写或重绑；`Function::Apply` 对非叶可微输出标记 `AliasState`，阻断 grad-enabled 模式下对活跃计算图视图的原地写入 |
| `dims_` / `strides_` / `offset_` | `dims_` 为唯一形状来源；`strides_` 以元素为单位；`offset_` 以字节保存（`DataPtr()` 仅加一次偏移，`StorageOffset()` 以元素返回）；`IsContiguous()` 忽略 size-1 维并将 `numel == 0` 视为连续，在几何更新时缓存 |
| `AsStridedInternal` | 唯一零拷贝别名原语：校验非负 stride、非负 offset、checked span 与减法边界 |
| `Tensor(const Tensor&, byte_offset, dims)` | 保持“从连续源取连续子块”语义，强化连续性、对齐与减法边界检查 |
| `Detach()` / 同设备 `To()` | 共享 `Storage`、几何、`VersionCounter` 与 `AliasState`（保留 strides） |
| `SetData` 协议 | 校验设备、类型、参数可写性与对齐，用减法检查重绑后稠密字节区间同时落于源张量逻辑区间与底层存储内；`preserve_data=true` 时先检查目标子区间图保护与内部重叠，再在 `NoGradGuard` 下拷贝；旧参数递增版本后双向注册 `ByteRange()` 并为新绑定分配独立版本与别名状态 |
| 初始化器、宿主快照与跨设备同步 | `nn::init::{Normal,Uniform,Ones,Zeros}` 统一经 `WriteHostFloatBuffer` 先校验 FP32/`CheckWritable`/`!HasInternalOverlap` 再经 `StridedCopy` 写入并在加速器同步流；非连续张量 `To(Device)`、`CopyFrom` 与跨设备暂存均在释放/读取 host 缓冲前同步流；`DataLoader`、`Checkpoint::SaveStateDict` 与 `PrecisionChecker` 统一通过 `layout::ContiguousHostSnapshot` 在同步流后按逻辑顺序物化宿主副本（并按实际 dtype 转 FP32 计算统计量），避免零步长扩展/非连续/BF16 视图越界读 |

## 3. 运行模式与回滚开关

`INFINITRAIN_VIEW_MODE` 为进程级默认开关（首次访问惰性读取，测试可用线程局部 `ViewModeGuard` 隔离切换，避免多线程串扰）：

* `strided`（**默认模式**）：`Slice/Transpose/Split/View/Contiguous/Squeeze/Unsqueeze/Flatten` 及全部新增 View API 返回零拷贝元数据 View；`Contiguous` 在已连续输入上短路返回自身；满足 `layout::PlanGemm` 资格（FP32/BF16、兼容 2D/batch 步长、非重叠输出 batch）的 `Linear`/`Matmul`/`BMM` 经 `layout::ExecuteGemm` 零拷贝执行，不满足条件的布局自动回退 Stage-A 物化路径；满足条件的 `TransformerChunk` 自动启用 Path A-Ultra（可用 `INFINITRAIN_PATH_A_ULTRA=0` 单独关闭做对照）。
* `legacy`（**回滚开关**）：`Slice/Transpose/Split` 沿用原始拷贝内核，`View`/`Contiguous` 沿用 `NoOp`，关闭 Path A-Ultra 与 strided GEMM 快路径，回归原始拷贝执行路径。注意在确定性配置下可与基线严格对齐，而在存在原子累加非确定性的 MACA 训练配置中应结合同硬件基线自方差评估容差。
* 新增 View API（`Narrow/Permute/Reshape/Expand/Chunk/SplitWithSizes/Unbind`）、`Storage` 分层、类型安全 `KernelFunction`、Stage-A 守卫、通信边界连续化守卫、宿主快照、版本与别名校验及安全初始化器在两种模式下均保留启用。

## 4. View 语义、标量边界与反向引擎

| 算子 | strides / offset / 边界规则 | Backward |
|---|---|---|
| `Slice` / `Narrow` | Python 切片规范化（`NormalizeSlice`），checked 偏移；空切片保留原 `StorageOffset()`（与 PyTorch 可能推进空切片偏移的行为存在已知差异）；`Narrow` 拒绝 0 维标量 | CPU：零张量 + 视图散射；加速器：未修改 `SliceBackward` 核 + 连续 shape carrier（空输出直接返回零） |
| `Transpose` / `Permute` | 交换/重排 dims 与 strides；0 维标量 `Transpose(0, 0)` 返回 0 维 View | 梯度的逆排列 View（0 kernel） |
| `View` | `ComputeViewStrides`（参考 PyTorch `computeStride`）；布局不兼容即明确报错 | 梯度 reshape（可 view 则 0 kernel） |
| `Reshape/Flatten/Squeeze/Unsqueeze` | 兼容则返回零拷贝 View，否则经 `ContiguousCopy(kReshapeCopy)` 物化；0 维 `Squeeze(0/-1)` 返回 0 维 View、`Flatten()` 返回 `{1}` | 同上 |
| `Expand` | 右对齐广播，扩展维 `stride = 0`（参考 PyTorch `inferExpandGeometry`）；禁止原地写入 | 升 FP32 沿全部广播轴逆序求和后 cast 回梯度 dtype（已修复 CPU 非尾轴规约步长与 64 位乘积缩窄缺陷） |
| `Split/Chunk/SplitWithSizes` | 单一多输出节点 + 多个 narrow View；`Split(0, dim)` 在 `strided` 模式下显式拒绝（已知边界）；`Chunk` 采用防溢出 `(n-1)/chunks+1`；拒绝 0 维标量 | `ConcatForward`；空输出短路返回空张量，缺失分支按显式精度提升策略对齐 dtype 并补零 |
| `Unbind` | 删轴 View 列表；拒绝 0 维标量 | `StackForward`（CPU 非 FP32 梯度经 FP32 栈规约后转回目标精度）；空输出短路，缺失分支自动补零 |
| `Contiguous` | 已连续在 `strided` 模式下于 `Apply` 前短路返回自身；否则物化 | 透传 |

**反向引擎与显存所有权优化**：
1. **私有梯度与零拷贝所有权转移**：`AccumulateGrad::Backward` 对所有分支统一对齐 dtype；首次安装梯度时，若上游梯度独占引用（`use_count == 1`）、独占底层存储、连续且非视图，直接零拷贝接管所有权（避免 1,002 MiB 词表梯度翻倍峰值），否则经 `CloneContiguous` 分配私有连续缓冲，防止后续 `ZeroGrad(false)` 或累加篡改调用方张量。已有梯度覆写路径保持原地址 `CopyFrom`（兼容 DDP 桶）。
2. **可达性边计数与弱引用累加器**：`ExecuteBackwardGraph` 预遍历可达反向子图计算精确入边数，支持 `Chunk/Split/Unbind` 部分输出反向并自动补零；`grad_accumulator_` 为 `std::weak_ptr<AccumulateGrad>`，消除放弃计算图的循环引用泄漏。
3. **空张量与广播安全**：二元算术/比较/逻辑运算在分发前校验单向广播兼容性；空输出与空反向（含 `Matmul`/`BMM`/`Linear` 的 `M=0`/`N=0`/`K=0` 与偏置直出情形）严格按原形状与提升类型安全处理。

## 5. 核心算子 Stride 适配、分布式边界与 Path A-Ultra 端到端架构

### 5.1 零拷贝 Strided `Linear` / `Matmul` / `BMM`（`gemm_planner.h/.cc`, `linear.cc`, `matmul.cc`）
* `layout::ClassifyMatrix` 将 `[..., rows, cols]` 分类为 `kRowMajor`、`kColMajor` 或 `kNeedPack`，并将前导维折叠为等步长 batch。
* `layout::PlanGemm` / `layout::ExecuteGemm` 校验设备、类型（FP32/BF16）、尺寸、非重叠输出 batch（兼容合法交错大 LD 布局）、以及 `K == 0` 精确语义（`beta == 0` 清零、`beta == 1` no-op、其他 `beta` 按 FP32 精度缩放回目标类型并单次递增版本），直接调度后端注册的 `{device, "Gemm"}` 内核。
* `autograd::Linear` 带偏置的非连续输入路径在 2D 折叠输出 `[bs, out_features]` 上先广播填充偏置，再以 `beta = 1.0f` 执行 `ExecuteGemm`，同时保留 BF16 的完整 FP32 偏置累加精度并规避 MACA 8 维广播上限（支持任意高秩与切片偏置）。

### 5.2 分布式通信边界连续性守卫（`process_group.cc`, `work.h/.cc`, `tensor_parallel.cc`, `comm.cc`, `ddp/reducer.cc`）
* `ProcessGroup` 全部集体/点对点通信入口（`AllReduce`/`Reduce`/`AllGather`/`ReduceScatter`/`Broadcast`/`Scatter`/`AlltoAll`/`Send`/`Recv`/`BatchSendRecv`/`BroadCast_`/`ReduceAddCoalesced`/`Scatter_`/`Gather`）统一在通信边界物化非连续输入，将异步暂存张量挂载至 `Work::RetainTensor` 保持生命周期直至异步通信完成；对全部直接写入的连续目标缓冲（区分 root/non-root 写入角色、且不与 strided write-back 重复递增）集中调用 `NotifyCollectiveWrite` 递增版本号并传播至重叠别名区间。
* `ProcessGroup::Scatter` 在根进程写本地输出前检测输出间重叠及输出与待发送输入间的别名重叠，对重叠输入自动暂存克隆；`Scatter_` 与 `Gather` 对齐前反向源/目标设备集合契约（支持目标集合不包含源设备的单向分片与汇聚，并对本机分片直走 D2D `MemcpyAsync`）。
* `tensor_parallel.cc` 在序列并行（SP）与通信计算重叠（`AllGatherWhileGemm` / `GemmWhileReduceScatter`）入口确保 `[S, B, H]` 序列主序张量连续；`autograd/comm.cc` 规范化负 `dim`、正确传递 `pg_` 并支持非整除维度的无损分片 `Scatter_`/`Gather`。

### 5.3 Path A-Ultra（`autograd/attention_ultra.h/.cc`, `transformer.cc`, `causal_self_attention.cc`）
针对满足条件的单 chunk / 单 microbatch Transformer 训练主循环（Llama-3.2-1B / GPT-2 / Qwen3），在 **零改动 `InfiniTrain-Backends`** 前提下消除全部层内 `Slice` / `Transpose` / `RepeatInterleave` / `Stack`：
1. **`ChunkLayoutTranspose`**：仅在 `TransformerChunk` 入口与出口执行一次 `[B, T, C] ↔ [T, B, C]` 转换（单 chunk、单 microbatch 稳态每步仅 `2 fwd + 2 bwd = 4` 次转置调度；多 chunk / 多 microbatch 按 chunk×microbatch 数线性计次）。显式通过线程局部 `ChunkUltraContext`（经 `CheckpointTransformerLayers` 跨全部激活重计算模式透传）标识布局。
2. **`SplitQKVLinear`**：按 0 轴连续子切片将 `W_qkv` 映射为三个连续 `[T, B, H_local/KV_local, D]` 张量（无 `Slice`）；支持无偏置与带偏置（反向直接以入栈梯度精度 FP32 规约 `dBias`；因果掩码与全 1 规约向量均在设备端按需构建、不跨步静态驻留，避免钉住异步显存池分段）。
3. **Qwen3 `qk_layernorm` 完整保留**：若 `config_.qk_layernorm` 为真，在 `SplitQKVLinear` 之后、`BatchedTRoPE` 之前执行 `kQNormLayerName` / `kKNormLayerName`；在非 Path A-Ultra 回退路径下使用 `Reshape` 处理打包 QKV 切片的非连续视图。
4. **`BatchedTRoPE`（默认 Precision-First FP32 精确伴随）**：预构建精确 `seq_len` 的块正交旋转矩阵 `R_f32[T, D, D]`（`T = D = 64` 时约 1.5 MiB，容量 8 的有界 FIFO 设备缓存，缓存键绑定 `freqs_cis` 存储身份、偏移与版本号，发布前同步流并调用 `MarkReadOnly()` 防止外部修改或重绑污染缓存，返回零拷贝只读 `Detach()` 视图）。`BatchedTRoPE::SetupContext` 将实际使用的旋转矩阵经 `SaveForBackward` 纳入版本校验，即使调用方传入自定义可变旋转矩阵，前反向间原地修改或 `SetData` 重绑亦会被拒绝；默认 FP32 路径保证精确伴随 `dQ = dY R^T`，实验性 `INFINITRAIN_ROPE_FP32=0` 路径反向同样使用与前向一致的 BF16 量化矩阵升精度伴随。
5. **`InterleavedGqaQK` & `InterleavedGqaPV`**：利用大 LD（`ld = B·H·D` / `B·G·D`）与组步长（`stride = R·D` / `D`）直接在 `[T, B, H, D]` / `[T, B, G, D]` 布局上执行 GQA 注意力，多重复组反向（`R > 1`）各重复份以 `beta = 0` 计算后通过 FP32 `AccumulateGrad` 精确规约（消除大 LD 混合精度 `beta = 1` 尾声舍入漂移），无需 `Transpose(1, 2)` 与 `RepeatKVHeads`，打分张量 `[R, B·G, T, T]` 天然连续直通 `MaskForward` 与 `SoftmaxForward`。
6. **钩子与回退**　切换为序列优先布局前，逐层调用 `HasHooksInSubtree()`。层本身或其任意已注册子模块有活跃的前向或反向钩子时，整段保留批次优先布局。钩子移除后留下的空槽不影响下次判断。全局钩子、上下文并行、序列并行、MoE、KV 缓存、Flash Attention 和缺少 `Gemm` 的设备同样回退。LoRA 默认使用原实现，只有显式开启 `INFINITRAIN_PACKED_LORA=1`、单路 TP 且投影尚未合并时才允许进入候选路径。小批量 BF16 的特殊条件见 `CanUseChunkUltra`。

## 6. Stage-A 内核布局守卫、物化引擎与 `LayoutFeedback`

* **类型安全 `KernelFunction`**（`dispatcher.h/.cc`）：注册期由 `detail::KernelTraits` 生成类型化调用包装器并校验签名，保存注册键确保缓存 `GetKernel().Call` 的 `ProfileContext` 始终准确。
* **Stage-A 守卫与零开销热路径**（`kernel_layout_guard.h/.cc`、`storage.h/.cc`）：在 `Dispatcher::Register` 注册期一次性预计算 `KernelProfile` 特性位与内建 `void` 核可写掩码，配合栈上固定容量 `SmallList`、单次 `find()` 分发与 `Storage::has_ranges_` 无锁快路径消除每核字符串比较、堆分配与锁竞争；在连续快路径前校验设备类型/编号一致、单类型核统一 dtype、累加核统一 numel、可写参数契约（通过 `RegisterVoidKernelWritableArgs` 注册位掩码，预注册 `Fill:{0}`, `AccumulateGrad:{2}`, `AdamAccumulateGrad:{1,2,3}`，未注册契约的新增 `void` 张量核在 Stage-A 显式 fail-closed 报错而非静默丢写）、可写参数图保护/内部重叠/两两不相交、CPU `float*` 核（含全部 CPU Reduction、`Mask*`、`Triu*`、`Tril*` 核）的 FP32 保护、以及加速器空二元/掩码张量与 `AddBackward`/`SubBackward` 维度向量合法性；对非连续输入调用 `MaterializeContiguous`，写回仅作用于可写参数并单次递增版本；在 `Mask::Forward/Backward` 边界对空输入短路并对非纯尾缀广播掩码（如 `[2,1]→[2,3]`）先规范化广播；对未修改后端中异步拷贝 host 指针数组的核（`Stack*`/`Concat*`/`SplitBackward`）在 `Scope::Finish()` 补齐流同步（确保返回后后续流/主机操作可见；核函数返回前未修改 `.maca` 内部栈上指针向量的 DMA 安全性依赖 MACA 运行时的主机内存暂存契约）。
* **零改动后端物化引擎**（`strided_copy.h/.cc`）：CPU 走合并维 strided 循环；加速器在满足非重叠、嵌套 stride、base 不超存储容量且 rank ≤ 8 时，通过 `PlanSlicePermute` 分解为后端已注册的 `SliceForward` + `TransposeForward`；无法分解的布局回退为合并逐段 D2D memcpy 并记账 `kSpanCopyFallback`。
* **`LayoutFeedback`**（`layout_feedback.h/.cc`）：统计 `gate_materialize / gate_write_back / contiguous_copy / reshape_copy / span_copy_fallback / overlap_staged / view_write` 的次数、字节数与框架调度段数（注意：计数对应框架层物化/回退事件，而非物理硬件核总发射数；完整物理发射统计需结合 `Profiler` 与 `mcTracer`）；设置 `INFINITRAIN_LAYOUT_FEEDBACK=1` 时向 stderr 输出 `[LayoutFeedbackStatus] enabled=1`、逐事件 `[LayoutFeedback] {json}` 与退出汇总 `[LayoutFeedbackSummary] total=...`。

## 7. PyTorch 行为对照与显式未覆盖边界

| 维度 | PyTorch 参考行为 | 本实现对齐状态与显式边界 |
|---|---|---|
| `Storage` / `Tensor` 元数据分层 | `c10::StorageImpl` / `TensorImpl` | **核心语义对齐**：`Storage` 解耦 `TensorBuffer` 与 `(dims, strides, storage_offset)` |
| `is_contiguous()` / `contiguous()` | 忽略 size-1 维，空张量连续 | **对齐**（仅针对标准行主序 contiguous，不含 channels_last 内存格式） |
| `View` / `Reshape` / `Expand` / `Slice` / `Narrow` / `Transpose` / `Permute` / `Split` / `Chunk` / `Unbind` | 共享 `Storage`、零拷贝、不兼容时 `View` 报错 / `Reshape` 拷贝 | **常规训练路径对齐，含显式边界**：空切片保留原 `StorageOffset()`；`Split(0, dim)` 在 `strided` 模式下显式拒绝；`Max`/`Min` 并列极值反向沿用上游 `InfiniTrain`（含不可修改的 `reduction.maca`）语义，将完整上游梯度赋给每个并列极值（与 PyTorch 按并列数均分或单选不同，以保持 CPU 与 MACA 后端一致） |
| 版本计数与活跃图原地写保护 | `VersionCounter` + autograd inplace check | **更保守**：`AliasState` 一旦进入活跃计算图即在该视图生命周期内保持只读保护（反向完成后不清除）；`Checkpoint`/`Mask`/`BatchedTRoPE`/`ProcessGroup` 同步校验或递增版本；CPU 裸映射接口 `Tensor::EigenMatrix()` / `Tensor::EigenVector()` 区分只读 `const` 重载与可写重载（可写重载强制校验连续性、CPU FP32、`CheckWritable` 并递增版本） |
| 负步长（`flip` / `step < 0`）、公开 `as_strided`、view 原地反向 `CopySlices` | PyTorch 高级扩展 | **未实现（已显式校验拒绝）**：超出本赛题核心范围，在边界校验层报错而非静默错误 |
| 逐元素 / 归一化非连续内核 | PyTorch 原生 strided CUDA 内核 | **受限于零改动 `InfiniTrain-Backends`**：`Linear`/`Matmul`/`BMM` 与 Transformer 注意力全路径零拷贝；其余非连续输入经 Stage-A 守卫自动物化并通过 `LayoutFeedback` 暴露 |
| 自动化验收脚本 | — | 新增 `scripts/compare_kernel_counts.py`（三口径核计数与 `mcTracer` 非空计算核校验、训练步完整与插桩标记校验）与 `scripts/check_acceptance.py`（G1–G12 独立校验脚本，检查完整步序、GoogleTest 逐例对账与必需多卡用例、全量基线覆盖、正有限微基准耗时、固定后端 HEAD 及 LF 归一化受保护文件哈希），官方 `scripts/run_models_and_profile.bash`、`scripts/test_config.json`、`scripts/compare_loss.py`、`scripts/compare_tps.py` **零字节修改** |
