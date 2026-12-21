# Tensor View / Stride / Transpose Design

本文档描述 `InfiniTrain` 中 Tensor 视图（View）、步长（Stride）与零拷贝 `Transpose / Slice / Split / Expand` 机制的总体架构、语义边界、跨后端兼容方案及核心算子非连续适配设计。

---

## 1. 背景与核心目标

在原有实现中，`Tensor` 直接持有扁平 `TensorBuffer` 与逻辑形状 `dims_`，缺乏元素级 `strides_` 与 `storage_offset_` 追踪，导致 `Slice`、`Transpose`、`Split`、`Squeeze`、`Unsqueeze`、`Flatten` 等形状/索引变换必须触发底层数据搬运 Kernel。

以 `Llama-3.2-1B BF16 (BS=80, Seq=64)`（16 层）为例，单步训练共触发 **417 次** `Slice / Transpose` 数据搬运：

| 源码位置 | 操作链路 | 每层前向 | 每层反向 | 16 层合计 | 改造后预期 |
|---|---|---:|---:|---:|---|
| `causal_self_attention.cc` | `qkv->Slice(2, ...)->View({B, T, H/KV, D})` | 3 | 3 | 96 | 零拷贝 View + 非连续 `View` 兼容 |
| `transformer/utils.cc` (RoPE) | `cos_sin->Slice(-1, 0/1, 1)->Squeeze(-1)` | 2 | 0 | 32 | 全零拷贝，直入 strided Elementwise |
| `transformer/utils.cc` (RoPE) | `xq`/`xk` 各 2 次 `Slice(-1, ...)` | 4 | 4 | 128 | 零拷贝，直入 strided Binary 核 |
| `causal_self_attention.cc` | `q/k/v = ->Transpose(1, 2)` | 3 | 3 | 96 | 前反向 100% 零拷贝 |
| `causal_self_attention.cc` | `q->Matmul(k->Transpose(-2, -1))` | 1 | 1 | 32 | 前反向 100% 零拷贝（直调 `Gemm`） |
| `causal_self_attention.cc` | `y->Transpose(1, 2)->Contiguous()->View(...)` | 1 | 1 | 32 | `Transpose` 零拷贝，合并时按需单次连续化 |
| `PrecomputeFreqsCis` / 掩码 | 单次切片 | — | — | +1 | 零拷贝 |
| **合计** | — | **14/层** | **12/层** | **417 次** | **搬运次数下降 >90%** |

核心设计目标：
1. 参考 PyTorch `StorageImpl` / `TensorImpl` 分层，解耦底层存储所有权与多维视图元数据；
2. 完整实现 9 大 View 算子前反向（`Slice` / `Narrow` / `Transpose` / `Permute` / `View` / `Reshape` / `Expand` / `Split` / `Chunk`）与 `Squeeze` / `Unsqueeze` / `Flatten` 零拷贝；
3. 完成 5 类核心算子（`Elementwise`、`Cast/Fill`、`Matmul/BMM`、`Linear`、`LayerNorm/RMSNorm`）非连续适配；
4. 严格保持向后兼容与多后端安全（不修改 `InfiniTrain-Backends`，同时在框架层为 `kPrivateUse1` 提供 `Matmul/Linear` 零拷贝及未升级算子的集中式安全回退）；
5. 提供可扩展的 `StrideFeedback` 观测机制与 `INFINITRAIN_STRIDE_VIEW_ENABLE=0` 一键回退开关。

---

## 2. 总体分层架构

```text
+-------------------------------------------------------------------+
|  Tensor / nn::function / autograd::Function (9 View + Core Ops)   |
+-------------------------------------------------------------------+
         |                                      |
         v                                      v
+-------------------------+        +--------------------------------+
|  utils::view_utils      |        |  utils::StrideFeedback         |
|  - ComputeViewStrides   |        |  - StrideCapabilityRegistry    |
|  - InferExpandGeometry  |        |  - StrideModeGuard (RAII)      |
|  - HasInternalOverlap   |        |  - EnsureLayout (Guard/Report) |
|  - TryExtractBlasLayout |        +--------------------------------+
+-------------------------+                     |
         |                                      v
         v                         +--------------------------------+
+-------------------------+        |  Dispatcher (CPU/CUDA/MACA)    |
|  TensorImpl             |        |  - Contiguous / StridedCopy    |
|  - storage_             |        |  - Strided Elementwise/Cast/   |
|  - storage_offset_(elem)|        |    Fill / Gemm / Norm / Reduce |
|  - sizes_, strides_     |        +--------------------------------+
|  - is_contiguous_       |
|  - is_non_overlapping_  |
+-------------------------+
         | shared_ptr (zero-copy aliasing)
         v
+-------------------------+
|  StorageImpl            |
|  (using TensorBuffer)   |
|  - device_, data_       |
|  - size_bytes_          |
|  - version_counter_     |
+-------------------------+
```

### 2.1 `StorageImpl`（`infini_train/include/storage.h`）
- 取代并向后兼容原 `TensorBuffer`（提供 `using TensorBuffer = StorageImpl;`）；
- 管理设备内存异步分配/释放（空张量 `size_bytes == 0` 跳过分配，析构安全检查 `data_ != nullptr`）；
- 维护 `version_counter_`（`Version()` / `BumpVersion()`），在原地写入（`Fill` / `CopyFrom`）时递增，为别名变更检测预留基础。

### 2.2 `TensorImpl`（`infini_train/include/tensor_impl.h`）
- 采用与 PyTorch 一致的**元素级** `storage_offset_` 与 `strides_`；
- 构造或 `SetStorageAndOffset` 时执行 `ValidateStorageBounds()`：
  - 支持 0-dim 标量、空张量（`num_elements_ == 0`）与 `Expand` 零步长（`strides_[i] == 0`）；
  - 计算 `max_elem_offset = storage_offset_ + sum_{sizes[i] > 1} (sizes[i] - 1) * strides[i]`，断言 `(max_elem_offset + 1) * elem_size <= storage_->Size()`；
- 缓存 `is_contiguous_`（跳过 `size == 1` 维度）与 `is_non_overlapping_and_dense_`（按步长排序检查无重叠稠密）。

### 2.3 向后兼容保证
- 保留 `Tensor(const Tensor &tensor, size_t offset, const std::vector<int64_t> &dims)` 与 `SetData(const Tensor &tensor, size_t offset, bool preserve_data)` 的**字节偏移**语义（内部校验 `offset % elem_size == 0` 并转换为元素偏移），确保 DDP `ParamAndGradBuffer` 与 `InfiniTrain-Backends` 的 `no_op.maca` 零改动兼容；
- 保留 `SliceForward/Backward`、`TransposeForward/Backward`、`SplitForward/Backward` 原有内核注册名，供 `INFINITRAIN_STRIDE_VIEW_ENABLE=0` 回退及 `kPrivateUse1` 兜底；
- 修复 6 处既有 `Tensor` 方法以保证非连续安全：`Detach()` 经 `MakeView` 保留步长与偏移；`To(Device)` / `To(DataType)` / `CopyFrom()` 使用 `MakeView` 避免对栈分配 `Tensor` 调用 `shared_from_this()` 引发 `bad_weak_ptr`；`CopyFrom()` 拦截内部重叠并处理部分重叠源；`EigenMatrix()` / `EigenVector()` 强制 `CHECK(IsContiguous())`。

---

## 3. View 元数据算法与 Autograd 设计

### 3.1 核心算法（`infini_train/include/utils/view_utils.h`）
- **`ComputeViewStrides`**（参考 PyTorch `ATen/TensorUtils.cpp:computeStride_impl`）：支持 `-1` 维度推导、0-dim/空张量处理，以及**非连续张量上的合法 `View`**（如 `qkv->Slice(2, ...)->View({B, T, H_local, D})` 与 `RepeatKVHeads` 对 `Transpose` 后张量调用 `View({B, H, 1, T, D})`）；不兼容时返回 `std::nullopt`，由 `View` 明确报错（含 `sizes`/`strides` 诊断）、由 `Reshape` 自动 `Contiguous()` 并记录 Feedback；
- **`InferExpandGeometry`**（参考 PyTorch `ATen/ExpandUtils.cpp:inferExpandGeometryImpl`）：支持前导维扩增、`-1` 保持原维，将广播维步长置 `0`；
- **`HasInternalOverlap` / `AssertNoInternalOverlap` / `GetOverlapStatus`**（参考 PyTorch `ATen/MemoryOverlap.cpp`）：在 `Fill` 与 `CopyFrom` 入口禁止对 `stride == 0` 视图执行原地写入，并在同存储部分重叠拷贝时先安全实体化源张量。

### 3.2 9 大 View 算子前反向矩阵

| 算子 | 前向实现 | `SetupContext` 保存 | 反向实现 |
|---|---|---|---|
| `View` | `ComputeViewStrides` → `MakeView`（失败 `LOG(FATAL)`） | `input_dims_` | `grad_output->Reshape(input_dims_)` |
| `Reshape` | 先试零拷贝 `ComputeViewStrides`，失败 `Contiguous()` + Feedback | `input_dims_` | `grad_output->Reshape(input_dims_)` |
| `Transpose` | 交换 `sizes`/`strides` → `MakeView`（`ENABLE=0` 回退原核） | `dim0_`, `dim1_` | 零拷贝再次交换 `sizes`/`strides` |
| `Permute` | 双射校验 + 重排 `sizes`/`strides` → `MakeView` | `inv_dims_` | 零拷贝按 `inv_dims_` 重排 |
| `Slice` | 规范负索引与 `step > 0`，更新 `offset`/`strides` → `MakeView` | 仅存 `input_dims_`（移除旧 FIXME 对 `input` 的显存持有） | 零初始化 `grad_input`，建立切片视图调用 `CopyFrom`（POD `StridedCopy`，零 `cudaMallocAsync`） |
| `Narrow` | 单维边界校验 + `offset += start * stride[dim]` → `MakeView` | `input_dims_`, `dim_`, `start_`, `length_` | 零初始化 `grad_input`，窄视图 `CopyFrom` |
| `Expand` | `InferExpandGeometry` → `MakeView`（广播维 `stride = 0`） | `input_dims_` | 先沿新增前导维 `Sum(0, false)`，再沿原 `size==1` 广播维 `Sum(d, true)` |
| `Split` | 沿 `dim` 循环生成零拷贝子视图 | `input_dims_`, `split_size_`, `dim_` | 零初始化 `grad_input`，对每个非空 `grad_outputs[i]` 经窄视图 `CopyFrom` |
| `Chunk` | 按 PyTorch 块数语义计算 `split_size` 后复用 `Split` / `Narrow` | 复用 `Split` / `Narrow` | 复用 `Split` / `Narrow` 反向 |
| `Contiguous` | 已连续返回自身；非连续调 `"Contiguous"` 核（`kPrivateUse1` 缺核时仅拷贝受访字节区间至 Host 实体化） | 无需保存 | 恒等透传 `grad_outputs[0]` |

此外，`Squeeze` / `Unsqueeze` 统一改为零拷贝 `View`，`Flatten` 改为 `Reshape`；`AccumulateGrad::Backward` 与 `Function::BackwardPartial` 累加入口统一保护非连续 `grad_output`。

---

## 4. 核心算子非连续适配与跨后端策略

### 4.1 POD 元数据与连续化内核
- `infini_train/include/common/stride_meta.h` 定义 `StrideMeta` 与 `StridedCopyMeta`（`kMaxTensorDims = 8`），以按值传参进入 CUDA 内核，彻底消除元数据上传所需的 `cudaMallocAsync` + `cudaMemcpyAsync`；
- `kernels/cpu/contiguous.cc` 在尾维双连续时采用 `std::memcpy` 行拷贝 + OpenMP；`kernels/cuda/contiguous.cu` 使用 grid-stride loop 覆盖全部数值与逻辑类型。

### 4.2 已完成适配（4 类算子 + 框架守卫）
1. **`Elementwise Unary / Binary`**（CPU & CUDA 注册 `kFullStride`）：
   - CUDA 新增 `UnaryStridedForwardKernel` / `UnaryStridedBackwardKernel`；`BroadcastMeta` 读取真实 `Strides()`；
   - **修复 `kernels/cuda/elementwise.cu` 反向越界与读错位 Bug**：补齐快路径对 `input_a`/`input_b` 连续性的校验，并在 `BroadcastMeta` 中严格区分读步长（`a_strides`/`b_strides`/`grad_out_strides`）与新分配梯度的连续写步长（`out_a_strides`/`out_b_strides`）；
   - `autograd/elementwise.cc` 入口统一经 `EnsureLayout("Elementwise", ..., kFullStride)` 守卫（CPU/CUDA 零拷贝命中，`kPrivateUse1` 自动安全回退）。
2. **`Cast / Fill`**（CPU & CUDA 注册 `kFullStride`）：
   - `Cast` 支持任意非连续源读取；`Fill` 支持非连续就地写并在入口强拦截 `AssertNoInternalOverlap`。
3. **`Matmul / BMM` 与 `Linear`**（CPU 原生 strided；**CUDA & MACA `kPrivateUse1` 框架层零拷贝**）：
   - 利用 `TryExtractBlasLayout`（参考 PyTorch `Blas.cpp` `lda_cond` + 均匀批步长判定），在 `autograd/matmul.cc` 与 `autograd/linear.cc` 直接构造列主序 `GemmParams` 并调用 `{device, "Gemm"}`（保留 BF16 反向输出 FP32 精度提升语义）；
   - 因 `InfiniTrain-Backends` 已向 `Dispatcher` 注册 `{kPrivateUse1, "Gemm"}`，无需修改 `InfiniTrain-Backends` 即可同时在 CUDA 与 MACA C550 获得 `Matmul / BMM / Linear` 零拷贝。
4. **`LayerNorm` / `Reduction` (`RMSNorm`) / `Softmax` / `Comm`**：
   - `autograd/normalization.cc`、`reduction.cc`、`softmax.cc`、`comm.cc` 已统一接入 `EnsureLayout` 守卫（现阶段防静默错算，后续期中后迭代 T6 只需在 `kernels/*/layernorm.*` 与 `reduction.*` 实现 strided 核并注册能力即可无缝切入零拷贝）。

---

## 5. `StrideFeedback` 观测与回退机制

`infini_train/include/utils/stride_feedback.h` 提供：
- `StrideCapabilityRegistry`：按 `(DeviceType, op_name)` 注册 `StrideSupportLevel`（`kContiguousOnly` / `kInnerContiguous` / `kBlasStrided` / `kFullStride`），未注册算子（含外部后端旧内核）默认 `kContiguousOnly`；
- `StrideFeedback`：线程安全统计各设备、各算子的 `zero_copy_hits`、`contiguous_fallbacks`、`legacy_fallbacks` 及 `last_fallback_reason`；设置 `INFINITRAIN_STRIDE_FEEDBACK=1` 时进程退出自动打印汇总；
- `StrideModeGuard`：支持作用域级及环境变量 `INFINITRAIN_STRIDE_VIEW_ENABLE=0` 一键回退至原拷贝路径，便于同机 A/B 对比。

---

## 6. PyTorch 行为对齐与边界说明

| 维度 | PyTorch 语义 | 本实现状态 | 边界说明 |
|---|---|---|---|
| `Storage`/`Sizes`/`Strides`/`Offset` | 元素级 stride & offset，共享 Storage | 对齐 | 兼容旧字节偏移构造与 `SetData` |
| `IsContiguous()` / `Contiguous()` | 忽略 `size==1` 维；已连续返回自身 | 对齐 | 当前面向 Row-Major（不含 ChannelsLast） |
| `Slice` / `Narrow` | 零拷贝 View | 对齐 | `Slice` 仅支持 `step > 0`（非正步长显式报错） |
| `Transpose` / `Permute` | 前反向零拷贝 View | 对齐 | 支持负维度与任意合法排列 |
| `View` / `Reshape` | `ComputeViewStrides` 判定；`View` 不兼容报错，`Reshape` 按需拷贝 | 对齐 | `View` 失败信息输出当前 `sizes`/`strides` |
| `Expand` | 零拷贝 `stride=0`；反向广播维求和 | 对齐 | 支持前导维扩增与 `-1` 保持 |
| `Chunk` / `Split` | 零拷贝子视图列表 | 对齐 | 非整除块数语义对齐 PyTorch |
| 别名与原地操作 | 禁止写入 `stride==0` 视图；重叠拷贝保护 | 部分对齐（明确边界） | 已强拦截 `Expand` 原地写与部分重叠拷贝；`version_counter_` 已预留追踪 |

---

## 7. 当前验证状态与后续迭代计划

- **期中阶段已完成（T1–T5 架构与单测）**：
  - 已完成 `StorageImpl` / `TensorImpl` / `view_utils` / `StrideFeedback` / 9 大 View 算子前反向 / 4 类核心算子非连续适配及两套 GTest（`tests/tensor/test_tensor_view_stride.cc`、`tests/autograd/test_autograd_view_stride.cc`）；
  - 全部 24 个新增/修改 `.cc` 翻译单元与 5 个关键下游调用文件（含 DDP `ParamAndGradBuffer`、`CausalSelfAttention`）已通过本地 GCC 16.2 `-std=c++20 -Wunused -Wunused-function` 编译核验。
- **期中后按 Reviewer 意见持续迭代（T6–T8）**：
  1. 在 Linux GPU 算力机跑通全量 CPU/CUDA `ctest`、`clang-format-16` / `clang-tidy-18`（`InfiniTrainTidy.so`）/ `IWYU` CI 检查及 PyTorch 数值对拍；
  2. 补齐 `LayerNorm`（外维任意 stride、尾维连续）与 `Reduction`（支撑 `RMSNorm` 与 `ExpandBackward`）原生 CPU/CUDA strided 内核；
  3. 在 `Llama-3.2-1B BF16 (BS=80, Seq=64)` 上跑通 `run_models_and_profile.bash` 与 `nsys` / `mcTracer` A/B 对比，验证 `Slice / Transpose` 搬运 Kernel 调用次数下降 **>90%**、峰值显存不高于基线，并针对嵌套批步长调优冲击 **8%–12%+** 单步提速。
