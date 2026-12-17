# InfiniTrain View / Stride / Transpose 技术文档（初稿）

> 赛题：训练系统赛道 · InfiniTrain View / Stride / Transpose 功能开发
> 文档状态：初稿，随实现进度持续更新
> 说明：第 4 节如实标注了当前进度与**尚未编译验证**的部分

---

## 1. 设计文档

### 1.1 现状分析

当前 `Tensor` 的布局表达能力仅支持「连续行主序」一种布局：

| 位置 | 现状 |
| --- | --- |
| `infini_train/include/tensor.h` | 私有成员只有 `buffer_ / offset_ / dims_ / num_elements_ / dtype_`，**没有 strides** |
| `Tensor::IsContiguous()` | 硬编码 `return true`，原注释标注 "Requires stride tracking in the Tensor class" |
| `Tensor::View()` / `Tensor::Contiguous()` | 均经 `autograd::NoOp` 返回**共享 Storage 的视图**（`Tensor(*input, 0, dims)`，CPU 与 CUDA 一致），**并不物化**；因此对非连续输入语义不正确 |
| `Tensor::Transpose()` | 经 `autograd::Transpose` 调用专用 kernel，**物化**新张量 |
| `Tensor::Slice()` | 同上，专用 kernel 搬运 |
| `src/kernels/cuda/elementwise.cu` | 快路径以 `IsContiguous()` 为守卫，注释说明"等 stride 支持补齐后再启用" |

结论：框架已经具备「共享 Storage 的视图」这一原语（三参数视图构造函数 + `NoOp`），缺少的是 `strides` 元数据、基于它的**布局校验**，以及 `Contiguous()` 在非连续输入下的**真实物化**能力。

### 1.2 目标设计

采用 PyTorch `TensorImpl / StorageImpl` 的分层思路，**存储与布局元数据解耦**：

```
Storage (TensorBuffer)          Tensor (布局元数据)
┌────────────────────┐          ┌──────────────────────────┐
│ device_            │◄─shared──│ buffer_   (Storage 引用) │
│ size_  (字节)       │          │ offset_   (字节偏移)      │
│ data_              │          │ dims_     (sizes)        │
└────────────────────┘          │ strides_  (元素步长)      │
                                │ dtype_                   │
                                └──────────────────────────┘
```

设计取舍：

1. **复用现有 `TensorBuffer` 作为 Storage**，不新增 Storage 类。`TensorBuffer` 已具备设备、容量、引用计数语义（`std::shared_ptr`），可直接承担 Storage 职责，避免大范围重构。
2. **`strides_` 以元素为单位**（与 PyTorch 一致），`offset_` 保持字节单位，两者通过 `dtype` 大小换算。
3. **布局判断收敛在 `Tensor` 层**，算子不重复实现连续性判断。

### 1.3 View / Copy 边界

| 操作 | 零拷贝条件 | 不满足时行为 |
| --- | --- | --- |
| `transpose(d0, d1)` | 总是 | — |
| `permute(perm)` | 总是 | — |
| `slice` / `narrow` | 总是（含 `step > 1`） | — |
| `expand` | 总是（被广播维 stride = 0） | — |
| `chunk` / `split` | 复用 `slice`，总是 | — |
| `view(dims)` | 目标形状可由当前 strides 直接表达 | **报错**（对齐 PyTorch） |
| `reshape(dims)` | 同 `view` | **拷贝**后返回连续张量 |
| `contiguous()` | 当前已连续 | 物化拷贝 |

`view` 与 `reshape` 的区别是本设计的核心边界：`view` 失败即报错，`reshape` 失败则回退拷贝。

### 1.4 Storage 生命周期与别名关系

- 视图与原张量**共享同一个 `TensorBuffer`**，`offset_` 指向视图起始字节，`strides_` 描述各维步长。
- 生命周期由 `std::shared_ptr<TensorBuffer>` 管理，最后一个引用析构时释放显存。
- **别名写语义**：对任一视图做 in-place 写入会影响同一 Storage 的所有视图，与 PyTorch 一致。这一点必须在测试中覆盖。
- 视图不持有数据的独立副本，析构视图不释放底层数据。

### 1.5 Autograd 适配

视图类操作仍通过 `autograd::Function` 建图，保证梯度可回传：

| 操作 | 反向 |
| --- | --- |
| `transpose` / `permute` | 对梯度做同样的转置/重排 |
| `slice` / `narrow` | 将梯度零填充回原形状 |
| `expand` | 被广播维度做**梯度累加** |
| `view` / `reshape` | 梯度形状还原 |

共享 Storage 场景下，梯度沿 autograd 图回传，不依赖别名关系；优化器更新的是叶子张量的参数张量，与视图无关。

### 1.6 算子适配策略

采用「**集中兜底 + 逐个优化**」两步走：

1. **集中兜底**：所有算子都经由 `Function::Apply` 进入，可在 `compute_inputs` 处统一处理——对非连续输入调用 `Contiguous()` 物化后再交给 kernel。视图类算子通过虚函数 `AllowsNonContiguousInputs()` 声明例外，避免被自身物化。
2. **逐个优化**：对 `Linear / Matmul / BMM` 进一步识别转置布局，利用转置标记、Leading Dimension、Batch Stride 直接计算，避免物化。

核心算子范围（官方要求）：

| 算子 | 策略 |
| --- | --- |
| Elementwise Unary / Binary | 兜底物化，后续视情况写 stride 感知 kernel |
| Cast / Fill | 兜底物化 |
| LayerNorm / RMSNorm | 兜底物化 |
| Linear | 转置标记 + Leading Dimension |
| Matmul / BMM | 转置标记 + Batch Stride |

### 1.7 Feedback 机制

设计目标：记录算子对输入 stride 的支持情况、回退原因，并保留回退到原实现的路径。

接口草案：

```cpp
namespace infini_train::feedback {
struct Record {
  const char *op_name;
  std::vector<int64_t> input_dims;
  std::vector<int64_t> input_strides;
  bool stride_supported;
  const char *fallback_reason;  // 例如 "kernel assumes contiguous"
};
void Record(const Record &record);
}
```

- 由算子入口在检测到非连续输入并选择物化时上报。
- 通过环境变量（如 `INFINI_TRAIN_STRIDE_MODE=fallback|view`）整体切换新旧实现，便于性能对比与问题定位。
- 记录以结构化日志输出，便于后续统计「哪些算子仍在物化」。

---

## 2. 行为分析（对标 PyTorch）

| 行为 | PyTorch | 本实现 | 状态 |
| --- | --- | --- | --- |
| strides 以元素为单位 | 是 | 是 | 已对齐 |
| `view` 布局不兼容时报错 | 是 | 计划一致 | 待实现 |
| `reshape` 不兼容时拷贝 | 是 | 计划一致 | 待实现 |
| `transpose` 零拷贝 | 是 | 计划一致 | 待实现 |
| `expand` 使用 stride = 0 | 是 | 计划一致 | 待实现 |
| `is_contiguous()` 忽略 size=1 维 | 是 | 是 | 已对齐 |
| 视图与原张量共享 Storage | 是 | 是 | 已对齐 |
| in-place 写影响别名视图 | 是 | 计划一致 | 待实现 |
| `as_strided` | 支持 | 暂不暴露 | 未实现 |
| 跨设备视图 | 不允许 | 继承现有约束 | 未实现 |

---

## 3. 测试与性能计划

### 3.1 单元测试

| 测试文件 | 覆盖内容 |
| --- | --- |
| `tests/tensor/test_tensor_stride.cc` | strides 取值、连续性判断、共享 Storage、转置布局 |
| `tests/autograd/test_autograd_transform_forward.cc` | 视图类前向形状与**数值** |
| `tests/autograd/test_autograd_transform_backward.cc` | 梯度形状、数值、Expand 累加 |

已实现的用例（6 个）：行主序 strides（2D / 3D）、新建张量连续性、size=1 维不约束布局、视图继承 strides 并共享 Storage、转置布局判定为非连续。

### 3.2 统一验证

按官方要求使用仓库脚本：

```bash
./scripts/run_models_and_profile.bash
```

验证三层：

1. **功能**：元数据、共享 Storage、View / Copy 边界、非连续算子输入
2. **正确性**：前向、反向、Expand 梯度累加，与 PyTorch 对照（不要求逐 bit 一致）
3. **性能**：Kernel 调用次数、算子耗时、端到端训练耗时、吞吐、显存峰值

### 3.3 性能目标

| 指标 | 目标 |
| --- | --- |
| Llama-3.2-1B BF16 数据搬运 Kernel 调用次数 | 减少 ≥ 90% |
| 零拷贝 View 操作额外数据搬运 | 0 |
| 核心算子性能 | 无明显退化 |
| 显存峰值 | 不高于原实现 |
| 每步训练耗时（加分项） | 优化 8%–12% |

---

## 4. 当前进度与未覆盖范围

### 已完成（已编译验证）

**阶段一：布局元数据**

- `Tensor` 增加 `strides_` 成员与 `Strides()` 访问器
- 新增带显式 strides 的视图构造函数
- `IsContiguous()` 改为真实计算（忽略 size ≤ 1 的维度）
- 视图构造的存储边界检查改为按 stride 跨度计算

**阶段二：View / Copy 语义**

- `Contiguous()`：已连续时返回自身，否则经 `NoOp` 物化为连续张量
- CPU `NoOpForward`：连续输入保持零拷贝视图，**非连续输入按 strides 收集为连续张量**（dtype 无关，按元素字节拷贝）
- `View()`：布局不兼容时明确报错（对齐 PyTorch 的 `view` 语义）
- CUDA `NoOpForward`：非连续输入加显式 `CHECK` 报错，避免静默错误解读（CUDA 侧收集实现待补）

**阶段三：零拷贝 Transpose 视图与算子兜底**

- `autograd::Transpose` 前向与反向均改为**纯元数据视图**（交换 dims 与 strides），不再调用搬运 kernel
- 新增 `Tensor::ContiguousCopy()`：不记录 autograd 节点的物化，供内部路径使用
- `Function::Apply()` 增加 `AllowsNonContiguousInputs()` 开关：默认在 Forward / Backward 前物化非连续张量，视图类算子（`NoOp`、`Transpose`）豁免
- 直接读内存的路径补齐保护：`To(Device)`、`To(DataType)`、`Print`、`SaveAsNpy` 先物化；`CopyFrom`、`EigenMatrix`、`EigenVector` 断言连续

**阶段四：零拷贝 Slice 视图**

- `autograd::Slice` 前向改为纯元数据视图：偏移移动到首个选中元素，各维 stride 乘以 step，不再调用搬运 kernel
- `Slice` 反向保持使用既有 scatter kernel，但先物化非连续梯度，保证 kernel 的线性索引假设成立

**测试**

- 新增 `tests/tensor/test_tensor_stride.cc`（12 个用例），覆盖 strides 取值、连续性判断、共享 Storage、转置布局、物化正确性、Transpose 前反向零拷贝、Slice 视图与 step 缩放

验证结果（CPU-only 构建，`USE_CUDA=OFF -DUSE_NCCL=OFF -DBUILD_TEST=ON`）：

- 编译零错误零警告
- `ctest`：**322 / 322 全部通过**，其中 `TensorStrideTest` 12 个用例全部通过

实现过程中修正的一处问题：三参数视图构造函数最初继承基张量的 strides，但 `Tensor::SetData()` 会用它做**改变形状**的重新解释（基张量 1 维、目标 4 维），导致维度数不匹配、7 个既有测试失败。改为按目标 `dims` 计算连续 strides 并断言基张量连续后恢复通过。

### 未覆盖范围

- CUDA 侧非连续输入的收集实现（当前为显式报错）
- `slice` / `narrow` / `permute` / `expand` / `chunk` / `split` 的零拷贝视图实现
- `reshape`（拷贝回退路径）与 `view` 严格语义的分流
- `Expand` 广播梯度累加
- 核心算子非连续适配与 `Linear / Matmul / BMM` 布局复用
- Feedback 机制
- Llama-3.2-1B BF16 性能验证（依赖算力平台）

---

## 5. 风险

| 风险 | 对策 |
| --- | --- |
| 核心类改动波及面广 | 分三个 commit 递进，每步可独立编译 |
| 算子 kernel 假设连续 | 先集中兜底，再逐个改造 |
| 视图别名引入隐蔽 bug | 补充别名写测试与数值对拍 |
| 时间窗口紧张（期中 12/25） | 优先打通「元数据 + View + Autograd」闭环，算子优化与性能验证后置 |
