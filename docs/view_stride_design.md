# InfiniTrain View / Stride / Transpose 设计文档

> 赛题：训练系统赛道 · InfiniTrain View / Stride / Transpose 功能开发（T2-1）
> 说明：第 4 节如实标注当前进度与**尚未运行验证**的部分（CUDA 仅编译验证、性能数据待算力平台）

---

## 1. 设计文档

### 1.1 现状分析

改造前 `Tensor` 的布局表达能力仅支持「连续行主序」一种布局：

| 位置 | 现状 |
| --- | --- |
| `infini_train/include/tensor.h` | 私有成员只有 `buffer_ / offset_ / dims_ / num_elements_ / dtype_`，**没有 strides** |
| `Tensor::IsContiguous()` | 硬编码 `return true`，原注释标注 "Requires stride tracking in the Tensor class" |
| `Tensor::View()` / `Tensor::Contiguous()` | 均经 `autograd::NoOp` 返回**共享 Storage 的视图**，**并不物化**；对非连续输入语义不正确 |
| `Tensor::Transpose()` / `Tensor::Slice()` | 调用专用 kernel，**物化**新张量 |
| `src/kernels/cuda/elementwise.cu` | 快路径以 `IsContiguous()` 为守卫，注释说明"等 stride 支持补齐后再启用" |

结论：框架已经具备「共享 Storage 的视图」这一原语，缺少的是 `strides` 元数据、基于它的**布局校验**，以及 `Contiguous()` 在非连续输入下的**真实物化**能力。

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

1. **复用现有 `TensorBuffer` 作为 Storage**，不新增 Storage 类，避免大范围重构。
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
- **别名写语义**：对任一视图做 in-place 写入会影响同一 Storage 的所有视图，与 PyTorch 一致；`Fill` 已按 strides 只写视图覆盖的元素（见 4 节测试）。
- 视图不持有数据的独立副本，析构视图不释放底层数据。

### 1.5 Autograd 适配

视图类操作仍通过 `autograd::Function` 建图，保证梯度可回传：

| 操作 | 反向 |
| --- | --- |
| `transpose` / `permute` | 对梯度做同样的转置 / 逆置换重排 |
| `slice` / `narrow` | 将梯度零填充回原形状（先物化非连续梯度再走 scatter kernel） |
| `expand` | 被广播维度做**梯度累加** |
| `view` / `reshape` | 梯度形状还原 |

共享 Storage 场景下，梯度沿 autograd 图回传，不依赖别名关系；优化器更新的是叶子张量，与视图无关。

### 1.6 算子适配策略

采用「**集中兜底 + 逐个优化**」两步走：

1. **集中兜底**：所有算子都经由 `Function::Apply` 进入，默认在 Forward / Backward 前对非连续输入调用 `ContiguousCopy()` 物化；视图类算子与已支持 stride 的算子通过虚函数 `AllowsNonContiguousInputs()` 声明例外。
2. **逐个优化**：对 `Linear / Matmul` 直接按 strides 寻址或用带动态 stride 的 Eigen Map，避免物化。

核心算子范围（官方要求）与当前状态：

| 算子 | 策略 | 状态 |
| --- | --- | --- |
| Elementwise Unary / Binary | 兜底物化 | 已完成（CPU 路径有测试覆盖） |
| Cast | `To(DataType)` 先物化 | 已完成 |
| Fill | kernel 内按 strides 逐元素写入 | 已完成（CPU + CUDA） |
| LayerNorm / RMSNorm | 兜底物化 | 已完成 |
| Linear | Eigen Map + 动态 row/col stride（CPU）；转置标记 + Leading Dimension（CUDA） | 已完成，CUDA 仅编译验证 |
| Matmul / BMM | 按 operand strides 寻址（CPU）；转置标记 + Batch Stride（CUDA） | 已完成，CUDA 仅编译验证 |

CUDA 侧的布局复用由 `infini_train/include/common/gemm_layout.h` 统一推导：把张量最后两维（Linear 则是全部前导维）描述成 cuBLAS 需要的列主序矩阵，得到转置标记、`lda/ldb` 与 batch stride；两种 stride 都不为 1、广播 stride 为 0 等无法表达的布局仍会先物化。参数推导逻辑由 CPU 上的 **cuBLAS 语义仿真测试**（`tests/tensor/test_gemm_layout.cc`）验证，因此即使没有 GPU 也能排除转置标记 / leading dimension 推导错误。

### 1.7 Feedback 机制

已实现为 `infini_train/include/utils/stride_feedback.h`：

```cpp
namespace infini_train::utils {
enum class StrideHandling { kZeroCopyView, kMaterialized };

struct StrideRecord {
  std::string op_name;
  StrideHandling handling;
  std::vector<int64_t> dims;
  std::vector<int64_t> strides;
  std::string reason;  // 回退原因，零拷贝视图为空
};

using StrideSink = std::function<void(const StrideRecord &)>;

class StrideFeedback {
 public:
  static StrideFeedback &Instance();
  bool active() const;                 // 原子标志，未开启时录制开销可忽略
  void Record(StrideRecord record);
  void RegisterSink(StrideSink sink);  // 可扩展：外部可挂接统计 / 日志
  void ClearSinks();
  void set_enabled(bool enabled);
  const std::vector<StrideRecord> &records() const;
  void Clear();
  std::string Summary() const;         // 每个算子的「零拷贝 / 物化」计数
};

bool LegacyStrideMode();               // 回退到原实现
}
```

- **记录点**：`Function::Apply` 的前向 / 反向兜底、`NoOp`（视图或收集）、`Transpose / Slice / Permute / Expand` 的零拷贝路径，以及 legacy 回退路径；每条记录带算子名、输入 dims/strides、处理方式与回退原因。
- **环境变量开关**：
  - `INFINI_TRAIN_STRIDE_FEEDBACK=1`：开启记录（默认关闭，仅一次原子读取开销）。
  - `INFINI_TRAIN_STRIDE_MODE=legacy`：视图类算子恢复原实现（`Transpose` / `Slice` 走搬运 kernel，`Permute` / `Expand` 返回稠密结果），用于在同一二进制上做 A/B 对比。
- **可扩展性**：通过 `RegisterSink()` 挂接任意回调，无需改动录制点。

---

## 2. 行为分析（对标 PyTorch）

| 行为 | PyTorch | 本实现 | 状态 |
| --- | --- | --- | --- |
| strides 以元素为单位 | 是 | 是 | 已对齐 |
| `view` 布局不兼容时报错 | 是 | 是 | 已对齐 |
| `reshape` 不兼容时拷贝 | 是 | 是 | 已对齐 |
| `transpose` / `permute` 零拷贝 | 是 | 是 | 已对齐 |
| `expand` 使用 stride = 0 | 是 | 是 | 已对齐 |
| `is_contiguous()` 忽略 size=1 维 | 是 | 是 | 已对齐 |
| 视图与原张量共享 Storage | 是 | 是 | 已对齐 |
| in-place 写影响别名视图 | 是 | 是 | 已对齐（`Fill` 用例覆盖） |
| `as_strided` | 支持 | 暂不暴露 | 未实现 |
| 跨设备视图 | 不允许 | 继承现有约束 | 未实现 |

---

## 3. 测试与性能计划

### 3.1 单元测试

| 测试文件 | 用例数 | 覆盖内容 |
| --- | --- | --- |
| `tests/tensor/test_tensor_stride.cc` | 20 | strides 取值、连续性判断、共享 Storage、转置布局、物化正确性、Transpose / Slice / Narrow / Permute / Expand / Chunk / Split / Reshape 视图语义 |
| `tests/tensor/test_tensor_stride_ops.cc` | 18 | 核心算子非连续输入：elementwise unary/binary/scalar、cast、fill（别名写）、LayerNorm、RMSNorm、Linear、Matmul、归约、梯度回传、Feedback 注册表 |
| `tests/tensor/test_gemm_layout.cc` | 10 | CUDA GEMM 布局推导：转置标记、leading dimension、batch stride、无法表达的布局，以及按推导参数仿真的 cuBLAS 结果与逻辑结果对拍 |

### 3.2 统一验证

按官方要求使用仓库脚本：

```bash
./scripts/run_models_and_profile.bash
```

验证三层：

1. **功能**：元数据、共享 Storage、View / Copy 边界、非连续算子输入
2. **正确性**：前向、反向、Expand 梯度累加，与稠密路径对拍（不要求逐 bit 一致）
3. **性能**：Kernel 调用次数、算子耗时、端到端训练耗时、吞吐、显存峰值

> 该脚本与性能验证依赖算力平台，尚未执行。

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

### 已完成（CPU 编译 + 运行验证）

**阶段一：布局元数据**

- `Tensor` 增加 `strides_` 成员与 `Strides()` 访问器
- 新增带显式 strides 的视图构造函数
- `IsContiguous()` 改为真实计算（忽略 size ≤ 1 的维度）
- 视图构造的存储边界检查改为按 stride 跨度计算

**阶段二：View / Copy 语义**

- `Contiguous()`：已连续时返回自身，否则经 `NoOp` 物化为连续张量
- `NoOpForward`：连续输入保持零拷贝视图，非连续输入按 strides 收集为连续张量（dtype 无关，按元素字节拷贝；CPU 与 CUDA 均已实现）
- `View()`：布局不兼容时明确报错（对齐 PyTorch 的 `view` 语义）
- `Reshape()`：布局不兼容时先拷贝再返回连续张量

**阶段三：零拷贝视图与算子兜底**

- `autograd::Transpose` / `Slice` / `Permute` / `Expand` 前向与反向均为纯元数据视图
- `Tensor::Narrow / Permute / Expand / Chunk / Reshape`；`Split` 改为返回零拷贝切片
- 新增 `Tensor::ContiguousCopy()`：不记录 autograd 节点的物化
- `Function::Apply()` 增加 `AllowsNonContiguousInputs()`：默认物化非连续输入，视图类算子豁免
- 直接读内存的路径补齐保护：`To(Device)`、`To(DataType)`、`Print`、`SaveAsNpy` 先物化；`CopyFrom`、`EigenMatrix`、`EigenVector` 断言连续
- 修复 CPU `ReduceOpForward` 归约非最后一维时忽略 stride 的既有 bug

**阶段四：核心算子非连续输入**

- CPU `Fill` 按 strides 逐元素写入，只覆盖视图元素，不破坏共享 Storage 的其余部分
- CPU `Linear` 用带动态 row/col stride 的 Eigen Map 直接读取视图（前导维不是稠密块时才物化）
- CPU `Matmul` 全部按 operand strides 寻址（含 batch offset），支持转置 / 切片 / 广播视图
- `autograd::Linear` / `autograd::Matmul` 声明 `AllowsNonContiguousInputs()`，CPU 与 CUDA kernel 都直接消费视图（无法表达的布局由 kernel 内部物化）

**阶段五：Feedback 机制**

- `utils::StrideFeedback` 注册表 + sink 扩展点 + `Summary()` 统计
- `INFINI_TRAIN_STRIDE_FEEDBACK` 开关、`INFINI_TRAIN_STRIDE_MODE=legacy` 回退原实现

**测试与验证结果**

- CPU-only 构建（`USE_CUDA=OFF -DUSE_NCCL=OFF -DUSE_OMP=ON -DBUILD_TEST=ON`）：`ctest` **358 / 358 全部通过**
- `INFINI_TRAIN_STRIDE_MODE=legacy` 下仅两个视图语义测试套件失败（它们断言零拷贝），其余全部通过，说明回退路径与原实现行为一致
- 改动文件均已按仓库要求跑过 clang-format 16
- 本地 clang-tidy（`readability-identifier-naming`）对新增/改动文件无告警；仓库自定义 clang-tidy 插件需要 LLVM 18，本地未构建，新头文件未在头文件内定义成员函数

### 已完成但仅编译验证（CUDA）

- `kernels/cuda/no_op.cu`：按 strides 收集为连续张量的字节拷贝 kernel
- `kernels/cuda/fill.cu`：按 strides 写入的填充 kernel
- `kernels/cuda/linear.cu` / `matmul.cu`：按 `common/gemm_layout.h` 推导的转置标记、leading dimension 与 batch stride 直接消费视图，无法表达的布局才物化；`sgemv` 快路径只在两个操作数都稠密时启用

四个翻译单元用 nvcc 12.4（host g++-13，sm_75/80/90）单独编译通过；布局推导由 CPU 侧的 cuBLAS 语义仿真测试覆盖，但 **CUDA kernel 本身没有 GPU，未做运行验证**。

### 未覆盖范围

- 上述 CUDA 改动在真实 GPU 上的运行验证（算力到账后的第一优先级）
- `scripts/run_models_and_profile.bash` 统一验证与 Llama-3.2-1B BF16 性能数据（依赖算力平台）
- `as_strided`、跨设备视图
- 性能对比表（kernel 调用次数、显存峰值、每步耗时）

---

## 5. 风险

| 风险 | 对策 |
| --- | --- |
| 核心类改动波及面广 | 分多个 commit 递进，每步可独立编译并跑全量 ctest |
| 算子 kernel 假设连续 | 集中兜底 + 逐个改造，改造后与稠密路径对拍 |
| 视图别名引入隐蔽 bug | 补充别名写（Fill）与梯度对拍测试 |
| CUDA 改动无法运行验证 | 只做可编译验证的最小改动，并在文档与 PR 中如实标注 |
| 性能数据缺失 | 算力到账后按 3.2 节脚本补测 |
