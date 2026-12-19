# InfiniTrain View / Stride / Transpose 技术文档

> 赛题：训练系统赛道 · InfiniTrain View / Stride / Transpose 功能开发（T2-1）
> 文档状态：随实现进度持续更新（最近更新：RTX 5090 32GB 上的官方 bs=80 数据、`run_models_and_profile.bash` 统一验证与显存阈值实测）
> 说明：第 4 节如实标注当前进度、**在 32GB 显存上无法运行的非 recompute / block recompute 官方配置**与未覆盖范围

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
| `squeeze` | 总是（删除 size=1 维） | — |
| `expand` | 总是（被广播维 stride = 0） | — |
| `chunk` / `split` | 复用 `slice`，总是 | — |
| `view(dims)` | 目标形状可由当前 strides 直接表达（即连续布局） | **报错**（对齐 PyTorch） |
| `reshape(dims)` | 同 `view` | **拷贝**后返回连续张量 |
| `contiguous()` | 当前已连续 | 物化拷贝 |

`view` 与 `reshape` 的区别是本设计的核心边界：`view` 失败即报错，`reshape` 失败则回退拷贝。

### 1.4 Storage 生命周期与别名关系

- 视图与原张量**共享同一个 `TensorBuffer`**，`offset_` 指向视图起始字节，`strides_` 描述各维步长。
- 生命周期由 `std::shared_ptr<TensorBuffer>` 管理，最后一个引用析构时释放显存。
- **别名写语义**：对任一视图做 in-place 写入会影响同一 Storage 的所有视图，与 PyTorch 一致；`Fill` 已按 strides 只写视图覆盖的元素。
- 视图不持有数据的独立副本，析构视图不释放底层数据。

### 1.5 Autograd 适配

视图类操作仍通过 `autograd::Function` 建图，保证梯度可回传：

| 操作 | 反向 |
| --- | --- |
| `transpose` / `permute` | 对梯度做同样的转置 / 逆置换（零拷贝视图） |
| `slice` / `narrow` | `SliceBackward` 直接按 strides 读取梯度并 scatter 回原形状（梯度可非连续） |
| `squeeze` | 在梯度上插回 size=1 维（纯元数据视图） |
| `expand` | 被广播维度做**梯度累加** |
| `view` / `reshape` | 梯度形状还原（梯度非连续时先物化） |

共享 Storage 场景下，梯度沿 autograd 图回传，不依赖别名关系；优化器更新的是叶子张量，与视图无关。

### 1.6 算子适配策略

采用「**集中兜底 + 逐个优化**」两步走：

1. **集中兜底**：所有算子都经由 `Function::Apply` 进入，默认在 Forward / Backward 前对非连续输入调用 `ContiguousCopy()` 物化；视图类算子与已原生支持 stride 的算子通过 `AllowsNonContiguousInputs()` 声明例外。
2. **后端安全**：只有 in-tree CPU / CUDA kernel 读取 strided 布局。对于其它后端（如 MACA provider），`Apply` / `BackwardPartial` 仍会把这些算子的 strided 操作数物化（`Function::IsLayoutOnlyView()` 为 true 的纯元数据视图除外，它们在任意后端保持零拷贝），保证第三方后端安全。
3. **逐个优化**：对 Elementwise、Cast、Slice 反向、RepeatInterleave 等直接按 strides 寻址；Linear / Matmul 用转置标记 + Leading Dimension + Batch Stride。

核心算子范围（官方要求）与当前状态：

| 算子 | 策略 | 状态 |
| --- | --- | --- |
| Elementwise Unary / Binary | CPU / CUDA kernel 均按 strides 直接读写（含广播 stride 0、stride 0 广播梯度累加；反向支持 strided 保存张量与 strided 梯度），autograd Function 声明 `AllowsNonContiguousInputs()` | 已完成，CPU + CUDA 真机验证 |
| Cast | CPU / CUDA `CastKernel` 增加 strided 路径，`Tensor::To(DataType)` 直接消费 strided 源；非 CPU/CUDA 后端仍走兜底物化 | 已完成，CPU + CUDA 真机验证 |
| Fill | kernel 内按 strides 逐元素写入（含别名写） | 已完成（CPU + CUDA） |
| LayerNorm / RMSNorm | 保持兜底物化（正确性已验证，性能路径不在热区） | 已完成（CPU + CUDA 正确性验证） |
| Linear | Eigen Map + 动态 row/col stride（CPU）；转置标记 + Leading Dimension（CUDA） | 已完成，CPU + CUDA 真机验证 |
| Matmul / BMM | 按 operand strides 寻址（CPU）；转置标记 + Batch Stride（CUDA） | 已完成，CPU + CUDA 真机验证 |
| RepeatInterleave | 前向 / 反向 kernel 支持 strided 操作数，`RepeatKVHeads` 直接沿 head 维重复，不再物化转置 KV 视图 | 已完成，CPU + CUDA 验证 |
| Squeeze | 新增 `autograd::Squeeze` 纯元数据视图（RoPE 的 cos/sin 切片不再物化） | 已完成，CPU + CUDA 验证 |
| Slice 反向 | `SliceBackward` 直接按 strides 读取 strided 梯度，不再先 gather | 已完成，CPU + CUDA 验证 |

CUDA 侧的布局复用由 `infini_train/include/common/gemm_layout.h` 统一推导：把张量最后两维（Linear 则是全部前导维）描述成 cuBLAS 需要的列主序矩阵，得到转置标记、`lda/ldb` 与 batch stride；两种 stride 都不为 1、广播 stride 为 0 等无法表达的布局仍会先物化。参数推导逻辑由 CPU 上的 **cuBLAS 语义仿真测试**（`tests/tensor/test_gemm_layout.cc`）和真机训练共同验证。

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
  std::string DetailedSummary() const; // 按 (算子, 方式, 原因, dims, strides) 聚合
};

bool LegacyStrideMode();               // 回退到原实现
}
```

- **记录点**：`Function::Apply` 的前向 / 反向兜底、`NoOp`（视图或收集）、`Transpose / Slice / Permute / Expand / Squeeze` 的零拷贝路径与 `Slice / NoOp` 反向的物化路径，以及 legacy 回退路径；每条记录带算子名、输入 dims/strides、处理方式与回退原因。
- **环境变量开关**：
  - `INFINI_TRAIN_STRIDE_FEEDBACK=1`：开启记录（默认关闭，仅一次原子读取开销）。
  - `INFINI_TRAIN_STRIDE_MODE=legacy`：视图类算子恢复原实现（`Transpose` / `Slice` 走搬运 kernel，`Permute` / `Expand` 返回稠密结果），用于在同一二进制上做 A/B 对比。
- **Runner 接入**：`example/llama3/main.cc` 在训练结束后若 feedback 开启，输出 `StrideFeedback::Summary()` 与 `DetailedSummary()`。
- **可扩展性**：通过 `RegisterSink()` 挂接任意回调，无需改动录制点。

---

## 2. 行为分析（对标 PyTorch）

### 2.1 语义对齐

| 行为 | PyTorch | 本实现 | 状态 |
| --- | --- | --- | --- |
| strides 以元素为单位 | 是 | 是 | 已对齐 |
| `view` 布局不兼容时报错 | 是 | 是 | 已对齐 |
| `reshape` 不兼容时拷贝 | 是 | 是 | 已对齐 |
| `transpose` / `permute` 零拷贝 | 是 | 是 | 已对齐 |
| `slice` / `narrow` / `chunk` / `split` 零拷贝 | 是 | 是 | 已对齐 |
| `squeeze` 零拷贝 | 是 | 是 | 已对齐 |
| `expand` 使用 stride = 0 | 是 | 是 | 已对齐 |
| `is_contiguous()` 忽略 size=1 维 | 是 | 是 | 已对齐 |
| 视图与原张量共享 Storage | 是 | 是 | 已对齐 |
| in-place 写影响别名视图 | 是 | 是 | 已对齐（`Fill` 用例覆盖） |
| `as_strided` | 支持 | 暂不暴露 | 未实现 |
| 跨设备视图 | 不允许 | 继承现有约束 | 未实现 |

### 2.2 数值对照（PyTorch 2.6，float32）

`tests/tensor/test_pytorch_reference.cc` 使用 PyTorch 2.6 对同一逻辑输入计算参考值，与本实现在**非连续/广播输入**下的前向、反向结果做数值比较（不要求逐 bit，容差 1e-4）：

| 用例 | 覆盖路径 | 前向 | 反向 |
| --- | --- | --- | --- |
| ElementwiseBinaryBroadcastOnStridedOperand | `Mul` 广播 + strided 操作数 + strided 梯度 | 对照通过 | 输入/广播基张量梯度对照通过 |
| LinearGradientsOnTransposedInput | `Linear` 输入为转置视图 | 对照通过 | input / weight 梯度对照通过 |
| MatmulGradientsOnTransposedInputs | `Matmul` 两个操作数均为转置视图 | 对照通过 | 两个操作数梯度对照通过 |
| LayerNormOnTransposedView | `LayerNorm` 输入为转置视图（兜底物化路径） | 对照通过 | 输入 / weight / bias 梯度对照通过（weight 梯度容差 1e-4） |
| RotaryEmbeddingMatchesPyTorch | `PrecomputeFreqsCis` + 交错 RoPE（Slice/Squeeze/Stack/Flatten/Mul/Sub/Add） | 对照通过 | q / k 梯度对照通过 |

CPU（`ctest` 371/371）与 NVIDIA CUDA（4090 sm_89 与 5090 sm_120 均为 381/381）均通过。

---

## 3. 测试与性能报告

### 3.1 单元测试

| 测试文件 | 用例数 | 覆盖内容 |
| --- | --- | --- |
| `tests/tensor/test_tensor_stride.cc` | 20 | strides 取值、连续性判断、共享 Storage、转置布局、物化正确性、Transpose / Slice / Narrow / Permute / Expand / Chunk / Split / Reshape 视图语义、Detach 保留 strides |
| `tests/tensor/test_tensor_stride_ops.cc` | 24 | 核心算子非连续输入：elementwise unary/binary/scalar（含 strided 梯度、广播反向累加）、cast、fill（别名写）、LayerNorm、RMSNorm、Linear、Matmul、归约、Squeeze 零拷贝与反向、RepeatInterleave 前反向、梯度回传、Feedback 注册表与 sink |
| `tests/tensor/test_gemm_layout.cc` | 10 | CUDA GEMM 布局推导：转置标记、leading dimension、batch stride、无法表达的布局，以及按推导参数仿真的 cuBLAS 结果与逻辑结果对拍 |
| `tests/tensor/test_pytorch_reference.cc` | 5 | 与 PyTorch 2.6 的数值对照（见 2.2） |
| `tests/backend/test_privateuse1_backend.cc` | 2 | 非 CPU/CUDA 后端的 host 兜底 gather / scatter、Fake 后端 Cast/Fill/NoOp |

其他既有测试（autograd、module、optimizer、checkpoint、lora、transformer 架构等）全部保留并通过。

### 3.2 官方统一验证与性能数据

#### 3.2.1 运行环境与官方 runner

- **RTX 5090 32GB**（sm_120）：Ubuntu 24.04，driver 610.43.02，CUDA 12.8，PyTorch NGC 2.6.0 / Python 3.12，48GB 内存；本地构建仅把 `CUDA_ARCHITECTURES` 临时改为 `120`（未提交）。
- **RTX 4090 24GB**（sm_89）：driver 570.124.06，CUDA 12.8，其余相同；本地构建临时改为 `89`。
- **官方统一验证脚本**：`cd scripts && bash run_models_and_profile.bash --test-config test_config_5090.json --only-run basic,recompute`。
  - 因 32GB 显存只能运行部分单卡配置，自建了 `test_config_5090.json`（仅从官方 `test_config.json` 抽取单卡可运行项：`basic/1_bfloat16`、`recompute/2_recompute_uniform2`，并补充同参数的 `2_recompute_uniform2_bfloat16` 用于 BF16 5120 tokens/step 验证；其余模型组置空），并把编译命令改为 `cmake -DUSE_CUDA=ON -DUSE_NCCL=OFF .. && make -j8`、`RUN_CTEST=false`（全量 ctest 单独执行 381/381）、`RUN_PROFILE_TEST=false`（性能分析使用 nsys）、`COMPARE_LOG_DIR=/data/baseline_logs`。
  - **runner 结果**：编译步骤 `build_1` 成功，**3/3 测试用例通过**（`llama3_1_bfloat16`、`llama3_2_recompute_uniform2`、`llama3_2_recompute_uniform2_bfloat16`），`compare_loss.py` 2/2 通过（fp32 阈值 1e-5、bf16 阈值 1e-2），`compare_tps.py` 2/2 通过（无回退）。完整日志与 `test_summary.log` 见 `性能数据/5090_bs80/runner/`。

#### 3.2.2 官方 bs=80（5120 tokens/step）A/B 实测（RTX 5090，view vs legacy 同一二进制）

| 配置（bs=80, seq=64, total=5120, 10 iters） | 模式 | 稳态平均 step 耗时（step 2–10） | 稳态平均吞吐 | 峰值显存 used / reserved | Loss 对照 |
| --- | --- | --- | --- | --- | --- |
| `2_recompute_uniform2`（fp32，官方配置） | view | **946.5 ms** | **5409.7 tok/s** | 28292 / 29856 MB | 1/1 通过（阈值 1e-5，step1/10 完全相同） |
| 同上 | legacy | 974.3 ms | 5255.3 tok/s | 28492 / 30048 MB | baseline |
| 同参数 BF16（5120 tokens/step） | view | **415.4 ms** | **12325.2 tok/s** | 26507 / 28224 MB | 1/1 通过（阈值 1e-2） |
| 同上 | legacy | 438.7 ms | 11671.1 tok/s | 26607 / 28032 MB | baseline |

- **耗时/吞吐变化**：BF16 5120 tokens/step **−5.3% 耗时 / +5.6% 吞吐**；fp32 **−2.8% 耗时 / +2.9% 吞吐**（`compare_tps.py` 报告 +2.9% / +5.6%，均视为 PASS）。未达 8%–12% 加分项。
- **显存峰值**：两种模式下 view 均**低于** legacy（BF16 −100 MB，fp32 −200 MB），满足「不高于原实现」。
- **Loss 一致性**：fp32 各步独立对比 ≤1e-6（阈值 1e-5）；BF16 各步差异 ~1e-3 量级（阈值 1e-2，允许非逐 bit）。

#### 3.2.3 Kernel 调用次数（nsys，`cuda_gpu_kern_sum`，bs=80 BF16 uniform2，1 个 step）

| Kernel / 类别 | legacy 原实现 | 当前 view 实现 | 说明 |
| --- | --- | --- | --- |
| `TransposeForwardKernel`（float 176 + bf16 64） | 240 | **0** | 含 recompute 重算前向，全部零拷贝 |
| `SliceForwardKernel`（bf16 224 + float 66） | 290 | **0** | 全部零拷贝 |
| `StridedGatherKernel`（物化 gather） | 0 | 64 | 32 次 attention 输出布局拷贝（16 层 × 前向+重算）+ 32 次 RoPE 反向 reshape 梯度物化 |
| `SliceBackwardKernel` | 112 | 112 | 反向 scatter（必须执行，直接读 strided 梯度） |
| `RepeatInterleave`（前向 strided 路径 + 反向） | 96 | 96 | 前向改用 strided kernel，调用数不变、无额外 gather |
| `StackForwardKernel` | 97 | 97 | RoPE 交错前向（必须） |
| Cast 类 kernel 合计 | 1221 | 1221 | 其中 `CastStridedKernel` 480 替代原 gather→cast，总数不变 |
| `FillKernel` 合计 | 988 | 748 | 零初始化路径减少 |
| **Kernel 调用总数** | **4819** | **4112** | **−14.7%** |

对已改造的 Slice / Transpose 前向路径：搬运 kernel **530 → 0（−100%）**；若把其余必要物化（attention 输出布局拷贝 32 + RoPE 反向 reshape 32）也计入搬运口径，搬运类 kernel 530 → 64（−87.9%）。零拷贝 View 操作自身不产生任何数据搬运 kernel。

#### 3.2.4 Feedback 汇总（`INFINI_TRAIN_STRIDE_FEEDBACK=1`，bs=80 BF16 uniform2，1 step）

```
NoOpFunction: 161 zero-copy view, 64 materialized
SliceFunction: 290 zero-copy view, 0 materialized
SqueezeFunction: 64 zero-copy view, 0 materialized
TransposeFunction: 240 zero-copy view, 0 materialized
```

64 次 `NoOpFunction` 物化与 3.2.3 的 64 次 `StridedGatherKernel` 一一对应；`DetailedSummary()` 列出每组 dims/strides 与回退原因（如 `NoOpFunction: 32 materialized dims=[80,64,32,64] strides=[131072,64,4096,1]`）。

#### 3.2.5 显存阈值实测与官方非 recompute 配置的硬件要求（RTX 5090 32GB）

32GB 卡上的 batch size 扫描（BF16，`total_batch_size = batch_size * 64`，1 step）：

| batch_size | 配置 | 结果 | 峰值 used |
| --- | --- | --- | --- |
| 8 / 16 / 24 / 32 / 40 / 48 | 无 recompute | 成功 | 23226 / 23583 / 24793 / 26220 / 27647 / 29074 MB |
| 64 / 72 | 无 recompute | OOM | — |
| 48 / 56 / 64 | block recompute（num_layers=2） | 成功 | 28206 / 29527 / 30848 MB |
| 72 / 80 | block recompute（num_layers=2） | OOM | — |
| **80** | **uniform recompute（num_layers=2, BF16）** | **成功** | **26507 MB** |
| **80** | **uniform recompute（num_layers=2, FP32，官方 `2_recompute_uniform2`）** | **成功** | **28292 MB** |
| 80 | 无 recompute（`2` / `2_bfloat16`） | OOM | 外推约 34.8 GiB |
| 80 | block recompute（`2_recompute_block2_bfloat16` / block1 / block4） | OOM | 外推约 33.0 GiB |

结论：框架在 bs=80 下权重/梯度/Adam 等常驻显存约 19.8GB，激活随 batch 线性增长（无 recompute 约 +178 MiB/batch，block recompute 约 +165 MiB/batch），因此**无 recompute 与 block recompute 的官方 bs=80 配置需要 ≥36GB 可用显存（建议 48GB 卡，如 L40S / RTX A6000；A100 40GB 处于边界）**。32GB 卡可以完整运行 `2_recompute_uniform2`（FP32，官方配置）以及同参数的 BF16 uniform recompute（用于 BF16 5120 tokens/step 数据）。

#### 3.2.6 小规模对照：RTX 4090 24GB，bs=4（总 batch 256）

在 24GB 卡上以 `--batch_size 4 --sequence_length 64 --total_batch_size 256 --dtype bfloat16` 做同二进制 A/B：

| 指标 | legacy 原实现 | view 实现 | 变化 |
| --- | --- | --- | --- |
| 稳态平均 step 耗时（step 2–4） | 98.65 ms | 94.89 ms | −3.8% |
| 稳态平均吞吐 | 2595 tok/s | 2698 tok/s | +4.0% |
| 峰值显存 used / reserved | 23047 / 23360 MB | 23047 / 23456 MB | 持平 / +96 MB |
| Kernel 调用总数（nsys，1 step） | 3597 | 3196 | −11.1% |
| Slice/Transpose 前向搬运 kernel | 306 | 0 | −100% |
| StridedGatherKernel | 0 | 48 | 16 输出布局 + 32 RoPE 反向 reshape |

### 3.3 性能目标对照

| 指标 | 目标 | 当前状态 |
| --- | --- | --- |
| 已改造 Slice/Transpose 前向路径的数据搬运 Kernel 调用次数 | 减少 ≥ 90% | bs=80：530 → 0（**−100%**）；bs=4：306 → 0（**−100%**）。若把剩余必要物化（attention 输出布局拷贝 + RoPE 反向 reshape）也计入搬运口径：bs=80 530 → 64（−87.9%） |
| 零拷贝 View 操作额外数据搬运 | 0 | 0（Transpose / Slice / Permute / Expand / Squeeze 均无 kernel） |
| 核心算子性能 | 无明显退化 | bs=80 BF16 整步 −5.3% 耗时、fp32 −2.8%；bs=4 −3.8%；无退化 |
| 显存峰值 | 不高于原实现 | bs=80：BF16 26507 vs 26607 MB、fp32 28292 vs 28492 MB（均更低） |
| 官方 bs=80 正确性 | 与 PyTorch/基线一致 | 官方 `2_recompute_uniform2` 与 BF16 uniform2 通过 `compare_loss.py`（1e-5 / 1e-2） |
| 每步训练耗时（加分项） | 优化 8%–12% | bs=80 BF16 **−5.3%**、fp32 −2.8%（未达 8%–12%，如实记录） |

---

## 4. 当前进度与未覆盖范围

### 已完成并在真机（RTX 4090 24GB 与 RTX 5090 32GB）验证

**阶段一：布局元数据**

- `Tensor` 增加 `strides_` 成员与 `Strides()` 访问器
- 新增带显式 strides 的视图构造函数
- `IsContiguous()` 改为真实计算（忽略 size ≤ 1 的维度）
- 视图构造的存储边界检查改为按 stride 跨度计算

**阶段二：View / Copy 语义**

- `Contiguous()`：已连续时返回自身，否则经 `NoOp` 物化为连续张量
- `NoOpForward`：连续输入保持零拷贝视图，非连续输入按 strides 收集为连续张量（dtype 无关；CPU 与 CUDA 均已实现）
- `View()`：布局不兼容时明确报错（对齐 PyTorch 的 `view` 语义）
- `Reshape()`：布局不兼容时先拷贝再返回连续张量

**阶段三：零拷贝视图与算子兜底**

- `autograd::Transpose` / `Slice` / `Permute` / `Expand` / `Squeeze` 前向与反向均为纯元数据视图（Squeeze 反向插回 size=1 维）
- `Tensor::Narrow / Permute / Expand / Chunk / Reshape / Squeeze`；`Split` 返回零拷贝切片
- 新增 `Tensor::ContiguousCopy()`：不记录 autograd 节点的物化
- `Function::Apply()` 增加 `AllowsNonContiguousInputs()` 与 `IsLayoutOnlyView()`：默认物化非连续输入；非 CPU/CUDA 后端自动兜底物化，纯视图算子全后端零拷贝
- 直接读内存的路径补齐保护：`To(Device)`、`Print`、`SaveAsNpy` 先物化；`CopyFrom`、`EigenMatrix`、`EigenVector` 断言连续
- 修复 CPU `ReduceOpForward` 归约非最后一维时忽略 stride 的既有 bug

**阶段四：核心算子非连续输入**

- CPU `Fill` 按 strides 逐元素写入，只覆盖视图元素，不破坏共享 Storage 的其余部分
- CPU `Linear` 用带动态 row/col stride 的 Eigen Map 直接读取视图；CUDA `Linear` 通过 `gemm_layout.h` 复用转置标记 / leading dimension，无法表达的布局才物化
- CPU `Matmul` 全部按 operand strides 寻址（含 batch offset）；CUDA `Matmul` 通过 `gemm_layout.h` 复用转置标记 / batch stride
- CPU / CUDA Elementwise Unary / Binary（前向 + 反向）按 strides 读写（含广播 stride 0、stride 0 梯度累加、strided 梯度输入），autograd Function 声明 `AllowsNonContiguousInputs()`
- CPU / CUDA `Cast` 支持 strided 源，`Tensor::To(DataType)` 不再先物化
- CPU / CUDA `RepeatInterleave` 前向 / 反向支持 strided 操作数；`RepeatKVHeads` 直接沿 head 维重复，不再物化转置 KV 视图
- CPU / CUDA `SliceBackward` 直接按 strides 读取 strided 梯度
- Transformer 注意力适配零拷贝 Slice/Transpose 视图（q/k/v 切片、RoPE、GQA、输出合并）

**阶段五：Feedback 机制**

- `utils::StrideFeedback` 注册表 + sink 扩展点 + `Summary()` + `DetailedSummary()`
- `INFINI_TRAIN_STRIDE_FEEDBACK` 开关、`INFINI_TRAIN_STRIDE_MODE=legacy` 回退原实现
- `example/llama3/main.cc` 训练结束输出 feedback 汇总

**阶段六：真机验证与数值对照**

- CPU-only 构建：`ctest` **371 / 371 全部通过**
- CUDA 构建（RTX 4090 24GB sm_89、RTX 5090 32GB sm_120，CUDA 12.8）：`ctest` **381 / 381 全部通过**（5090 上并发超时的 8 个用例单独重跑全部通过）
- Llama-3.2-1B BF16 训练在 4090（bs=4）与 5090（bs=80，5120 tokens/step）跑通（tiny shakespeare），loss 曲线与 legacy 一致（浮点舍入级差异）
- nsys kernel 计数 A/B、step 耗时 / 吞吐 / 显存对比（见 3.2）
- PyTorch 2.6 数值对照测试（见 2.2）
- 改动文件已通过 clang-format 16.0.6 检查；clang-tidy（LLVM 19，`readability-identifier-naming`）对全部改动的 C++ 翻译单元 0 诊断；仓库自定义 clang-tidy 插件（需 LLVM 18）与 IWYU（需 clang-17 配套数据库）本地未构建/未执行，`.cu` 不在 CPU lint 覆盖范围内

### 尚未完成（需要 ≥36GB 显存，建议 48GB 卡）

- 官方 `scripts/test_config.json` 中在 32GB 上 OOM、需 ≥36GB 显存的 bs=80 单卡配置：`2`（fp32 无 recompute）、`2_bfloat16`（bf16 无 recompute）、`2_recompute_block2_bfloat16`（bf16 block recompute）——需在 48GB 卡（L40S / RTX A6000，或 A100 40GB 边界）上补测 Loss/TPS/耗时/显存/kernel 计数
- 官方完整 `test_config.json` 中的多卡配置（8_proc / TP / PP / CP / zero / lora / checkpoint / qwen3 / mixtral 等）需要 ≥8 卡环境，不在单卡验收范围
- 官方配置下 `PROFILE_MODE`（`RUN_PROFILE_TEST=true`）的 profile 归档与最终报告定稿（当前性能分析以 nsys 为准）
- 加分项 8%–12%：当前 bs=80 BF16 实测 −5.3%、fp32 −2.8%，如后续继续优化（例如消除 RoPE 反向 reshape 物化或融合布局拷贝）再复测

### 已完成（RTX 5090 32GB，本轮补齐）

- 5090（sm_120）构建 + 全量 ctest 381/381 通过（并行超时的 8 个用例单独重跑全部通过）
- 官方 `run_models_and_profile.bash`（自定义单卡可运行子集配置）3/3 用例通过，`compare_loss.py`/`compare_tps.py` 各 2/2 通过
- 官方 bs=80 配置 `2_recompute_uniform2`（fp32）与 BF16 uniform recompute（5120 tokens/step）view vs legacy A/B：Loss 一致、耗时 −5.3%/−2.8%、显存峰值更低
- bs=80 nsys kernel 计数对比（总 kernel 4819 → 4112，Slice/Transpose 前向搬运 530 → 0）与 Feedback 汇总（物化 64 次）
- 显存阈值扫描：确定 32GB 可运行条件与无 recompute/block recompute bs=80 的 ≥36GB 需求

### 其他未覆盖范围

- `as_strided` 通用视图接口、跨设备视图
- RoPE 反向 reshape 梯度物化（32 次 gather）与 attention 输出布局拷贝（16 次 gather）的进一步消除（需要通用 strided `view` 推断或融合 kernel；当前已如实记录在 feedback 中）
- `Function` 的 `BackwardPartial` 在 grad_output 非连续且算子不允许时的行为沿用原有物化语义

---

## 5. 风险

| 风险 | 对策 |
| --- | --- |
| 核心类改动波及面广 | 分多个 commit 递进，每步可独立编译并跑全量 ctest |
| 算子 kernel 假设连续 | 集中兜底 + 逐个改造，改造后与稠密路径、PyTorch 参考值三方对拍 |
| 视图别名引入隐蔽 bug | 补充别名写（Fill）、strided 梯度与渐变对拍测试 |
| 非 CPU/CUDA 后端不支持 strided | `Apply` 集中按设备判断并物化，纯视图算子保持零拷贝；Fake privateuse1 用例覆盖 |
| 官方 bs=80 中无 recompute / block recompute 配置依赖 ≥36GB 显存 | 32GB 上已完成可运行配置（官方 uniform2 fp32 与 BF16 uniform2）并与基线 A/B；剩余 3 个配置需 48GB 卡按 3.2 节命令补测 |
| 文档与代码不一致 | 每次提交同步更新本文档第 3、4 节与 `工作计划.md` |
