# InfiniTrain Tensor View 与 Stride 技术报告（中期初版）

> **赛题**：2026 秋季启元人工智能大赛 — 训练系统赛道 题目 1（InfiniTrain View / Stride / Transpose 功能开发）
> **队伍**：`eueueq`｜**成员**：徐政中（队长）、陈天钦、李轩
> **随附合规文件**：[HONOR_CODE.md](../../HONOR_CODE.md) · [REFERENCE.md](../../REFERENCE.md)

**中期进展结论**　本分支已完成 Tensor Storage/Stride 解耦、基础零拷贝视图、5 类核心算子 CPU/CUDA 非连续适配、Autograd 反向与优化器更新闭环，以及可扩展 Feedback 诊断与回退开关，并已默认开启共享视图（CPU、CUDA 常规、SP 与 CP 单测全部 0 失败）。在赛题参照配置 `#8 Llama-3.2-1B BF16（80 × 64）` 上，每步目标搬运核从 `417` 次降至 `16` 次（**减少 96.16%**）；单卡三轮配对中基线与本版步时中位数分别为 `444.52 ms` 与 `380.56 ms`，配对步时降幅中位数为 **14.47%**（配对吞吐中位数 **+16.92%**），CUDA 内存池 `used` 高水位下降 **839.1 MB**（按 `1 MB = 10^6 B` 计）。作为中期初版，当前已定位 4 类待收敛项（另外 6 个单卡配置吞吐中位数下降、部分配置显存峰值上升与 OOM、8 项 BF16 Loss 超限、双卡 SP 默认 P2P 的 memcheck 报错）；全量 440 项矩阵中已有 320 项完整配对、254 项同时通过 Loss 与吞吐判据，将在结赛前逐项收敛并完成指定评测平台验证。

| 对象 | 版本与证据 |
| --- | --- |
| 基线 | `9df8a0ce764ca5976d24911c77b763a3a8004c87` |
| 受测源码 | `46ed42d314d607b7a03041987c58e5ac34ce887d`，默认开启共享视图 |
| 训练记录 | [440 项模型结果](model_matrix.csv) · [21 对单卡重复测量](single_gpu.csv) |
| 复现入口 | [构建与复测](#reproduction) · [仓库测试配置](../../scripts/test_config.json) |

## 1. 设计文档：从一个转置看共享与复制

令 `x` 为按行连续的 `[3, 4]` 张量，按行填入 0 到 11。下表中的偏移和步长都以元素为单位。切片只选中每行的第 2 至第 4 列。

| 表达式 | 尺寸 | 步长 | 存储偏移 | 与 `x` 共享存储 |
| --- | --- | --- | ---: | --- |
| `x` | `[3, 4]` | `[4, 1]` | 0 | 是 |
| `y = x->Narrow(1, 1, 3)` | `[3, 3]` | `[4, 1]` | 1 | 是 |
| `z = y->Transpose(0, 1)` | `[3, 3]` | `[1, 4]` | 1 | 是 |
| `z->View({9})` | — | — | — | 步长不兼容，明确报错 |
| `z->Reshape({9})` | `[9]` | `[1]` | 0 | 否，按逻辑顺序复制 |

例如 `z[1, 2]` 的存储下标为 `1 + 1×1 + 2×4 = 10`，与 `x[2, 2]` 指向同一元素。展平后得到 `[1, 5, 9, 2, 6, 10, 3, 7, 11]`。若对 `z` 的每个元素传入单位梯度，`x` 每一行收到 `[0, 1, 1, 1]`。这也是区分按逻辑顺序复制和直接拷贝一段物理内存的最小用例。

### 1.1 存储、布局、别名与生命周期

[Tensor](../../infini_train/include/tensor.h) 通过 `shared_ptr<TensorBuffer>` 持有底层分配。缓冲区统一管理设备、容量、指针、借用状态与写版本号；每个 `Tensor` 独立保存尺寸、步长与元素单位的存储偏移。只要仍有视图或作用域内的访问对象持有缓冲区，释放原 `Tensor` 不会使视图悬空。

[布局检查](../../infini_train/src/tensor_storage.cc) 在建立视图时验证尺寸、元素数、偏移和最大可达地址。非空张量忽略长度为 1 的轴，按正步长从小到大证明各轴覆盖区间互不重叠。零步长广播可以重复读取同一地址，不能证明安全的正步长重叠布局会被直接拒绝。旧的字节窗口接口使用相对父张量的字节偏移，不能与元素级 `StorageOffset()` 混用。

- `IsContiguous()` 和 `is_contiguous()` 收敛在框架层，判断逻辑顺序能否按行紧排；非零偏移本身不破坏连续性。连续输入的 `Contiguous()` 直接复用原存储，需要独立副本时不能只依赖该调用。
- `ReadLayout()` 返回的指针已包含存储偏移，内核只需累加各轴索引与步长的乘积。`BeginWrite()` 管理受控写访问：合法写入对共享别名立即可见并递增版本号；广播重叠写、活跃计算图中的受保护写与冲突借用会被拦截。
- 访问对象应在当前流提交完设备工作后再结束作用域。CUDA 缓冲区用流与事件维护跨流先后依赖（默认流路径延迟创建事件）。直接获取外部可写裸指针可能绕过版本更新，框架会标记外部写风险；新算子宜使用受控访问接口。

### 1.2 与 PyTorch 视图语义的对齐边界

设计参考 PyTorch 将张量布局元数据（`TensorImpl`）与底层存储（`StorageImpl`）分离的分层思路。下表汇总本分支公开接口在默认共享模式下的对齐状态与未覆盖边界（对应单测见 [切片与置换](../../tests/tensor/test_slice_permute.cc)、[形状推导](../../tests/tensor/test_reshape.cc)、[广播](../../tests/tensor/test_expand.cc)、[分块](../../tests/tensor/test_split_views.cc) 与 [训练测试](../../tests/tensor/test_view_training.cc)）：

| 能力维度 | 对齐状态 | 共享条件与行为 | 边界与未覆盖原因 |
| --- | :---: | --- | --- |
| `Storage` / `Sizes` / `Strides` / `StorageOffset` / `IsContiguous` | **已对齐** | 底层 `TensorBuffer` 引用计数共享；忽略单维轴步长，非零偏移不破坏连续性 | 旧字节窗口构造器仍使用相对父张量的字节偏移，不可与元素偏移混用 |
| `Slice`、`Narrow` | **已对齐** | 零拷贝移动偏移并按步长调整尺寸与 stride；`Narrow` 支持负起点 | `Slice` 使用严格半开区间和正步长，越界不自动截断；暂不支持负步长 |
| `Transpose`、`Permute` | **已对齐** | 零拷贝交换或重排尺寸与步长，反向执行逆置换 | 轴必须合法，置换不允许漏轴或重复 |
| `View`、`Reshape` | **已对齐** | 在有固定步长关系的相邻轴内拆分或合并，支持单个 `-1` 推断 | `View` 不隐式复制、不兼容时报错；`Reshape` 跨不兼容区间时按逻辑顺序复制；空张量含糊推断报错 |
| `Expand` | **已对齐** | 右对齐尺寸，通过零步长扩展单例轴，`-1` 保留已有轴；反向对扩展轴求和 | 重复地址只读，禁止通过广播视图原地写入 |
| `Split`、`Chunk` | **已对齐** | 各分段共享原存储与步长，按起点计算各自偏移；支持零长度分段 | `Chunk` 按向上取整的段宽切分，非空轴段数可能少于请求数；旧拷贝模式仅保留定宽 `Split` |
| 注意力与 RoPE 零拷贝路径 | **扩展对齐** | [CausalSelfAttention](../../infini_train/src/nn/modules/transformer/causal_self_attention.cc) 打包 QKV 切片与转置零拷贝，[RoPE](../../infini_train/src/nn/modules/transformer/utils.cc) 奇偶/半维切片零拷贝，GQA 通过 `ExpandAsRepeat` 共享头视图 | `ExpandAsRepeat` 后续跨广播轴与头轴合并的 `Reshape` 仍会触发物化 |
| `as_strided` / 负步长 / 任意重叠写 | **暂未实现** | 仅开放安全非重叠正步长与零步长广播视图 | 避免引入无界访存与未定义原地写语义，超出本期基础闭环范围 |
| 归约 `Sum` 与激活检查点 | **部分对齐** | 共享模式支持浮点末轴 `Sum`；激活检查点默认走重入模式以保留保存张量版本校验 | 重入检查点限单输出，需校验版本的张量应显式传入；非重入保存钩子须在复制模式下构图 |
| 非 CUDA / 指定评测后端 | **待硬件验收** | 元数据、布局分发、Autograd 与 Feedback 均在框架层实现，与后端解耦 | 本期仅完成 CPU 与 NVIDIA CUDA 实测，其他后端待指定平台到位后接入 |

## 2. 算子适配边界、Feedback 与反向闭环

### 2.1 核心算子 Stride 适配与回退边界

[LayoutPlan](../../infini_train/src/layout_dispatch.cc) 在算子入口统一检查参数的读写角色、设备和别名，再决定直接消费或局部物化。能表示某种布局与能直接消费它是两个独立条件，决定复制成本的是后续消费者：

| 算子类别 | 非连续执行方式 | 边界与触发物化/拒绝的原因 |
| --- | --- | --- |
| **Elementwise Unary / Binary** | 连续输入走紧排内核；支持的跨步路径按操作数分别寻址，双侧广播反向分别归约 | 仅支持浮点及部分 `INT64` 比较/运算；CUDA 受最大支持维度与 `INT32_MAX` 元素数约束，跨类型仅支持浮点提升 |
| **Cast / Fill** | 按逻辑下标直接读写；浮点间 `Cast` 保留梯度边，`CastFrom` 同存储覆盖前按需取快照 | 广播重叠目标不可写；非浮点类型不支持梯度传递 |
| **Linear / Matmul / BMM** | [MatrixPlan](../../infini_train/src/matrix_layout.cc) 为各操作数计算转置标志、Leading Dimension 与批步长，映射至 Eigen / cuBLAS | 仅支持 FP32（CUDA 另支持 BF16/FP16）；矩阵行/列尺寸或批次数超出 `INT32_MAX` 时直接拒绝；Leading Dimension 超出 `INT32_MAX`、`Linear` 行前缀步长不均匀、`Matmul/BMM` 批前缀步长不均匀、CUDA 零批步长或二维步长不满足 BLAS 约束时，仅对受影响操作数局部物化 |
| **LayerNorm / RMSNorm** | `LayerNorm` 原生处理 3D `[B, T, H]` 非连续输入与上游梯度并保留稳定方差归约；`RMSNorm` 组合算子并在 FP32 下归约，见 [归一化测试](../../tests/tensor/test_norm_views.cc) | `LayerNorm` 固定归约末轴且要求 3D 输入与 1D 权重/偏置（FP32，CUDA 含 FP16/BF16）；保存的 `mean`/`rstd` 须连续 FP32 |
| **通信、序列并行与其他稠密算子** | [张量并行](../../infini_train/src/nn/parallel/tensor_parallel.cc) 与上下文并行在集合通信边界（如 batch/seq 转置后）显式准备连续缓冲区；`Concat`、`Stack` 与 `RepeatInterleave` 在反向传播中自动物化非连续上游梯度 | `Softmax` 等仅支持连续布局的算子在前反向均拒绝非连续输入；`Concat`/`Stack` 前向同样拒绝非连续输入；通信边界、跨广播轴 `Reshape` 与显式 `Contiguous()` 触发物化拷贝并在 Feedback 中记录 |

### 2.2 追踪调用与双模式回退

[Feedback 接口](../../infini_train/include/layout_dispatch.h) 按执行线程提供有容量上限的结构化记录，可在已有 C++ 调用点配合 `LayoutGuard` 使用（假设 `x` 与第 1 节相同）：

```cpp
auto feedback = std::make_shared<infini_train::Feedback>(64);
{
  infini_train::LayoutGuard guard({.feedback = feedback});
  auto z = x->Narrow(1, 1, 3)->Transpose(0, 1);
  auto flat = z->Reshape({9});
}
// Inspect feedback->records and feedback->dropped.
```

记录包含算子名、父调用关系、前后向、参数角色、尺寸、步长、偏移、存储标识及版本，先看执行路径（直接执行、物化拷贝、旧实现或拒绝），再结合原因、目标核与复制字节数定位开销。异步设备状态仅表示工作已提交；记录容量不足时需查看 `dropped`，统计 GPU 实际活动仍需配合 Profiler。

每个新线程默认启用共享视图。要恢复旧式拷贝切片和转置，在构图前创建 `infini_train::LayoutGuard guard({.shared_views = false});`，离开作用域后自动恢复；反向沿用构图时的策略。旧模式仅保留定宽 `Split` 等已有接口；强制回退选项仅影响允许回退的算子，关闭记录不会切换共享策略。

### 2.3 反向传播与参数更新

[Autograd](../../infini_train/src/autograd/function.cc) 按从反向根可达的边收集梯度贡献：切片把梯度散射回原位置，置换使用逆置换，`Split` 只等待参与计算的输出，多个重叠切片的梯度在交集相加，`Expand` 对本节点引入的广播轴归约（例如 `[1, 3]` 扩成 `[4, 3]` 后，上游全 1 产生 `[4, 4, 4]` 的单行梯度）。在 CUDA 路径下，对满足条件的完整切片分区通过 [layout_copy.cu](../../infini_train/src/kernels/cuda/layout_copy.cu) 合并写回，避免逐段分配整张梯度：2 路或 3 路完整切片走 `SliceMergeKernel`，带 RoPE 奇偶切片的完整 Q/K/V 5 路输入走融合 `QkvMergeKernel`。

保存张量及其关联存储版本在反向前接受检查，并预检叶参数与梯度绑定的存储不与保存张量或彼此重叠。共享视图模式下，[AccumulateGrad](../../infini_train/src/autograd/accumulate.cc) 在首次建立叶梯度时按逻辑顺序生成独立连续副本，多消费者入边也会先隔离副本再累加，防止逆转置等视图引用调用方种子或跨分支别名覆盖。两种布局模式都依据生产者支持的精度处理 AMP 分支，序列并行 `Linear` 保留 FP32 梯度至合并阶段；若前两支已用 BF16 相加，后续提升精度无法恢复丢掉的低位，分支到达顺序仍会影响结果。

[优化器](../../infini_train/src/optimizer.cc) 对原始参数去重并预检更新目标，SGD 和 Adam 更新叶参数；Adam 为有梯度的参数分别维护步数和矩状态，非连续 Adam 目标和冲突别名会被拒绝。复合视图、钩子、共享参数与混合精度回归见 [训练测试](../../tests/tensor/test_view_training.cc)。

## 3. 验证结果

### 3.1 构建、单测、数值对照与内存消毒

验证平台使用共享 NVIDIA A100 80 GB、GCC 13.3、CMake 3.31.6、Ninja、CUDA 13.1 和 NCCL 2.28.9。CPU 使用 Release，关闭 OpenMP、CUDA 与 NCCL；CUDA 版本开启这三项，构建类型留空；单测关闭 `PROFILE_MODE`。受测源码在独立工作区重新构建，核对了运行程序、实际加载库和测试状态。

| 本次复测 | 通过 | 跳过 | 失败 | 计数方式 |
| --- | ---: | ---: | ---: | --- |
| CPU | 565 | 29 | 0 | CTest 项 |
| CUDA 常规 | 565 | 3 | 0 | 双卡可见，10 个测试程序内的 GTest 用例 |
| 序列并行（SP） | 1 | 0 | 0 | 双卡，含转置输入、梯度和精度检查 |
| 上下文并行（CP） | 75 | 0 | 0 | 15 种配置各 5 例，使用 2、4 或 8 卡 |

CPU 跳过项依赖加速器，CUDA 跳过 3 个 CPU 专用用例。**不同层次的计数不重复相加。** `clang-format 16.0.6` 和 Black 通过；`clang-tidy 18` 加项目插件与 `IWYU 0.21` 分别检查 CPU 配置的 196 个及 CUDA 配置的 201 个 C++ 翻译单元，均通过；26 个 `.cu` 文件由格式检查、nvcc 编译和 CUDA 测试覆盖，未直接参加这两项静态分析。

以下为同一源码此前的独立验证，未计入上表：

- 与 PyTorch `2.10.0a0` 的逐元素和广播对照在 CPU、CUDA 各检查 238 个张量、1,972 个值及 214 条 Feedback，最大绝对误差分别为 `1.19e-7` 和 `4.77e-7`；切片分区的 19 个张量和 QKV 分区的 50 个张量逐值相同（覆盖上述输入，未对所有模型、类型和布局做穷举对照）。
- CPU 的 ASan、UBSan 与 LSan 联合测试通过 565 项、跳过 29 项；CUDA 9 个常规目标在 memcheck 和 synccheck 下各通过 548 项、跳过 3 项，未报告错误，memcheck 泄漏 `0 B`。
- **已知异常（SP 严格 memcheck 失败）**：双卡默认 P2P 首次 `ReduceScatter` 创建通信环时，两次使用不同构建的 NCCL 2.28.9 均在 `p2pMap` 报告 94 条 CUDA 704，退出码 86，泄漏 `0 B`；SP `synccheck` 通过。该现象已定位到这一调用栈，其他通信错误仍需单独排查。

### 3.2 全量 440 项模型训练矩阵

2026-12-24 使用仓库 [runner](../../scripts/run_models_and_profile.bash) 和原配置参数，覆盖 GPT-2、Llama、Qwen3、Mixtral 的 220 个模型与配置组合，每项按普通和 PROFILE 两种模式分别计数，共 440 项。按模型、组和 ID 拆分执行，基线与本版使用相同的卡序和输入，取首个双方普通和 PROFILE 均完整、日志与程序身份可核对的运行组；无合格配对时按末次候选状态记录，普通和 PROFILE 不交叉比较。

**按运行模式汇总：**

| 模式 | 计划 | 完整配对 | Loss 通过 | 吞吐通过 | 两者通过 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 普通 | 220 | 160 | 155 | 104 | 99 |
| PROFILE | 220 | 160 | 157 | 158 | 155 |
| 合计 | 440 | 320 | 312 | 262 | 254 |

**按模型家族汇总（基于 [model_matrix.csv](model_matrix.csv)）：**

| 模型 | 计划项 | 完整配对 | Loss 通过 | 吞吐通过 | 两者通过 | 缺配对原因 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| GPT-2 | 194 | 194 | 191 | 160 | 157 | 无 |
| Llama 3 | 194 | 98 | 97 | 77 | 76 | 可用显存预检阻断 46 · OOM 41 · 缺基线 4 · 同组失败 3 · 依赖缺失 2 |
| Mixtral | 24 | 24 | 24 | 21 | 21 | 无 |
| Qwen3 | 28 | 4 | 0 | 4 | 0 | 可用显存预检阻断 24（4 项完整配对均在 BF16 Loss 超限） |

本次从两侧模型日志重新调用 [compare_loss.py](../../scripts/compare_loss.py) 与 [compare_tps.py](../../scripts/compare_tps.py)，共核对 3,700 个配对训练步，学习率记录一致。Loss 按每步绝对差判断（FP32 上限 `1e-5`、BF16 上限 `1e-2`）；吞吐排除步号 1 后取 tokens/s 算术平均，较基线下降超过 20% 判失败。共享负载和并行调度影响了吞吐，该批次用于矩阵判定，单卡重复测量另列。

- **8 项 Loss 超限**均为 BF16：普通模式涉及 `#3`、`#167`、`#168`、`#179`、`#186`，PROFILE 涉及 `#167`、`#179`、`#186`，最大绝对差为 `#167` 普通模式的 `0.046354`。控制归约次序的复查不能抵消自然运行的失败。
- **58 项吞吐未达标**（其中普通模式 56 项，PROFILE 2 项）：序列并行 `#17`、`#19`、`#29` 两种模式的 Loss 均通过，但 `#17`、`#29` 普通吞吐分别下降 22.93%、28.69%。
- **120 项缺完整对照**：末次候选 OOM 41 项，同组另一模式失败 3 项，缺合格基线 4 项；另有 70 项因可用显存低于必要下界未启动，2 项因 `#172` 未生成第 30 步断点导致 `#174` 未启动（预检受阻和实际 OOM 分开记录）。
- **断点恢复边界**：`#169`、`#170` 主对照共用基线第 30 步断点；若双方分别从自己的断点恢复，`#169` 另有普通 9/20 步、PROFILE 11/20 步超限，不能根据公共起点结果推断保存再恢复完全一致。

[模型明细](model_matrix.csv) 用 `case` 关联本报告编号，`model + group + test_id` 标识仓库配置。`PASS_CORRECTNESS` 只表示 Loss 通过，吞吐需另看 `tps` 列；无完整配对时留空，不将缺测填成零值。各次尝试的原始日志、权重和断点不随源码分发。

### 3.3 同卡三轮重复测量

为区分大批次与小批次，每个配置取三轮在同一张卡上串行执行的普通模式对照。原实验轮换三个版本的执行顺序，下表只取基线和本版的配对，采样期间这些组未发现其他计算上下文。每次取第 2–10 步均值，表中步时为各自三轮中位数，吞吐变化为各轮配对比值的中位数及范围，完整原始均值与运行编号见 [单卡测量](single_gpu.csv)。

| 编号与模型 | 精度 | 基线 ms/步 | 本版 ms/步 | 吞吐变化中位数 | 三轮范围 |
| --- | :---: | ---: | ---: | ---: | --- |
| `#1` GPT-2 | FP32 | 31.34 | 33.37 | −6.22% | −9.94% 至 −5.28% |
| `#2` Llama | FP32 | 164.65 | 166.73 | −1.21% | −1.41% 至 +0.09% |
| `#3` GPT-2 | BF16 | 31.46 | 35.89 | −12.48% | −14.35% 至 −11.15% |
| `#4` Llama | BF16 | 81.71 | 94.13 | −13.76% | −16.96% 至 −11.26% |
| `#8` Llama | BF16 | 444.52 | 380.56 | **+16.92%** | +16.63% 至 +17.13% |
| `#189` Mixtral | FP32 | 264.62 | 274.79 | −1.26% | −6.54% 至 −0.94% |
| `#190` Mixtral | BF16 | 297.91 | 341.36 | −12.79% | −12.98% 至 −11.37% |

`#8` 是 Llama-3.2-1B，batch 80、序列长 64，每步 5,120 tokens。基线与本版步时中位数分别为 `444.52 ms` 与 `380.56 ms`，三轮配对步时下降 `14.26%` 至 `14.63%`（降幅中位数 **14.47%**）；吞吐中位数从 `11,518.00` 增至 `13,453.78 tokens/s`（配对增幅中位数 **+16.92%**），三轮最大 Loss 绝对差 `0.001474`。`#3` 有一轮 Loss 超限，表中仍保留该次测量。受共享环境和三轮样本量限制，这些数据用于开发分析，不能外推为所有训练场景的收益。

### 3.4 Nsight Systems 与显存分析

在单独的普通模式轨迹中，按训练步关联 CUDA 提交与设备活动。第 10 步末尾部分 Adam 事件缺少设备时间戳，故只取第 2–9 步的完整窗口。下表是 `#8` 每步均值；耗时是所列设备活动的时长之和，不能直接相加减推算端到端步时。

| 指标 | 基线 | 本版 |
| --- | ---: | ---: |
| Slice 前向 / 反向核次数 | 145 / 112 | 0 / 0 |
| 转置核次数，含反向 | 160 | 0 |
| `QkvMergeKernel` 次数 | 0 | 16 |
| 上述目标核合计耗时 | 44.536 ms | 1.695 ms |
| 布局 gather 次数 | 0 | 112 |
| 显式同卡设备内复制（D2D）次数 | 0 | 212 |
| D2D 字节数 | 0 | 8,888,000,512（8.89 GB，按 `1 GB = 10^9 B` 计） |
| D2D 耗时 | 0 | 10.232 ms |

计入替代切片梯度操作的 `QkvMergeKernel` 后，目标核减少了 `1 − 16/417 = 96.16%`；若再纳入新增的 112 次 `gather`，按这几类核统计的降幅为 `69.30%`。结合源码实现，新增复制的典型来源包括：
- **布局 gather 路径**：GQA `RepeatKVHeads` 跨广播轴 `Reshape`、注意力输出转置后的显式 `Contiguous()`，以及 [MatrixPlan](../../infini_train/src/matrix_layout.cc) 遇到不均匀批步长或不支持步长时的操作数局部打包；
- **显式 D2D 路径**：共享视图模式下 [AccumulateGrad](../../infini_train/src/autograd/accumulate.cc) 叶梯度首次建立时的独立连续写回、[Function::BackwardPartial](../../infini_train/src/autograd/function.cc) 多消费者反向边隔离拷贝，以及 `ContiguousCopy::Backward` 等逻辑复制路径。

各项来源的精确拆解占比尚待下一阶段细分 Profile 验证。在大 batch `#8` 上，零拷贝收益显著超过新增复制成本，配对步时下降 14.47%；而在小 batch 配置上，原有 Slice/Transpose 占比本就较低，新增复制与分发开销盖过了零拷贝收益，导致吞吐回退。判断优化是否有净收益时应同时检查这些成本和训练步时。

独立分配记录按 CUDA 内存池 **`used`（实际使用量）** 高水位比较（按 `1 MB = 10^6 B` 计）：`#8` 从 `37,532,631,052 B` 降至 `36,693,508,108 B`（**下降 839.1 MB**），但 `#1` 增加 `69,257,728 B`（**+69.3 MB**），`#2` 和 `#4` 各增加 `929,038,336 B`（**+929.0 MB**）。池保留量（`reserved`）、实际使用量（`used`）和整进程显存是不同口径；`used` 水位上升主要需排查反向隔离副本与视图延长父存储生命周期的影响。现有结果尚未满足各配置显存峰值不高于基线的目标。

<a id="reproduction"></a>

## 4. 构建与复测

在基线和受测源码上分别使用独立的源码目录、构建目录和输出目录。`Tensor` 与 `Function` 的布局发生变化，切换版本时要重编依赖它们的程序。以下命令从仓库根目录执行。需要子模块、CMake 3.28 或更高版本、Ninja、C++20 编译器，GPU 测试还需要 CUDA、NCCL 和可见设备。

```bash
git submodule update --init third_party/eigen third_party/gflags third_party/glog third_party/googletest
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_SCAN_FOR_MODULES=OFF -DBUILD_TEST=ON -DPROFILE_MODE=OFF \
  -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DUSE_OMP=OFF
cmake --build build/cpu -j 8
ctest --no-tests=error --test-dir build/cpu --output-on-failure

cmake -S . -B build/cuda -G Ninja -DCMAKE_CXX_SCAN_FOR_MODULES=OFF \
  -DBUILD_TEST=ON -DPROFILE_MODE=OFF -DUSE_CUDA=ON -DUSE_NCCL=ON -DUSE_OMP=ON
cmake --build build/cuda -j 8
export NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=2
ctest --no-tests=error --test-dir build/cuda -L cuda -E 'ContextParallelCUDA|SequenceParallelCUDA' -V
ctest --no-tests=error --test-dir build/cuda -R '^SequenceParallelCUDA' -V
ctest --no-tests=error --test-dir build/cuda -R '^ContextParallelCUDA' -V
```

以上单测选择器对应本版。基线没有新增的 SP 测试。常规测试使用两张可见卡以覆盖跨卡复制，SP 使用两卡，完整 CP 组需要八卡。可通过 `CUDA_VISIBLE_DEVICES` 分别选卡。单卡运行时请单列跨卡跳过。

### 模型运行与日志配对

准备好配置中指定的数据、模型权重及 LoRA 权重，安装 `jq`。下例生成独立配置，保留原测试参数。请在运行前检查生成配置中的输入文件位置。**runner 会清空构建目录和断点目录**，仅使用新建的专用目录。下例按默认配置的 `cmake ..` 要求在源码根下新建构建目录。

```bash
cd scripts
out=$(mktemp -d)
build=$(mktemp -d "$PWD/../build-models.XXXXXXXX")
jq --arg build "$build" --arg out "$out" '
  .variables.BUILD_DIR = $build |
  .variables.LOG_DIR = ($out + "/logs") |
  .variables.CKPT_ROOT_DIR = ($out + "/checkpoints") |
  .variables.RUN_CTEST = "false" |
  .variables.RUN_PROFILE_TEST = "true"
' test_config.json > "$out/config.json"
MAX_TEST_ATTEMPTS=1 bash run_models_and_profile.bash --test-config "$out/config.json"
```

以上命令运行整套配置。复查单组可追加 `--only-run basic`。本报告按模型组、测试 ID 和模型拆分原配置，单测单独执行，普通与 PROFILE 使用独立构建。每次尝试分配独立输出根目录，多进程任务按进程数分配总计 32 个 OpenMP 线程。恢复训练需先保留同一组上游保存的断点。

以 `#8` 为例，在各自的日期与版本输出目录内，按下面的文件对应关系查找记录。

| 内容 | 路径或字段 |
| --- | --- |
| 运行元数据 | `logs/run_metadata.log` 中的 `RUN_ID`，基线与本版分别对应 CSV 中的 `baseline_run_id`、`view_run_id` |
| 普通训练 | `logs/basic/llama3_2_bfloat16.log` |
| PROFILE 训练 | `logs/basic/llama3_2_bfloat16_profile.log` |
| 对应 rank 的汇总与事件 | `profile_logs/basic/llama3_2_bfloat16_profile_llama3.report.rank0` 与同前缀的 `.records.log.rank0` |

历史训练在提交前执行，元数据中的本版 HEAD 为 `8929545`。当时应用的源码补丁与上述受测源码相对该提交的差异逐字节一致，可用下列命令核验，预期 SHA-256 为 `54c648c1a8cc0501876c33351ecf2634787164e50ba0c99884c43188513cc896`。

```bash
git diff --binary --full-index 8929545 46ed42d -- infini_train tests | sha256sum
```

在配置里设置 `variables.COMPARE_LOG_DIR` 可触发普通日志比较。runner 会继续执行后续步骤，需检查比较器本身的返回码。建议分别准备只有同模式模型日志的两个目录，按原 basename 一一配对，避免混入构建或测试汇总日志。[日志收集脚本](../../scripts/compare_utils.py) 默认忽略 `_profile.log`，对比 PROFILE 时须在**单独的对照目录**中把两侧文件都映射为去掉 `_profile` 的同名文件，保留精度后缀且不改原始日志。

```bash
# Run from scripts/ with the two prepared directories.
python3 compare_loss.py "$baseline_logs" "$view_logs"
python3 compare_tps.py "$baseline_logs" "$view_logs"
```

对 `#8` 另用 Nsight Systems 采集普通模式的单卡命令。保持原始实参与工作目录，在训练命令前加 `nsys profile --trace=cuda --output=llama_view`，再用 `nsys export --type=sqlite llama_view.nsys-rep` 导出。基线与本版分别命名。用每步内存池高水位重置和读取界定窗口，按关联 ID 对齐 CUDA API 与设备活动。分别统计 Slice 前后向、转置（两种方向都可能显示为 `TransposeForwardKernel`）和 `QkvMergeKernel`，另计 gather、D2D 及其持续时间，检查末步事件是否完整。

## 5. 结赛前收敛计划

1. **细分开销并消除冗余复制，扭转小批次吞吐回退**：针对小批次分开测量布局整理、叶梯度写回、多消费者反向边隔离与算子提交的精确占比，补齐 5 类核心算子单算子微基准；优化叶梯度写回、多消费者反向边隔离等路径，减少冗余 D2D 复制，推进 GQA 重复头免物化消费。
2. **压降显存峰值至不高于基线**：排查 `#1`（+69.3 MB）、`#2`/`#4`（各 +929.0 MB）的 `used` 水位上升和 41 项 OOM，定位延长父 `TensorBuffer` 生命周期的视图引用与临时隔离副本，使全配置显存峰值不高于基线。
3. **收敛 BF16 数值偏差、断点自恢复与 SP memcheck**：复核 8 项 BF16 Loss 超限配置与 `#169` 自恢复轨迹中的舍入与归约次序；专项排查双卡 SP 默认 P2P 下 NCCL `p2pMap` 触发的 CUDA 704。
4. **补齐全量矩阵与指定评测平台验收**：在空闲显存充足环境下补齐显存受阻、断点缺失及缺少基线的 120 项配置；待主办方指定评测平台到位后接入 `InfiniTrain-Backends` 完成跨后端验收，持续配合 Reviewer 意见推进合入。
