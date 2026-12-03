# InfiniTrain 张量视图

## 存储和布局

`TensorBuffer` 继续管理分配、设备和释放流。每个 `Tensor` 单独保存尺寸、以元素计的步长、起始字节偏移和元素总数。公开的 `StorageOffset()` 返回元素偏移，`DataPtr()` 指向视图第一个元素。逻辑坐标对应底层存储的元素下标为 `StorageOffset() + sum(index[d] * Strides()[d])`。每个视图持有同一份存储的共享所有权，因此释放父张量后子视图仍有效。

构造别名时检查 rank、负步长、偏移对齐、最后可达元素和空张量。连续性允许忽略尺寸为 1 的轴。空视图没有可访问的元素。元数据接口集中在 `tensor_layout.cc`。

## View 和 Copy

| 调用 | 存储与反向语义 |
|---|---|
| Slice、Narrow | 正步长切片共享存储。反向在原形状的零梯度中按切片步长写回。 |
| Transpose、Permute | 交换或重排尺寸和步长。反向执行逆变换。 |
| View、Reshape | 在连续的物理维度段内拆分或合并轴。无法跨接步长缺口时，View 抛出异常，Reshape 进行一次逻辑顺序拷贝。 |
| Expand | 扩张维的步长为零。反向沿新增或广播的轴求和。 |
| Chunk、Split | 通过 Narrow 返回共享存储的分段。反向只依赖本次输出所达的单根计算图。 |
| Contiguous | 输入连续时直接返回自身，其余布局物化，保留梯度路径。 |
| Fill、CopyFrom | Fill 对广播位置写相同值。CopyFrom 拒绝对广播目的地的多值写入，重叠别名拷贝先保存源的快照。 |

普通可写视图上的填充和优化器写回对其基张量可见。基础对照包括父子别名、转置后切片、带孔布局、空切片、无法共享的 reshape、重复使用一个分段和未使用的兄弟分段。当前不提供负步长、通用公开 as_strided 接口、PyTorch 的全部 inplace 版本计数及高阶自动微分。原来由多个根分别送回梯度的节点仍走框架原有的等待逻辑。

## 算子与诊断

MACA 插件随核心源码放在 `integrations/maca`。使用 Backends 的 CMake 入口时，将可选源文件加到现有 MACA 目标，standalone CPU 和 CUDA 构建沿用相应设备实现。运行时通过 Dispatcher 查询设备能力。

浮点逐元素 Add/Sub/Mul/Div/Neg 对视图直接按步长读取。二元入口保留框架既有的右操作数向左操作数广播规则。FP32 与 BF16 的互转可直接读非连续源。LayerNorm 前向可按三维步长读取输入，LayerNorm 反向沿用通用布局适配。MACA 的三维 FP32 RMSNorm 对输入、权重和上游梯度直接按步长读，反向只分配请求的梯度。Linear 遇到仅交换两轴的密集权重时，可复用底层权重并反转转置标记。矩阵乘在矩阵轴可由转置标记和 leading dimension 表达且批次可分组时，比较可合并的批量维度，选择一次能处理最多矩阵的分组。MACA BF16 保留连续 GEMM 数值路径，此决定来自同一 GPT‑2 权重和输入的直接对照。

在当前 shell 设置 `INFINITRAIN_LAYOUT_FEEDBACK=1` 并启用 INFO 输出（例如 `GLOG_logtostderr=1 GLOG_minloglevel=0`），日志列出算子、行为、尺寸、步长和偏移。未注册直接入口的布局由框架物化，再调用原 kernel。SGD、Adam 原位目标需要写回到原视图。设备端单个步长拷贝支持最高 12 维，其他布局保留通用迭代器。

`INFINITRAIN_LEGACY_VIEWS=1` 可切回已有 Slice、Transpose、Split kernel，`INFINITRAIN_PACK_GEMM=1` 可独立关闭直接步长 GEMM。这些诊断开关在进程启动前设置。

参照 [PyTorch Tensor Views](https://docs.pytorch.org/docs/stable/tensor_view.html)、[torch.as_strided](https://docs.pytorch.org/docs/stable/generated/torch.as_strided.html)、[TensorImpl](https://github.com/pytorch/pytorch/blob/main/c10/core/TensorImpl.h) 和 [StorageImpl](https://github.com/pytorch/pytorch/blob/main/c10/core/StorageImpl.h)。

## 与 PyTorch 对照的范围

| 状态 | 接口或行为 | 支持范围和可执行对照 |
|---|---|---|
| 已对齐 | stride、storage_offset、共享存储与生命周期 | 步长和公开偏移以元素计，嵌套偏移累加，父视图释放后存储由剩余别名持有。tensor 套件检查子视图写回、步长和偏移。 |
| 已对齐 | 正步长基本切片、narrow、transpose、permute | 共享存储。测试覆盖带孔行、负轴、空切片、非法轴序和零切片步长。 |
| 已对齐 | view、reshape、contiguous 的浮点形状重排 | 由连续维段决定能否共享。测试要求同一布局的 view 失败、reshape 复制后按逻辑序返回，兼容布局保持别名。 |
| 已对齐 | expand、split、chunk 的常用形状和一阶梯度 | 广播维使用零步长，梯度求和；单根图可只使用部分分段。测试包括重复消费、丢弃兄弟分段和 SGD 更新。 |
| 部分对齐 | 别名写入、广播和自动微分 | Fill 写同值，CopyFrom 防止广播目的地冲突并为重叠源留快照。二元算子的广播保留框架原有的右操作数规则。inplace 版本跟踪、多根图调度及高阶梯度有各自边界。 |
| 部分对齐 | 非连续张量参与计算 | C500 上，浮点逐元素、FP32/BF16 转换和部分归一化、矩阵乘、旋转位置编码与注意力直接使用布局；未注册的 kernel 由分派器物化。TopK 有非连续输入和反向散射测试。 |
| 未实现 | 通用公开 as_strided、负步长存储布局、dtype 重解释 view、channels_last 内存格式 | Alias 是受边界检查的框架内部布局原语。公开 API 未承诺上述接口。 |

矩阵中的“已对齐”限定于该行给出的输入范围。独立数值对照位于 tests/tensor/test_tensor.cc，包含 PyTorch 参考输出、非均匀上游梯度和矩阵转置。tests/transformer/test_packed_attention.cc 以常规稠密图对照融合注意力的输出和整块 QKV 梯度，tests/transformer/test_rotary_layout.cc 检查旋转编码的三个输出及其梯度。

## MACA 注意力与诊断

学习位置编码的注意力将 Q、K、V 作为同一投影的别名。按头排列的地址表允许一次 batched GEMM 处理整个批次。Q、V 直接读取，转置 K 单独物化一次。输入末维必须连续；快路径要求矩阵起点、头偏移及行和批次步长满足 16 字节对齐。测试分别覆盖带 padding 的对齐子视图和无法进入快路径的偏移。RoPE 和分组 KV 有专用前后向 kernel，其输出含实际数值运算，应在性能报告中单列。

在进程启动前设置 INFINITRAIN_LAYOUT_FEEDBACK=1、GLOG_logtostderr=1 和 GLOG_minloglevel=0。PackedSelfAttention.qkv 报告直接读取或对齐回退，PackedSelfAttention.key 报告转置 K 的物化，分派器报告要求连续输入的 kernel 及其可写参数的回写。日志中的 dims、strides 和 offset 描述触发该决策的逻辑张量；调用统计以设备 trace 为准。

## 新算子接入

1. 只接受连续输入的只读 kernel 沿现有 Dispatcher 注册。传入非连续张量时，分派器按逻辑顺序物化，Feedback 会记录 kernel 名、形状、步长和存储偏移。
2. 支持原生 Stride 的实现注册独立的设备 kernel，由算子入口用 HasKernel 查询能力，并检查 dtype、秩、广播、矩阵对齐及后端限制。传给设备的数据指针已包含视图偏移；索引使用元素步长。入口用 layout::Report 说明直接执行、物化或回退的原因。
3. 原位算子需声明哪些参数会被写入。当前在 KernelLayoutArguments::Prepare 中登记位置，WriteBack 将同一份临时结果写回目的视图。接入测试应检查基张量上的改动、未选元素、重叠写语义和反向梯度。
4. 对照测试使用同一输入的密集独立实现。直接路径至少覆盖转置、带孔或带偏移的正步长布局；另用无法满足直接入口约束的布局检查回退。数值、是否共享底层存储、设备搬运次数分别核验。

MACA 上的 BF16 自动混合精度交叉熵将前向运算保留为 FP32。后端声明支持相应反向实现时，核心保存独立 BF16 logits 快照，并在反向加载时转为 FP32，返回 FP32 梯度。前向后改写父张量不会改变梯度；注册 saved-tensor hooks 时仍向钩子提供原来的 FP32 保存张量。两种行为由 autograd 的交叉熵测试分别验证。

### Embedding 梯度的存储与别名

对外，Embedding 的 FP32 权重梯度始终具有完整的词表形状。后端同时注册索引归约与稠密还原入口、且按形状估算可以节省空间时，反向按 token 的输入顺序累加重复行。每个词表行保存一个索引，每个输入 token 最多占用一行梯度空间。梯度拥有归约结果，反向结束后可释放或改写原始 token 和上游梯度。

Adam 直接读取这些行并更新全部参数。当前批次缺失的行以零梯度参与更新，因此历史一阶矩与二阶矩仍会衰减。普通消费者首次取得数据指针时，由共享存储在所属设备还原完整梯度，等待还原完成后发布指针。此后所有别名读写同一分配。绑定权重、多条反向边和普通优化器可通过这条路径访问完整梯度。没有对应设备入口时，Embedding 和 Adam 分别沿用已有的稠密实现。

优化器测试用独立的稠密梯度检查参数与两组历史矩，覆盖重复 token、缺失行、非连续 token 与上游梯度、反向后改写输入，以及通过梯度视图改写数据。
