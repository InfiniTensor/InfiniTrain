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

浮点逐元素 Add/Sub/Mul/Div/Neg 对视图直接按步长读取。二元入口保留框架既有的右操作数向左操作数广播规则。FP32 与 BF16 的互转可直接读非连续源。LayerNorm 前向可按三维步长读取输入，反向及 RMSNorm 的未适配子算子会先物化。Linear 遇到仅交换两轴的密集权重时，可复用底层权重并反转转置标记。矩阵乘在矩阵轴可由转置标记和 leading dimension 表达且批次可分组时，比较可合并的批量维度，选择一次能处理最多矩阵的分组。MACA BF16 保留连续 GEMM 数值路径，此决定来自同一 GPT‑2 权重和输入的直接对照。

在当前 shell 设置 `INFINITRAIN_LAYOUT_FEEDBACK=1` 并启用 INFO 输出（例如 `GLOG_logtostderr=1 GLOG_minloglevel=0`），日志列出算子、行为、尺寸、步长和偏移。未注册直接入口的布局由框架物化，再调用原 kernel。SGD、Adam 原位目标需要写回到原视图。设备端单个步长拷贝支持最高 12 维，其他布局保留通用迭代器。

`INFINITRAIN_LEGACY_VIEWS=1` 可切回已有 Slice、Transpose、Split kernel，`INFINITRAIN_PACK_GEMM=1` 可独立关闭直接步长 GEMM。这些诊断开关在进程启动前设置。

参照 [PyTorch Tensor Views](https://docs.pytorch.org/docs/stable/tensor_view.html)、[torch.as_strided](https://docs.pytorch.org/docs/stable/generated/torch.as_strided.html)、[TensorImpl](https://github.com/pytorch/pytorch/blob/main/c10/core/TensorImpl.h) 和 [StorageImpl](https://github.com/pytorch/pytorch/blob/main/c10/core/StorageImpl.h)。
