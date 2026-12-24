# View 与 StrideFeedback

## Storage 和布局

CPU 和 CUDA 的 Tensor 共享引用计数的 TensorBuffer。每个别名单独保存形状、步长、偏移和梯度边。StorageOffset() 和 Strides() 的单位都是元素。DataPtr() 已包含偏移，内核只需累加每轴逻辑坐标乘步长。旧版构造函数和 SetData 的 offset 参数仍以字节为单位。最后一个别名释放前，底层分配保持有效。

| 接口 | 布局与反向语义 |
|---|---|
| Slice、Narrow | 正步长切片共享存储。Narrow 支持负轴和负起点。反向在零梯度中回填对应区域。 |
| Transpose、Permute | 成对交换或按完整排列重排形状与步长。反向使用逆变换。重复或越界轴报错。 |
| View | 允许推断一个 -1 维。合并或拆分不得跨越不连续的步长区间。不兼容时明确报错。 |
| Reshape、Flatten、Squeeze、Unsqueeze | 优先共享存储。仅在逻辑元素顺序无法用新步长表示时，先执行可微的 Contiguous。 |
| Expand | 右对齐，新增前导轴和放大的单例轴使用零步长。已有轴可用 -1 保持原长度。反向对所有被放大的轴求和，移除新增前导轴。 |
| Chunk、Split | 分块共享存储，末块可以较短。Chunk 可能返回少于所请求数量的块。反向未使用的块贡献零，重复使用同一块时累加梯度。 |

共享意味着通过别名修改数据会影响其他别名。Fill 会将零步长轴折叠至一个元素后写入。CopyFrom 拒绝向实际发生广播的目标写入，源和目标共享存储时先取快照。任意自定义重叠步长、负步长，以及前向保存之后的原地修改版本检查均未完整支持。不要在前向与反向之间修改已保存的激活。通用 CUDA 索引最多处理 16 个非单例轴。

反向传播从当前损失重新统计可达输入边，未参与损失的下游操作不阻塞梯度。存储共享不会自动合并两个叶子的梯度。多条边写入同一梯度前检查缓冲区是否私有，避免写回用户的种子张量。

## 使用 Feedback

接口位于 `infini_train/include/stride_feedback.h`。状态保存在当前线程，默认关闭。每个执行线程必须分别启用和读取，调用方负责合并线程间结果。

```cpp
using infini_train::StrideFeedback;
StrideFeedback::Reset();
StrideFeedback::Enable(true);
auto y = x->Transpose(0, 1);
auto a = y->Add(y);
StrideFeedback::ForceContiguous(true);
auto b = y->Add(y);
StrideFeedback::ForceContiguous(false);
auto events = StrideFeedback::Snapshot();
StrideFeedback::Enable(false);
StrideFeedback::Reset();
```

Snapshot 返回独立的统计副本，不持有 Tensor 或 Storage。Reset 清空记录，保留开关设置。每项按算子、输入序号、路径、原因、设备、形状、步长、元素偏移聚合，记录 calls 与 copied_bytes。后者表示已记录的物化逻辑字节，不包括临时指针表、分配对齐、显式通信等设备流量。不同事件可能涉及同一缓冲区。全局流量和运行时间需单独测量。

| 枚举 | CSV 编号 | 含义 |
|---|---:|---|
| kDense | 0 | 连续输入 |
| kView | 1 | 仅变更元数据 |
| kStrided | 2 | 内核直接读取非连续输入 |
| kMaterialized | 3 | 为兼容内核进行物化，附带原因 |

ForceContiguous 仅对 Autograd 计算入口非连续输入生效。View 保留别名语义。底层直接调用 Dispatcher 不会经过该开关。新内核可通过 Record 提交布局决策。按默认策略，未声明适配的非连续输入在执行前转为连续。对于 Matmul，cuBLAS 不支持的矩阵间距与批布局会记录专用回退原因。LayerNorm、RMSNorm 的非连续输入沿用连续化路径。

## BF16 验证方式

应区分不同起始权重的训练轨迹、同一检查点的下一步，以及固定归约顺序后的完整轨迹。Embedding 反向稳定排序并按原始位置累加，常用 Add 广播反向采用固定归约树。二者解决此次 GPT-2 测试中的重复性问题，未覆盖所有 GPU 算子。不得将单步回放通过代替原版完整轨迹对比，也不得为消除偏差修改比较脚本或放宽阈值。
