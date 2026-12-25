# Tensor 视图、步幅与训练中的连续化

## 元数据约定

每个 Tensor 拥有自己的 dims、strides 和以元素为单位的存储偏移。共享 buffer 保持存储和写版本存活。逻辑坐标的存储下标等于偏移与各维坐标乘步幅之和。DataPtr 已指向逻辑原点，内核只应叠加坐标项。字节偏移构造函数和 SetData 继续服务于原有打包路径。

```cpp
auto y = x->Slice(-1, 1, 4, 2);  // x 的形状为 [3, 4]
auto z = y->Transpose(0, 1);     // [2, 3]，步幅 [2, 4]，偏移 1
auto a = y->View({6});           // 同一缓冲区，步幅 2
auto b = z->Reshape({6});        // 复制后保持逻辑顺序
```

View 从最内侧开始合并可用同一步长表达的连续子空间，匹配目标维度，忽略单例轴。不能表达时触发项目的检查机制。Reshape 会先尝试 View，失败时才整理为连续张量。Expand 的零步幅轴允许多个逻辑位置映射到同一元素。Fill 会折叠这些轴，CopyFrom 拒绝歧义写入并对同一存储的源数据创建快照。

## 布局准备和反馈

Function::Apply 在自动类型转换之后调用 TensorLayout::Prepare。Forward 与 SetupContext 使用相同的输入，反向边指向原来的张量。CUDA 逐元素算子的常用布局通过逻辑索引读取。GemmLayout 检查转置标志、主维长度和批间距。不能描述的输入交给连续化路径。CPU 通过通用步幅复制为旧内核准备输入。

要增加直接读取步幅的算子，先验证前向及保存张量的物理读地址、反向梯度写入位置、数据类型和维数上限，再放开 Prepare 中对应的布局条件。添加与强制连续化路径对照的单元测试。直接调用 Dispatcher 不会自动完成该过程。

```cpp
StrideFeedback::Enable(true);
StrideFeedback::ForceDense(false);
auto out = z->Sin();
auto events = StrideFeedback::Drain();
StrideFeedback::Enable(false);
```

事件按线程保存，包含算子名称、是否复制、原因、形状、步幅和偏移。设置 INFINITRAIN_STRIDE_TRACE=1 可输出决策。ForceDense(true) 对计算输入强制连续化，视图仍然共享缓冲区。对照旧行为需另行构建原始提交。

## 一阶梯度

反向遍历仅等待从当前损失可达的边。切片梯度写入清零后的原形状区域，逆置换还原轴顺序。Expand 对扩展轴和新增轴求和。拆分未使用的输出贡献零梯度。通过 Fill、CopyFrom 和优化器写入时，别名的共享版本递增。常规保存张量在反向取回时检查版本。直接写裸指针或自定义保存钩子不在这项保护内。

## 可选的 CUDA 注意力优化

TryPackedRotary 只接受连续、非空、FP32 或 BF16 的打包投影与同设备 FP32 常量频率，要求头维度为偶数且查询头可按键值头整分。注意力模块在交错旋转、无 QK 归一化且无上下文并行时尝试此路径，其他情况继续使用组合算子。设置 INFINITRAIN_DISABLE_PACKED_ROTARY=1 可以单独关闭融合。

前向每个线程处理一对特征，按目标 BHTD 布局直接写入旋转后的 Q、K 和展开的 V。反向使用三个输出各自的四维步幅，先归并重复头，再做逆旋转并写回打包梯度。每对特征只有一个写入者。省去的独立复制伴随着融合内核内的读写，独立搬运内核次数无法反映全部显存流量。

## 验证与边界

启用 BUILD_TEST 后运行以下命令。单元测试使用默认融合选择，环境变量只用于单独的对照训练。

```bash
ctest --test-dir build --output-on-failure -LE cuda
ctest --test-dir build --output-on-failure -L cuda
build/tests/tensor/test_tensor_cuda --gtest_filter='*LayoutTest*'
```

负步幅、任意重叠 as_strided、高阶梯度、非 CUDA 扩展后端没有在本次实现中完整覆盖。CUDA 通用复制最多支持 64 维，逐元素专用索引计划支持至多 8 维。
