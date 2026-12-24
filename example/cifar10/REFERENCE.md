# 参考资源说明（REFERENCE.md）

本次赛题（2026 秋季启元人工智能大赛 — 赛道二 赛题二：InfiniTrain 小型视觉模型训练支持）提交的全部 C++/CUDA 算子实现、Autograd 封装、Module/Optimizer 扩展、CIFAR-10 数据集加载与 DDP 训练示例、Checkpoint 读写及数值对齐验证脚本均由参赛选手 **闫超美（启忆智存 / `yanchaomei`）** 独立设计与编写。

实现过程中参考的公开学术论文、官方框架数学定义及标准数据集规范如下：

1. **PyTorch & TorchVision 官方文档与数学定义**
   - **链接**：https://github.com/pytorch/pytorch 、https://github.com/pytorch/vision
   - **开源协议**：BSD-3-Clause
   - **参考内容**：`nn.Conv2d`、`nn.BatchNorm2d`（含无偏方差更新 `running_var` 与 train/eval 行为）、`nn.ReLU`、`nn.ReLU6`、`nn.MaxPool2d`、`nn.AdaptiveAvgPool2d`、`nn.Flatten`、`nn.init.kaiming_normal_` 及 `torch.optim.SGD`（含 `momentum` 与 `weight_decay` 更新公式）的公开数学定义与接口语义；`ResNet-18`（CIFAR-10 3×3 stride-1 stem 变体）与 `MobileNetV2`（CIFAR-10 适配 stride）的层结构与权重命名规范，用于确保与 PyTorch 参考模型的 1:1 数值对齐验证。
   - **独立开发与优化说明**：全部 CPU/CUDA 前反向内核、InfiniTrain Autograd/Module/Dispatcher 注册、`Conv2d` 零依赖自研多路径 CUDA 内核（Depthwise 专用 kernel、1×1 零 im2col Strided-Batched GEMM、分块 im2col + cuBLAS SGEMM、确定性 gather col2im、线程局部可复用显存工作区）与可选确定性 cuDNN 后端、FP64 统计累加 `BatchNorm2d`、融合 `SGDAccumulateGrad` 内核及完整 DDP 训练/Checkpoint 续训流程均为独立从零实现。

2. **Deep Residual Learning for Image Recognition (ResNet) & MobileNetV2 原始论文**
   - **链接**：https://arxiv.org/abs/1512.03385 、https://arxiv.org/abs/1801.04381
   - **参考内容**：残差块（BasicBlock）与倒残差块（InvertedResidual）结构定义及超参数配置。
   - **独立开发说明**：基于 InfiniTrain `nn::CloneableModule` 与 `nn::Sequential` 独立构建 C++ 模型实现。

3. **CIFAR-10 官方二进制数据集格式**
   - **链接**：https://www.cs.toronto.edu/~kriz/cifar.html
   - **参考内容**：`data_batch_{1..5}.bin` / `test_batch.bin` 每条样本 `1 byte label + 3072 bytes CHW uint8` 的标准二进制格式说明。
   - **独立开发说明**：在 `example/cifar10/dataset.{h,cc}` 中独立实现 OpenMP 批构建、数据增强与无重叠确定性 DDP 分片逻辑。

## 4. 本 PR 增量贡献与基础来源披露（梁力兮 / `lkhhfd1`）

本 PR 基于 **PR#278（作者闫超美，`yanchaomei`，commit `f0df15c`）** 的 CIFAR-10 vision 训练实现，分支从 `pr278` checkout 后在增量文件中叠加以下工作，**基础实现版权与署名归原作者所有**：

| 来源 | 许可/性质 | 在本 PR 中的角色 |
| --- | --- | --- |
| PR#278（`InfiniTensor/InfiniTrain` pull/278，闫超美） | 赛事参赛实现 / Apache-2.0 仓库 | 基础代码：vision ops、ResNet-18/MobileNetV2、CIFAR-10 加载与 DDP、Checkpoint 初版 |
| InfiniTrain 自带 `autocast.h` / `gpt2/main.cc` | 本仓库既有 Apache-2.0 代码 | 混合精度机制参考：`AutocastGuard`、`kOpCastPolicyMap`、`Function::Apply` 自动转换链 |
| PyTorch autocast 官方文档（BSD-3-Clause，见 [1]） | 公开数学定义 | 算子精度策略参考：Conv2d→低精度，BN/ReLU/ReLU6/MaxPool/AdaptiveAvgPool→FP32 |

增量实现（均为本人独立完成）：
- `infini_train/include/autocast.h`：新增视觉算子 cast-policy 映射。
- `example/cifar10/main.cc`：`--amp` / `--amp_dtype` 开关与 `AutocastGuard`（前向开、反向前 Disable）。
- `infini_train/src/kernels/cpu/amp_compat.h` + 7 个 CPU kernel：BF16/FP16 → FP32 升宽兼容层（CUDA 原生路径未改）。
- `example/cifar10/checkpoint_io.{h,cc}` / `main.cc`：scheduler 状态与 `std::mt19937` RNG 字节流持久化与恢复。
- `启元大赛调研/T2-2-2_混合精度与Checkpoint差异化_实测报告.md`：实测数据与差异说明（存于本地工作区，非仓库文件）。

增量贡献者：梁力兮（GitHub ID: `lkhhfd1`），日期：2026年12月1日


## 2026-12-02 续轮补充来源

- SyncBatchNorm2d 设计参考 PyTorch `torch.nn.SyncBatchNorm` 的标准语义（跨 DP 组 all-reduce per-channel mean/var）；实现为本项目自研最小实现，复用 InfiniTrain 现有 BN kernel/Tensor 算子/ProcessGroup AllReduce API，未复制第三方代码。
- 双卡 NCCL 2.27.3 `LD_PRELOAD` 绕过 2.25.1 sm_120 共享内存 bug 的做法沿用本 PR 上一轮双卡 DDP 验证（见 `docs/2026_fall_t2_2_2_p3_dual_gpu_ddp.md`）。
- 本轮 AI 辅助（DeepSeek Harness）用于代码编写排版与实验脚本生成；所有精度/吞吐数字来自真实硬件实测。


## 2026-12-02 续轮补充来源 2

- SyncBN×MNV2 与 SyncBN×AMP 的组合测试为本轮新增实测，方法（NCCL AllReduce [C] 统计、FP32 BN）与来源披露同上一轮补充，未引入新第三方代码。
