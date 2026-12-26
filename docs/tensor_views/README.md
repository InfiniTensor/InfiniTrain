# InfiniTrain View / Stride / Transpose 功能开发

> [原中期 PR #282](https://github.com/InfiniTensor/InfiniTrain/pull/282) 是唯一评审入口。[比赛规范分支](https://github.com/bzf0654-coder/InfiniTrain/tree/2026-fall-bzf0654-coder-T2-2-1) 和原分支 `tensor-views-maca` 同步到同一提交，保留原 PR 的提交时间和讨论记录。

**2026 秋季启元人工智能大赛 · 训练系统赛道 T2-2-1**　队名 **hah**　队员 **冯柄志**　GitHub **bzf0654-coder**

[赛题要求](https://gxtctab8no8.feishu.cn/wiki/X2XNwCOZui21Hzk2au4cqw2nnsb) · [设计与 PyTorch 行为](DESIGN.md) · [测试与性能](experiments/README.md) · [截图](experiments/SCREENSHOTS.md) · [复现](VALIDATION.md) · [诚信声明](../../HONOR_CODE.md) · [引用](../../REFERENCE.md)

## 单卡训练的完整通过记录

[沐曦 C500](experiments/metax-c500/README.md) 在未修改上游 [bf8d208](https://github.com/InfiniTensor/InfiniTrain/commit/bf8d20836ba800084e78caface3022bcb282f964) 下通过全部 32 项。另在 CUDA 和 MACA 上单独构建了修复版上游，以区分梯度累加顺序、张量生命周期和视图优化的影响。

| 设备 | 受测代码 | 对照 | 通过配置 | Loss 达标步数 |
| --- | --- | --- | ---: | ---: |
| [C500](experiments/metax-c500/README.md) | R72-B | **原始上游** | **32/32** | **520/520** |
| [C550](experiments/metax-c550/README.md) | R92、R91 | 分别对修复版 ctrl5、ctrl4 | 各 32/32 | 各 520/520 |
| [A100 40 GB](experiments/a100-a800/README.md) | R77 V2 | 修复版 U1 | 32/32 | 520/520 |
| [RTX PRO 6000 Blackwell](experiments/rtx-pro-6000-blackwell/README.md) | R79 | 修复版 CUDA 归约 | 32/32 | 520/520 |

修复版用于诊断。上表按 Release 统计，原始上游的所有判定及其他设备见[完整对照表](experiments/README.md)。C500 的 Llama-3.2-1B BF16 在 B80、T64 下步时下降 **23.69%**，数据搬运内核调用减少 **92.33%**。

## 当前代码与验证范围

当前构建使用 [R93](https://github.com/bzf0654-coder/InfiniTrain/commit/2e75bbbf040a30ed8b8b13aa02ff5bb077724c29)。它修复了小操作数在左侧时的广播越界风险，以及前导单例维度、非连续上游梯度下的偏置梯度错误。[C550 专项](experiments/metax-c550/README.md) 覆盖 1,200 个广播用例、109 组 PyTorch 对照和 9 种零拷贝操作。尚无 R93 的完整 32 项配对归档。各硬件历史结果仅归属于实测代码。

| 审查重点 | 实现 | 回归测试 |
| --- | --- | --- |
| 共享存储、偏移和布局边界 | [视图](../../infini_train/src/tensor_views.cc) · [布局](../../infini_train/src/tensor_layout.cc) | [共享与复制](../../tests/tensor/test_tensor_views.cc) · [越界](../../tests/tensor/test_layout_bounds.cc) |
| 非连续输入、回退与写回 | [分派](../../infini_train/src/dispatcher.cc) · [复制](../../infini_train/src/tensor_copy.cc) | [核心算子](../../tests/tensor/test_strided_ops.cc) |
| 广播、反向和参数更新 | [二元运算](../../infini_train/src/autograd/elementwise.cc) · [梯度归约](../../infini_train/src/autograd/transform.cc) · [优化器](../../infini_train/src/optimizer.cc) | [梯度](../../tests/tensor/test_view_gradients.cc) · [更新](../../tests/optimizer/test_view_training.cc) |
| MACA 与 CUDA 的梯度顺序 | [MACA](../../integrations/maca/broadcast.maca) · [CUDA](../../infini_train/src/kernels/cuda/elementwise.cu) | [MACA 舍入与广播](../../integrations/maca/test_ordered_gradients.cc) |

[独立复现实测代码](reproduce/README.md) 可还原 C500 候选及各修复版对照。多卡 188 项未运行，LoRA 和 Mixtral 导出输入仍待核对赛方摘要。
