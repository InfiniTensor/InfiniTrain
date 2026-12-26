# 引用与辅助工具说明

[训练系统赛道 T2-2-1](https://gxtctab8no8.feishu.cn/wiki/X2XNwCOZui21Hzk2au4cqw2nnsb) · 队伍 hah · 冯柄志 · [诚信声明](HONOR_CODE.md)

## 基础代码和验证标准

- [InfiniTrain bf8d208](https://github.com/InfiniTensor/InfiniTrain/commit/bf8d20836ba800084e78caface3022bcb282f964) 是未改动的基线。试验沿用该版本的 [配置](scripts/test_config.json)、[运行脚本](scripts/run_models_and_profile.bash) 和比较程序。原始单卡结果与修复版对照分表记录。
- [InfiniTrain-Backends 4ef053d](https://github.com/InfiniTensor/InfiniTrain-Backends/commit/4ef053dcca757df2d114081357a6b3a839032aa4) 提供 MACA 运行支持。相关适配放在主仓 [integrations/maca](integrations/maca) 中。
- [赛事提交要求](https://www.infinitensor.com/contests/autumn2026) 和 [赛题任务书](https://gxtctab8no8.feishu.cn/wiki/X2XNwCOZui21Hzk2au4cqw2nnsb) 用于确定交付内容、复现要求和性能指标。辅助对照的修改范围见[源码复现说明](docs/tensor_views/reproduce/README.md)。

## 设计参考

- [Tensor Views](https://docs.pytorch.org/docs/stable/tensor_view.html)、[Tensor 接口](https://docs.pytorch.org/docs/stable/tensors.html) 和 [as_strided](https://docs.pytorch.org/docs/stable/generated/torch.as_strided.html) 用于核对别名、视图兼容性、广播和复制边界。
- [TensorImpl](https://github.com/pytorch/pytorch/blob/main/c10/core/TensorImpl.h) 与 [StorageImpl](https://github.com/pytorch/pytorch/blob/main/c10/core/StorageImpl.h) 用于理解布局元数据与底层存储的分工。InfiniTrain 采用自己的 TensorBuffer 和分派接口。[行为对照与限制](docs/tensor_views/DESIGN.md) 说明适用范围。

## 验证工具与 AI 辅助

PyTorch 用于独立的功能和梯度对照。Nsight Systems 和 mcTracer 用于核对设备端的调用和搬运。训练输入沿用各组登记的相同文件，LoRA 及 Mixtral 使用导出文件，尚待核对赛方摘要。PR 不包含模型权重或断点。

开发中使用 OpenAI Codex 辅助分析源码、提出方案、编写与修改代码和测试、运行实验、复核日志及撰写报告。模型生成内容不构成独立测试证据。所有实验结论按设备、版本和参考实现标注。代码仍需参赛者及维护者审核，未声称通过合入审查。
