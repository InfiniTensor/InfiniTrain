# REFERENCE

本文件用于记录本次参赛过程中参考的代码、文档、库与工具，随开发进度持续补充。

## 官方仓库与赛事文档

- InfiniTensor/InfiniTrain：https://github.com/InfiniTensor/InfiniTrain
- InfiniTensor/InfiniLM：https://github.com/InfiniTensor/InfiniLM
- 2026 秋季启元人工智能大赛官网：https://www.infinitensor.com/contests/autumn2026
- 官方赛题详文入口：https://gxtctab8no8.feishu.cn/docx/MA4UdAetQoO3QKxn2HUcuXo1naf
- 官方 FAQ：https://gxtctab8no8.feishu.cn/wiki/HxkPwkJ9BiP8MckUmydcRUZWn8e

## 参考实现与基础库（后续按实际使用增删）

- PyTorch（仅用于独立脚本导出权重、固定输入和数值对齐参考，不参与 InfiniTrain 运行时计算）
- 仓库已引入的 BLAS / cuBLAS / cuDNN / NCCL（具体调用位置将在最终报告中写明）
- ResNet-18（CIFAR 结构）与 MobileNetV2（`width_mult=1.0`）原论文及 torchvision 结构定义

## AI 辅助说明

- 赛题要点整理、中期报告排版与文档初稿使用了 AI 助手辅助；所有代码实现、编译、实测与提交内容均由本人审阅并负责。

署名：张杰（`heyew` / 小组 `heyewuyue`）
日期：2026-12-25
