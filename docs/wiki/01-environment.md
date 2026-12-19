# 开发环境指南

> 队内协作文档。新成员/新环境按此页搭建；命令如有出入，请更新本页。

## 云平台（模力方舟）
- RTX 5090，¥4/卡时。**训练结束立刻释放实例**，别烧冤枉钱。
- 代码目录：`/data/InfiniTrain`（git 仓库，远程：gitee master）

## 日常开发流程
```bash
cd /data/InfiniTrain
git checkout master && git pull gitee master   # 每次开工先同步
git checkout -b feat/<任务名>                  # 一张任务卡一个分支

# 编译（cmake，含 googletest 子模块）
cmake -B build && cmake --build build

# 跑 CIFAR-10 训练示例（真实 target 名为 cifar10_train）
./build/cifar10_train --epochs 3

# 提交
git add <只加本任务相关文件>
git commit -m "类型(范围): 一句话改动"          # 信息最后一段写"怎么验证的"
git push gitee feat/<任务名>
```
完整提交规范见 `docs/wiki/04-commit-guide.md`。

## 数值对齐（改 kernel 必跑）
- 对齐测试位置：`tests/`（PyTorch 同输入比对，误差 < 1e-5）
- 当前状态：**CPU 路径已过，CUDA 路径未测**（见 Issue P2 扩展包）
- 改任何训练相关代码后：先跑 3 epoch 冒烟，测试准确率持续上升才算数

## 调试方法论
1. **逐 step loss 对齐**（借鉴 llm.c）：与 PyTorch 同种子跑 10 步逐 step 比 loss，第一个分叉的 step 就是 bug 位置
2. 不信任何"已经修好了"的口头/文档声明——去代码 grep、去跑一遍
3. 训练日志异常时把整段日志发给 Gemini 3 Pro（长上下文），根因裁决用 GPT-5（双模型交叉验证）

## 相关文档
- CIFAR-10 环境与构建、数据集准备、训练/评测与数值对齐的完整复现步骤见 [`docs/cifar10_usage_guide.md`](../cifar10_usage_guide.md)。
- 路线图：`docs/wiki/02-roadmap.md`
- AI 开发规范：`docs/wiki/03-ai-workflow.md`
- 提交规范：`docs/wiki/04-commit-guide.md`
- 任务看板：仓库 Issues 页（8 张任务卡已就位）