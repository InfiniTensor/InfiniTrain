# CPU ResNet-18 第 20 轮独立复评

研究院备用机以 PyTorch CPU 复评第 20 轮、第 7,820 步的冻结 checkpoint。CIFAR-10 测试集 Top-1 为 **9,240 / 10,000（92.40%）**，错分 760 张。训练作业 `159508` 的末轮原生测试准确率为 92.40%，正确总数差为 0 张，准确率差为 0.00 个百分点。两侧原标签复算结果一致。 [推理回执](receipt.json) · [Windows 复算](local-recount.json) · [备用机复算](remote-recount.json) · [训练原始事件](native-events.jsonl)

## 运行身份与输入

本次运行编号 `infinitrain-resnet18-e20-20261207-bc7f3a91`，通过 SSH 在研究院备用机直接执行。北京时间 2026-12-07 18:22:37 启动，推理 PID `642567`。全量推理循环用时 45.19 秒。实际 affinity 为 `9,16,21,27`，nice 为 15，PyTorch 计算线程 4、算子间线程 1，CUDA 可见设备为空。GPU 卡时为 0。集群 `160333` 按原交接继续看护。 [启动回执](eval-launch.txt) · [资源快照](runtime.txt) · [阶段退出记录](collection.json)

使用 Python `3.12.3`、PyTorch `2.6.0+cpu`、torchvision `0.21.0+cpu`、NumPy `2.1.2`。在私有 venv 装入官方 CPU wheel，随后将 NumPy 对齐到第 16 轮环境。续传接上首轮 SFTP 中断后经 SHA-256 核对的 7,050,240 字节。checkpoint、READY 和测试集均在推理前后通过完整 SHA-256 检查。环境准备、分块续传、提交、推理、回收和两侧复算均退出 0。首轮 SFTP 连接重置，传输启动器退出 141。 [依赖清单](pip-freeze-final.txt) · [输入身份](source.json) · [输入摘要](INPUTS.sha256) · [续传日志](chunk-transfer.log)

## 评估口径

沿用第 16 轮 evaluator 和参考模型包装，显式固定种子 42，增加推理前模型状态核对计数。严格装载 62 个参数张量及 60 个缓冲区张量，推理前后 122 项均与 checkpoint 逐项相等，梯度数为 0。采用 `eval()`、CPU FP32、NCHW RGB 归一化和无增强测试，使用 78 批 128 张和末批 16 张。测试标签流与归一化输入的 SHA-256 均和第 16 轮一致。逐图表保有全部 10,000 个连续索引，独立校验器逐条对照原始标签并重算混淆矩阵。 [评估入口](evaluate.py) · [逐图预测](predictions.tsv) · [冻结输入来源](source.json)

## 核验命令

在本证据目录下用 Git Bash 核验回收证据。`local-recount.command` 通过 Python 3.12 启用断言并读取项目中原始测试文件。 [Windows 运行配置](local-recount-runtime.json)

```sh
sha256sum --strict -c SHA256SUMS
bash ./local-recount.command
```

在备用机新建私有运行目录，按 `INPUTS.sha256` 的相对路径放置脚本、事件、checkpoint、READY 和测试文件，再执行以下命令。两份依赖安装记录包含实际 wheel 的下载来源和摘要。 [实际推理命令](eval.command) · [PyTorch wheel 回执](pip-install.json) · [NumPy wheel 回执](numpy-install.json)

```sh
sha256sum --strict -c INPUTS.sha256
nice -n 15 taskset -c 9,16,21,27 bash ./setup_runtime.sh > setup.log 2>&1
nice -n 15 taskset -c 9,16,21,27 bash ./setup_numpy.sh > numpy-setup.log 2>&1
nice -n 15 taskset -c 9,16,21,27 bash ./run_eval.sh
```
