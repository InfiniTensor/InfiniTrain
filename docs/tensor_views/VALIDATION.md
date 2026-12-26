# 验证与复现

[PR #282](https://github.com/InfiniTensor/InfiniTrain/pull/282) · [技术报告](README.md) · [设计](DESIGN.md) · [实测代码](reproduce/README.md) · [实验数据及不足](experiments/README.md)

## 选取相同的代码和输入

1. 从 [原始 bf8d208](https://github.com/InfiniTensor/InfiniTrain/commit/bf8d20836ba800084e78caface3022bcb282f964) 单独建立参考工作树。候选选用[实测版本](reproduce/README.md)。C500 的完整训练使用 R72-B，C550 最近的完整训练使用 [R92](https://github.com/bzf0654-coder/InfiniTrain/tree/4e236fe38282c5d1532a75844b0f79f451899d11)，当前 [R93](https://github.com/bzf0654-coder/InfiniTrain/tree/2e75bbbf040a30ed8b8b13aa02ff5bb077724c29) 的证据为算子和功能专项。
2. 为每侧设置独立的构建、日志与断点目录。runner 会清理工作目录。核对模型、数据、LoRA 和 Mixtral 导出文件的摘要，两侧使用相同输入。参见 [Blackwell 实测清单](experiments/rtx-pro-6000-blackwell/r79-inputs.sha256) 和 [C550 实测清单](experiments/metax-c550/r92-inputs.sha256)。尚未收到赛方对导出文件的校验摘要。
3. 沐曦使用 [InfiniTrain-Backends 4ef053d](https://github.com/InfiniTensor/InfiniTrain-Backends/commit/4ef053dcca757df2d114081357a6b3a839032aa4)，通过其 `third_party/InfiniTrain` 指向待测主仓。历史实验还使用 `INFINITRAIN_SOURCE_DIR` 指向各自的主仓工作树。后端代码不变。CUDA 在主仓构建，启用 CUDA、OpenMP 和测试。Blackwell 单卡采用原生 SM120，关闭 NCCL。
4. 同一对照内保持设备、构建选项、线程数和模型参数一致。先执行原始参考。修复版另建工作树和日志目录，沿用同一候选的首次运行记录。所有版本保持 [runner](../../scripts/run_models_and_profile.bash)、[配置模板](../../scripts/test_config.json)、[Loss 比较器](../../scripts/compare_loss.py) 和 [吞吐比较器](../../scripts/compare_tps.py) 不变。

## 统一 runner

从 `scripts/test_config.json` 复制配置并指定实际输入、构建和输出路径。完整验证保留所有组。复现本次单卡子集时只保留[单卡配置 ID](experiments/rtx-pro-6000-blackwell/r79-tests.json)，不改对应参数。GPT-2 与 Llama 各运行 basic、recompute、LoRA 和 checkpoint 共 14 项，Mixtral 运行 moe 共 4 项。断点组先连续训练 50 步，另一进程从同侧第 30 步恢复至第 50 步。

配置文件中参考侧的 `variables.COMPARE_LOG_DIR` 留空，候选侧指向参考日志目录。做框架 Profile 时设 `RUN_PROFILE_TEST=true`，做单元测试时设 `RUN_CTEST=true`。在各自工作树中运行下列命令。CONFIG 为准备好的单侧配置绝对路径。

```bash
export OMP_NUM_THREADS=4 MAX_TEST_ATTEMPTS=1
bash scripts/run_models_and_profile.bash --test-config "$CONFIG"
```

CUDA 单卡另设置 `CUDA_VISIBLE_DEVICES=0`。C550 复现实验的环境包含 `MACA_MPS_MODE=1` 和 `MACA_LAUNCH_BLOCKING=1`。每组保留 run metadata、模型日志、比较器输出和可用的 profile 文件。C550 将两种精度的 checkpoint 分开运行，共 11 个运行组、32 项。

runner 允许比较脚本失败后继续运行，进程退出码不能单独证明通过。逐对检查模型日志，避免把目录顶层的汇总文件当成训练配置。逐步绝对误差阈值为 FP32 0.00001、BF16 0.01，吞吐下限为参考的 80%。另核对已用和预留显存峰值。每项任何一个条件失败都保留。

## 行为与性能检查

| 验证 | 入口与方法 |
| --- | --- |
| 元数据、共享存储、复制与异常 | [布局边界](../../tests/tensor/test_layout_bounds.cc) · [视图测试](../../tests/tensor/test_tensor_views.cc) |
| 非连续输入和两侧广播 | [算子测试](../../tests/tensor/test_strided_ops.cc) · [R93 PyTorch 实测](experiments/metax-c550/r93-pytorch.csv) |
| 反向、别名和优化器 | [梯度](../../tests/tensor/test_view_gradients.cc) · [分支合并](../../tests/autograd/test_autograd.cc) · [参数更新](../../tests/optimizer/test_view_training.cc) |
| Feedback 和回退 | 在启动前设置 `INFINITRAIN_LAYOUT_FEEDBACK=1 GLOG_logtostderr=1 GLOG_minloglevel=0`。单独用 `INFINITRAIN_LEGACY_VIEWS=1` 核对旧路径 |
| 视图是否触发设备工作 | [R93 的 14 个 mcTracer 窗口](experiments/metax-c550/r93-views.csv) 同时记录别名、数据校验、内核、分配和搬运 |
| 端到端性能 | 步时及吞吐分别对步号大于 1 的日志求平均。显存和 Loss 保留所有步。Release 和 Profile 分开统计 |
| 搬运次数 | 沐曦 mcTracer 对照第 2、3 步。CUDA Nsight Systems 使用可完整配对的 8 步。单列切片、转置、布局复制与对应的显式展开，不能由调用数直接推算字节数 |

## 复核范围

R93 在 C550 上完成 [9 组设备测试](experiments/metax-c550/r93-suites.csv)，348 项通过，1 项跨卡测试跳过。主机侧使用 clang-format 16.0.6、Black、clang-tidy 18 和 IWYU，分别检查全量格式、213 条编译命令和 190 个翻译单元。静态扫描采用 CPU 编译数据库，设备代码另按实际硬件记录说明。

32 个单卡配置之外还有 2 个双卡、20 个四卡和 166 个八卡配置未运行。各设备的超差、显存不足和独立计时波动见[分设备记录](experiments/README.md)。技术报告保留原始上游结果和辅助比较，最终判定由赛方按照指定平台及参考实现执行。
