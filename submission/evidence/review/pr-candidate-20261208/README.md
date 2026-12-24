# InfiniTrain 2-2 本地 PR 候选

12 月 8 日将冻结 `conv-batch` 和已存档的两处 Slice 质量修订回放到公开 `master`。从上游重新取回提交后，核实 `bf8d20836ba800084e78caface3022bcb282f964` 是 `9df8a0ce764ca5976d24911c77b763a3a8004c87` 的祖先，两次提交均只修改 `scripts/run_models_and_profile.bash`。候选继承当前 `master` 的脚本。[上游提交](https://github.com/InfiniTensor/InfiniTrain/commit/9df8a0ce764ca5976d24911c77b763a3a8004c87) · [提交链复核](upstream-history.json)

候选 Git tree 为 `5af886d14c5d6935dc877fb96bfa4baf5a349272`。补丁 SHA-256 为 `3beb1bc38b0691be60e62affe6124444b4e50181589e0c2c3bc6bd6adf02e03e`。从现行上游基线重新应用整份补丁后，69 个路径和四个依赖版本均已核对。[候选补丁](candidate.patch) · [路径与依赖清单](manifest.json) · [本地复核回执](verification.json)

## 检查结果

| 检查 | 当前候选 |
| --- | --- |
| Git 补丁应用及 `git diff --check` | 退出 0，从独立索引得到相同源码树 |
| clang-format 16.0.6 | 378 个 C/C++/CUDA 路径，退出 0 |
| Black 25.11.0 | 13 个文件，退出 0 |
| 独立只读源码审查 | 严格回放 69 个路径，核对四个子模块。两处 Slice 文件补齐直接 include 并调整换行。去除新增 include 后，Clang 词法记号一致。[独立审查回执](independent-review.json) |
| clang-tidy 18.1.3 | 自定义插件已加载。复跑退出 0，230 条项目编译命令覆盖 200 个不同翻译单元，工具调用 200 次。仓库规则报告的有效诊断和编译中断均为 0。[覆盖回执](ci-lint-recheck/result/candidate-retry/clang-tidy/verified-coverage.json) |
| IWYU 0.21（Clang 17.0.6） | 复跑退出 0，230 次工具调用均退出 0，覆盖 200 个不同翻译单元。逐项诊断、编译中断和 include 建议均为 0。[逐次回执](ci-lint-recheck/result/candidate-retry/iwyu/invocations.json) |
| CPU-only 构建及 CTest | 同版远端 CMake 配置、构建及 CTest 均退出 0。346 项中 325 项通过、21 项跳过。`CpuSlice` 两项和视觉训练 Checkpoint 四项全部通过。[构建与逐例回执](cpu-recheck/README.md) |
| 真实 CIFAR-10 读取补跑 | 同一 CPU 二进制单项通过，退出 0。核对 50,000 条训练样本、10,000 条测试样本及四个训练样本的标签与指定像素。[真实数据补跑与对照](cpu-real-data-recheck/README.md) |
| CPU 旧模型补跑 | 同版 GPT-2、LLaMA3 各训练两步，MNIST 训练一轮并评估 10,000 张。Transformer CPU 测试 9 通过、12 跳过。[逐项结果与原核验器退出码](cpu-legacy-recheck/README.md) |
| CPU 普通 FP32 | 同一批构建的探针完成六例。两组评估通过，四组训练超差。六份评分报告与同输入的冻结报告逐字节一致。[逐例回执](cpu-ordinary-recheck/README.md) · [3,080 条判定](cpu-ordinary-recheck/threshold-rows.csv) · [离线复判 ZIP](cpu-ordinary-offline/InfiniTrain-5af886d-CPU-FP32-evidence-20261208.zip) |
| CUDA/NCCL 全量构建 | `vision-cuda-ddp` 配置为 Release、架构 `120`。全量构建退出 0。两个 CIFAR-10 ELF 和视觉测试 ELF 各含 29 个 `sm_120` cubin。CTest 登记 372 项，本轮直接执行 CUDA 视觉套件。[独立核验](cuda-sm120-independent-review.json) |
| RTX 6000D 单卡复验 | CUDA 视觉测试 18 通过、1 跳过、0 失败。两模型真数据训练各从第 2 步恢复到第 8 步，末步 checkpoint 与连续训练逐字节一致。使用冻结 RTX 5090 PyTorch 快照按原阈值复判，普通 FP32 两例评估通过、四例训练超差。[逐例及恢复回执](cuda-sm120-independent-review.json) |
| RTX 6000D 同卡 PyTorch 对照 | 同一物理卡生成 PyTorch `2.7.1+cu128` 参考，复用十份产品快照。通过 2/6，超差 4/6。新旧评分的 583 个超差项全部对应。第 2 版离线证据包通过原工单 `t_85e6ead2` 的独立复核，16 个异常样例均被拒绝。[实测](cuda-same-device-recheck/README.md) · [独立配对](cuda-parity-pairing/same-device-pairing.json) · [第 2 版包回执](cuda-same-device-archive-review2.json) |
| RTX 6000D 第二批 CUDA 状态交叉 | 两条普通原路径各 316 项逐字节复现。固定框架换首步状态时全模型梯度差 L2 为 36.305555–36.329846，固定状态换框架为 0.402167–0.432110。[四臂原始统计](../../runs/mobilenet-step2-cross-state/rtx6000d-5af886d/README.md) |
| CUDA 旧模型回归 | 复用同版全量构建。GPT-2、LLaMA3 各训练两步，MNIST 评估 10,000 张且正确 5,822 张。Transformer 19 通过、2 跳过、0 失败。评分汇总与冻结 CUDA 回归逐字节一致。[回归日志与复核](cuda-legacy-recheck/README.md) |

远端复跑号为 `infinitrain-lint-20261208-5af886d14c5d-t22142cd0`。两组使用 CMake 3.28.4，按仓库工作流分别生成 CPU-only 编译数据库，关闭 OpenMP 并启用测试。CMake 3.28.1 首轮两组各记录 230 条缺失 `.modmap` 的驱动错误。固定基线复现了同一翻译单元的 clang-tidy 错误。IWYU 首轮入口和 230 个子进程均退出 0，230 条错误逐条去重后仍为 230 条，涉及 230 次调用和 200 个不同翻译单元，判定为环境故障。[复跑回执](ci-lint-recheck/result/candidate-retry/exit.json) · [首轮 IWYU 复算](ci-lint-recheck/initial-iwyu-recount.json) · [配对定位](ci-lint-recheck/result/baseline-pair/original-cmake/comparison.json)

两版完整 CPU CTest 的 346 个同名用例逐一配对。冻结版为 326 通过、20 跳过。当前候选的完整 CTest 未设置 `CIFAR10_DATA_DIR`，`Cifar10RealDataTest.ReadsExternalBinaryWhenExplicitlyProvided` 按设计跳过。独立补跑为该用例传入六个官方二进制数据文件。未设置数据路径的对照跳过，错误路径对照退出 1。主控比对了原运行和补跑记录中的二进制及原 CTest JUnit 摘要，并核对补跑交付的 34 项文件摘要。构建回执另附两组直接运行的视觉 GTest 和两项 Python 检查。[完整套件 JUnit](cpu-recheck/ctest-junit.xml) · [冻结版 JUnit](../conv-batch-review/runs/conv-batch/accept/ctest-cpu.xml) · [补跑 GoogleTest XML](cpu-real-data-recheck/execution/real-data/gtest.xml)

质量修订补齐 `slice.cc` 和 `test_slice.cc` 的四条直接 include，并调整代码换行。格式修订前，二者均被仓库格式检查拒绝。原先隔离质量版已在实机重链接并通过两项 `CpuSlice.*`。两模型长训、普通 FP32 和双卡记录归属原冻结版。当前候选待参赛者核准，公开 PR 和对应 CI 待完成。[先前隔离质量记录](../conv-batch-review/runs/conv-batch/quality/result.json) · [冻结版送审核验](../送审核验-20261207.md)

## CPU 20 轮文档增量

叠加 `docs.patch` 后，参赛者审阅用 Git tree 为 `77bd4eeb0ffdce4c8362f69d5980ccd869d0329b`。两份 Markdown 按题面第六节说明 CPU 20 轮训练要求，引用早期冻结版的两模型末轮复评。构建、CTest 和真实数据补跑的受测树为 `5af886d`。独立索引严格应用两层补丁成功，449 个其余树条目逐项一致。八段 Bash 命令通过语法检查，四个仓内文档链接可解析。本地 PR 附件已收录仓内报告引用的 `cpu-recheck/test-results.json`、`cpu-recheck/ctest-junit.xml` 和 `cpu-real-data-recheck/execution/`。从两个新目录解包均通过 95 项摘要核验，包内两层补丁独立回放得到上述两棵树。[文档增量与复放命令](docs-review-update/README.md) · [固定补丁](docs-review-update/docs.patch) · [CPU 证据补充 ZIP](cpu-evidence-delivery/InfiniTrain-CPU-PR-evidence-20261208.zip) · [附件说明](cpu-evidence-delivery/README.md)

## 复现 Git 回放

将 `PATCH_FILE` 设为候选补丁的绝对路径。在干净的独立检出中执行：

```sh
set -eu
test "$(git rev-parse HEAD)" = 9df8a0ce764ca5976d24911c77b763a3a8004c87
git apply --index --check --whitespace=error-all "$PATCH_FILE"
git apply --index --whitespace=error-all "$PATCH_FILE"
git diff --cached --check
test "$(git write-tree)" = 5af886d14c5d6935dc877fb96bfa4baf5a349272
```

构建前按 `manifest.json` 核对四个第三方子模块。CPU-only 验收使用 `cmake --preset vision-cpu`、`cmake --build --preset vision-cpu --parallel 2` 与 `ctest --preset vision-cpu --output-on-failure`。
