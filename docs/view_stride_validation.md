# View 与 Stride 复测记录

## 局部钩子的布局

修复前，分块路径只对全局钩子和 QKV 投影的局部钩子做检查。若仅在 Transformer 层上注册钩子，模型可能先转置隐藏态，导致按第零维选样本的操作选到时间步。现在选路前检查层本身及其已注册子模块。发现活跃钩子时整段使用批次优先布局，移除钩子后重新判断。

[回归用例](../tests/view/test_attention_layout.cc)用同一组参数和输入，分别在 Transformer 层及其第一层归一化模块上安装局部钩子。输入形状为 `[2,5,16]`。测试对照开关 Ultra 时的全部输入与输出值，并检查只留前置钩子、移除所有钩子两种情况。

| 复核范围 | 结果 |
| --- | --- |
| 2026-12-28，CPU 构建 | 528 项中 439 通过，89 跳过，0 失败。常规 CPU 注册表不提供通用 Gemm，默认只覆盖回退路径。 |
| 独立 FP32 参考 Gemm 对照 | 在测试进程中额外链接一个按列主序计算的 CPU 参考实现，激活相同的选路条件。旧选路下层钩子收到 `[5,2,16]`，新增回归失败。修复后局部、投影、全局钩子三项均通过。参考实现仅用于诊断，未加入产品注册表。 |
| 格式与静态检查 | clang-format 16.0.6、Black、IWYU 193 个编译单元、clang-tidy 222 个编译单元均通过。另对新增头文件和设备源码做了格式检查。CPU 静态分析不覆盖设备编译。 |

在提供 Gemm 的后端上，可以用同一测试过滤器核对回退及恢复。若是 CPU 环境，先按下列步骤构建常规测试。

```bash
cmake -S . -B build/cpu -G Ninja -DUSE_CUDA=OFF -DUSE_NCCL=OFF \
  -DUSE_OMP=OFF -DBUILD_TEST=ON -DCMAKE_CXX_SCAN_FOR_MODULES=OFF
cmake --build build/cpu -j 3
ctest --test-dir build/cpu --no-tests=error --output-on-failure \
  -R 'LocalHooksPreserveBatchMajorInputsAndOutputs|ProjectionHooksRunWithUltraEnabled|GlobalHooksDisableChunkUltra'
```

## 单卡 C550 记录

硬件数据来自 2026-12-27 的独立构建。对照 A 为上游 `9df8a0c`，候选 B 的版本见下表。各版本单独计数，不能将历史结果合为最新提交的通过率。12 月 28 日的钩子修改和包含顺序调整只在本地核验。

| 候选 | 实测配置数 | Release 吞吐比较通过 | Release 损失通过 | Profile 损失通过 |
| --- | ---: | ---: | ---: | ---: |
| R75，树 `1a270cce` | 32 | 32 | 28 | 27 |
| R78，GPT-2 和 Tiny Mixtral 子集 | 6 | 6 | 6 | 6 |
| R79，提交 `1e3530f`，树 `954e99af` | 2 | 2 | 2 | 2 |

R75 的每侧每种构建有 520 步。31 项吞吐变快，31 项实际峰值下降，1 项峰值持平。GPT-2 和 Llama 的 BF16 连续训练与恢复共 4 项在 Release 中有 40 步超差。Profile 的 5 项有 24 步超差，其中包含一次 FP32 边界。自恢复一致性不能抵消与上游的差异。R79 还有 30 个单卡配置未测，长程损失仍是开放问题。

### R79 的两组短测

单卡 BF16，先 B 后 A。每个配置从第 2 到第 10 步取日志吞吐均值，实际与预留显存各取全部十步峰值，损失对照覆盖全部十步。Release 计时与 Profile 分开。每项只有一对运行，未估计轮间波动。

| 配置 | token/s A → B | 实际峰值 MiB | 预留峰值 MiB | 最大损失差，Release / Profile |
| --- | ---: | ---: | ---: | ---: |
| `mixtral_1_bfloat16` | 419.11 → 638.00 | 13,246 → 13,245 | 13,248 → 13,247 | 0.001212 / 0.000713 |
| `mixtral_2_bfloat16` | 3,586.33 → 5,276.22 | 27,808 → 22,618 | 27,810 → 22,620 | 0.000159 / 0.000176 |

[逐步摘录](view_stride_mixtral.csv)中 A、B 各有两种构建、两个配置，每组十步。Profile 中两组的切片和转置调用分别从 18,567 和 18,571 降至 960。各自另有 1,921 次步幅复制，两类合计 2,881 次。拼接从 640 增至 1,280 次。调用数无法直接折算成数据量或耗时。

### 复测条件

使用原始 InfiniTrain-Backends 的 MACA 后端、MCCL、Release 编译和独立的 `PROFILE_MODE=ON` 构建。八项可选设备内核默认关闭。下列 Bash 片段生成构建参数并设置当次选择的运行开关。将 `IT_SRC` 指向候选源码，`BACKENDS` 指向后端仓库。原始测量另外注册了一个独立的布局检查目标，它不参与训练程序链接。

```bash
opts=()
for op in RMSNORM ROW_SOFTMAX DIRECT_ROPE SORTED_EMBED FUSED_GELU \
          STRIDED_COPY PLAIN_ROPE PACKED_SWIGLU; do
  opts+=("-DINFINITRAIN_MACA_${op}=ON")
  export "INFINITRAIN_MACA_${op}=1"
done
for mode in OFF ON; do
  cmake -S "$BACKENDS" -B "build/maca-$mode" -G Ninja \
    -DINFINITRAIN_BACKEND=maca -DINFINITRAIN_SOURCE_DIR="$IT_SRC" \
    -DINFINITRAIN_MACA_WITH_MCCL=ON -DMACA_PATH=/opt/maca \
    -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DBUILD_TEST=ON \
    -DCMAKE_BUILD_TYPE=Release -DPROFILE_MODE="$mode" "${opts[@]}"
  cmake --build "build/maca-$mode" -j 3
done
export OMP_NUM_THREADS=2 MAX_TEST_ATTEMPTS=1 INFINITRAIN_VIEW_MODE=strided
export INFINITRAIN_PACKED_LORA=1 INFINITRAIN_MACA_PACK_QKV=2
export INFINITRAIN_MACA_COMPACT_CE=1 INFINITRAIN_MACA_TILE_CE=1
export INFINITRAIN_MACA_STABLE_ADD=1 INFINITRAIN_MACA_STABLE_EMBED=1
export INFINITRAIN_MACA_REUSE_CAST=1
```

实测从 [原配置](../scripts/test_config.json) 选取 `moe` 下两个 BF16 单卡测试，用 [原 runner](../scripts/run_models_and_profile.bash) 处理本地输入路径与独立日志目录。编译阶段安装了预先校验的程序。两侧收到相同的环境变量，比较使用原有 [Loss](../scripts/compare_loss.py) 和 [TPS](../scripts/compare_tps.py) 脚本。Tiny Mixtral 使用本地导出的 LLMC v2 文件，未与组委会共享权重核对摘要。

| 输入或程序 | SHA-256 |
| --- | --- |
| Tiny Mixtral，3,428,453,376 字节 | `577731967bf325bf06859ab11d10fd11f04ffadcbd23c058c291028703933397` |
| Tiny Shakespeare，Llama 分词 | `85e2405a3659baf85a2a0f77a481326e1dee494774030424e1de9d7895bc8d12` |
| A release | `7cf24c47864df1f659bc514d1e5f04ef77766792ab7f35b7dd33cd5b6be72939` |
| A profile | `8833cf436915680fdd836356fc42444ad2ca514a21507297ca11aa9e0388e88d` |
| B release | `1e130393aec21ba517737ad30de5f8881380c90fd9153deeedcfc79f9df3f701` |
| B profile | `5c17f782f540d8fb51340862dd677c51815e0704070572e23d2647315b8d97b1` |
