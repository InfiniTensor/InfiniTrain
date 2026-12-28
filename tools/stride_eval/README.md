# 布局与训练复现实验

这里的探针不改变默认构建、模型入口、测试用例或官方比较脚本。它们把三个问题分开验证。

* Tensor 行为是否正确？运行 CTest 和独立的 PyTorch CPU 对照。
* 加快的是哪部分？在同一份合成输入上交替运行基线、保留原注意力组合的参赛版、完整参赛版。再用独立的 Nsight Systems 采样核对搬运。
* 接入真实训练程序后能否跑通？用缩小权重运行仓库 `gpt2`、`llama3` 和统一 runner。正式验收还需指定平台、完整数据与原定全部配置。

[技术报告](../../docs/strided_views.md) 记录具体结果和限制。[本地记录](../../docs/stride_evidence/README.md) 提供核对数据。下文在 Linux 的参赛分支根目录执行，使用 Bash、CMake、Ninja、GCC 13、Python 3.11+、PyTorch CPU 与 NumPy。CUDA 路径另需 CUDA Toolkit、cuBLAS、驱动，采样需 `nsys`，统一 runner 需 `jq`。工具不自动安装依赖或下载模型。

## 无 GPU 时复算提交数据

```bash
python3 tools/stride_eval/verify_evidence.py
python3 -m unittest discover -s tools/stride_eval -p 'test_*.py'
```

只需 Python 标准库。第一条命令从公开 CSV 重算主实验、搬运计数、逐步 Loss 差、附加诊断、单算子耗时和缩小模型入口的结果，并核对 JSON 汇总。第二条命令使用小型构造数据与已导出记录的独立临时副本，检查缺步、预热、异常区间、阳性对照、运行配对和峰值增量。复算只能核对记录内部一致性，重新测量请按以下步骤执行。

## 1　同源构建

```bash
set -euo pipefail
ENTRY=$PWD
T=$ENTRY/tools/stride_eval
RUN=$(mktemp -d)
BASE=$RUN/upstream
git clone --no-hardlinks --no-checkout "$ENTRY" "$BASE"
git -C "$BASE" checkout --detach 4503ea0e8cb8a1687bfb58a0856a06d361f4e411
for p in "$ENTRY" "$BASE"; do
  git -C "$p" -c 'url.https://github.com/.insteadOf=git@github.com:' \
    submodule update --init --recursive
done
FLAGS=(-G Ninja -DBUILD_TEST=ON -DUSE_OMP=OFF -DUSE_NCCL=OFF
       -DCMAKE_BUILD_TYPE=Release '-DCMAKE_CXX_FLAGS_RELEASE=-O2 -DNDEBUG'
       -DCMAKE_POLICY_VERSION_MINIMUM=3.5)
cmake -S "$ENTRY" -B "$RUN/cpu" "${FLAGS[@]}" -DUSE_CUDA=OFF \
  -DCMAKE_PROJECT_INCLUDE="$T/attach.cmake"
cmake --build "$RUN/cpu" -j 3
cmake --build "$RUN/cpu" --target stride_oracle -j 3
ctest --test-dir "$RUN/cpu" -j 2 --output-on-failure --output-junit "$RUN/cpu.xml"
```

GPU 构建还需要 NCCL 的头文件和链接库。将 `NCCL_ROOT` 设为含 `include/nccl.h` 与 `lib/libnccl.so` 的安装位置。实测使用 NCCL 2.28.9。仅 CPU 时可省略所有 GPU 构建。

本地显卡为 SM 120。上游 CMake 给内核目标直接设置了架构，单独传 `CMAKE_CUDA_ARCHITECTURES` 不会覆盖它。以下独立 include 只为这次构建设置架构，两版本完全相同。其他显卡按实际架构修改，或使用仓库默认目标并直接传 `attach.cmake`。本地 CUDA 12.9 头文件与 glibc 2.43 兼容调整仅用于隔离工具链，建议在厂商支持的环境构建。

```bash
cat > "$RUN/arch.cmake" <<'CMAKE'
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  cmake_language(DEFER CALL set_target_properties infini_train_cuda_kernels
                 PROPERTIES CUDA_ARCHITECTURES "120")
endif()
CMAKE
printf 'include("%s")\ninclude("%s")\n' "$RUN/arch.cmake" "$T/attach.cmake" \
  > "$RUN/probes.cmake"
test -f "$NCCL_ROOT/include/nccl.h"
export CPATH="$NCCL_ROOT/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$NCCL_ROOT/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$NCCL_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for target in base gpu; do
  src=$ENTRY
  if [ "$target" = base ]; then src=$BASE; fi
  cmake -S "$src" -B "$RUN/$target" "${FLAGS[@]}" -DUSE_CUDA=ON -DUSE_NCCL=ON -DNCCL_ROOT="$NCCL_ROOT" \
    -DCMAKE_PROJECT_INCLUDE="$RUN/probes.cmake"
  cmake --build "$RUN/$target" --target stride_train stride_ops -j 3
done
cmake --build "$RUN/gpu" -j 3
cmake --build "$RUN/gpu" --target stride_oracle -j 3
ctest --test-dir "$RUN/gpu" -j 2 --output-on-failure --output-junit "$RUN/gpu.xml"
```

排查专项时直接运行设备对应的 GoogleTest 二进制。仓库按用例注册 CPU 测试，但按整个可执行文件注册 CUDA 测试。只对 CTest 使用 `-R StridedViewTest` 会漏掉 CUDA。下列两条命令分别显示 35 个专项结果。完整 CTest 的跳过项以 XML 为准。

```bash
"$RUN/cpu/tests/tensor/test_tensor_cpu" --gtest_filter='*StridedViewTest*'
"$RUN/gpu/tests/tensor/test_tensor_cuda" --gtest_filter='*StridedViewTest*'
```

## 2　对照前向与梯度

```bash
for d in cpu cuda; do
  bin=$RUN/cpu/stride_oracle
  if [ "$d" = cuda ]; then bin=$RUN/gpu/stride_oracle; fi
  python3 "$T/compare_torch.py" "$bin" --device "$d" --output "$RUN/$d.json"
  python3 "$T/compare_torch.py" "$bin" --device "$d" --dense \
    --output "$RUN/$d-dense.json"
done
```

每个种子同时在 C++ 和 PyTorch 中构造数据，不读取预存答案。记录名和字段须一一对应。形状、步长、别名、偏移和布尔属性精确比较。浮点数用 `torch.testing.assert_close`，绝对与相对容差均为 `2e-5`。`--dense` 强制支持策略下的非连续计算输入连续化，保留视图操作本身。CPU-only 环境只运行 CPU 部分。

### 组合视图与通信边界

`stride_view_chain` 和 `stride_multi` 通过独立的 `attach.cmake` 接入，不进入默认框架或训练程序。CPU-only 机器可构建在 `$RUN/cpu`，CUDA 机器按下例复测。两组随机链每次使用新的输出目录。

```bash
cmake --build "$RUN/gpu" --target stride_view_chain stride_multi -j 3
for d in cpu cuda; do
  python3 "$T/check_chains.py" "$RUN/gpu/stride_view_chain" "$d" "$RUN/chains-$d" \
    --seed 20261225 --cases 4096
  python3 "$T/check_chains.py" "$RUN/gpu/stride_view_chain" "$d" "$RUN/holdout-$d" \
    --seed 331009 --cases 16384
done
"$RUN/cpu/tests/parallel/test_collective_layout" --gtest_filter='CollectiveLayout.*'
"$RUN/gpu/tests/parallel/test_collective_layout" --gtest_filter='CollectiveGPU.*'
python3 "$T/check_parallel.py" "$RUN/transport" --binary "$RUN/gpu/stride_multi"
python3 "$T/check_parallel.py" "$RUN/transport"
```

`check_chains.py` 组合 Slice、Permute、Expand、View 和 Reshape，检查共享、布局、异常、数值及梯度。`check_parallel.py` 在独立进程内运行框架的 CPU 并行层并用 PyTorch 全局计算图对照。文件传输层仅供本机测试，目录按调用隔离。需要复现开发中出现的错误时，用 `e0e410a` 的检出配合当前版本的 `attach.cmake` 和探针，另建构建与结果目录，传 `--control` 允许记录预期失败。旧版本没有通信专项测试。单卡 NCCL 测试要求同时启用 CUDA 与 NCCL。CPU 模拟不评价多卡性能。

## 3　分开测量端到端和算子

```bash
export STRIDE_BATCH=80 STRIDE_SEQUENCE=64 STRIDE_LAYERS=16 STRIDE_WIDTH=256
export STRIDE_HEADS=8 STRIDE_KV=2 STRIDE_FFN=1024 STRIDE_VOCAB=1024
export STRIDE_INTERLEAVED=1 STRIDE_BF16=1
export STRIDE_FORCE_DENSE=0 STRIDE_FEEDBACK=0 STRIDE_REFERENCE_ATTENTION=0
train_trial() {
  python3 "$T/benchmark.py" --baseline "$RUN/base/stride_train" \
    --candidate "$RUN/gpu/stride_train" --ablate --rounds "$2" \
    --warmup "$3" --steps "$4" --output "$RUN/$1"
  python3 "$T/analyze_trials.py" "$RUN/$1" --output "$RUN/$1/audit.json"
}
train_trial review16 6 5 15
STRIDE_BF16=0 train_trial diagnostic-fp32 3 5 15
STRIDE_VOCAB=5120 train_trial diagnostic-unique 3 5 15
STRIDE_LAYERS=1 STRIDE_WIDTH=2048 STRIDE_HEADS=32 STRIDE_KV=8 STRIDE_FFN=8192 \
  train_trial wide1 6 3 7
python3 "$T/operator_benchmark.py" --baseline "$RUN/base/stride_ops" \
  --candidate "$RUN/gpu/stride_ops" --rounds 16 --output "$RUN/operators"
for mode in native reference dense; do
  ref=0
  dense=0
  if [ "$mode" = reference ]; then ref=1; fi
  if [ "$mode" = dense ]; then dense=1; fi
  STRIDE_REFERENCE_ATTENTION=$ref STRIDE_FORCE_DENSE=$dense STRIDE_FEEDBACK=1 \
    STRIDE_WARMUP=0 STRIDE_STEPS=1 "$RUN/gpu/stride_train" \
    > "$RUN/fb-$mode.csv" 2> "$RUN/fb-$mode.log"
done
```

`benchmark.py` 使用新目录，校验配置、步骤、有限值与退出状态。`metadata.json` 含顺序、配置和可执行文件摘要。`summary.json` 按计时步汇总。`analyze_trials.py` 另外读取预热步，按相同轮号和更新序号检查 Loss，记录最差差值、越界个数和组内范围。每轮重置模型。吞吐以总 token 数除以总同步耗时。显存指标是设备内存池高水位，不能直接解释为整卡使用量。

`stride_ops` 以 FP32 输入计时，每项预热 64 次，再运行 1024 次，整个区间末同步。`dense/*` 的输入已连续。`pipeline/*` 包含列切片或右矩阵转置。视图区间只创建切片与转置，后面的 `dense/neg` 是检查采集是否工作的阳性对照。计时、反馈、采样使用独立进程。

## 4　独立采集 GPU 内核

```bash
export STRIDE_WARMUP=3 STRIDE_STEPS=5
capture_trace() {
  nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --export=sqlite -o "$RUN/$1" "$RUN/$2/$3"
}
capture_trace review-base base stride_train
STRIDE_REFERENCE_ATTENTION=1 capture_trace review-reference gpu stride_train
capture_trace review-optimized gpu stride_train
python3 "$T/profile_counts.py" "$RUN"/review-{base,reference,optimized}.sqlite \
  --output "$RUN/review-counts.json"
capture_trace views-basegpu base stride_ops
capture_trace views-fastgpu gpu stride_ops
python3 "$T/profile_counts.py" "$RUN"/views-{basegpu,fastgpu}.sqlite \
  --range views --output "$RUN/views-counts.json"
export STRIDE_LAYERS=1 STRIDE_WIDTH=2048 STRIDE_HEADS=32 STRIDE_KV=8 STRIDE_FFN=8192
export STRIDE_WARMUP=2
capture_trace wide-base base stride_train
STRIDE_REFERENCE_ATTENTION=1 capture_trace wide-reference gpu stride_train
capture_trace wide-optimized gpu stride_train
python3 "$T/profile_counts.py" "$RUN"/wide-{base,reference,optimized}.sqlite \
  --output "$RUN/wide-counts.json"
python3 "$T/trace_crosscheck.py" "$RUN"/*.sqlite --output "$RUN/crosscheck.json"
```

单层采样切换为 `wide1` 形状并用 2 步预热、5 步采样，文件名前缀改为 `wide`。解析器读取 Nsight Systems 2026.3.2 导出格式，要求 NVTX 区间完整且互不重叠。主表只统计完整落在同步区间内的 GPU 事件。独立脚本对单进程采样按运行时调用编号复核，并保留与时间法不同的事件。缺少活动表记为 null，不能直接推断为零。按短名的匹配规则、逐内核明细和显式 memcpy 均写入 JSON。`BatchPointers` 只建地址表，单列并计入总数。更换采集器版本时应先核实 SQLite 架构和内核短名。

## 5　单卡合成 runner

以实测版本重跑时，让 `T` 始终指向当前包含复现工具的交付分支，`ENTRY` 可以另取 `5a20d31` 的干净检出。`BASE` 是 `4503ea0`。给两个检出准备相同子模块、同一工具链和相同环境变量。命令假定使用第 1 节路径，路径须为无空格、无 shell 元字符的绝对路径。使用两个版本都能读的同一份数据。每次运行专用新目录。需要有足够的模型、临时检查点、编译和日志空间。

**注意**　上游 runner 清理构建和检查点目录。不要复用正式数据目录、历史构建或共享检查点。`prepare_single_gpu.py` 只接受尚不存在的运行目录。它抽取原配置中 GPT-2 和 Llama3 各 14 项单卡参数，保留 basic、recompute、lora、checkpoint 的测试定义、顺序与步数。单独重设合成输入、编译命令、输出目录、测试选择和采集选项。CTest 在前面单独验证。比较在两版完成后执行。

```bash
set -euo pipefail
export MAX_TEST_ATTEMPTS=1
cmake --build "$RUN/base" --target gpt2 llama3 -j 3
for model in gpt2 llama3; do
  fixture="$RUN/fixture-$model"
  python3 "$T/synthetic_inputs.py" "$model" "$fixture"
  "$RUN/base/$model" --input_bin "$fixture/tokens.bin" \
    --llmc_filepath "$fixture/synthetic.llmc" --device cuda --num_iteration=1 \
    --lora_rank=8 --lora_alpha=16.0 --lora_target_modules=c_attn,attn.c_proj,c_fc \
    --lora_save_path="$RUN/$model-schema.bin"
  python3 "$T/synthetic_inputs.py" "$model" "$fixture" \
    --adapter-schema "$RUN/$model-schema.bin"
done
for tag in base entry; do
  repo=$BASE
  if [ "$tag" = entry ]; then repo=$ENTRY; fi
  run="$RUN/runner-$tag"
  python3 "$T/prepare_single_gpu.py" "$repo" "$run" "$RUN/fixture-gpt2" \
    "$RUN/fixture-llama3" --arch "$RUN/arch.cmake" --nccl "$NCCL_ROOT" --case-set all
  (cd "$repo/scripts" && bash run_models_and_profile.bash \
    --test-config "$run/synthetic_config.json") > "$run/console.log" 2>&1
  mapfile -t metas < <(find "$run" -name run_metadata.log)
  test "${#metas[@]}" = 1
  logs=$(dirname "${metas[0]}")
  tail -10 "$logs/test_summary.log"
  if [ "$tag" = base ]; then B="$logs"; else C="$logs"; fi
done
for dir in basic recompute lora checkpoint .; do
  for metric in loss tps; do
    rc=0
    python3 "$ENTRY/scripts/compare_$metric.py" "$B/$dir" "$C/$dir" --verbose \
      > "$RUN/$dir-$metric.log" 2>&1 || rc=$?
    echo "$dir $metric exit=$rc"
  done
done
```

两组权重均为四层合成模型，非比赛数据。LoRA 只从原版导出文件读取结构，使用固定种子重新生成权重。`runner.json` 包含输入文件摘要、运行标识、源提交、模型日志与采集文件对应表和原版比较汇总。`runner.csv` 保存逐步输出。保留的源日志摘要针对未脱敏的本地原件。单卡能运行的其余模型未计入本组。比较时先核对每个 `logs/<组>/<模型>.log` 和同一次 `profile_logs` 下的成对文件。递归比较包括没有训练步的编译和汇总日志，勿将其混同模型计数。

## 6　指定平台全量验收

在主办方提供的环境分别准备干净的基线和参赛检出。使用同一版 `scripts/test_config.json` 和原版 runner，保留全部测试组、精度、并行模式、步数和 profile 设置。确认模型、数据集、LoRA、NCCL 和设备数齐备。**runner 会清空 BUILD_DIR 并移除 CKPT_ROOT_DIR。** 必须为每次运行指定专用的空目录，不可指向共享检查点或已有构建。上游编译命令用 `cmake ..`，构建目录要在仓库根目录直属一级。保存实用配置和与原配置的差异。对基线留空 `COMPARE_LOG_DIR`，对参赛版设为本次基线的 `logs` 绝对路径。

```bash
# 在每个检出的 scripts 目录执行。CONFIG 为核对完路径的完整配置。
test -f "$CONFIG"
bash run_models_and_profile.bash --test-config "$CONFIG"
# B 和 C 为该轮产生的基线及参赛版日志目录。
python3 compare_loss.py "$B" "$C" --verbose
python3 compare_tps.py "$B" "$C" --verbose
```

保留每组成功、跳过、失败和重试记录，核查双方用例集合、步数、Loss、吞吐和内存高水位。核对 `run_metadata.log` 中的提交、运行 ID 与 profile 所属目录。若汇总比较出现非模型条目，应保留原始输出并逐组复核，不能仅用 runner 返回码判定通过。非 CUDA 指定后端另按赛题说明准备 InfiniTrain-Backends，并将其 InfiniTrain 子模块指向同一参赛版本。
