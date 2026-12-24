# InfiniTrain 2-2 CPU-only 复验

运行 `infinitrain-cpu-20261208-5af886d14c5d` 于 2026-12-08 11:04:07–11:10:24 UTC 完成。全部阶段退出 0，构建用时 5 分 33 秒。CTest 实测 2.25 秒，共 346 项，其中 325 项通过、21 项跳过、0 项失败。JUnit、CTest 注册清单和逐例 GoogleTest 输出均已回读。[阶段回执](stages.tsv) · [CTest 输出](ctest.log) · [逐例结果与命令](test-results.json)

| 用例 | 通过 | 跳过 | 失败 |
| --- | ---: | ---: | ---: |
| 视觉算子 | 17 | 2 | 0 |
| CpuSlice | 2 | 0 | 0 |
| 视觉训练 Checkpoint | 4 | 0 | 0 |
| 既有 Checkpoint | 36 | 0 | 0 |
| 视觉数据加载 | 9 | 1 | 0 |
| 其余既有测试 | 257 | 18 | 0 |

20 项的 GoogleTest 输出为 `skipped on CPU`，其中包括两项 CUDA stream 用例。另外一项外部数据读取测试因未设置 `CIFAR10_DATA_DIR` 跳过。CTest 将这 21 项均记入 JUnit 的跳过计数。[逐例原始输出](ctest-junit.xml) · [LastTest 日志](ctest-LastTest.log)

仓库 CPU 工作流要求的 `infini_run`、`cifar10`、`cifar10_probe`、`test_vision_cpu`、`test_vision_state_cpu`、`mnist`、`gpt2` 和 `llama3` 均已构建。直接执行视觉算子套件得到 17 通过、2 跳过，视觉状态套件得到 13 通过、1 跳过。`test_verify_run.py` 两项通过。验收脚本语法检查和 CIFAR-10 baseline JSON 检查退出 0。启动器输出 `0/2`、`1/2`。[视觉算子](ci_vision_ops.log) · [视觉状态](ci_vision_state.log) · [Python 检查](ci_verify_run.log) · [rank 输出](ci_launcher_ranks.log)

## 环境与复现

Ubuntu 24.04.5 LTS，GCC 13.3.0，CMake/CTest 3.28.1，Ninja wheel 1.11.1.4，Python 3.12.3。Ninja 二进制报告 `1.11.1.git.kitware.jobserver-1`。控制器及其子进程固定在两个 CPU 核，`nice 15`，GPU 卡时为 0。[环境回执](environment.json) · [工具版本输出](toolchain.log) · [wheel 来源和摘要](tools.json)

CMake 配置为 Ninja、`Release`、`BUILD_TEST=ON`、`USE_CUDA=OFF`、`USE_NCCL=OFF`、`USE_OMP=ON`。OpenMP 实际检测为 4.5，27 个 CPU 内核编译单元带 `-fopenmp -O3 -DNDEBUG -DUSE_OMP=1`。已记录 26 个 ELF 的 SHA-256 和 `DT_NEEDED`，其中 CUDA/NCCL 依赖条目均为 0。[配置日志第 129 行](configure.log#L129) · [CMake 与编译核验](cmake-settings.json) · [ELF 和静态库摘要](elf-and-versions.json)

从固定候选的独立检出根目录运行。将 `RUN` 设为已创建的私有运行目录，并准备 `result/` 子目录。使用上述工具及双核亲和性。

```bash
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2
python3 -m json.tool example/cifar10/baseline.json >/dev/null
cmake --preset vision-cpu
cmake --build --preset vision-cpu --parallel 2
ctest --preset vision-cpu --parallel 2 --output-junit "$RUN/result/ctest-junit.xml"
./build/vision-cpu/tests/vision/test_vision_cpu
./build/vision-cpu/tests/vision/test_vision_state_cpu
python3 tests/vision/test_verify_run.py
bash -n tests/vision/run_acceptance.sh
./build/vision-cpu/infini_run --nnodes=1 --nproc_per_node=2 /bin/sh -c 'echo "$RANK/$WORLD_SIZE"' | sort
```

阶段命令与 CTest 实际注册的命令、参数及测试属性均收入回执。[阶段命令](commands.tsv) · [CTest 注册清单](ctest-catalog.json)

## 源码与依赖

公开基线为 `9df8a0ce764ca5976d24911c77b763a3a8004c87`，补丁 SHA-256 为 `3beb1bc38b0691be60e62affe6124444b4e50181589e0c2c3bc6bd6adf02e03e`。严格应用后得到 Git tree `5af886d14c5d6935dc877fb96bfa4baf5a349272`，69 个变更路径逐项匹配候选清单。本地从回收的 Git blob 和模式清单独立重建了同一 Git tree。[候选清单](../manifest.json) · [应用前检查](patch_check.log) · [输入摘要](input_digests.log)

运行前后核对 447 个 Git 跟踪文件和 2,204 个依赖文件的字节。两份清单的 SHA-256 均为 `3fa7666e378abe5f06d4b37b08f178f9e7ee04d1f085d324a0c4c2e5285c651a`。 [运行前清单](source-before.json) · [运行后清单](source-after.json)

| 依赖 | 版本 | Git link 与 tar PAX commit | 冻结 tar SHA-256 |
| --- | --- | --- | --- |
| Eigen | 3.4.1 | `68f4e58cfacc686583d16cff90361f0b43bc2c1b` | `e83ac369bf033f3231a10083f2b58a55391947c564fdd246332a8519f6187b43` |
| gflags | 2.2.2 | `e171aa2d15ed9eb17054558e0b3a6a413bb01067` | `63fddac98a943c62166d4be53ac7ee7a0f12db008cb6c80f4b896a2a7df5fc05` |
| glog | 0.7.1 | `7b134a5c82c0c0b5698bb6bf7a835b230c5638e4` | `97c5073bad218f63f7d3cd9c3c1540bd8efce287732c06af9f587ca2855d0428` |
| GoogleTest | 1.14.0 | `f8d7d77c06936315286eb55f8de22cd23c188571` | `e5f89b43d9cc0916723695c8503430fdd5cc25e8bd50881dbd242cef468a0533` |

Eigen 版本与 CMake 配置输出和源码版本宏一致，其余版本取自本次构建生成的 CMake 包文件。[依赖归档回执](dependencies.json) · [Eigen 配置输出](configure.log#L132) · [生成的依赖版本记录](elf-and-versions.json)

## JUnit 原件与团队副本

原件保存在远端私有运行目录，SHA-256 为 `a7ee15809aa9d5ec28e9ad4dcb4c93ef3e4f19011cb1c9693a0047322bd325b9`。团队副本将 31 处私有运行路径替换为 `$RUN`，保留用例状态及其余字节。副本 SHA-256 为 `d3a957cf35629cedf739a258cb527e1d68d0c9eee673ea95b14e769a36fa3111`。文件回执逐项列出原件和导出副本的摘要，以及路径替换次数。[JUnit 副本](ctest-junit.xml) · [文件回执](evidence-manifest.json) · [导出摘要](SHA256SUMS)
