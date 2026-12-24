# InfiniTrain 2-2 同版 clang-tidy 与 IWYU 复核

候选 `5af886d` 在 research-box 的 clang-tidy 和 IWYU 全量扫描均通过。两组仓库入口都退出 `0`，各完成 200 个不同翻译单元，编译中断和有效诊断均为 `0`。这是 Ubuntu 24.04.5 上的独立 CPU 运行，两个组使用各自生成的编译数据库。 [运行回执](result/candidate-retry/exit.json) · [汇总](summary.json)

运行号 `infinitrain-lint-20261208-5af886d14c5d-t22142cd0`。复跑控制器在 2026-12-08T12:35:59+00:00 至 2026-12-08T12:45:06+00:00 UTC 执行，共 547.25 秒。CPU 亲和性为 2 核，`nice 15`，CUDA 可见设备为空，GPU 卡时为 0。 [运行环境](result/candidate-retry/environment.json) · [提交回执](result/retry-launch.json)

| 组 | 仓库入口退出码 | 数据库记录 | 项目命令 | 不同 TU | 底层调用 | 原始 / 去重诊断 | 扫描用时 | 进程组合计 RSS 峰值采样 | 扫描期间最低可用磁盘 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clang-tidy 18.1.3 | `0` | 248 | 230 | 200 | 200 | 0 / 0 | 249.91 秒 | 565.3 MiB | 18.47 GB |
| IWYU 0.21，Clang 17.0.6 | `0` | 248 | 230 | 200 | 230 | 0 / 0 | 282.71 秒 | 516.0 MiB | 18.46 GB |

clang-tidy 的发行版 runner 对每个源文件发出一次调用，并加载 `infinitrain-no-member-definitions-in-headers`。仓库过滤数据库保留同一源文件在不同目标里的编译记录。IWYU 从仓库入口选择不同 TU，发行版 runner 实际执行 230 条编译命令，所有子进程退出 `0`。原始及去重 include 建议均为 `0`。 [clang-tidy 独立覆盖复算](result/candidate-retry/clang-tidy/verified-coverage.json) · [IWYU 逐次回执](result/candidate-retry/iwyu/invocations.json)

| 目录 | 不同 TU | clang-tidy 调用 | IWYU 调用 |
| --- | ---: | ---: | ---: |
| `example` | 20 | 20 | 33 |
| `infini_train` | 122 | 122 | 122 |
| `tests` | 57 | 57 | 74 |
| `tools` | 1 | 1 | 1 |

## 首轮故障与配对定位

CMake 3.28.1 的 Ninja 编译数据库引用未生成的 `@*.modmap`。clang-tidy 首轮触达 200 个 TU，退出 `1`。原始输出有 230 条无源码行号的缺失 `.modmap` 驱动错误。仓库脚本按源码行号统计的诊断为 0，这一计数未覆盖驱动错误。固定基线 `9df8a0ce764ca5976d24911c77b763a3a8004c87` 与候选的 `infini_train/src/autograd/grad_mode.cc` 字节相同，用同一版本、插件和配置分别退出 `1`，均复现同一缺失文件错误。 [首轮原始输出](result/candidate/clang-tidy/clang-tidy-raw.txt) · [首轮独立复算](result/candidate/clang-tidy/verified-coverage.json) · [基线配对](result/baseline-pair/original-cmake/comparison.json)

IWYU 首轮判定为环境故障。仓库入口和全部 230 个子进程均退出 `0`。逐次 `stderr` 各有一条缺失 `.modmap` 的驱动错误，原始和去重后均为 230 条，涉及 230 次调用、200 个不同翻译单元。首轮控制器的统计遗漏了这些无源码行号的错误。派生回执逐次比对了子进程日志、聚合日志和仓库入口输出，收录了去重后的错误全文。 [首轮复算回执](initial-iwyu-recount.json) · [首轮原始回执的团队副本](result/candidate/iwyu/summary.json) · [首轮原始日志的团队副本](result/candidate/iwyu/iwyu-raw.txt)

两组切换到 CMake 3.28.4，沿用原配置选项重新生成数据库，`.modmap` 参数均为 0。同一 `infini_train/src/autograd/grad_mode.cc` 的 IWYU 子进程在两轮均退出 `0`，缺失 `.modmap` 的错误从 1 条降为 0。 [clang-tidy 数据库](result/candidate-retry/clang-tidy/module-map-audit.json) · [IWYU 数据库](result/candidate-retry/iwyu/module-map-audit.json)

复跑使用 CMake 3.28.4，工具来自经校验的PyPI 发布的 wheel，整包 SHA-256 为 `bc06b483cb2bcaf78184e66ac7fd0f3bbe4ed9a690369b1e4897b19568d566dd`。最小 C++20 配置用同一 Clang 18 和 Ninja 复现了 3.28.1 的导出问题，并确认补丁版已修复。 [最小复现配对](result/cmake-wheel-recovery/modmap-reproduction.json) · [发布页](https://pypi.org/project/cmake/3.28.4/) · [上游问题](https://gitlab.kitware.com/cmake/cmake/-/work_items/25657) · [上游修订](https://gitlab.kitware.com/cmake/cmake/-/merge_requests/9100)

签名索引选出 33 个包，实际核验并解包 31 个，共 222,364,848 字节。`icu-devtools` 和 `libicu-dev` 的索引版本返回 HTTP 404。两组工具的动态链接和配置均实测通过，clang-tidy 自定义插件已验证加载。 [签名索引](result/toolchain/signed-indexes.json) · [包摘要](result/toolchain/verified-packages.json) · [工具链首轮](result/toolchain/exit.json) · [工具链恢复](result/toolchain/recovery/exit.json)

## 固定输入与完整性

候选 Git tree 为 `5af886d14c5d6935dc877fb96bfa4baf5a349272`，补丁 SHA-256 为 `3beb1bc38b0691be60e62affe6124444b4e50181589e0c2c3bc6bd6adf02e03e`。源码清单 SHA-256 为 `3fa7666e378abe5f06d4b37b08f178f9e7ee04d1f085d324a0c4c2e5285c651a`。复跑前后核对 447 个 Git 跟踪文件和 2,204 个依赖文件，并回核四个 Git link 及冻结 tar 的 PAX commit。原 CTest JUnit SHA-256 为 `a7ee15809aa9d5ec28e9ad4dcb4c93ef3e4f19011cb1c9693a0047322bd325b9`，团队 CTest 副本也已回读。 [固定候选输入](result/inputs/candidate-before.json) · [复跑后核验](result/candidate-retry/source-and-parent-after.json) · [既有 CTest 副本](../cpu-recheck/ctest-junit.xml)

| Git 对象文件 | SHA-256 |
| --- | --- |
| `.github/workflows/clang-tidy.yaml` | `a829e0bdb3446053a19b74e1b2814af5d6c59907f2880c5fc8689b6c843a1f15` |
| `.github/workflows/iwyu.yaml` | `08f37bb7040e5ed8814bd7615623867d35d026e4267b15a6e09ee132dbb79d12` |
| `.clang-tidy` | `d2fd75e9c8354aa52a3f9694ad2cb7bdcf80b6e0f1bff91c11dc96fae5cd9c52` |
| `scripts/iwyu.imp` | `4ad0a5f19305961eb5f2c7e74ebd4dc3ea5e84dd140e2fe7d09f7db10c578512` |

工具版本、runner 文件、插件、编译数据库和配置的摘要可逐项回读。 [Git 对象摘要](result/inputs/workflow-and-config-digests.json) · [clang-tidy 工具](result/candidate-retry/clang-tidy/tools.json) · [插件验证](result/candidate-retry/clang-tidy/plugin.json) · [IWYU 工具](result/candidate-retry/iwyu/tools.json)

## 复现

在新建的私有候选副本中执行。`RUN` 指具备已验证工具前缀的私有目录，`OUT` 指新建的配置输出目录。将进程亲和性限制在两个获准的 CPU 核并使用 `nice 15`。源码、插件配置和 mapping 取上表对应的 Git 对象。下列 `cmake` 命令只编译自定义插件，项目本体由两条 `cmake -S .` 生成独立数据库。 [clang-tidy 实际配置](result/candidate-retry/clang-tidy/configure.json) · [IWYU 实际配置](result/candidate-retry/iwyu/configure.json)

```bash
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2
prefix="$RUN/llvm/usr"
export PATH="$RUN/venv/bin:$prefix/bin:$prefix/lib/llvm-18/bin:$prefix/lib/llvm-17/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="$prefix/lib/x86_64-linux-gnu:$prefix/lib/llvm-18/lib:$prefix/lib/llvm-17/lib"
export CMAKE_PREFIX_PATH="$prefix"
cmake_bin="$RUN/cmake-wheel-recovery/cmake/data/bin/cmake"
opts=(-G Ninja -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_CXX_SCAN_FOR_MODULES=OFF
      -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DUSE_OMP=OFF -DBUILD_TEST=ON)
"$cmake_bin" -S tools/clang_tidy -B "$OUT/plugin" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$prefix/bin/clang-18" -DCMAKE_CXX_COMPILER="$prefix/bin/clang++-18" \
  -DLLVM_DIR="$prefix/lib/llvm-18/lib/cmake/llvm" -DClang_DIR="$prefix/lib/llvm-18/lib/cmake/clang"
"$cmake_bin" --build "$OUT/plugin" --parallel 2
"$cmake_bin" -S . -B "$OUT/clang-tidy" "${opts[@]}" -DCMAKE_CXX_COMPILER="$prefix/bin/clang++-18"
"$cmake_bin" -S . -B "$OUT/iwyu" "${opts[@]}" \
  -DCMAKE_C_COMPILER="$prefix/bin/clang-17" -DCMAKE_CXX_COMPILER="$prefix/bin/clang++-17"
python3 scripts/clang_tidy.py --all --jobs 2 --build-dir "$OUT/clang-tidy" \
  --load-plugin "$OUT/plugin/InfiniTrainTidy.so"
python3 scripts/iwyu.py --all --jobs 2 --build-dir "$OUT/iwyu"
```

正式复跑复用了已校验摘要并重新加载验证的插件。IWYU 用观察器记录真实子进程的两路输出、退出码和参数，发行版 runner 通过 `IWYU_BINARY` 调用观察器。 [clang-tidy 执行回执](result/candidate-retry/clang-tidy/scan.json) · [IWYU 执行回执](result/candidate-retry/iwyu/scan.json) · [IWYU 观察器回执](result/candidate-retry/iwyu/observer.json)

## 证据回查

远端原件由获准的 `research-box` 入口按运行号和 `result/` 相对路径回查。团队目录保存脱敏副本，`$RUN` 和 `$CPU_PARENT` 分别代表本次运行目录和既有 CPU 复验目录。清单记录 1,887 份远端原件及其团队副本的摘要、字节数和替换次数，并记录本地生成的首轮复算回执与汇总的摘要。在团队归档根目录执行 `sha256sum --strict --quiet --check SHA256SUMS` 可核验其余 1,891 份文件。 [原件、副本与派生文件清单](evidence-manifest.json) · [团队归档 SHA-256](SHA256SUMS)
