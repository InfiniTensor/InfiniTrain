# CIFAR-10 真实数据读取补跑

在 `research-box` 上直接运行历史 CPU 二进制的 `Cifar10RealDataTest.ReadsExternalBinaryWhenExplicitlyProvided`。真实数据用例于 `2026-12-08T11:51:48.778Z` 至 `2026-12-08T11:51:48.942Z` 执行，原始退出码为 **0**，stdout 输出 `[  PASSED  ] 1 test.`，GoogleTest XML 记录 `skipped="0"` 和 `failures="0"`，stderr 为 0 字节。[标准输出](execution/real-data/stdout.log) · [标准错误](execution/real-data/stderr.log) · [GoogleTest XML](execution/real-data/gtest.xml) · [退出码](execution/real-data/exit-code.txt)

| 调用 | `CIFAR10_DATA_DIR` | 退出码 | GoogleTest 结果 | 运行记录 |
| --- | --- | ---: | --- | --- |
| 无数据对照 | 未设置 | 0 | 1 跳过 | [回执](execution/control-unset/result.json) · [输出](execution/control-unset/stdout.log) |
| 错误路径对照 | `missing-cifar10` | 1 | 1 失败，无法打开首个训练文件 | [回执](execution/control-missing/result.json) · [输出](execution/control-missing/stdout.log) |
| 真实数据 | `../../fixture/cifar-10-batches-bin` | 0 | 1 通过、0 跳过 | [回执](execution/real-data/result.json) · [命令与环境变量](execution/real-data/invocation.json) |

候选 Git tree 为 `5af886d14c5d6935dc877fb96bfa4baf5a349272`。历史运行为 `infinitrain-cpu-20261208-5af886d14c5d`，执行文件 SHA-256 为 `4a894bd700c28bb081ff52c61428d97bfaf8f1cae44935f5221134885acf6364`。执行前后复算的二进制、动态依赖、测试源码和历史 JUnit 摘要一致。历史 CTest 的原始统计是 346 项、325 通过、21 跳过、0 失败。[执行汇总](execution/verification.json) · [执行前输入](execution/inputs-before.json) · [执行后输入](execution/inputs-after.json) · [历史 CTest 回执](../cpu-recheck/README.md)

官方 HTTPS 下载收到 288,000 字节后超时，`curl` 原始退出码为 28。使用项目已有归档经 SSH 传输了 170,052,171 字节，逐块复核 21 段。归档 SHA-256 为 `c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd`。解出的六个 `.bin` 文件在执行前后的 SHA-256 均与项目清单逐项一致。六个文件均可以读取，在测试进程权限下打开写入均被拒绝。[下载原始 stderr](download/stderr.log) · [传输分块回执](download/chunks.jsonl) · [归档回执](archive-source.json) · [六文件清单](data.expected.sha256) · [项目原始清单](../../../runs/cpu-resnet-epoch1/data.sha256)

固定测试断言训练集 50,000 条、测试集 10,000 条，并逐个比较训练索引 `0`、`9999`、`10000`、`49999` 的标签与行 13、列 9 的归一化 RGB，容差为 `1e-6`。回执同时记录了从归档单独读出的原始标签与 RGB 字节。[固定测试补丁](../candidate.patch) · [原始样本回读](fixture.json)

## 命令与环境

实际调用在权限 `0700` 的 `$RUN` 下执行，每次调用使用独立的工作目录、`HOME` 和 `TMPDIR`。三次测试继承控制器实测的 `nice 15`，CPU 亲和均为 `2,11`，`CUDA_VISIBLE_DEVICES` 为空。[环境快照](execution/environment.json) · [运行目录与资源回执](setup.json)

复核命令中的 `$OLD_RUN` 指历史运行目录，`$CASE` 指新私有运行目录的 `execution/real-data` 工作目录。`nice -n 15` 对应从默认 nice 0 启动，数据目录及 `$CASE/home`、`$CASE/tmp` 按回执准备。此命令用于新建的工作目录。

```sh
cd "$CASE"
env -i PATH=/usr/bin:/bin LC_ALL=C LANG=C TZ=UTC \
  HOME="$CASE/home" TMPDIR="$CASE/tmp" CUDA_VISIBLE_DEVICES= \
  OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2 GTEST_COLOR=no GTEST_OUTPUT=xml:gtest.xml \
  CIFAR10_DATA_DIR=../../fixture/cifar-10-batches-bin \
  nice -n 15 /usr/bin/taskset -c 2,11 \
  /usr/bin/setpriv --no-new-privs \
  --bounding-set=-dac_override,-dac_read_search,-fowner,-chown \
  "$OLD_RUN/source/build/vision-cpu/tests/vision/test_vision_state_cpu" \
  --gtest_filter=Cifar10RealDataTest.ReadsExternalBinaryWhenExplicitlyProvided \
  >stdout.log 2>stderr.log
printf '%s\n' "$?" >exit-code.txt
```

导出清单逐文件记录远端原件和团队副本的 SHA-256。脱敏时以 `$OLD_RUN` 替换 GoogleTest 输出中的历史绝对路径。团队副本可在本目录执行 `sha256sum -c SHA256SUMS` 校验。[导出清单](export-manifest.json) · [本地回读](local-verification.json) · [交付文件摘要](SHA256SUMS)
