# InfiniTrain CPU 证据补充包交付说明

[打开 ZIP](InfiniTrain-CPU-PR-evidence-20261208.zip)

| 项目 | 核验结果 |
| --- | --- |
| ZIP 字节数 | 577,661 |
| ZIP SHA-256 | `7e5cfa9c6d3ade6c841a510f88651f52d518dc474c9f9661ab4fd710bea5cc90` |
| 成员 | 96 个文件，解压共 3,146,214 字节 |
| 根清单 | 95 项，其余全部成员逐项核对 |
| 独立解包 | zipfile 与 unzip 各通过 CRC、成员白名单、全部 SHA-256、包内 `verify.py` 和补丁 Git 回放 |
| 来源快照 | 100 份来源文件打包前后的 SHA-256 一致 |

CPU 构建、原 CTest 和两次补跑均归属 `5af886d14c5d6935dc877fb96bfa4baf5a349272`。原 CTest 为 325 通过、21 跳过、0 失败。真实数据在同一 ELF 上单独通过 1 项，缺配置对照跳过，坏路径对照失败。旧模型四个 CPU 进程均退出 0，Transformer 为 9 通过、12 跳过、0 失败。从已归档日志复核的原 CUDA 核验器仍退出 1。两项 Markdown 改动的树为 `77bd4eeb0ffdce4c8362f69d5980ccd869d0329b`。

解包后先读包根 `README.md`，并执行 `python -I -B verify.py`。完整 CTest 从 `cpu-recheck/test-results.json` 和 `cpu-recheck/ctest-junit.xml` 查阅，真实数据从 `cpu-real-data-recheck/execution/` 查阅，旧模型从 `cpu-legacy-recheck/` 查阅。来源和交付摘要见 `provenance.json`。本次实际执行范围为离线证据与补丁回放核验。
