#!/usr/bin/env python3
"""Static consistency self-check for the CIFAR-10 checkpoint/resume path.

Pure text-level heuristics: no compiler, no CMake/CTest, no CUDA, no build
artifacts, no third-party dependencies (Python 3 standard library only).

Checks:
  1. Both example/cifar10/*_train.cc declare the 4 checkpoint flags.
  2. Resume/save/shuffle logic lines in the two entrypoints are in sync.
  3. Flags documented in docs/cifar10_usage_guide.md exist in both entrypoints.
  4. The iteration directory's latest pointer and rng/idx writes are ordered
     as documented (text-level heuristic only).
  5. Mid-epoch resume is not rejected by the entrypoints.
  6. tests/checkpoint/test_*.cc files are covered by the CMake GLOB and the
     new suite uses the standard registration/ONLY_CPU macros.

Exit code is 0 only when every check passes. A FAIL is a *static* finding, not
proof of a runtime failure; the report must not claim compilation or CTest was
run.
"""

from __future__ import annotations

import argparse
import difflib
import re
import sys
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILES = (
    "example/cifar10/train.cc",
    "example/cifar10/mobilenetv2_train.cc",
)
DOC_FILE = "docs/cifar10_usage_guide.md"
MANAGER_FILE = "infini_train/src/checkpoint/checkpoint_manager.cc"
TESTS_DIR = "tests/checkpoint"
TEST_CMAKE = "tests/checkpoint/CMakeLists.txt"
SUITE_CMAKE = "tests/CMakeLists.txt"

FLAGS = ("save", "resume", "save_interval_steps", "max_checkpoint_keep")

# Lines containing any of these tokens carry the resume/save/shuffle logic.
LOGIC_TOKENS = (
    "ResumeFromCheckpoint",
    "DataLoaderBatchesToSkip",
    "SaveCheckpoint",
    "SaveRNGState",
    "SaveShuffleIndices",
    "LoadRNGState",
    "LoadShuffleIndices",
    "ResolveCheckpointDirectory",
    "FLAGS_save",
    "FLAGS_resume",
    "std::shuffle",
    "batches_to_skip",
    "start_step",
    "start_epoch",
    "consumed_train_samples",
    "save_at",
    "skip_vocab_validation",
    "skip_model_config_validation",
)

CKPT_FILES = (
    "metadata.json",
    "rank_000000/model.ckpt",
    "rank_000000/optimizer.ckpt",
    "trainer_state.json",
    "lr_scheduler.ckpt",
    "rng_state.json",
    "idx.bin",
)


class Report:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0

    def check(self, ok: bool, title: str, detail: str = "") -> None:
        status = "PASS" if ok else "FAIL"
        if ok:
            self.passed += 1
        else:
            self.failed += 1
        print(f"[{status}] {title}")
        if detail:
            for line in detail.rstrip().splitlines():
                print(f"       {line}")

    def summary(self) -> int:
        print(f"\nSUMMARY: {self.passed} PASS, {self.failed} FAIL")
        if self.failed:
            print("静态自检存在 FAIL；不代表编译/CTest 已运行。请按说明逐项复核。")
            return 1
        print("全部静态检查通过；本脚本未编译、未运行 CTest 或 GPU 用例。")
        return 0


def read(root: Path, rel: str) -> str | None:
    path = root / rel
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8")


def logic_signature(text: str) -> list[str]:
    return [
        " ".join(line.split())
        for line in text.splitlines()
        if any(token in line for token in LOGIC_TOKENS)
    ]


def check_flags(report: Report, sources: dict[str, str]) -> None:
    expected = {
        "save": "DEFINE_string(save,",
        "resume": "DEFINE_string(resume,",
        "save_interval_steps": "DEFINE_int32(save_interval_steps,",
        "max_checkpoint_keep": "DEFINE_int32(max_checkpoint_keep,",
    }
    for rel, text in sources.items():
        missing = [f for f, decl in expected.items() if decl not in text]
        report.check(
            not missing,
            f"4 个 checkpoint flag 声明: {rel}",
            (
                "缺失: " + ", ".join(missing)
                if missing
                else ", ".join(f"--{f}" for f in FLAGS)
            ),
        )


def check_logic_sync(report: Report, sources: dict[str, str]) -> None:
    if len(sources) != 2:
        report.check(
            False, "两个训练入口的 resume/shuffle 逻辑同步", "源文件数量不足 2"
        )
        return
    (first_rel, first), (second_rel, second) = list(sources.items())
    a, b = logic_signature(first), logic_signature(second)
    diff = list(
        difflib.unified_diff(a, b, fromfile=first_rel, tofile=second_rel, lineterm="")
    )
    report.check(
        not diff and bool(a),
        "两个训练入口的 resume/shuffle 逻辑同步",
        (
            f"关键逻辑行 {len(a)} 行，逐行一致"
            if not diff and a
            else ("关键逻辑行为空或不一致:\n" + "\n".join(diff[:40]))
        ),
    )


def check_doc_flags(report: Report, sources: dict[str, str], doc: str | None) -> None:
    if doc is None:
        report.check(False, f"文档 flag 与代码一致: {DOC_FILE}", "文档不存在")
        return
    # Only the section-4 parameter table is authoritative: lines like
    # "| `--flag` | ... |" in a fenced markdown table.
    documented = set(re.findall(r"^\|\s*`(--[a-z0-9_]+)`\s*\|", doc, re.M))
    missing_docs = [f for f in FLAGS if f"--{f}" not in documented]
    report.check(
        not missing_docs,
        f"文档第 4 节参数表列出 4 个 checkpoint flag: {DOC_FILE}",
        (
            "参数表缺少: " + ", ".join(f"--{f}" for f in missing_docs)
            if missing_docs
            else "已列出: " + ", ".join(f"--{f}" for f in FLAGS)
        ),
    )
    for rel, text in sources.items():
        absent = [f for f in FLAGS if f"FLAGS_{f}" not in text]
        report.check(
            not absent,
            f"文档 flag 在代码中有 FLAGS_ 使用: {rel}",
            "无 FLAGS_ 引用: " + ", ".join(absent) if absent else "4 个 flag 均被引用",
        )
    missing_files = [f for f in CKPT_FILES if f not in doc]
    report.check(
        not missing_files,
        "文档列出 iter_XXXXXXX 目录内容",
        "缺少: " + ", ".join(missing_files) if missing_files else ", ".join(CKPT_FILES),
    )
    for needle in (
        "latest_checkpointed_iteration.txt",
        "--resume",
        "已知边界",
        "save_interval_steps",
    ):
        report.check(needle in doc, f"文档包含关键说明: {needle}")


def check_ordering(
    report: Report, sources: dict[str, str], manager: str | None
) -> None:
    """latest 发布是否发生在 rng/idx 写入之后（文本级启发式）。

    当前实现由 SaveCheckpoint 的 pre_commit hook 在发布 latest 前写
    rng_state.json / idx.bin；旧实现则在 SaveCheckpoint 返回后写。两种写法
    都接受，但都必须保证「先 payload、后 latest」。
    """
    if manager is None:
        report.check(False, f"latest 发布位置: {MANAGER_FILE}", "文件不存在")
    else:
        body = manager[manager.find("void SaveCheckpoint(") :]
        pre_commit = body.find("args.pre_commit(iteration_dir)")
        latest = body.find("kLatestIterationFilename")
        publish = body.find("output << args.global_step")
        ok = pre_commit >= 0 and latest > pre_commit and publish > pre_commit
        report.check(
            ok,
            f"latest 在 pre_commit(rng/idx) 之后发布: {MANAGER_FILE}",
            f"pre_commit={pre_commit}, latest={latest}, publish={publish}"
            "（文本级启发式：只检查函数体内的先后位置，不能证明运行时顺序）",
        )
    for rel, text in sources.items():
        save = text.find("SaveCheckpoint(")
        pre_hook = text.find(".pre_commit")
        rng_write = text.find("SaveRNGState(")
        idx_write = text.find("SaveShuffleIndices(")
        resume = text.find("ResumeFromCheckpoint(")
        rng_read = text.find("LoadRNGState(")
        idx_read = text.find("LoadShuffleIndices(")
        write_ok = min(save, rng_write, idx_write) >= 0 and save < rng_write < idx_write
        if pre_hook >= 0:
            write_ok = write_ok and save < pre_hook < rng_write
        read_ok = min(resume, rng_read, idx_read) >= 0 and resume < rng_read < idx_read
        report.check(
            write_ok and read_ok,
            f"rng/idx 写入先于 latest 发布、读取在 resume 之后: {rel}",
            "顺序: "
            f"SaveCheckpoint={save}, pre_commit={pre_hook}, "
            f"SaveRNGState={rng_write}, SaveShuffleIndices={idx_write}, "
            f"ResumeFromCheckpoint={resume}, LoadRNGState={rng_read}, "
            f"LoadShuffleIndices={idx_read}"
            "（文本级启发式，不能证明运行时顺序）",
        )


def check_mid_epoch(report: Report, sources: dict[str, str]) -> None:
    reject = re.compile(
        r"CHECK_EQ\s*\(\s*batches_to_skip\s*%\s*steps_per_epoch\s*,\s*0\s*\)"
    )
    for rel, text in sources.items():
        hits = reject.findall(text)
        report.check(
            not hits,
            f"中途 checkpoint 不被 epoch 边界断言拒绝: {rel}",
            (
                "仍存在 epoch-boundary-only 断言（另一位工程师的改动可能在进行中）"
                if hits
                else "未发现 epoch 边界拒绝断言"
            ),
        )
        report.check(
            "batches_to_skip % steps_per_epoch" in text or "start_step" in text,
            f"入口使用批内偏移 start_step: {rel}",
        )


def check_glob(report: Report, root: Path, suite_cmake: str | None) -> None:
    cmake = read(root, TEST_CMAKE)
    report.check(
        cmake is not None and "file(GLOB" in cmake and "test_*.cc" in cmake,
        f"tests/checkpoint/CMakeLists.txt 用 GLOB 收集 test_*.cc: {TEST_CMAKE}",
        "file(GLOB CHECKPOINT_SOURCES .../test_*.cc)" if cmake else "文件不存在",
    )
    test_dir = root / TESTS_DIR
    tests = sorted(test_dir.glob("test_*.cc")) if test_dir.is_dir() else []
    report.check(
        bool(tests),
        "tests/checkpoint 下存在可收集的 test_*.cc",
        "\n".join(f"  - {p.name}" for p in tests) or "目录为空",
    )
    for path in tests:
        text = path.read_text(encoding="utf-8")
        uses_fixture = "test::InfiniTrainTest" in text
        registered = (
            "INFINI_TRAIN_REGISTER_TEST(" in text
            or re.search(r"^TEST\(", text, re.M) is not None
        )
        report.check(
            not uses_fixture or registered,
            f"参数化测试已注册: {path.name}",
            "参数化 fixture 需 INFINI_TRAIN_REGISTER_TEST",
        )
    new_test = "test_checkpoint_manager_resume.cc"
    if (test_dir / new_test).is_file():
        text = (test_dir / new_test).read_text(encoding="utf-8")
        report.check(
            "INFINI_TRAIN_REGISTER_TEST(" in text and "ONLY_CPU()" in text,
            f"新增 CPU-only 测试遵循注册宏: {new_test}",
        )
        for api in (
            "SaveCheckpoint(",
            "ResumeFromCheckpoint(",
            "DataLoaderBatchesToSkip(",
            ".pre_commit",
        ):
            report.check(api in text, f"新增测试调用真实 API: {api}")
    else:
        report.check(False, f"新增测试存在: {new_test}", "文件缺失")
    report.check(
        suite_cmake is not None
        and "INFINI_TRAIN_CPU_TEST_SUITES" in suite_cmake
        and "if(USE_CUDA)" in suite_cmake,
        f"CPU suite 恒定实例化、CUDA suite 受 USE_CUDA 保护: {SUITE_CMAKE}",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="CIFAR-10 checkpoint 静态一致性自检（不编译、不跑 CTest）"
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help="仓库根目录（默认脚本上一级目录）",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    print(f"InfiniTrain checkpoint 静态一致性自检 | root={root}")
    print("模式：纯文本启发式；未编译、未运行 CTest / GPU 用例。\n")

    report = Report()
    sources: dict[str, str] = {}
    for rel in TRAIN_FILES:
        text = read(root, rel)
        if text is None:
            report.check(False, f"训练入口存在: {rel}", "文件不存在")
        else:
            sources[rel] = text
    doc = read(root, DOC_FILE)
    manager = read(root, MANAGER_FILE)
    suite_cmake = read(root, SUITE_CMAKE)

    check_flags(report, sources)
    check_logic_sync(report, sources)
    check_doc_flags(report, sources, doc)
    check_ordering(report, sources, manager)
    check_mid_epoch(report, sources)
    check_glob(report, root, suite_cmake)
    return report.summary()


if __name__ == "__main__":
    sys.exit(main())
