"""Select original single-GPU case definitions and verified synthetic inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil

CASES = {
    "basic": ("1", "1_bfloat16", "2", "2_bfloat16"),
    "recompute": ("2_recompute_uniform2", "2_recompute_block2_bfloat16"),
    "lora": ("1_lora", "1_lora_bfloat16", "2_lora", "2_lora_bfloat16"),
    "checkpoint": (
        "ckpt_no_resume",
        "ckpt_resume",
        "ckpt_bfloat16",
        "ckpt_bfloat16_resume",
    ),
}


def inputs(fixture, model):
    meta = json.loads((fixture / "fixture.json").read_text())
    adapter = json.loads((fixture / "adapter.json").read_text())
    if (
        not meta["synthetic"]
        or not adapter["synthetic"]
        or meta.get("model", "llama3") != model
    ):
        raise ValueError("expected synthetic inputs for " + model)
    for name, digest in {**meta["sha256"], "lora.bin": adapter["sha256"]}.items():
        with (fixture / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("fixture mismatch " + name)
    return {
        model.upper() + "_" + k: str(fixture / v)
        for k, v in (
            ("INPUT_BIN", "tokens.bin"),
            ("LLMC_FILEPATH", "synthetic.llmc"),
            ("LORA_WEIGHTS_DIR", "lora.bin"),
        )
    }


def prepare():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("repo", "run", "gpt2", "llama3"):
        p.add_argument(field, type=Path)
    p.add_argument("--arch", type=Path)
    p.add_argument("--nccl", type=Path)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument(
        "--case-set",
        choices=("all", "common", "gpt2-large", "llama3-large", "gpt2", "llama3"),
        default="all",
    )
    opt = p.parse_args()
    repo, run, gpt, llama = [
        f.resolve() for f in (opt.repo, opt.run, opt.gpt2, opt.llama3)
    ]
    for f in (repo, run, gpt, llama):
        if str(f) != shlex.quote(str(f)):
            raise ValueError("use simple paths")
    if opt.jobs < 1 or opt.run.is_symlink():
        raise ValueError("bad run parameters")
    orig = json.loads((repo / "scripts/test_config.json").read_text())
    groups = []
    for group in orig["test_groups"]:
        tag = group["tag"]
        if tag not in CASES:
            continue
        tests = [t for t in group["tests"] if t["id"] in CASES[tag]]
        if tuple(t["id"] for t in tests) != CASES[tag] or group.get("infini_run_args"):
            raise ValueError("check test group " + tag)
        for t in tests:
            if any(
                t["args"].get(k, 1) != 1
                for k in (
                    "nthread_per_process",
                    "tensor_parallel",
                    "pipeline_parallel",
                    "context_parallel",
                )
            ):
                raise ValueError("not single GPU")
        if opt.case_set == "common":
            tests = [t for t in tests if t["args"].get("batch_size", 4) != 80]
        if opt.case_set.endswith("-large"):
            tests = [t for t in tests if t["args"].get("batch_size", 4) == 80]
        if tests:
            groups.append(dict(group, tests=tests))
    n = sum(len(g["tests"]) for g in groups)
    if n != {"common": 8, "llama3-large": 6, "gpt2-large": 6}.get(opt.case_set, 14):
        raise ValueError("unexpected case count")
    models = (
        ["gpt2", "llama3"]
        if opt.case_set in ("all", "common")
        else [opt.case_set.split("-")[0]]
    )
    v = dict(
        BUILD_DIR=str(run / "scratch-build"),
        CKPT_ROOT_DIR=str(run / "scratch-ckpt"),
        LOG_DIR=str(run / "logs"),
        PROFILE_LOG_DIR=str(run / "profile_logs"),
        COMPARE_LOG_DIR="",
        RUN_CTEST="false",
        RUN_PROFILE_TEST="true",
        MAX_TEST_ATTEMPTS="1",
        DEVICE_BACKEND="cuda",
    )
    for m in ("gpt2", "llama3", "mixtral", "qwen3"):
        v[m.upper() + "_TEST_GROUPS"] = (
            ",".join(g["tag"] for g in groups) if m in models else "disabled"
        )
        if m in models:
            v.update(inputs(gpt if m == "gpt2" else llama, m))
    command = [
        "cmake",
        "-G",
        "Ninja",
        "-S",
        str(repo),
        "-B",
        ".",
        "-DUSE_CUDA=ON",
        "-DUSE_NCCL=" + ("ON" if opt.nccl else "OFF"),
        "-DUSE_OMP=OFF",
        "-DBUILD_TEST=OFF",
        "-DPROFILE_MODE=OFF",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_CXX_FLAGS_RELEASE=-O2 -DNDEBUG",
        "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
    ]
    if opt.arch:
        command.append("-DCMAKE_PROJECT_INCLUDE=" + str(opt.arch.resolve(strict=True)))
    if opt.nccl:
        command.append("-DNCCL_ROOT=" + str(opt.nccl.resolve(strict=True)))
    if shutil.which("ccache"):
        command.extend(
            [
                "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache",
                "-DCMAKE_CUDA_COMPILER_LAUNCHER=ccache",
            ]
        )
    build = (
        shlex.join(command)
        + " && cmake --build . --target "
        + " ".join(models)
        + " -j "
        + str(opt.jobs)
    )
    config = dict(
        variables=v,
        basic_compile_commands=[dict(id="local_scaled", cmd=build)],
        test_groups=groups,
    )
    run.mkdir(parents=True, exist_ok=False)
    (run / "synthetic_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(models, n, "definitions each, normal and profiled")


if __name__ == "__main__":
    prepare()
