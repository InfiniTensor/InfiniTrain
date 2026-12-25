"""Create a synthetic miniature LLMC fixture and isolated runner configuration.

Uses the actual example/llama3 loader and training executable. The generated
weights are random, not a model release. The fixture never replaces the
organizer's test_config.json, datasets or checkpoints.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import struct

import numpy as np


def fixture(path):
    path.mkdir(parents=True, exist_ok=False)
    vocab, width, heads, kv, layers, multiple = 128256, 128, 4, 1, 4, 128
    ffn = ((8 * width // 3 + multiple - 1) // multiple) * multiple
    seed = 20261225
    rng = np.random.default_rng(seed)
    with (path / "synthetic.llmc").open("xb") as f:
        header = struct.pack(
            "<8IfIff4i",
            20240803,
            3,
            128,
            vocab,
            layers,
            heads,
            kv,
            width,
            1.0,
            multiple,
            1e-5,
            500000.0,
            0,
            4,
            3,
            2,
        )
        f.write(header.ljust(1024, b"\x00"))

        def random_weights(size):
            # Bounded host memory even with the full Llama vocabulary.
            for offset in range(0, size, 1048576):
                (
                    rng.standard_normal(min(size - offset, 1048576), dtype=np.float32)
                    * 0.02
                ).astype("<f4").tofile(f)

        def ones(size):
            np.ones(size, dtype="<f4").tofile(f)

        random_weights(vocab * width)
        ones(layers * width)
        random_weights(layers * (width + 2 * kv * width // heads) * width)
        random_weights(layers * width * width)
        ones(layers * width)
        for _ in range(3):
            random_weights(layers * ffn * width)
        ones(width)
        random_weights(vocab * width)
    with (path / "tokens.bin").open("xb") as f:
        count = 65536
        f.write(struct.pack("<iii", 20240801, 1, count).ljust(1024, b"\x00"))
        ((np.arange(count, dtype="<i4") * 13 + 7) % 1024).tofile(f)
    hashes = {}
    for name in ("tokens.bin", "synthetic.llmc"):
        with (path / name).open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    meta = dict(
        synthetic=True,
        seed=seed,
        numpy=np.__version__,
        vocab=vocab,
        width=width,
        heads=heads,
        kv_heads=kv,
        layers=layers,
        ffn=ffn,
        sha256=hashes,
    )
    (path / "fixture.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))


def configure(args):
    base = json.loads((args.checkout / "scripts" / "test_config.json").read_text())
    out = args.output.resolve()
    inputs = args.fixture.resolve()
    # This runner removes BUILD_DIR/* and CKPT_ROOT_DIR. Never allow a path
    # supplied by a caller or the official config to be a cleanup target.
    out.mkdir(parents=True, exist_ok=False)
    for path in (out, inputs, args.checkout.resolve()):
        if shlex.quote(str(path)) != str(path):
            raise ValueError("Use simple paths without spaces or shell metacharacters")
    fixture_info = json.loads((inputs / "fixture.json").read_text())
    if fixture_info.get("synthetic") is not True:
        raise ValueError("Expected the local synthetic fixture")
    variables = dict(
        BUILD_DIR=str(out / "scratch-build"),
        CKPT_ROOT_DIR=str(out / "scratch-ckpt"),
        LOG_DIR=str(out / "logs"),
        PROFILE_LOG_DIR=str(out / "profile_logs"),
        COMPARE_LOG_DIR=str(args.compare.resolve()) if args.compare else "",
        LLAMA3_INPUT_BIN=str(inputs / "tokens.bin"),
        LLAMA3_LLMC_FILEPATH=str(inputs / "synthetic.llmc"),
        LLAMA3_TEST_GROUPS="basic",
        GPT2_TEST_GROUPS="disabled",
        QWEN3_TEST_GROUPS="disabled",
        MIXTRAL_TEST_GROUPS="disabled",
        RUN_CTEST="false",
        RUN_PROFILE_TEST="true",
        MAX_TEST_ATTEMPTS="1",
        DEVICE_BACKEND="cuda",
    )
    # Preserve both upstream single-device basic FP32/BF16 tests. No attempt
    # is made to turn unavailable multi-GPU cases into passing local cases.
    group = next(g for g in base["test_groups"] if g["tag"] == "basic")
    tests = [t for t in group["tests"] if t["id"] in ("1", "1_bfloat16")]
    if len(tests) != 2:
        raise ValueError("Check upstream basic test IDs")
    command = [
        "cmake",
        "-G",
        "Ninja",
        "-S",
        str(args.checkout.resolve()),
        "-B",
        ".",
        "-DUSE_CUDA=ON",
        "-DUSE_NCCL=OFF",
        "-DUSE_OMP=OFF",
        "-DBUILD_TEST=OFF",
        "-DPROFILE_MODE=OFF",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_CXX_FLAGS_RELEASE=-O2 -DNDEBUG",
        "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
    ]
    if args.project_include:
        command.append("-DCMAKE_PROJECT_INCLUDE=" + str(args.project_include.resolve()))
    if args.ccache:
        command.extend(
            [
                "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache",
                "-DCMAKE_CUDA_COMPILER_LAUNCHER=ccache",
            ]
        )
    cmd = (
        shlex.join(command) + " && cmake --build . --target llama3 -j " + str(args.jobs)
    )
    config = dict(
        variables=variables,
        basic_compile_commands=[{"id": "local_scaled", "cmd": cmd}],
        test_groups=[{"tag": "basic", "tests": tests}],
    )
    (out / "synthetic_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(out / "synthetic_config.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--create", action="store_true", help="create inputs only")
    parser.add_argument("--checkout", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--project-include", type=Path)
    parser.add_argument("--ccache", action="store_true")
    args = parser.parse_args()
    if args.create:
        fixture(args.fixture)
    elif args.output and args.jobs > 0:
        configure(args)
    else:
        parser.error("specify --create or --output and positive --jobs")
