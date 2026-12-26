"""Run the stride benchmark against an existing baseline or candidate build."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile


def run_benchmark(args, source, build, binary, compile_command=None):
    command = [str(binary), args.device, args.dtype]
    if args.force:
        command.append("force")
    env = {
        **os.environ,
        "INFINITRAIN_STRIDE_VIEW": "0" if args.legacy else "1",
    }
    with args.output.open("w") as out:
        subprocess.run(command, cwd=source, stdout=out, check=True, env=env)
    timing = "host clock" if args.device == "cpu" else "device stream events"
    args.output.with_suffix(".command.json").write_text(
        json.dumps(
            {
                "compile": compile_command,
                "run": command,
                "source": str(source),
                "build": str(build) if build else None,
                "legacy": args.legacy,
                "timing": timing,
            },
            indent=2,
        )
    )
    if args.device == "cpu":
        print(args.output.read_text())


def legacy_link_dependencies(build):
    """Reuse link libraries when a checkout lacks the benchmark target."""
    link_file = build / "CMakeFiles/llama3.dir/link.txt"
    if link_file.is_file():
        commands = link_file.read_text().splitlines()
    elif (build / "build.ninja").is_file():
        commands = subprocess.check_output(
            ["ninja", "-C", str(build), "-t", "commands", "llama3"], text=True
        ).splitlines()
    else:
        raise ValueError("Legacy builds require Unix Makefiles or Ninja")

    for line in reversed(commands):
        tokens = shlex.split(line)
        if "-o" not in tokens:
            continue
        target = tokens.index("-o") + 1
        if target >= len(tokens) or Path(tokens[target]).name != "llama3":
            continue
        path_flags = ("-L", "-Wl,-rpath,")
        prefix = tokens[:target]
        search_paths = [flag for flag in prefix if flag.startswith(path_flags)]
        start = target + 1
        end = tokens.index("&&", start) if "&&" in tokens[start:] else None
        libraries = tokens[start:end]
        if libraries:
            return search_paths + libraries
    raise ValueError(f"No llama3 link command in {build}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--device", default="cpu", help="Backend name accepted by the binary"
    )
    parser.add_argument(
        "--dtype", default="float32", help="Arithmetic type accepted by the binary"
    )
    parser.add_argument(
        "--legacy", action="store_true", help="Use historical view kernels"
    )
    binary_mode = parser.add_mutually_exclusive_group()
    binary_mode.add_argument(
        "--binary",
        type=Path,
        help="Run this executable without inspecting a build tree",
    )
    binary_mode.add_argument(
        "--use-built",
        action="store_true",
        help="Run the stride_benchmark executable already built by CMake",
    )
    build_micro_help = (
        "Compile the standalone microbenchmark to --output without running it"
    )
    binary_mode.add_argument(
        "--build-micro",
        action="store_true",
        help=build_micro_help,
    )
    args = parser.parse_args()
    if args.force and not args.candidate:
        parser.error("--force requires --candidate")
    if args.build_micro and (args.force or args.legacy):
        parser.error("--force and --legacy are runtime options")
    if args.binary is None and (args.source is None or args.build is None):
        parser.error("--source and --build are required unless --binary is supplied")
    root = Path(__file__).resolve().parents[1]
    source = args.source.resolve() if args.source else root
    build = args.build.resolve() if args.build else None
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.binary is not None:
        binary = args.binary.resolve()
        if not binary.is_file() or not os.access(binary, os.X_OK):
            parser.error(f"Not an executable: {binary}")
        if binary == args.output:
            parser.error("--output must differ from --binary")
        run_benchmark(args, source, build, binary)
        return
    binary_name = "stride_benchmark"
    directories = (build / "tests/benchmarks", build / "tests")
    for directory in directories:
        binary = directory / binary_name
        if args.use_built:
            if binary.is_file() and os.access(binary, os.X_OK):
                run_benchmark(args, source, build, binary)
                return
        elif (
            not args.build_micro
            and (directory / "CMakeFiles/stride_benchmark.dir").is_dir()
        ):
            # Keep CMake in charge of the compiler and registration archives.
            command = ["cmake", "--build", str(build), "--target", binary_name]
            subprocess.run(command, check=True)
            run_benchmark(args, source, build, binary, command)
            return
    if args.use_built:
        parser.error(
            "No executable stride_benchmark in tests/benchmarks or tests",
        )

    database = json.loads((build / "compile_commands.json").read_text())
    sample = next(
        c for c in database if c["file"].endswith("infini_train/src/tensor.cc")
    )
    flags = shlex.split(sample["command"])
    # Keep the compiler, defines and includes. Remove the source and output.
    for option in ("-o", "-c"):
        start = flags.index(option)
        stop = start + 2
        del flags[start:stop]
    # Older releases lack the CMake target. Use their own CPU or CUDA
    # libraries, including the same whole-archive flags for registration.
    dependencies = legacy_link_dependencies(build)

    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        binary = args.output if args.build_micro else Path(temp) / binary_name
        compile_command = (
            flags
            + (["-DSTRIDE_IMPLEMENTATION=1"] if args.candidate else [])
            + [
                str(root / "tests/benchmarks/stride_benchmark.cc"),
                "-o",
                str(binary),
            ]
            + dependencies
        )
        subprocess.run(compile_command, cwd=sample["directory"], check=True)
        if args.build_micro:
            args.output.with_suffix(".command.json").write_text(
                json.dumps(compile_command, indent=2)
            )
            return

        run_benchmark(args, source, build, binary, compile_command)


if __name__ == "__main__":
    main()
