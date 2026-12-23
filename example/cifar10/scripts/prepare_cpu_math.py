"""Build optional CPU math libraries from pinned local archives without network access."""

import argparse
import hashlib
import os
import platform
import shlex
import subprocess
import sys
from pathlib import Path

SLEEF = "sleef-3.9.0.tar.gz"
SLEEF_HASH = "af60856abac08a3b5e72a8d156dd71fec1f7ac23de8ee67793f45f9edcdf0908"
WHEELS = {
    "mkl": "8b4b731a5652258d84e10dd9c28d68d391e5a81a97a482348f602649837611da",
    "mkl_devel": "11381a99d69547f67e1c45299cf4f7bf46ce0fe31883bb5d4e2074d26c7c45e9",
    "mkl_include": "63ed16ece64d9420e9fe1d5e1b55e0680632b61ad1c0e5f207b17f85233fcc09",
}


def checked(path, expected):
    sha = hashlib.sha256()
    with path.open("rb") as archive:
        for chunk in iter(lambda: archive.read(1 << 20), b""):
            sha.update(chunk)
    if sha.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return path


def prepare(assets, prefix, jobs):
    system, arch = platform.system(), platform.machine().lower()
    mkl = system == "Linux" and arch in ("x86_64", "amd64")
    if not mkl and arch not in ("aarch64", "arm64"):
        raise ValueError(f"Unsupported CPU math target {system} {arch}")
    archive = checked(assets / SLEEF, SLEEF_HASH)
    wheels = []
    if mkl:
        for name, expected in WHEELS.items():
            filename = f"{name}-2024.2.0-py2.py3-none-manylinux1_x86_64.whl"
            wheels.append(checked(assets / filename, expected))

    source, build = prefix / "sleef-src", prefix / "sleef-build"
    source.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["tar", "-xzf", archive, "--strip-components=1", "-C", source], check=True
    )
    subprocess.run(
        [
            "cmake",
            "-S",
            source,
            "-B",
            build,
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_INSTALL_PREFIX={prefix / 'sleef'}",
            "-DCMAKE_INSTALL_LIBDIR=lib",
            "-DBUILD_SHARED_LIBS=OFF",
            "-DSLEEF_BUILD_TESTS=OFF",
            "-DSLEEF_BUILD_DFT=OFF",
            "-DSLEEF_BUILD_QUAD=OFF",
            "-DSLEEF_BUILD_GNUABI_LIBS=OFF",
            "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
        ],
        check=True,
    )
    # Building the library target alone avoids the OpenSSL-dependent hash tests.
    subprocess.run(
        ["cmake", "--build", build, "--target", "sleef", "--parallel", str(jobs)],
        check=True,
    )
    subprocess.run(["cmake", "--install", build], check=True)
    if mkl:
        # The example links oneMKL LP64 with GNU OpenMP or sequential execution.
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "--isolated",
                "install",
                "--no-index",
                "--no-deps",
                "--ignore-installed",
                "--prefix",
                prefix / "mkl",
                *wheels,
            ],
            check=True,
        )
    print(f"export CIFAR_SLEEF_PREFIX={shlex.quote(str(prefix / 'sleef'))}")
    if mkl:
        print(f"export CIFAR_MKL_PREFIX={shlex.quote(str(prefix / 'mkl'))}")
        print(
            'export LD_LIBRARY_PATH="$CIFAR_MKL_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"'
        )
        print("export CIFAR_USE_OMP=ON MKL_THREADING_LAYER=GNU MKL_DYNAMIC=FALSE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--prefix", type=Path, default=Path("build/cifar10-math"))
    parser.add_argument(
        "--jobs",
        type=int,
        default=int(os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL", "4")),
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    prepare(args.assets.resolve(), args.prefix.resolve(), args.jobs)


if __name__ == "__main__":
    main()
