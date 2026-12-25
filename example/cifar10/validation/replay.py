"""Run a compiled InfiniTrain probe continuously, then save and resume in distinct processes."""

import argparse
import os
from pathlib import Path
import subprocess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("native", type=Path)
    p.add_argument("fixtures", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", required=True, choices=["cpu", "cuda"])
    args = p.parse_args()
    env = dict(
        os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2"
    )
    for block in ("projection", "depthwise"):
        for mode in ("continuous", "save", "resume"):
            out = (
                args.output
                / block
                / ("continuous" if mode == "continuous" else "split")
            )
            out.mkdir(parents=True, exist_ok=mode == "resume")
            command = [
                str(args.native.resolve()),
                block,
                args.device,
                str(args.fixtures / block),
                str(out),
                mode,
            ]
            print("Running", command, flush=True)
            subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
