"""Run the full CIFAR-10 alignment matrix against PyTorch references.

Covers both models, batch sizes 1/8/128, resolution 32/64, eval/train BN modes,
a single SGD step (logits/loss/grads/optimizer-step params/running stats) and a
multi-step loss trend, plus checkpoint reload, on CPU and CUDA.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

CONFIGS = [
    # model, batch, height, width, bn_train, steps, tag
    ("resnet18", 1, 32, 32, False, 1, "bs1_32_eval_1step"),
    ("resnet18", 8, 32, 32, False, 1, "bs8_32_eval_1step"),
    ("resnet18", 128, 32, 32, False, 1, "bs128_32_eval_1step"),
    ("resnet18", 8, 64, 64, False, 1, "bs8_64_eval_1step"),
    ("resnet18", 8, 32, 32, True, 1, "bs8_32_train_1step"),
    ("resnet18", 8, 32, 32, True, 5, "bs8_32_train_5step"),
    ("resnet18", 8, 32, 32, False, 5, "bs8_32_eval_5step"),
    ("mobilenetv2", 1, 32, 32, False, 1, "bs1_32_eval_1step"),
    ("mobilenetv2", 8, 32, 32, False, 1, "bs8_32_eval_1step"),
    ("mobilenetv2", 128, 32, 32, False, 1, "bs128_32_eval_1step"),
    ("mobilenetv2", 8, 64, 64, False, 1, "bs8_64_eval_1step"),
    ("mobilenetv2", 8, 32, 32, True, 1, "bs8_32_train_1step"),
    ("mobilenetv2", 8, 32, 32, True, 5, "bs8_32_train_5step"),
    ("mobilenetv2", 8, 32, 32, False, 5, "bs8_32_eval_5step"),
]


def run(cmd, **kwargs):
    print("+", " ".join(str(x) for x in cmd))
    subprocess.run(cmd, check=True, **kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--align-bin", type=Path, required=True)
    parser.add_argument("--cpu-align-bin", type=Path)
    parser.add_argument("--cuda-align-bin", type=Path)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--devices", nargs="+", default=["cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument(
        "--weights-dir",
        type=Path,
        help="shared weight directory (default: example/cifar10/weights)",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    args.work_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = args.weights_dir or (script_dir / "weights")
    weights_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_export:
        for model in ("resnet18", "mobilenetv2"):
            run(
                [
                    sys.executable,
                    str(script_dir / "export_torch_weights.py"),
                    "--model",
                    model,
                    "--seed",
                    str(args.seed),
                    "--save-torch-state",
                    str(weights_dir / f"{model}.pth"),
                    "--output",
                    str(weights_dir / f"{model}.bin"),
                ]
            )

    # PyTorch and oneDNN pick reduction orders based on the active OpenMP
    # thread count. Pin both references and InfiniTrain to PyTorch's default
    # intra-op thread count so CPU comparisons are reproducible.
    torch_threads = int(
        subprocess.check_output(
            [sys.executable, "-c", "import torch; print(torch.get_num_threads())"],
            text=True,
        ).strip()
    )
    run_env = os.environ.copy()
    run_env["OMP_NUM_THREADS"] = str(torch_threads)
    run_env["MKL_NUM_THREADS"] = str(torch_threads)
    run_env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    print(f"Using {torch_threads} intra-op threads for PyTorch and InfiniTrain")

    if args.report.exists():
        args.report.unlink()
    args.report.write_text(
        f"# Full alignment matrix (seed={args.seed})\n\n", encoding="utf-8"
    )

    failures = []
    for model, batch, height, width, bn_train, steps, tag in CONFIGS:
        label = f"{model} {tag}"
        case_dir = args.work_dir / "cases" / f"{model}_{tag}"
        for device in args.devices:
            torch_dir = case_dir / f"torch_{device}"
            torch_cmd = [
                sys.executable,
                str(script_dir / "align_matrix_torch.py"),
                "--output-dir",
                str(torch_dir),
                "--model",
                model,
                "--state",
                str(weights_dir / f"{model}.pth"),
                "--batch",
                str(batch),
                "--height",
                str(height),
                "--width",
                str(width),
                "--steps",
                str(steps),
                "--device",
                device,
            ]
            if bn_train:
                torch_cmd.append("--bn-train")
            run(torch_cmd, env=run_env)

            infini_dir = case_dir / device
            binary = args.align_bin
            if device == "cpu" and args.cpu_align_bin:
                binary = args.cpu_align_bin
            if device == "cuda" and args.cuda_align_bin:
                binary = args.cuda_align_bin
            infini_cmd = [
                str(binary),
                f"--output_dir={infini_dir}",
                f"--device={device}",
                f"--model={model}",
                f"--weights={weights_dir / (model + '.bin')}",
                f"--batch={batch}",
                f"--height={height}",
                f"--width={width}",
                f"--bn_train={'true' if bn_train else 'false'}",
                f"--steps={steps}",
            ]
            run(infini_cmd, env=run_env)
            compare_cmd = [
                sys.executable,
                str(script_dir / "compare_matrix.py"),
                "--torch",
                str(torch_dir / "torch.npz"),
                "--infini",
                str(infini_dir),
                "--device",
                device,
                "--label",
                label,
                "--markdown-out",
                str(args.report),
                "--json-out",
                str(infini_dir / "result.json"),
            ]
            result = subprocess.run(compare_cmd)
            if result.returncode != 0:
                failures.append(f"{label} [{device}]")

    with open(args.report, "a", encoding="utf-8") as f:
        if failures:
            f.write("\n## Failures\n\n" + "\n".join(f"- {x}" for x in failures) + "\n")
            print("FAILURES:", failures)
            raise SystemExit(1)
        f.write("\nAll alignment matrix cases passed.\n")
    print("ALL PASS")


if __name__ == "__main__":
    main()
