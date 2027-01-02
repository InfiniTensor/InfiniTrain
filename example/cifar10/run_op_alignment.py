"""Run the single-operator PyTorch alignment matrix on CPU and CUDA.

Each case runs InfiniTrain (--device) and the same-device PyTorch reference,
then checks output, input gradients, parameter gradients and BN running stats
against the contest FP32 thresholds. 45 operator configurations per device.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_ops import compare_case


def case(op, name, **kwargs):
    return {"op": op, "name": name, **kwargs}


CASES = [
    # Conv2d: dense 3x3 / 5x5, pointwise 1x1, and depthwise 3x3 variants.
    case(
        "conv",
        "conv_dense3x3_basic",
        n=1,
        c=2,
        h=3,
        w=3,
        out_channels=2,
        kernel=3,
        stride=1,
        padding=1,
        groups=1,
        bias=True,
    ),
    case(
        "conv",
        "conv_dense3x3_batch2",
        n=2,
        c=8,
        h=8,
        w=8,
        out_channels=16,
        kernel=3,
        stride=1,
        padding=1,
        groups=1,
        bias=True,
    ),
    case(
        "conv",
        "conv_dense3x3_stride2",
        n=2,
        c=8,
        h=9,
        w=9,
        out_channels=12,
        kernel=3,
        stride=2,
        padding=1,
        groups=1,
        bias=True,
    ),
    case(
        "conv",
        "conv_dense3x3_nopad_nobias",
        n=2,
        c=4,
        h=7,
        w=7,
        out_channels=6,
        kernel=3,
        stride=2,
        padding=0,
        groups=1,
        bias=False,
    ),
    case(
        "conv",
        "conv_dense5x5_pad2",
        n=1,
        c=4,
        h=10,
        w=10,
        out_channels=8,
        kernel=5,
        stride=1,
        padding=2,
        groups=1,
        bias=True,
    ),
    case(
        "conv",
        "conv_pointwise_single",
        n=1,
        c=1,
        h=1,
        w=3,
        out_channels=2,
        kernel=1,
        stride=1,
        padding=0,
        groups=1,
        bias=True,
    ),
    case(
        "conv",
        "conv_pointwise_small",
        n=2,
        c=2,
        h=2,
        w=2,
        out_channels=3,
        kernel=1,
        stride=1,
        padding=0,
        groups=1,
        bias=True,
    ),
    case(
        "conv",
        "conv_pointwise_mid",
        n=4,
        c=16,
        h=8,
        w=8,
        out_channels=24,
        kernel=1,
        stride=1,
        padding=0,
        groups=1,
        bias=True,
    ),
    case(
        "conv",
        "conv_pointwise_nobias",
        n=2,
        c=32,
        h=16,
        w=16,
        out_channels=64,
        kernel=1,
        stride=1,
        padding=0,
        groups=1,
        bias=False,
    ),
    case(
        "conv",
        "conv_depthwise3x3",
        n=1,
        c=2,
        h=4,
        w=4,
        out_channels=2,
        kernel=3,
        stride=1,
        padding=1,
        groups=2,
        bias=False,
    ),
    case(
        "conv",
        "conv_depthwise3x3_bias",
        n=2,
        c=8,
        h=8,
        w=8,
        out_channels=8,
        kernel=3,
        stride=1,
        padding=1,
        groups=8,
        bias=True,
    ),
    case(
        "conv",
        "conv_depthwise3x3_stride2",
        n=2,
        c=8,
        h=10,
        w=10,
        out_channels=8,
        kernel=3,
        stride=2,
        padding=1,
        groups=8,
        bias=True,
    ),
    # BatchNorm2d train/eval, including a large N*H*W split-K shape.
    case("bn", "bn_small_train", n=2, c=2, h=1, w=2, train=True),
    case("bn", "bn_small_eval", n=2, c=2, h=1, w=2, train=False),
    case("bn", "bn_mid_train", n=8, c=8, h=8, w=8, train=True),
    case("bn", "bn_mid_eval", n=8, c=8, h=8, w=8, train=False),
    case("bn", "bn_large_train", n=32, c=16, h=4, w=4, train=True),
    case("bn", "bn_splitk_train", n=128, c=16, h=8, w=8, train=True),
    case("bn", "bn_wide_eval", n=4, c=64, h=8, w=8, train=False),
    # Activations.
    case("relu", "relu_small", n=2, c=3, h=1, w=1),
    case("relu", "relu_mid", n=4, c=16, h=8, w=8),
    case("relu6", "relu6_small", n=2, c=3, h=1, w=1),
    case("relu6", "relu6_mid", n=4, c=16, h=8, w=8),
    # MaxPool2d.
    case(
        "maxpool",
        "maxpool_2x2_stride2",
        n=1,
        c=2,
        h=4,
        w=4,
        kernel=2,
        stride=2,
        padding=0,
    ),
    case(
        "maxpool", "maxpool_2x2_pad1", n=2, c=3, h=5, w=5, kernel=2, stride=2, padding=1
    ),
    case(
        "maxpool",
        "maxpool_3x3_stride2",
        n=2,
        c=8,
        h=8,
        w=8,
        kernel=3,
        stride=2,
        padding=1,
    ),
    case(
        "maxpool",
        "maxpool_2x2_stride1",
        n=2,
        c=8,
        h=8,
        w=8,
        kernel=2,
        stride=1,
        padding=0,
    ),
    case(
        "maxpool", "maxpool_odd", n=2, c=16, h=17, w=17, kernel=2, stride=2, padding=0
    ),
    # AdaptiveAvgPool2d(1).
    case("gap", "gap_small", n=1, c=2, h=3, w=3),
    case("gap", "gap_mid", n=4, c=8, h=7, w=7),
    case("gap", "gap_large", n=2, c=16, h=16, w=16),
    # Linear classifier variants.
    case("linear", "linear_small", n=1, in_features=8, out_features=4, bias=True),
    case("linear", "linear_batch", n=8, in_features=64, out_features=10, bias=True),
    case("linear", "linear_wide", n=16, in_features=128, out_features=256, bias=True),
    case("linear", "linear_nobias", n=32, in_features=256, out_features=64, bias=False),
    # CrossEntropyLoss.
    case("ce", "ce_n1", n=1),
    case("ce", "ce_n8", n=8),
    case("ce", "ce_n32", n=32),
    # Flatten.
    case("flatten", "flatten_small", n=2, c=3, h=2, w=2),
    case("flatten", "flatten_mid", n=4, c=8, h=8, w=8),
    # Batch-1 shapes matching MobileNetV2 stem/pointwise/depthwise/BN/classifier.
    case(
        "conv",
        "conv_stem_single",
        n=1,
        c=3,
        h=32,
        w=32,
        out_channels=32,
        kernel=3,
        stride=1,
        padding=1,
        groups=1,
        bias=False,
    ),
    case(
        "conv",
        "conv_pointwise_single_wide",
        n=1,
        c=32,
        h=32,
        w=32,
        out_channels=32,
        kernel=1,
        stride=1,
        padding=0,
        groups=1,
        bias=False,
    ),
    case(
        "conv",
        "conv_depthwise_single_wide",
        n=1,
        c=32,
        h=32,
        w=32,
        out_channels=32,
        kernel=3,
        stride=1,
        padding=1,
        groups=32,
        bias=False,
    ),
    case("bn", "bn_single_train", n=1, c=32, h=32, w=32, train=True),
    case(
        "linear",
        "linear_single_wide",
        n=1,
        in_features=1280,
        out_features=10,
        bias=True,
    ),
]


def build_flags(case_spec):
    values = {
        "--n": case_spec.get("n", 2),
        "--c": case_spec.get("c", 2),
        "--h": case_spec.get("h", 4),
        "--w": case_spec.get("w", 4),
        "--out_channels": case_spec.get("out_channels", 3),
        "--kernel": case_spec.get("kernel", 3),
        "--stride": case_spec.get("stride", 1),
        "--padding": case_spec.get("padding", 1),
        "--groups": case_spec.get("groups", 1),
        "--in_features": case_spec.get("in_features", 8),
        "--out_features": case_spec.get("out_features", 4),
    }
    infini = [f"{key}={value}" for key, value in values.items()]
    infini.append(f"--bias={'true' if case_spec.get('bias', True) else 'false'}")
    infini.append(f"--train={'true' if case_spec.get('train', True) else 'false'}")

    py = []
    for key, value in values.items():
        py.extend([key.replace("_", "-"), str(value)])
    py.extend(["--bias", "1" if case_spec.get("bias", True) else "0"])
    py.extend(["--train", "1" if case_spec.get("train", True) else "0"])
    return infini, py


def fmt_metric(metrics, key, field):
    entry = metrics.get(key)
    if not entry or entry.get(field) is None:
        return "-"
    return f"{entry[field]:.3e}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--infini-bin", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--torch-python", default="python3")
    parser.add_argument("--devices", default="cpu,cuda")
    args = parser.parse_args()
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    here = Path(__file__).resolve().parent
    torch_script = here / "align_ops_torch.py"
    args.work_dir.mkdir(parents=True, exist_ok=True)
    torch_threads = int(
        subprocess.check_output(
            [args.torch_python, "-c", "import torch; print(torch.get_num_threads())"],
            text=True,
        ).strip()
    )
    run_env = os.environ.copy()
    run_env["OMP_NUM_THREADS"] = str(torch_threads)
    run_env["MKL_NUM_THREADS"] = str(torch_threads)
    run_env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    print(
        f"Using {torch_threads} intra-op threads for PyTorch and InfiniTrain",
        flush=True,
    )

    results = []
    for device in devices:
        for spec in CASES:
            case_dir = args.work_dir / "cases" / spec["name"] / device
            infini_dir = case_dir / "infini"
            torch_dir = case_dir / "torch"
            infini_dir.mkdir(parents=True, exist_ok=True)
            torch_dir.mkdir(parents=True, exist_ok=True)
            infini_flags, py_flags = build_flags(spec)
            infini_cmd = [
                str(args.infini_bin),
                f"--output_dir={infini_dir}",
                f"--device={device}",
                f"--op={spec['op']}",
                *infini_flags,
            ]
            torch_cmd = [
                args.torch_python,
                str(torch_script),
                "--output-dir",
                str(torch_dir),
                "--device",
                device,
                "--op",
                spec["op"],
                *py_flags,
            ]
            with (case_dir / "infini.log").open("w", encoding="utf-8") as log:
                subprocess.run(
                    infini_cmd, check=True, stdout=log, stderr=log, env=run_env
                )
            with (case_dir / "torch.log").open("w", encoding="utf-8") as log:
                subprocess.run(
                    torch_cmd, check=True, stdout=log, stderr=log, env=run_env
                )
            outcome = compare_case(
                torch_dir / "torch.npz", infini_dir, device, spec["op"]
            )
            record = {
                "name": spec["name"],
                "op": spec["op"],
                "device": device,
                **outcome,
            }
            results.append(record)
            print(
                f"{'PASS' if outcome['pass'] else 'FAIL'} {device:4s} {spec['name']}",
                flush=True,
            )

    passed = sum(1 for r in results if r["pass"])
    lines = [
        f"# Single-operator alignment matrix ({len(CASES)} configs x {len(devices)} devices)",
        "",
        f"Result: **{passed}/{len(results)} PASS**.",
        "",
        "| case | op | device | output max_abs | output rel_L2 | input_grad rel_L2 | param_grads rel_L2 | buffers max_abs | verdict |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        m = r["metrics"]
        lines.append(
            "| {name} | {op} | {device} | {omax} | {orel} | {ig} | {pg} | {buf} | {verdict} |".format(
                name=r["name"],
                op=r["op"],
                device=r["device"],
                omax=fmt_metric(m, "output", "max_abs"),
                orel=fmt_metric(m, "output", "rel_l2"),
                ig=fmt_metric(m, "input_grad", "rel_l2"),
                pg=fmt_metric(m, "param_grads", "rel_l2"),
                buf=fmt_metric(m, "buffers", "max_abs"),
                verdict="PASS" if r["pass"] else "FAIL",
            )
        )
    failures = [
        f"- {r['device']} {r['name']}: {'; '.join(r['failures'])}"
        for r in results
        if not r["pass"]
    ]
    if failures:
        lines.extend(["", "## Failures", *failures])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if args.json_out:
        args.json_out.write_text(
            json.dumps(
                {
                    "cases_per_device": len(CASES),
                    "devices": devices,
                    "passed": passed,
                    "total": len(results),
                    "results": results,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    print(f"summary: {passed}/{len(results)} PASS -> {args.report}")


if __name__ == "__main__":
    main()
