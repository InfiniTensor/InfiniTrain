"""Compare InfiniTrain vs PyTorch full-network alignment exports.

Usage: python3 compare_network_errors.py \
  --torch torch_network_ref.npz --infini /tmp/opencode/infini_network_ref
"""

import argparse

import numpy as np


def stats(a, b):
    delta = np.abs(a - b)
    rel_l2 = np.linalg.norm(delta.reshape(-1)) / (np.linalg.norm(b.reshape(-1)) + 1e-12)
    return (
        float(delta.max()),
        float(delta.mean()),
        float(np.quantile(delta, 0.50)),
        float(np.quantile(delta, 0.95)),
        float(np.quantile(delta, 0.99)),
        float(rel_l2),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--torch", default="torch_network_ref.npz")
    parser.add_argument("--infini", default="/tmp/opencode/infini_network_ref")
    parser.add_argument("--report", default="")
    args = parser.parse_args()

    ref = np.load(args.torch)
    lines = [
        "# Full-network alignment: InfiniTrain vs PyTorch",
        "",
        "Shared FP32 weights, BN eval, fixed input, loss=sum(y^2). "
        "The report uses the contest relative-L2 definition.",
        "",
        "| Network | Tensor | elements | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | relative_L2 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("resnet18", "mobilenetv2"):
        torch_names = ref[f"{name}_param_names"].astype(str).tolist()
        infini_names = (
            open(f"{args.infini}/{name}_param_names.txt", encoding="utf-8")
            .read()
            .splitlines()
        )
        if torch_names != infini_names:
            raise ValueError(f"parameter-name/order mismatch for {name}")
        for field in ("logits", "loss", "input_grad", "param_grads"):
            a = ref[f"{name}_{field}"]
            b = np.fromfile(f"{args.infini}/{name}_{field}.bin", dtype=np.float32)
            if b.size != a.size:
                lines.append(
                    f"| {name} | {field} | {a.size}/{b.size} | SIZE MISMATCH | | | | | |"
                )
                continue
            b = b.reshape(a.shape)
            mx, mean, p50, p95, p99, rel_l2 = stats(a, b)
            lines.append(
                f"| {name} | {field} | {a.size} | {mx:.3e} | {mean:.3e} | "
                f"{p50:.3e} | {p95:.3e} | {p99:.3e} | {rel_l2:.3e} |"
            )
    report = "\n".join(lines) + "\n"
    print(report)
    if args.report:
        with open(args.report, "w") as f:
            f.write(report)


if __name__ == "__main__":
    main()
