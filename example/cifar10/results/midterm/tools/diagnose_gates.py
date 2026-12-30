"""Separate PyTorch-only diagnostic. Never used to compute acceptance metrics.

Compare two cuDNN interfaces with both cuBLASLt configurations left at their
defaults. Keep forward values unchanged in a third run and replace only the
derivative masks at ReLU and ReLU6 with those recorded by the first run.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np


def checksum(a):
    return hashlib.sha256(a).hexdigest()


def score(a, b):
    d = a.astype("float64") - b
    return dict(
        max_abs=float(np.max(np.abs(d))),
        reference_l2=float(np.sqrt(np.sum(np.square(b, dtype="float64")))),
        difference_l2=float(np.sqrt(np.sum(d * d))),
        relative_l2=float(
            np.sqrt(np.sum(d * d))
            / (np.sqrt(np.sum(np.square(b, dtype="float64"))) + 1e-12)
        ),
    )


def sample(mode, root, model_name, n):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    sys.path.insert(0, str(Path("example/cifar10/scripts").resolve()))
    from torch_reference import configure_cuda, load_model

    configure_cuda(deterministic=True)
    torch.set_num_threads(1)
    torch.set_default_device("cuda")
    torch.manual_seed(83)
    path = root / "weights.bin"
    model = load_model(model_name, path).to(torch.get_default_device())
    x = torch.randn(n, 3, 32, 32)
    y = torch.randint(0, 10, (n,))
    gates = []
    convs = []

    def array(t):
        return t.detach().cpu().numpy()

    def freeze_or_read(key, arr):
        f = root / (key + ".bin")
        if mode == "legacy":
            f.write_bytes(arr.tobytes())
            return arr
        return np.fromfile(f, dtype=arr.dtype).reshape(arr.shape)

    def conv_report(layer, args, out):
        a = array(out)
        z = freeze_or_read(f"conv-{len(convs)}", a)
        convs.append(dict(shape=list(a.shape), **score(a, z)))

    # Collect a stock forward/backward on this very same state and data.
    # Restore BN statistics and remove all gradients before observing the model.
    initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
    control = model(x)
    control_loss = F.cross_entropy(control, y)
    control_loss.backward()
    stock = {k: checksum(array(v.grad).tobytes()) for k, v in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    model.load_state_dict(initial)
    del initial

    def observe(t, output, cap=None):
        current = (t > 0) if cap is None else ((t > 0) & (t < cap))
        a = array(current)
        baseline = freeze_or_read(f"gate-{len(gates)}", a)
        changed = a != baseline
        mismatches = int(np.count_nonzero(changed))
        farthest = 0.0
        if mismatches:
            points = array(t)[changed]
            dist = np.abs(points)
            if cap is not None:
                dist = np.minimum(dist, np.abs(points - cap))
            farthest = float(np.max(dist))
        gates.append(
            dict(
                index=len(gates) + 1,
                activation="ReLU6" if cap else "ReLU",
                shape=list(a.shape),
                elements=a.size,
                different=mismatches,
                max_distance_to_boundary=farthest,
            )
        )
        if mode == "substitute":
            # For diagnosis only. The recorded gate replaces only the derivative.
            alternate = output.detach() + (t - t.detach()) * torch.from_numpy(
                baseline
            ).to(t.device)
            if not torch.equal(alternate, output):
                raise ValueError("changed forward")
            return alternate
        return output

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            module.register_forward_hook(conv_report)
        if isinstance(module, nn.ReLU6):
            # nn.ReLU6 may dispatch through Hardtanh instead of functional.relu6.
            module.register_forward_hook(
                lambda mod, args, out: observe(args[0], out, 6)
            )

    original_relu = F.relu
    active = False

    def measured_relu(t, inplace=False):
        nonlocal active
        if inplace:
            raise ValueError("unexpected in-place activation")
        # The default-device dispatcher can reenter functional.relu while
        # evaluating original_relu. Observe exactly the outer call.
        if active:
            return original_relu(t)
        active = True
        try:
            out = original_relu(t)
        finally:
            active = False
        return observe(t, out)

    F.relu = measured_relu
    try:
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
    finally:
        F.relu = original_relu
    if not torch.equal(logits, control) or not torch.equal(loss, control_loss):
        raise ValueError("instrumentation changed forward")
    counts = (len(convs), len(gates), sum(v["elements"] for v in gates))
    expected = {"resnet18": (20, 17, 71303168), "mobilenetv2": (52, 35, 12017664)}
    if counts != expected[model_name]:
        raise ValueError((model_name, "unexpected coverage", counts))
    measured = {
        k: checksum(array(v.grad).tobytes()) for k, v in model.named_parameters()
    }
    if mode != "substitute" and measured != stock:
        raise ValueError("recording changed a gradient")
    grads = {}
    for k, v in model.named_parameters():
        a = array(v.grad)
        b = freeze_or_read("g-" + k, a)
        grads[k] = score(a, b)
    out = dict(
        model=model_name,
        batch=n,
        side=32,
        input_seed=83,
        mode=mode,
        weights=checksum(path.read_bytes()),
        inputs=checksum(array(x).tobytes() + array(y).tobytes()),
        logits=checksum(array(logits).tobytes()),
        loss=loss.item(),
        convolutions=convs,
        gates=gates,
        gradient_to_legacy=grads,
        stock_forward_equal=True,
        stock_gradients_equal=(measured == stock),
        stock_gradients_sha256=checksum(json.dumps(stock, sort_keys=True).encode()),
        flipped=sum(e["different"] for e in gates),
        total=sum(e["elements"] for e in gates),
        max_gradient_l2=max(v["relative_l2"] for v in grads.values()),
        gradients_above_1em3_relative=sum(
            v["relative_l2"] > 1e-3 for v in grads.values()
        ),
    )
    print(json.dumps(out, allow_nan=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--child", nargs=4, metavar=("mode", "directory", "model", "batch"))
    a = p.parse_args()
    if a.child:
        mode, d, m, b = a.child
        sample(mode, Path(d), m, int(b))
        return
    if not a.output or not a.binary:
        p.error("--binary and --output required")
    anchor = Path("example/cifar10/weights/local")
    anchor.mkdir(exist_ok=True, parents=True)
    result = []
    for m, b in [("resnet18", 128), ("mobilenetv2", 8)]:
        with tempfile.TemporaryDirectory(dir=anchor) as d:
            subprocess.run(
                [
                    str(a.binary),
                    "--mode=init",
                    "--device=cuda",
                    "--model=" + m,
                    "--seed=42",
                    "--output=" + d + "/weights.bin",
                ],
                check=True,
            )
            rows = []
            for mode in ["legacy", "default", "substitute"]:
                env = {
                    **os.environ,
                    "NVIDIA_TF32_OVERRIDE": "0",
                    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                    "OPENBLAS_NUM_THREADS": "1",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                }
                for key in ("TORCH_CUDNN_V8_API_DISABLED", "DISABLE_ADDMM_CUDA_LT"):
                    env.pop(key, None)
                if mode == "legacy":
                    env["TORCH_CUDNN_V8_API_DISABLED"] = "1"
                r = subprocess.check_output(
                    [sys.executable, __file__, "--child", mode, d, m, str(b)],
                    text=True,
                    env=env,
                    timeout=120,
                )
                v = json.loads(r)
                rows.append(v)
                print(
                    m,
                    b,
                    mode,
                    v["flipped"],
                    v["total"],
                    v["max_gradient_l2"],
                    v["gradients_above_1em3_relative"],
                    flush=True,
                )
            if len({(r["inputs"], r["weights"]) for r in rows}) != 1:
                raise ValueError("input mismatch")
            for key in (
                "logits",
                "loss",
                "gates",
                "convolutions",
                "stock_gradients_sha256",
            ):
                if rows[1][key] != rows[2][key]:
                    raise ValueError("forward mismatch " + key)
            result.extend(rows)
    a.output.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
