#!/usr/bin/env python3
"""Export a TRAINED PyTorch CIFAR-10 checkpoint to InfiniTrain's portable IFTB
weight format (bonus acceptance item #6).

Unlike ``export_alignment_weights.py`` (which only emits deterministic
*initial* weights for alignment), this script converts an arbitrary PyTorch
checkpoint — a raw ``state_dict``, or a dict containing ``state_dict`` /
``model_state_dict`` / ``model`` — into the IFTB tensor-map binary understood by
``LoadTensorMap`` / ``--load_ckpt`` in ``example/cifar10``. It also verifies a
bit-exact roundtrip of every exported tensor.

Usage:
    python3 export_pytorch_checkpoint.py --model mobilenetv2 \
        --checkpoint trained.pt --out weights/mobilenetv2_trained.bin
    # then in InfiniTrain:
    #   ./cifar10 --model=mobilenetv2 --load_ckpt=weights/mobilenetv2_trained.bin \
    #     --device=cuda --eval_only=true --dataset=<data>
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_pytorch_alignment import build_ref_model, filter_state_dict, save_tensor_map, load_tensor_map


def extract_state_dict(obj):
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model", "net", "weights"):
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
        return obj
    if hasattr(obj, "state_dict"):
        return obj.state_dict()
    raise TypeError(f"Unsupported checkpoint type: {type(obj)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=("resnet18", "mobilenetv2"), required=True)
    p.add_argument("--checkpoint", required=True, help="PyTorch .pt/.pth checkpoint path")
    p.add_argument("--out", required=True, help="Output IFTB .bin path")
    p.add_argument("--map_location", default="cpu")
    args = p.parse_args()

    obj = torch.load(args.checkpoint, map_location=args.map_location, weights_only=False)
    sd = extract_state_dict(obj)
    # Strip common prefixes (e.g. "module." from DataParallel / DDP).
    cleaned = {}
    for k, v in sd.items():
        nk = k
        for prefix in ("module.", "model.", "net."):
            if nk.startswith(prefix):
                nk = nk[len(prefix):]
        cleaned[nk] = v

    ref = build_ref_model(args.model)
    ref_keys = set(filter_state_dict(ref.state_dict()).keys())
    missing = sorted(ref_keys - set(cleaned))
    extra = sorted(set(cleaned) - ref_keys)
    if missing:
        print(f"[WARN] {len(missing)} reference keys missing from checkpoint: {missing[:8]}", file=sys.stderr)
    if extra:
        print(f"[INFO] {len(extra)} extra keys ignored: {extra[:8]}", file=sys.stderr)

    exported = filter_state_dict(cleaned)
    if not exported:
        raise SystemExit("No matching tensors exported — checkpoint may be for a different model")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    save_tensor_map(args.out, exported)
    print(f"[EXPORT] {args.model}: {len(exported)} tensors -> {args.out}")

    # Bit-exact roundtrip verification.
    back = load_tensor_map(args.out)
    if set(back) != set(exported):
        raise SystemExit("Roundtrip key mismatch")
    max_err = 0.0
    for k, v in exported.items():
        a = v.detach().cpu().contiguous().numpy()
        b = np.asarray(back[k])
        if a.dtype != b.dtype or a.shape != b.shape:
            raise SystemExit(f"Roundtrip dtype/shape mismatch on {k}")
        max_err = max(max_err, float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.size else 0.0)
    print(f"[ROUNDTRIP] {len(back)} tensors, max_abs_err={max_err:.2e} (bit-exact={max_err == 0.0})")
    if max_err != 0.0:
        raise SystemExit("Roundtrip not bit-exact")


if __name__ == "__main__":
    main()
