"""PyTorch reference for the CIFAR-10 alignment matrix.

Generates deterministic input/target matching align_matrix_infini.cc, loads the
same shared state dict exported by export_torch_weights.py, runs the requested
BN mode and SGD steps, and exports tensors for compare_matrix.py.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from align_torch_networks import MobileNetV2, ResNet18


def make_input(batch, height, width):
    numel = batch * 3 * height * width
    idx = np.arange(numel, dtype=np.uint64)
    hashed = (idx * np.uint64(2654435761)) & np.uint64(0xFFFFFF)
    data = (
        hashed.astype(np.float32) / np.float32(16777215.0) - np.float32(0.5)
    ) * np.float32(3.0)
    return data.reshape(batch, 3, height, width)


def sorted_param_grads(model):
    items = []
    for name, value in model.named_parameters():
        if value.grad is None:
            raise RuntimeError(f"missing gradient for {name}")
        items.append((name, value.grad.detach().cpu().float().contiguous()))
    items.sort(key=lambda item: item[0])
    names = [name for name, _ in items]
    flat = np.concatenate([value.numpy().reshape(-1) for _, value in items])
    return names, flat


def sorted_named_tensors(model, want_buffers=False):
    if want_buffers:
        items = [
            (name, value.detach().cpu().float().contiguous())
            for name, value in model.named_buffers()
            if not name.endswith("num_batches_tracked")
        ]
    else:
        items = [
            (name, value.detach().cpu().float().contiguous())
            for name, value in model.named_parameters()
        ]
    items.sort(key=lambda item: item[0])
    names = [name for name, _ in items]
    flat = np.concatenate([value.numpy().reshape(-1) for _, value in items])
    return names, flat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", choices=("resnet18", "mobilenetv2"), required=True)
    parser.add_argument(
        "--state", type=Path, required=True, help="PyTorch state_dict .pth"
    )
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--height", type=int, default=32)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--bn-train", action="store_true")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="PyTorch reference device; match InfiniTrain device for alignment",
    )
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.device == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if args.device == "cuda" else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    state = torch.load(args.state, map_location="cpu", weights_only=True)
    cls = ResNet18 if args.model == "resnet18" else MobileNetV2
    model = cls()
    model.load_state_dict(state, strict=True)
    model.train(args.bn_train)
    model.to(device).float()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    x_np = make_input(args.batch, args.height, args.width)
    x = torch.from_numpy(x_np.copy()).to(device).requires_grad_(True)
    target = torch.from_numpy(
        np.array([(i * 7 + 3) % 10 for i in range(args.batch)], dtype=np.int64)
    ).to(device)

    losses = []
    export = {}
    for step in range(args.steps):
        if step > 0:
            x.grad = None
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, target)
        loss.backward()
        losses.append(float(loss.detach().cpu().item()))
        if step == 0:
            export["logits"] = logits.detach().cpu().numpy()
            export["loss"] = np.asarray([loss.detach().cpu().item()], dtype=np.float32)
            export["input_grad"] = x.grad.detach().cpu().numpy()
            names, grads = sorted_param_grads(model)
            export["param_names"] = np.array(names)
            export["param_grads"] = grads
        optimizer.step()

    after_names, after_params = sorted_named_tensors(model)
    buffer_names, buffers = sorted_named_tensors(model, want_buffers=True)
    export["after_param_names"] = np.array(after_names)
    export["after_params"] = after_params
    export["buffer_names"] = np.array(buffer_names)
    export["buffers"] = buffers
    export["losses"] = np.asarray(losses, dtype=np.float32)

    # Mirror the C++ checkpoint reload: fresh model + saved state dict + eval.
    state_path = args.output_dir / "state.pt"
    torch.save(
        {key: value.detach().cpu() for key, value in model.state_dict().items()},
        state_path,
    )
    reloaded = cls()
    reloaded.load_state_dict(
        torch.load(state_path, map_location="cpu", weights_only=True)
    )
    reloaded.to(device)
    reloaded.eval()
    with torch.no_grad():
        reload_logits = reloaded(x.detach())
    export["reload_logits"] = reload_logits.detach().cpu().numpy()

    np.savez(args.output_dir / "torch.npz", **export)
    print(f"wrote {args.output_dir / 'torch.npz'} losses={losses}")


if __name__ == "__main__":
    main()
