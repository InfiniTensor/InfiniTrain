"""Same-weight reference, real CIFAR training and full-step benchmark."""

import argparse
import json
import math
import os
import resource
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import state_dict

MODELS = ("resnet18", "mobilenetv2")


def conv(inc, out, k, stride=1, groups=1):
    return nn.Conv2d(
        inc, out, k, stride=stride, padding=k // 2, groups=groups, bias=False
    )


class BasicBlock(nn.Module):
    def __init__(self, inc, out, stride):
        super().__init__()
        self.body = nn.Sequential(
            conv(inc, out, 3, stride),
            nn.BatchNorm2d(out),
            nn.ReLU(),
            conv(out, out, 3),
            nn.BatchNorm2d(out),
        )
        self.skip = (
            nn.Sequential(conv(inc, out, 1, stride), nn.BatchNorm2d(out))
            if inc != out or stride != 1
            else nn.Identity()
        )

    def forward(self, x):
        return F.relu(self.body(x) + self.skip(x))


class InvertedResidual(nn.Module):
    def __init__(self, inc, out, expansion, stride):
        super().__init__()
        mid = inc * expansion
        body = (
            [conv(inc, mid, 1), nn.BatchNorm2d(mid), nn.ReLU6()]
            if expansion != 1
            else []
        )
        body.extend(
            [
                conv(mid, mid, 3, stride, mid),
                nn.BatchNorm2d(mid),
                nn.ReLU6(),
                conv(mid, out, 1),
                nn.BatchNorm2d(out),
            ]
        )
        self.body = nn.Sequential(*body)
        self.residual = stride == 1 and inc == out

    def forward(self, x):
        y = self.body(x)
        return y + x if self.residual else y


class Classifier(nn.Module):
    def __init__(self, name):
        super().__init__()
        if name == "resnet18":
            inc = 64
            layers = [conv(3, inc, 3), nn.BatchNorm2d(inc), nn.ReLU()]
            for c in (64, 128, 256, 512):
                layers.extend(
                    [BasicBlock(inc, c, 1 if inc == c else 2), BasicBlock(c, c, 1)]
                )
                inc = c
        elif name == "mobilenetv2":
            inc = 32
            layers = [conv(3, inc, 3), nn.BatchNorm2d(inc), nn.ReLU6()]
            for t, c, repeats, s in (
                (1, 16, 1, 1),
                (6, 24, 2, 1),
                (6, 32, 3, 2),
                (6, 64, 4, 2),
                (6, 96, 3, 1),
                (6, 160, 3, 2),
                (6, 320, 1, 1),
            ):
                for i in range(repeats):
                    layers.append(InvertedResidual(inc, c, t, s if i == 0 else 1))
                    inc = c
            layers.extend([conv(inc, 1280, 1), nn.BatchNorm2d(1280), nn.ReLU6()])
            inc = 1280
        else:
            raise ValueError(f"Unknown model {name}")
        self.features = nn.Sequential(*layers)
        self.fc = nn.Linear(inc, 10)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        nn.init.normal_(self.fc.weight, std=0.01)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        return self.fc(F.adaptive_avg_pool2d(self.features(x), 1).flatten(1))


def configure_cuda(rank=0, deterministic=False):
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False


def load_model(name, path):
    model = Classifier(name).cpu()
    if path:
        weights = state_dict.read(path)
        model.load_state_dict(
            {k: torch.from_numpy(weights[k]) for k in model.state_dict()}, strict=True
        )
    return model


MASK = (1 << 64) - 1


def random_words(state):
    while True:
        state = (state + 0x9E3779B97F4A7C15) & MASK
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        yield z ^ (z >> 31)


def epoch_order(size, seed, epoch):
    values = list(range(size))
    words = random_words((seed << 32) ^ epoch)
    for i in range(size - 1, 0, -1):
        j = next(words) % (i + 1)
        values[i], values[j] = values[j], values[i]
    return values


def records(root, train, limit=0):
    names = [f"data_batch_{i}" for i in range(1, 6)] if train else ["test_batch"]
    rows = np.concatenate(
        [
            np.memmap(
                root / (name + ".bin"), dtype="uint8", mode="r", shape=(10000, 3073)
            )
            for name in names
        ]
    )
    return rows[: limit or len(rows)]


def batch(rows, ids, augment, seed, epoch):
    subset = rows[ids]
    images = subset[:, 1:].reshape(-1, 3, 32, 32)
    if augment:
        padded = np.pad(images, ((0, 0), (0, 0), (4, 4), (4, 4)))
        images = np.empty_like(images)
        for i, idx in enumerate(ids):
            words = random_words(
                (seed << 32) ^ epoch ^ (((idx + 1) * 0xD1342543DE82EF95) & MASK)
            )
            y, x = next(words) % 9, next(words) % 9
            crop = padded[i, :, y : y + 32, x : x + 32]
            images[i] = crop[:, :, ::-1] if next(words) & 1 else crop
    means = np.array([0.4914, 0.4822, 0.4465], dtype="f4")[None, :, None, None]
    stds = np.array([0.2470, 0.2435, 0.2616], dtype="f4")[None, :, None, None]
    x = (images.astype("f4") / np.float32(255) - means) / stds
    return torch.from_numpy(x), torch.from_numpy(subset[:, 0].astype("int64"))


def training_step(args, model, opt, x, y):
    """Match the native training scale. Graph and eager training share this step."""
    opt.zero_grad(set_to_none=True)
    dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    with torch.amp.autocast(args.device, dtype=dtype, enabled=args.amp != "fp32"):
        loss = F.cross_entropy(model(x), y)
    if args.amp == "fp16":
        (loss * 128).backward()
        torch._foreach_mul_(
            [p.grad for p in model.parameters() if p.grad is not None], 1.0 / 128
        )
    else:
        loss.backward()
    opt.step()
    return loss.detach()


def capture_training(
    args, model, opt, rows, stream=None, world=1, rank=0, *, cleanup=None
):
    """Capture both batch sizes with the same device LR and momentum buffers."""
    if stream is None:
        stream = torch.cuda.Stream()
    initial = {k: t.clone() for k, t in model.state_dict().items()}
    opt.param_groups[0]["lr"] = torch.tensor(args.lr, device="cuda")
    stream.wait_stream(torch.cuda.current_stream())
    captured = {}
    sizes = {min(args.batch, len(rows)), len(rows) % args.batch} - {0}
    with torch.cuda.stream(stream):
        for size in sorted(sizes, reverse=True):
            ids = list(range(rank, size, world))
            x, y = batch(rows, ids, False, 0, 0)
            x, y = x.cuda(), y.cuda()
            if args.amp != "fp32":
                x = x.contiguous(memory_format=torch.channels_last)
            for _ in range(max(1, args.warmup)):
                training_step(args, model, opt, x, y)
            graph = torch.cuda.CUDAGraph()
            # Even a failed capture may be retained by an exception traceback.
            if cleanup is not None:
                cleanup.callback(graph.reset)
            with torch.cuda.graph(graph, stream=stream):
                loss = training_step(args, model, opt, x, y)
            captured[len(ids)] = graph, x, y, loss
        # Warmup must leave both affine parameters and BN buffers untouched.
        # The initial SGD velocity is zero for the selected recipe.
        model.load_state_dict(initial)
        for state in opt.state.values():
            if "momentum_buffer" in state:
                state["momentum_buffer"].zero_()
    stream.synchronize()
    return captured


def train(args, model, opt, stream=None, world=1, rank=0):
    # Release both the full and tail graphs before main tears down NCCL.
    with ExitStack() as cleanup:
        _train(args, model, opt, stream, world, rank, cleanup)


def _train(args, model, opt, stream, world, rank, cleanup):
    training = records(args.data, True, args.train_limit)
    testing = records(args.data, False, args.test_limit)
    if args.device == "cuda":
        # Replay reuses allocations made during capture. Include their peak.
        torch.cuda.reset_peak_memory_stats()
    if args.batch <= 0 or args.batch % world or len(training) % world:
        raise ValueError("reference training requires equal nonempty shards")
    graphs = (
        capture_training(
            args, model, opt, training, stream, world, rank, cleanup=cleanup
        )
        if args.cuda_graph
        else {}
    )
    eval_model = model.module if world > 1 else model
    for epoch in range(args.epochs):
        if epoch and args.device == "cuda":
            # Exclude evaluation and the preceding rank-consistency check.
            # Epoch 1 still includes capture and warmup allocations.
            torch.cuda.reset_peak_memory_stats()
        lr = args.lr * (1 + math.cos(math.pi * epoch / args.epochs)) / 2
        model.train()
        order = epoch_order(len(training), args.seed, epoch)
        losses = []
        if world > 1:
            torch.distributed.barrier()
        start = perf_counter()
        if graphs:
            opt.param_groups[0]["lr"].fill_(lr)
        else:
            opt.param_groups[0]["lr"] = lr
        for pos in range(0, len(order), args.batch):
            ids = order[pos : pos + args.batch][rank::world]
            x, y = batch(training, ids, args.augment, args.seed, epoch)
            if graphs:
                graph, pixels, labels, loss = graphs[len(ids)]
                pixels.copy_(x, non_blocking=True)
                labels.copy_(y, non_blocking=True)
                graph.replay()
                # The next replay overwrites the scalar in the graph pool.
                losses.append(loss.clone())
            else:
                losses.append(
                    training_step(
                        args, model, opt, x.to(args.device), y.to(args.device)
                    )
                )
        values = torch.stack(losses)
        if world > 1:
            torch.distributed.all_reduce(values)
            values.div_(world)
        values = values.cpu().tolist()
        total = sum(
            v * min(args.batch, len(order) - i * args.batch)
            for i, v in enumerate(values)
        )
        elapsed = perf_counter() - start
        if not math.isfinite(total):
            raise RuntimeError("non-finite training loss")
        peak = (
            torch.cuda.max_memory_allocated() / (1024**2)
            if args.device == "cuda"
            else 0
        )
        param_diff = None
        if world > 1:
            # Local BN buffers can differ. The trainable parameters must
            # agree on the two ranks after each epoch. Check outside timing.
            with torch.no_grad():
                current = torch.cat([p.flatten() for p in model.parameters()])
                expected = current.clone()
                torch.distributed.broadcast(expected, src=0)
                delta = (current - expected).abs().max()
                torch.distributed.all_reduce(delta, op=torch.distributed.ReduceOp.MAX)
                param_diff = delta.item()
                if param_diff != 0:
                    raise RuntimeError(f"DDP parameters diverged by {param_diff}")
                del current, expected, delta
        # Evaluate the same rank-zero BN buffers that the native trainer saves.
        # The next epoch's barrier keeps other ranks out of forward collectives.
        if rank:
            continue
        eval_model.eval()
        correct = 0
        test_loss = 0
        with torch.no_grad():
            for pos in range(0, len(testing), args.batch):
                ids = list(range(pos, min(pos + args.batch, len(testing))))
                x, y = batch(testing, ids, False, 0, 0)
                x, y = x.to(args.device), y.to(args.device)
                logits = eval_model(x)
                correct += (logits.argmax(1) == y).sum().item()
                test_loss += F.cross_entropy(logits, y, reduction="sum").item()
        print(
            json.dumps(
                dict(
                    event="epoch",
                    world=world,
                    rank_parameter_max_abs=param_diff,
                    warmup=args.warmup if graphs else 0,
                    augment=args.augment,
                    model=args.model,
                    amp=args.amp,
                    batch=args.batch,
                    seed=args.seed,
                    cuda_graph=args.cuda_graph,
                    samples=len(order),
                    steps=len(losses),
                    peak_device_mib=peak,
                    epoch=epoch + 1,
                    lr=lr,
                    train_loss=total / len(order),
                    test_loss=test_loss / len(testing),
                    accuracy=correct / len(testing),
                    train_seconds=elapsed,
                    images_s=len(order) / elapsed,
                )
            ),
            flush=True,
        )
    if args.output and not rank:
        state_dict.write(args.output, eval_model.state_dict())
    if world > 1:
        torch.distributed.barrier()


def graph_benchmark(args, model, opt, x, y, stream=None, world=1, rank=0):
    """Compare graph replay with identical resident inputs and fixed loss scaling."""
    amp = args.amp != "fp32"
    scale = 128.0 if args.amp == "fp16" else 1.0
    if stream is None:
        stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def step():
        return training_step(args, model, opt, x, y)

    with torch.cuda.stream(stream):
        for _ in range(max(1, args.warmup)):
            step()
        torch.cuda.synchronize()
        # Graph replay reuses captured allocations, so keep the capture peak.
        torch.cuda.reset_peak_memory_stats()
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, stream=stream):
                last_loss = step()
            graph.replay()
            torch.cuda.synchronize()
            if world > 1:
                torch.distributed.barrier()
            start = perf_counter()
            for _ in range(args.steps):
                graph.replay()
            torch.cuda.synchronize()
            if world > 1:
                torch.distributed.barrier()
            elapsed = perf_counter() - start
            loss = last_loss.item()
        finally:
            # An executable graph holds NCCL communicator references. Release it
            # before process-group destruction, which otherwise waits on them.
            graph.reset()
    torch.cuda.current_stream().wait_stream(stream)
    if not math.isfinite(loss):
        raise RuntimeError("non-finite loss after graph replay")
    if rank:
        return
    print(
        json.dumps(
            dict(
                event="benchmark",
                backend="pytorch",
                device="cuda",
                world=world,
                model=args.model,
                batch=args.batch * world,
                amp=args.amp,
                cuda_graph=True,
                channels_last=amp,
                loss_scale=scale,
                last_loss=loss,
                fused_sgd=True,
                warmup=args.warmup,
                steps=args.steps,
                ms_step=elapsed * 1000 / args.steps,
                images_s=args.steps * args.batch * world / elapsed,
                rank0_peak_device_mib=torch.cuda.max_memory_allocated() / (1024**2),
            )
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "benchmark", "export"))
    p.add_argument("--model", choices=MODELS, default=MODELS[0])
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--weights", type=Path)
    p.add_argument("--input", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--data", type=Path, default=Path("data/cifar-10-batches-bin"))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument(
        "--batch",
        type=int,
        default=128,
        help="global batch in train, per-rank batch in benchmark",
    )
    p.add_argument("--side", type=int, default=32)
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--test-limit", type=int, default=0)
    p.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=0.0005)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--amp", choices=("fp32", "bf16", "fp16"), default="fp32")
    p.add_argument(
        "--cuda-graph",
        action="store_true",
        help="CUDA replay with fused SGD and channels-last AMP",
    )
    a = p.parse_args()
    if a.cuda_graph and (a.mode not in ("train", "benchmark") or a.device != "cuda"):
        p.error("--cuda-graph requires CUDA training or benchmarking")
    if a.amp != "fp32" and (a.device != "cuda" or a.mode == "export"):
        p.error("--amp needs a CUDA training or benchmark run")
    torch.set_default_device("cpu")
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    model = load_model(a.model, a.weights)
    if a.mode == "export":
        if not a.output:
            p.error("--output is required")
        state_dict.write(a.output, model.state_dict())
        return
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0")) if world > 1 else 0
    if a.device == "cuda":
        configure_cuda(int(os.environ.get("LOCAL_RANK", 0)), deterministic=False)
        model.to(a.device)
        if a.cuda_graph:
            torch.backends.cudnn.benchmark = True
            if a.amp != "fp32":
                model.to(memory_format=torch.channels_last)
    capture_stream = None
    if world > 1:
        if a.mode == "train" and (world != 2 or a.device != "cuda"):
            p.error("the distributed training reference requires two local CUDA ranks")
        if a.cuda_graph:
            if a.warmup < 11:
                p.error("DDP CUDA graph capture requires at least 11 warmup steps")
            # The DDP capture contract requires async error handling off.
            # Limit the override to this graph reference process only.
            os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "0"
        torch.distributed.init_process_group(
            "nccl" if a.device == "cuda" else "gloo",
            **(
                {"device_id": torch.device("cuda", torch.cuda.current_device())}
                if a.device == "cuda" and a.cuda_graph
                else {}
            ),
        )
        devices = [torch.cuda.current_device()] if a.device == "cuda" else None
        if a.cuda_graph:
            # DDP construction, reducer warmup and capture share a side stream.
            capture_stream = torch.cuda.Stream()
            capture_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(capture_stream):
                model = nn.parallel.DistributedDataParallel(model, device_ids=devices)
            torch.cuda.current_stream().wait_stream(capture_stream)
        else:
            model = nn.parallel.DistributedDataParallel(model, device_ids=devices)
    opt = torch.optim.SGD(
        model.parameters(),
        lr=a.lr,
        momentum=a.momentum,
        weight_decay=a.weight_decay,
        fused=True if a.cuda_graph else None,
    )
    if a.mode == "train":
        try:
            train(a, model, opt, capture_stream, world, rank)
        finally:
            if world > 1:
                torch.distributed.destroy_process_group()
        return
    if a.input:
        data = state_dict.read(str(a.input).replace("{rank}", str(rank)))
        x = torch.from_numpy(data["x"])
        y = torch.from_numpy(data["y"])
        assert tuple(x.shape) == (a.batch, 3, a.side, a.side) and y.shape == (a.batch,)
    else:
        x = torch.randn(a.batch, 3, a.side, a.side)
        y = torch.arange(a.batch) % 10
    x, y = x.to(a.device), y.to(a.device)
    if a.cuda_graph:
        if a.amp != "fp32":
            x = x.contiguous(memory_format=torch.channels_last)
        try:
            graph_benchmark(a, model, opt, x, y, capture_stream, world, rank)
        finally:
            if world > 1:
                torch.distributed.destroy_process_group()
        return
    use_amp = a.device == "cuda" and a.amp != "fp32"
    amp_dtype = torch.bfloat16 if a.amp == "bf16" else torch.float16
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(a.device == "cuda" and a.amp == "fp16")
    )
    for i in range(a.warmup + a.steps):
        if i == a.warmup:
            if a.device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            if world > 1:
                torch.distributed.barrier()
            start = perf_counter()
        opt.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                loss = F.cross_entropy(model(x), y)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
        else:
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
    if a.device == "cuda":
        torch.cuda.synchronize()
    if world > 1:
        torch.distributed.barrier()
    elapsed = perf_counter() - start
    final_loss = loss.detach().item()
    if not math.isfinite(final_loss):
        raise RuntimeError("non-finite benchmark loss")
    if world > 1:
        torch.distributed.destroy_process_group()
    if rank:
        return
    print(
        json.dumps(
            dict(
                event="benchmark",
                backend="pytorch",
                amp=a.amp,
                last_loss=final_loss,
                cuda_graph=False,
                device=a.device,
                rank0_peak_device_mib=(
                    torch.cuda.max_memory_allocated() / (1024**2)
                    if a.device == "cuda"
                    else 0
                ),
                model=a.model,
                batch=a.batch * world,
                world=world,
                warmup=a.warmup,
                steps=a.steps,
                ms_step=elapsed * 1000 / a.steps,
                images_s=a.steps * a.batch * world / elapsed,
                rank0_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / (1024**2 if sys.platform == "darwin" else 1024),
            )
        )
    )


if __name__ == "__main__":
    main()
