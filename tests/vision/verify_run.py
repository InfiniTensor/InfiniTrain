"""核验 CIFAR-10 样本分片和连续训练、断点续训的一致性。"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct


def shard(args):
    covered = set()
    counts = []
    for rank in range(args.world_size):
        path = args.directory / f"epoch_{args.epoch}_rank_{rank}.txt"
        indices = [int(line) for line in path.read_text(encoding="utf-8").splitlines()]
        unique = set(indices)
        if len(unique) != len(indices) or unique & covered:
            raise ValueError(f"重复样本出现在 rank {rank} 的分片")
        if any(index < 0 or index >= args.samples for index in unique):
            raise ValueError(f"rank {rank} 的样本索引超出范围")
        covered.update(unique)
        counts.append(len(unique))
    if len(covered) != args.samples:
        raise ValueError(f"分片覆盖 {len(covered)} 个样本，期望 {args.samples}")
    return {"ranks": counts, "samples": len(covered), "epoch": args.epoch}


def events(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.startswith('{"event":')
    ]


def exact_read(stream, size):
    raw = stream.read(size)
    if len(raw) != size:
        raise ValueError(f"checkpoint 数据截断，期望 {size} 字节")
    return raw


def read_value(stream, format_string):
    parser = struct.Struct("<" + format_string)
    return parser.unpack(exact_read(stream, parser.size))[0]


def checkpoint_entries(path):
    with path.open("rb") as stream:
        magic, version, count = struct.unpack("<III", exact_read(stream, 12))
        if magic != 0x54504B43 or version != 1 or not 0 < count <= 1_000_000:
            raise ValueError(f"{path.name} 的格式或数量不匹配")
        manifest = {}
        for _ in range(count):
            name_size = read_value(stream, "I")
            if not 0 < name_size <= 1024 * 1024:
                raise ValueError(f"{path.name} 的张量名称长度无效")
            name = exact_read(stream, name_size).decode("utf-8")
            if name in manifest:
                raise ValueError(f"重复张量名 {name}")
            dtype = read_value(stream, "b")
            ndim = read_value(stream, "I")
            if ndim > 64:
                raise ValueError(f"{name} 的张量维度无效")
            dims = tuple(read_value(stream, "q") for _ in range(ndim))
            size = read_value(stream, "Q")
            widths = (1, 1, 1, 2, 2, 4, 4, 8, 8, 2, 2, 4, 8)
            if (
                not 0 <= dtype < len(widths)
                or any(dim < 0 for dim in dims)
                or size != math.prod(dims) * widths[dtype]
            ):
                raise ValueError(f"{name} 的张量数据长度无效")
            digest = hashlib.sha256()
            remaining = size
            while remaining:
                block = exact_read(stream, min(remaining, 1024 * 1024))
                digest.update(block)
                remaining -= len(block)
            manifest[name] = (dtype, dims, size, digest.hexdigest())
        payload_size = stream.tell()
        footer, length, _ = struct.unpack("<QQQ", exact_read(stream, 24))
        if footer != 0x3154504B434E5356 or length != payload_size or stream.read(1):
            raise ValueError(f"{path.name} 的完成尾标无效")
        return manifest


def recovery(args):
    full = events(args.full_log)
    interrupted = events(args.interrupted_log)
    resumed = events(args.resumed_log)
    starts = [row for row in resumed if row["event"] == "resume"]
    if len(starts) != 1 or starts[0]["step"] != args.split_step:
        raise ValueError("续训日志的恢复步数不符")
    tests = {
        "step": ["epoch", "step", "lr", "train_loss", "samples"],
        "epoch": ["epoch", "step", "lr", "train_loss", "test_loss", "test_accuracy"],
    }
    for event, fields in tests.items():
        expected = [
            tuple(row[key] for key in fields) for row in full if row["event"] == event
        ]
        actual = [
            tuple(row[key] for key in fields)
            for row in interrupted + resumed
            if row["event"] == event
        ]
        if not expected or expected != actual:
            raise ValueError(f"连续训练和续训的 {event} 记录不同")
        if event == "step" and [row[1] for row in expected] != list(
            range(1, args.final_step + 1)
        ):
            raise ValueError("缺少训练步数，运行训练时需要 --log_every=1")
    matched = []
    for rank in range(args.world_size):
        for path in (args.full_checkpoint, args.resumed_checkpoint):
            if int((path / "READY").read_text(encoding="utf-8")) != args.final_step:
                raise ValueError(f"{path} 的 checkpoint 尚未完成")
        name = f"rank_{rank}.ckpt"
        original = checkpoint_entries(args.full_checkpoint / name)
        recovered = checkpoint_entries(args.resumed_checkpoint / name)
        if original.keys() != recovered.keys():
            raise ValueError(f"rank {rank} 的 checkpoint 键集合不同")
        mismatch = [key for key in original if original[key] != recovered[key]]
        if mismatch:
            raise ValueError(f"rank {rank} 的 checkpoint 内容不同 {mismatch}")
        items = {
            "model": sum(key.startswith("model/") for key in original),
            "bn_buffers": sum(
                key.endswith(("running_mean", "running_var", "num_batches_tracked"))
                for key in original
            ),
            "optimizer": sum(key.startswith("optimizer/") for key in original),
        }
        if not all(items.values()) or "vision.metadata" not in original:
            raise ValueError("checkpoint 不包含完整的模型、BN、优化器和进度")
        matched.append({"rank": rank, **items})
    return {
        "split_step": args.split_step,
        "final_step": args.final_step,
        "matched_checkpoint_entries": matched,
    }


def accuracy(args):
    rows = [row for row in events(args.log) if row["event"] == "epoch"]
    if [row["epoch"] for row in rows] != list(range(1, 21)):
        raise ValueError("需要第 1 至 20 轮的连续评估记录")
    if any(row["timed_samples"] != 50_000 for row in rows):
        raise ValueError("基准训练须覆盖每轮完整的 50,000 个训练样本")
    scores = [row["test_accuracy"] for row in rows]
    if any(not 0 <= score <= 1 for score in scores):
        raise ValueError("测试精度须位于 [0, 1]")
    threshold = {"resnet18": 0.8, "mobilenet_v2": 0.7}[args.model]
    return {
        "passed": scores[-1] >= threshold,
        "model": args.model,
        "epoch20_accuracy": scores[-1],
        "minimum_accuracy": threshold,
        "epochs": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    shards = commands.add_parser("shards")
    shards.add_argument("directory", type=Path)
    shards.add_argument("--world-size", type=int, default=2)
    shards.add_argument("--samples", type=int, default=50_000)
    shards.add_argument("--epoch", type=int, default=1)
    shards.set_defaults(run=shard)
    resume = commands.add_parser("recovery")
    for name in (
        "full-log",
        "interrupted-log",
        "resumed-log",
        "full-checkpoint",
        "resumed-checkpoint",
    ):
        resume.add_argument(f"--{name}", required=True, type=Path)
    resume.add_argument("--world-size", default=1, type=int)
    resume.add_argument("--split-step", required=True, type=int)
    resume.add_argument("--final-step", required=True, type=int)
    resume.set_defaults(run=recovery)
    final_accuracy = commands.add_parser("accuracy")
    final_accuracy.add_argument("log", type=Path)
    final_accuracy.add_argument(
        "--model", choices=("resnet18", "mobilenet_v2"), required=True
    )
    final_accuracy.set_defaults(run=accuracy)
    args = parser.parse_args()
    if args.command in ("shards", "recovery") and args.world_size <= 0:
        parser.error("world-size must be positive")
    if args.command == "shards" and min(args.samples, args.epoch) <= 0:
        parser.error("samples and epoch must be positive")
    if args.command == "recovery" and not 0 < args.split_step < args.final_step:
        parser.error("require 0 < split-step < final-step")
    try:
        result = {"passed": True, **args.run(args)}
    except (OSError, ValueError, KeyError) as error:
        print(json.dumps({"passed": False, "error": str(error)}, ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
