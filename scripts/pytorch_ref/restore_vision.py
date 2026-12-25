"""Restore verified compiler caches and optional epoch snapshots into an empty destination.

This helper only consumes existing local archives and verifies SHA-256 checksums.
"""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
import tempfile


def check_milestone(state, completed_epochs, ddp_size=1):
    """Check the published CIFAR-10 run snapshots (50k images, per-rank batch 128).

    A periodic save records the cursor before the epoch transition. The
    final save after the scheduler transition points to the next epoch.
    """
    if type(ddp_size) is not int or ddp_size < 1:
        raise ValueError(f"Invalid ddp_size: {ddp_size!r}")
    steps_per_epoch = ((50000 // ddp_size) + 127) // 128
    if (state["epoch"], state["step_in_epoch"]) not in (
        (completed_epochs - 1, steps_per_epoch),
        (completed_epochs, 0),
    ):
        raise ValueError("Unexpected CIFAR-10 checkpoint cursor")
    expected = {
        "base_seed": 2026,
        "ddp_size": ddp_size,
        "global_step": steps_per_epoch * completed_epochs,
        "consumed_train_samples": 50000 * completed_epochs,
    }
    for key, value in expected.items():
        if state.get(key) != value:
            raise ValueError(f"Unexpected CIFAR-10 checkpoint {key}")


def validate_rel_posix(raw, label):
    if (
        not isinstance(raw, str)
        or not raw
        or raw.startswith(("/", "\\"))
        or "\\" in raw
        or ":" in raw
        or any(seg in ("", ".", "..") for seg in raw.split("/"))
    ):
        raise ValueError(f"Invalid {label}: {raw!r}")
    p_os = Path(raw)
    p_posix = PurePosixPath(raw)
    if (
        p_os.is_absolute()
        or bool(p_os.anchor)
        or p_posix.is_absolute()
        or not p_posix.parts
        or any(part in (".", "..") for part in p_posix.parts)
    ):
        raise ValueError(f"Invalid {label}: {raw!r}")
    return p_posix


def restore(source, out, manifest, keys):
    out_root = out.resolve()
    resolved = []
    seen_targets = set()
    for key in keys:
        info = manifest[key]
        # Prefer the newer cache. A checksum mismatch is a hard error,
        # even if the older archive is available.
        while "fallback" in info and not (source / info["archive"]).exists():
            info = info["fallback"]
        raw_target = info["target"]
        target_posix = validate_rel_posix(raw_target, f"target for {key}")
        raw_archive_root = info.get("archive_root", raw_target)
        expected_posix = validate_rel_posix(raw_archive_root, f"archive_root for {key}")
        target = out / Path(*target_posix.parts)
        target_key = target.resolve()
        if not target_key.is_relative_to(out_root):
            raise ValueError(f"Target escapes output root for {key}: {target}")
        if target_key in seen_targets:
            raise ValueError(f"Duplicate restore target for {key}: {target}")
        seen_targets.add(target_key)
        resolved.append((key, info, source / info["archive"], target, expected_posix))

    for key, info, path, target, expected_posix in resolved:
        if target.exists():
            print("Preserving existing path", target)
            continue
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != info["sha256"]:
                raise ValueError(f"Invalid checksum for {path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            with tarfile.open(path) as t:
                for member in t:
                    raw_name = member.name
                    trimmed = (
                        raw_name[:-1]
                        if (member.isdir() and raw_name.endswith("/"))
                        else raw_name
                    )
                    if (
                        not raw_name
                        or raw_name.startswith(("/", "\\"))
                        or "\\" in raw_name
                        or ":" in raw_name
                        or bool(Path(raw_name).anchor)
                        or any(seg in ("", ".", "..") for seg in trimmed.split("/"))
                    ):
                        raise ValueError(f"Invalid tar member path: {raw_name!r}")
                    name_posix = PurePosixPath(raw_name)
                    if (
                        not (member.isdir() or member.isfile())
                        or name_posix.is_absolute()
                        or ".." in name_posix.parts
                        or not name_posix.is_relative_to(expected_posix)
                    ):
                        raise ValueError(raw_name)
                t.extractall(temp, filter="data")
            staged = Path(temp) / Path(*expected_posix.parts)
            if not key.startswith("ccache"):
                state = json.loads((staged / "trainer_state.json").read_text())
                if state["global_step"] != int(staged.name.split("_")[-1]) or state[
                    "global_step"
                ] != int(target.name.split("_")[-1]):
                    raise ValueError("Mismatched checkpoint step")
                ddp_size = info.get("ddp_size", 1)
                if type(ddp_size) is not int or ddp_size < 1:
                    raise ValueError(f"Invalid ddp_size for {key}: {ddp_size!r}")
                if "completed_epochs" in info:
                    check_milestone(state, info["completed_epochs"], ddp_size)
                required = (
                    "rank_000000/model.ckpt",
                    "rank_000000/optimizer.ckpt",
                    "lr_scheduler.ckpt",
                    "metadata.json",
                    *(f"rng_state_rank_{r:06d}.ckpt" for r in range(ddp_size)),
                )
                for filename in required:
                    if (
                        not (staged / filename).is_file()
                        or not (staged / filename).stat().st_size
                    ):
                        raise ValueError(filename)
            if target.exists():
                raise FileExistsError(target)
            staged.rename(target)
        print("Restored", target)


if __name__ == "__main__":
    entries = json.loads(Path(__file__).with_name("vision_snapshots.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/content"))
    parser.add_argument("--out", type=Path, default=Path("/content"))
    parser.add_argument("--only", nargs="+", choices=entries, default=["ccache"])
    args = parser.parse_args()
    restore(args.source, args.out, entries, args.only)
