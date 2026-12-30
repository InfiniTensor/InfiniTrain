"""Install the official CIFAR-10 records from either verified Toronto archive."""

import argparse
import errno
import hashlib
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import tarfile
import tempfile

BINARY = "c32a1d4ab5d03f1284b67883e8d87530"
PYTHON = "c58f30108f718f92721af3b95e74349a"
# SHA-256 of the standard binary records, computed from the verified archive.
RECORDS = {
    "data_batch_1": "cee916563c9f80d84e3cc88e17fdc0941787f1244f00a67874d45b261883ada5",
    "data_batch_2": "a591ca11fa1708a91ee40f54b3da4784ccd871ecf2137de63f51ada8b3fa57ed",
    "data_batch_3": "bbe8596564c0f86427f876058170b84dac6670ddf06d79402899d93ceea26f67",
    "data_batch_4": "014e562d6e23c72197cc727519169a60359f5eccd8945ad5a09d710285ff4e48",
    "data_batch_5": "755304fc0b379caeae8c14f0dac912fbc7d6cd469eb67a1029a08a39453a9add",
    "test_batch": "8e2eb146ae340b09e24670f29cabc6326dba54da8789dab6768acf480273f65b",
}


def file_digest(path, algorithm):
    digest = hashlib.new(algorithm)
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_records(folder):
    for name, expected in RECORDS.items():
        path = folder / (name + ".bin")
        if not path.is_file() or file_digest(path, "sha256") != expected:
            raise ValueError(f"CIFAR-10 record failed verification: {path}")


def download(archive):
    sources = [
        ("https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz", BINARY),
        ("https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz", PYTHON),
    ]
    for url, expected in sources:
        result = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--connect-timeout",
                "15",
                "--speed-time",
                "30",
                "--speed-limit",
                "16384",
                "--retry",
                "1",
                "-o",
                str(archive),
                url,
            ]
        )
        if result.returncode == 0 and file_digest(archive, "md5") == expected:
            return expected
    raise RuntimeError("Could not download a verified CIFAR-10 archive")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("data/cifar-10-batches-bin")
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.archive is None and args.output.exists():
        verify_records(args.output)
        print(f"CIFAR-10: 50000 train, 10000 test, verified offline -> {args.output}")
        return
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        root = Path(temp)
        archive = args.archive or root / "cifar-10.tar.gz"
        checksum = file_digest(archive, "md5") if args.archive else download(archive)
        if checksum not in (BINARY, PYTHON):
            raise ValueError(f"Unexpected CIFAR-10 archive MD5 {checksum}")
        output = root / "records"
        output.mkdir()
        with tarfile.open(archive) as tar:
            for name in RECORDS:
                dest = output / (name + ".bin")
                if checksum == BINARY:
                    with dest.open("wb") as dst:
                        shutil.copyfileobj(
                            tar.extractfile("cifar-10-batches-bin/" + dest.name), dst
                        )
                else:
                    import numpy as np

                    obj = pickle.load(
                        tar.extractfile("cifar-10-batches-py/" + name), encoding="bytes"
                    )
                    data = obj[b"data"]
                    if data.dtype != np.uint8 or data.shape != (10000, 3072):
                        raise ValueError(f"Unexpected CIFAR-10 image layout in {name}")
                    labels = np.asarray(obj[b"labels"], dtype=np.uint8)
                    if labels.shape != (10000,) or int(labels.max()) >= 10:
                        raise ValueError(f"Unexpected CIFAR-10 labels in {name}")
                    np.column_stack((labels, data)).tofile(dest)
        verify_records(output)
        try:
            os.rename(output, args.output)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            verify_records(args.output)
        print(f"CIFAR-10: 50000 train, 10000 test, MD5 {checksum} -> {args.output}")


if __name__ == "__main__":
    main()
