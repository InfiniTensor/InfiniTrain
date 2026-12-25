"""Prepare the public CIFAR-10 binary distribution, with resumable range reads."""

import argparse
import concurrent.futures
import hashlib
import http.client
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path

SOURCE = "https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz"
SIZE = 170052171
MD5 = "c32a1d4ab5d03f1284b67883e8d87530"
CHUNK = 2 * 1024 * 1024
FILES = ["test_batch.bin"] + [f"data_batch_{i}.bin" for i in range(1, 6)]


def digest(path):
    with path.open("rb") as stream:
        checksum = hashlib.md5()
        for block in iter(lambda: stream.read(CHUNK), b""):
            checksum.update(block)
    return checksum.hexdigest()


def fetch_archive(directory):
    archive = directory / "cifar10-verified.tar.gz"
    if archive.exists() and digest(archive) == MD5:
        return archive
    parts = directory / "cifar10-parts"
    parts.mkdir(exist_ok=True)

    def part(begin):
        end = min(SIZE, begin + CHUNK) - 1
        output = parts / f"{begin:09d}.part"
        if output.exists() and output.stat().st_size == end - begin + 1:
            return output
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    SOURCE, headers={"Range": f"bytes={begin}-{end}"}
                )
                with urllib.request.urlopen(req, timeout=45) as response:
                    if (
                        response.headers.get("Content-Range")
                        != f"bytes {begin}-{end}/{SIZE}"
                    ):
                        raise OSError("Unexpected response range")
                    data = response.read()
                if len(data) != end - begin + 1:
                    raise OSError("Incomplete chunk")
                output.write_bytes(data)
                return output
            except (OSError, http.client.HTTPException):
                if attempt == 3:
                    raise
                time.sleep(attempt + 1)

    pending = directory / "cifar10-download.tmp"
    with concurrent.futures.ThreadPoolExecutor(3) as workers, pending.open("wb") as out:
        for item in workers.map(part, range(0, SIZE, CHUNK)):
            with item.open("rb") as stream:
                shutil.copyfileobj(stream, out)
    if digest(pending) != MD5:
        raise ValueError("CIFAR-10 archive checksum mismatch")
    pending.replace(archive)
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--archive", type=Path, help="Use an existing offline archive")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    archive = args.archive or fetch_archive(args.directory)
    if digest(archive) != MD5:
        raise ValueError("Invalid CIFAR-10 archive")
    dest = args.directory / "cifar-10-batches-bin"
    dest.mkdir(exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        for name in FILES:
            item = tar.getmember(f"cifar-10-batches-bin/{name}")
            if not item.isfile() or item.size != 30730000:
                raise ValueError(f"Unexpected record file: {name}")
            temporary = dest / (name + ".tmp")
            with tar.extractfile(item) as stream, temporary.open("wb") as output:
                shutil.copyfileobj(stream, output)
            temporary.replace(dest / name)
    print(f"Verified 50,000 train and 10,000 test records in {dest}")


if __name__ == "__main__":
    main()
