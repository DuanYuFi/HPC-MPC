"""On-disk envelope and atomic publication of the three CUDA programs."""
import ctypes
import errno
import gzip
import hashlib
import os
from pathlib import Path
import shutil
import sys

MAGIC = b"MPLAN\x02\x02"
NAMES = tuple(f"P{p}.mplan" for p in (1, 2, 3))


def digest(path):
    with path.open("rb") as f:
        value = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            value.update(chunk)
        return value.digest()


def publish_set(raw, staged, destination):
    staged.mkdir()
    hashes = [digest(raw / name) for name in NAMES]
    for rank, name in enumerate(NAMES):
        with (raw / name).open("rb") as src, (staged / name).open("wb") as dst:
            with gzip.GzipFile(filename="", mode="wb", fileobj=dst, mtime=0, compresslevel=6) as gz:
                gz.write(MAGIC + bytes([rank]) + b"".join(hashes))
                shutil.copyfileobj(src, gz)
    try:
        os.rename(staged, destination)
        return
    except OSError as exc:
        if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
            raise
    if destination.is_symlink() or set(os.listdir(destination)) != set(NAMES) or not all(
            (destination / n).is_file() and not (destination / n).is_symlink() for n in NAMES):
        raise ValueError(f"output directory contains other files: {destination}")
    # Exchange complete directories, including when two compilations finish concurrently.
    libc = ctypes.CDLL(None, use_errno=True)
    a, b = os.fsencode(staged), os.fsencode(destination)
    if sys.platform == "darwin":
        status = libc.renamex_np(a, b, 2)
    else:
        status = libc.renameat2(-100, a, -100, b, 2)
    if status:
        raise OSError(ctypes.get_errno(), "cannot replace plan directory atomically")


def unpack(source, payload):
    with source.open("rb") as f:
        compressed = f.peek(2)[:2] == b"\x1f\x8b"
        with gzip.GzipFile(fileobj=f) if compressed else f as stream:
            if stream.read(7) != MAGIC:
                raise ValueError("unsupported or old single-file plan; recompile with mc")
            rank_byte, hashes = stream.read(1), stream.read(96)
            if len(hashes) != 96 or rank_byte not in (b"\0", b"\1", b"\2"):
                raise ValueError("invalid party plan envelope")
            rank = rank_byte[0]
            with payload.open("wb") as out:
                shutil.copyfileobj(stream, out)
    if digest(payload) != hashes[32 * rank:32 * (rank + 1)]:
        raise ValueError("party program digest mismatch")
    return rank, hashlib.sha256(hashes).hexdigest()
