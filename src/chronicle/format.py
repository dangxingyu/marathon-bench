"""On-disk format of one split: `NAME.bin` tokens and `NAME.idx.npy` documents.

`NAME.bin` keeps the CLTM header used since v0: magic b"CLTM", version, token
count and vocabulary size (`<4sIQI`), followed by uint16 tokens.

Documents are packed back to back. Each document is followed by one end token,
so a split looks like `d0 EOT d1 EOT ... dn EOT`. `NAME.idx.npy` is a structured
array with one row per document: the token offset of its first token, its
length without the end token, its availability time in Unix seconds, and a
small integer source id (names are listed in the track manifest).
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import numpy as np

MAGIC = b"CLTM"
VERSION = 2
HEADER = "<4sIQI"
HEADER_SIZE = struct.calcsize(HEADER)
EOT = 256

DOC_DTYPE = np.dtype([("offset", "<u8"), ("length", "<u4"), ("time", "<i8"), ("source", "u1")])


def read_tokens(path: Path) -> tuple[np.ndarray, int]:
    """Memory-map a `.bin` shard. Returns (tokens, vocab_size)."""
    path = Path(path)
    with path.open("rb") as fh:
        magic, _version, count, vocab = struct.unpack(HEADER, fh.read(HEADER_SIZE))
    if magic != MAGIC:
        raise ValueError(f"{path}: bad magic {magic!r}")
    if count == 0:
        return np.zeros(0, dtype=np.uint16), vocab
    return np.memmap(path, dtype=np.uint16, mode="r", offset=HEADER_SIZE, shape=(count,)), vocab


def write_split(directory: Path, name: str, docs: list, times, sources, vocab_size: int) -> dict:
    """Write documents (token lists without end tokens) in the given order.

    Returns the manifest entry: file names, SHA-256 of both files, token and
    document counts.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    lengths = np.array([len(d) for d in docs], dtype=np.int64)
    offsets = np.zeros(len(docs), dtype=np.int64)
    if len(docs):
        offsets[1:] = np.cumsum(lengths + 1)[:-1]
    tokens = np.empty(int((lengths + 1).sum()), dtype=np.uint16)
    for doc, off, n in zip(docs, offsets, lengths):
        tokens[off : off + n] = doc
        tokens[off + n] = EOT
    if len(tokens) and int(tokens.max()) >= vocab_size:
        raise ValueError("token id outside vocabulary")
    index = np.zeros(len(docs), dtype=DOC_DTYPE)
    index["offset"], index["length"] = offsets, lengths
    index["time"], index["source"] = np.asarray(times, dtype=np.int64), np.asarray(sources, dtype=np.uint8)
    bin_path, idx_path = directory / f"{name}.bin", directory / f"{name}.idx.npy"
    with bin_path.open("wb") as fh:
        fh.write(struct.pack(HEADER, MAGIC, VERSION, len(tokens), vocab_size))
        fh.write(tokens.tobytes())
    np.save(idx_path, index, allow_pickle=False)
    return {
        "bin": bin_path.name,
        "idx": idx_path.name,
        "bin_sha256": sha256(bin_path),
        "idx_sha256": sha256(idx_path),
        "tokens": int(len(tokens)),
        "docs": int(len(docs)),
    }


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()
