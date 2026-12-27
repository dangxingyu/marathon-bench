"""Download Chronicle tracks and the official Nano parents from Hugging Face.

    python -m chronicle.hub track weekly data/           -> data/weekly/
    python -m chronicle.hub parent weekly 42 parents/    -> parents/marathon-v1-nano-weekly-s42.pt
    python -m chronicle.hub tokenizer data/              -> data/tokenizer.json

Every file is checked against the SHA-256 below before it is used. Only the
standard library is needed. Set HF_TOKEN if the repositories are private to you.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

DATA_REPO = "xingyudang/chronicle"
DATA_REVISION = "v4"  # tag of the Chronicle version used by Marathon v1
PARENT_REPO = "xingyudang/marathon-v1-nano-parents"

TRACKS = {
    "weekly": "b1ffe84bfcc4af4fff98e7778888fbad7b4aae1babaa7f092927eca4d043f9e1",
    "daily": "ee8859734ad91802e5c0f2bbe2e2ea4e158f3c0d74ec0e6cbc22d940c6b8fe5b",
}
TOKENIZER = "c11b20ffbc7d57629628539a8d0de51763a7b303413a726f84e652752dae189f"  # = manifest tokenizer_sha256
PARENTS = {
    ("weekly", 42): "37ff0dad4a923b25b49e1ab52ff1c1dc34453fb6a3f8aab60d7363d1d707dbd0",
    ("weekly", 2026): "ac2c01720eb8ba651c3411312bc8ef64284be67eadc398bff3dbe2366a6031c3",
    ("daily", 42): "51336cb24a7f941b09c1c6426c7982eeabca4d953b9b6f914e35d78034b9d987",
    ("daily", 2026): "d129a312faf5c4df6ba669b206f08dbb463c980a1475ccf80d8b11e7ba0912b5",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(url: str, dst: Path, expect: str) -> Path:
    if dst.exists() and sha256(dst) == expect:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url)
    if os.environ.get("HF_TOKEN"):
        req.add_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
    tmp = dst.with_name(dst.name + ".part")
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 22)
    got = sha256(tmp)
    if got != expect:
        tmp.unlink()
        raise RuntimeError(f"{url}: SHA-256 {got} does not match {expect}")
    tmp.rename(dst)
    return dst


def download_track(track: str, dest: str | Path = "data") -> Path:
    """Fetch and unpack one Chronicle track (version DATA_REVISION); returns the track directory."""
    out = Path(dest) / track
    if (out / "manifest.json").exists():
        return out
    tar = _fetch(f"https://huggingface.co/datasets/{DATA_REPO}/resolve/{DATA_REVISION}/{track}.tar",
                 Path(dest) / f"{track}.tar", TRACKS[track])
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar) as t:
        t.extractall(out, filter="data")
    tar.unlink()
    return out


def download_tokenizer(dest: str | Path = "data") -> Path:
    """Fetch the causal BPE (load with chronicle.build.tokenizer.CausalBPETokenizer.load)."""
    return _fetch(f"https://huggingface.co/datasets/{DATA_REPO}/resolve/{DATA_REVISION}/tokenizer.json", Path(dest) / "tokenizer.json", TOKENIZER)


def download_parent(track: str, seed: int, dest: str | Path = "parents") -> Path:
    """Fetch one official Nano parent checkpoint; returns its path."""
    name = f"marathon-v1-nano-{track}-s{seed}.pt"
    return _fetch(f"https://huggingface.co/{PARENT_REPO}/resolve/main/{name}", Path(dest) / name, PARENTS[(track, int(seed))])


if __name__ == "__main__":
    kind, *rest = sys.argv[1:] or ["-h"]
    if kind == "track":
        print(download_track(rest[0], *rest[1:2]))
    elif kind == "tokenizer":
        print(download_tokenizer(*rest[:1]))
    elif kind == "parent":
        print(download_parent(rest[0], int(rest[1]), *rest[2:3]))
    else:
        sys.exit(__doc__)
