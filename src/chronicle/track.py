"""Tracks, periods and the official batch order."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Iterator

import numpy as np

from .format import DOC_DTYPE, read_tokens, sha256

MODES = ("shuffled", "sequential", "random")


@dataclass
class Split:
    """One split of one period. Files are opened on first use."""

    root: Path
    entry: dict
    period_index: int
    verify: bool = False

    @cached_property
    def tokens(self) -> np.ndarray:
        path = self.root / self.entry["bin"]
        if self.verify and sha256(path) != self.entry["bin_sha256"]:
            raise ValueError(f"{path}: SHA-256 mismatch")
        tokens, _ = read_tokens(path)
        if len(tokens) != self.entry["tokens"]:
            raise ValueError(f"{path}: token count mismatch")
        return tokens

    @cached_property
    def docs(self) -> np.ndarray:
        path = self.root / self.entry["idx"]
        if self.verify and sha256(path) != self.entry["idx_sha256"]:
            raise ValueError(f"{path}: SHA-256 mismatch")
        index = np.load(path, allow_pickle=False)
        if index.dtype != DOC_DTYPE:
            raise ValueError(f"{path}: unexpected index dtype")
        return index

    def __len__(self) -> int:
        return int(self.entry["tokens"])

    def documents(self) -> Iterator[np.ndarray]:
        """Yield each document's tokens, without its end token."""
        for off, n in zip(self.docs["offset"].astype(np.int64).tolist(), self.docs["length"].astype(np.int64).tolist()):
            yield self.tokens[off : off + n]

    def batches(
        self,
        batch: int,
        seq: int,
        seed: int,
        mode: str = "shuffled",
        rank: int = 0,
        world: int = 1,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Endless (inputs, targets) int64 arrays of shape (batch, seq) for one rank.

        `shuffled` (official): the split is treated as a ring. Each pass draws a
        random phase in [0, n) and serves the n // seq windows starting at
        phase + k * seq (mod n) in a random order, so every token is a target
        at most once per pass and the n mod seq skipped tokens move each pass.
        The order is a pure function of (seed, period index, pass). A window
        that wraps joins the last document's end token to the first document,
        exactly like any other document boundary. Rank r takes positions
        r, r + world, ... of each pass, so the global batch is batch * world
        windows and ranks never repeat a window within a pass. An incomplete
        global batch at the end of a pass is carried into the next pass.

        `sequential`: windows starting at 0, seq, 2 * seq, ... in order, no wrap.
        `random`: uniform start offsets with replacement (the v0 behaviour).
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not 0 <= rank < world:
            raise ValueError("rank must be in [0, world)")
        tokens = self.tokens
        n = len(tokens)
        if n < seq + 1:
            raise ValueError(f"split has {n} tokens, fewer than seq + 1 = {seq + 1}")
        if mode == "random":
            rng = np.random.default_rng([seed, self.period_index, rank])
            while True:
                starts = rng.integers(0, n - seq, size=batch)
                yield _gather(tokens, starts, seq)
        pending = np.zeros(0, dtype=np.int64)
        epoch = 0
        while True:
            pending = np.concatenate([pending, self.pass_starts(seq, seed, epoch, mode)])
            step = batch * world
            while len(pending) >= step:
                block, pending = pending[:step], pending[step:]
                yield _gather(tokens, block[rank::world], seq)
            epoch += 1

    def pass_starts(self, seq: int, seed: int, epoch: int, mode: str = "shuffled") -> np.ndarray:
        """Start offsets of the windows in one pass, in the order they are served."""
        n = len(self.tokens)
        if mode == "sequential":
            return np.arange(0, n - seq, seq, dtype=np.int64)
        rng = np.random.default_rng([seed, self.period_index, epoch])
        phase = int(rng.integers(0, n))
        starts = (phase + seq * np.arange(n // seq, dtype=np.int64)) % n
        return starts[rng.permutation(len(starts))]


def _gather(tokens: np.ndarray, starts: np.ndarray, seq: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(tokens)
    rows = []
    for s in starts.tolist():
        if s + seq + 1 <= n:
            rows.append(np.asarray(tokens[s : s + seq + 1], dtype=np.int64))
        else:  # wraps around the ring
            rows.append(np.concatenate([tokens[s:], tokens[: s + seq + 1 - n]]).astype(np.int64))
    window = np.stack(rows)
    return window[:, :-1], window[:, 1:]


@dataclass
class Period:
    index: int
    id: str
    start: int
    end: int
    half: str
    train: Split
    eval: Split
    meta: dict = field(default_factory=dict)


class Track:
    """A track root: `manifest.json` plus one directory per period."""

    def __init__(self, root: Path, verify: bool = False):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.verify = verify
        self._periods = [self._period(i, p) for i, p in enumerate(self.manifest["periods"])]
        starts = [p.start for p in self._periods]
        if starts != sorted(starts) or len(set(p.id for p in self._periods)) != len(starts):
            raise ValueError("periods must be unique and in time order")

    def _period(self, index: int, entry: dict) -> Period:
        directory = self.root / entry["dir"]
        return Period(
            index=index,
            id=entry["id"],
            start=int(entry["start"]),
            end=int(entry["end"]),
            half=entry["half"],
            train=Split(directory, entry["train"], index, self.verify),
            eval=Split(directory, entry["eval"], index, self.verify),
            meta={k: v for k, v in entry.items() if k not in ("train", "eval")},
        )

    @property
    def name(self) -> str:
        return self.manifest["track"]

    @property
    def vocab_size(self) -> int:
        return int(self.manifest["vocab_size"])

    @property
    def token_bytes(self) -> np.ndarray:
        """UTF-8 byte length of each token id; 0 for the end token."""
        return np.asarray(self.manifest["token_byte_lengths"], dtype=np.int64)

    @property
    def sources(self) -> list[str]:
        return list(self.manifest["sources"])

    def periods(self, half: str | None = None) -> list[Period]:
        """Stream periods in time order; `half` selects base, dev or test."""
        return [p for p in self._periods if half is None or p.half == half]

    def history(self, period: Period) -> list[Split]:
        """Train splits of all periods strictly before `period`. Eval splits are never training data."""
        return [p.train for p in self._periods[: period.index]]


def open(root, verify: bool = False) -> Track:  # noqa: A001 - mirrors builtins.open on purpose
    return Track(Path(root), verify=verify)
