"""Score one eval split.

The model is any callable `logits(inputs) -> array` taking int64 inputs of shape
(B, T) and returning next-token logits of shape (B, T, V). The scorer computes
the cross-entropy itself, so the model never sees the targets. Rows are
right-padded; padded positions are ignored, so the model must be causal and
must keep no state between calls (batches are grouped by length, not by time).

Every token of the split is scored exactly once, including each document's end
token. Bits per byte is total nats / (total UTF-8 bytes * ln 2); end tokens add
nats but no bytes.

Context rules:

* `windows` (official, owner decision 12-24): the packed split, preceded by
  one end token, is cut into consecutive windows of `context` targets with no
  carried state; the last window is shorter, so every token is scored.
  Context crosses document boundaries.
* `documents` (diagnostic): each document is scored on its own, starting from an
  end token as beginning-of-sequence. Documents longer than the context are
  scored with a sliding window that advances by exactly context // 2; each
  window scores only targets not scored before, so every target after the
  first window sees between context // 2 and context - 1 earlier tokens of its
  own document. The last window is shorter rather than right-aligned, so the
  context of a target never depends on how long the document continues.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from chronicle.format import EOT

CONTEXT_RULES = ("windows", "documents")


def _plan(length: int, context: int, stride: int) -> list[tuple[int, int, int]]:
    """Windows over a sequence with `length` targets: (start, first scored, end).

    Starts are 0, stride, 2 * stride, ...; each window scores the targets after
    the previous window's end. A target's context is a function of its position
    only, never of the sequence length.
    """
    out, scored, start = [], 0, 0
    while scored < length:
        end = min(start + context, length)
        out.append((start, scored, end))
        scored = end
        start += stride
    return out


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits.astype(np.float64)
    top = logits.max(axis=-1, keepdims=True)
    return logits - top - np.log(np.exp(logits - top).sum(axis=-1, keepdims=True))


def score_split(
    logits: Callable[[np.ndarray], np.ndarray],
    split,
    token_bytes: np.ndarray,
    context: int = 1024,
    rule: str = "windows",
    batch: int = 32,
    buckets: tuple[int, ...] = (128, 256, 512),
    n_sources: int = 0,
) -> dict:
    """Return nats, bytes, bpb, scored token count and per-source sums for one split."""
    if rule not in CONTEXT_RULES:
        raise ValueError(f"rule must be one of {CONTEXT_RULES}")
    if context < 2:
        raise ValueError("context must be at least 2")
    tokens = np.asarray(split.tokens, dtype=np.int64)
    docs = split.docs
    if rule == "documents":
        seqs = [
            (np.concatenate([[EOT], tokens[o : o + n + 1]]), s)
            for o, n, s in zip(
                docs["offset"].astype(np.int64).tolist(),
                docs["length"].astype(np.int64).tolist(),
                docs["source"].astype(np.int64).tolist(),
            )
        ]
        stride = context // 2
    else:
        seqs = [(np.concatenate([[EOT], tokens]), -1)]
        stride = context
        # Attribute each target to its document's source.
        owner = np.repeat(docs["source"].astype(np.int64), (docs["length"] + 1).astype(np.int64))
    rows = []  # (sequence id, start, first scored, end)
    for i, (seq, _) in enumerate(seqs):
        for start, first, end in _plan(len(seq) - 1, context, stride):
            rows.append((i, start, first, end))
    rows.sort(key=lambda r: r[3] - r[1])
    widths = sorted({b for b in buckets if b < context} | {context})

    nats = np.zeros(max(n_sources, 1) + 1)  # last slot: unknown source
    nbytes = np.zeros_like(nats)
    count, eot_nats = 0, 0.0
    for lo in range(0, len(rows), batch):
        chunk = rows[lo : lo + batch]
        longest = max(end - start for _, start, _, end in chunk)
        width = next(w for w in widths if w >= longest)
        inputs = np.full((len(chunk), width), EOT, dtype=np.int64)
        targets = np.full((len(chunk), width), EOT, dtype=np.int64)
        mask = np.zeros((len(chunk), width), dtype=bool)
        for j, (i, start, first, end) in enumerate(chunk):
            seq = seqs[i][0]
            inputs[j, : end - start] = seq[start:end]
            targets[j, : end - start] = seq[start + 1 : end + 1]
            mask[j, first - start : end - start] = True
        z = np.asarray(logits(inputs.copy()))
        if z.ndim != 3 or z.shape[:2] != inputs.shape:
            raise ValueError(f"logits returned shape {z.shape}, expected {inputs.shape} + (V,)")
        out = -np.take_along_axis(_log_softmax(z), targets[..., None], axis=-1)[..., 0]
        for j, (i, start, first, end) in enumerate(chunk):
            m = mask[j]
            t_nats = out[j][m]
            t_bytes = token_bytes[targets[j][m]]
            if rule == "documents":
                src = np.full(len(t_nats), seqs[i][1])
            else:
                src = owner[first:end]
            src = np.where((src >= 0) & (src < n_sources), src, len(nats) - 1)
            np.add.at(nats, src, t_nats)
            np.add.at(nbytes, src, t_bytes)
            eot_nats += float(t_nats[targets[j][m] == EOT].sum())
            count += int(m.sum())
    if count != len(tokens):
        raise AssertionError(f"scored {count} targets, split has {len(tokens)} tokens")
    total_nats, total_bytes = float(nats.sum()), float(nbytes.sum())
    return {
        "nats": total_nats,
        "bytes": total_bytes,
        "bpb": total_nats / (total_bytes * math.log(2)),
        "tokens": count,
        "eot_nats": eot_nats,
        "rule": rule,
        "context": context,
        "source_nats": nats[:n_sources].tolist(),
        "source_bytes": nbytes[:n_sources].tolist(),
    }
