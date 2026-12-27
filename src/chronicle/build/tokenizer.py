"""Strictly Causal Base-Era-Only BPE Tokenizer (trained ONLY on 1980-2000, zero future vocab leakage).

Why this matters for Continual Learning Speedruns:
  Standard modern BPE tokenizers (GPT-2/Llama-3/Tiktoken) were trained on 2019-2025 web text,
  baking future vocabulary (`COVID`, `ChatGPT`, `Kubernetes`, `Bitcoin`) directly into the
  tokenizer before the model ever sees 1995.

  `CausalBPETokenizer` enforces a hard causal cutoff (`max_train_year <= 2000`): it trains
  byte-level BPE strictly on Base Era `train` shards, stores per-token UTF-8 byte lengths
  so `train_cl_gpt.py` computes exact, tokenizer-invariant Bits-Per-Byte (BPB) comparable
  apples-to-apples with UTF-8 byte-level models!
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

_ENCODE_PIECE_RE = re.compile(r" ?[^ ]+| ")

from .pipeline import load_year_split
from .schema import BASE_ERA_END, BASE_ERA_START


class CausalBPETokenizer:
    """Zero-dependency byte-level BPE tokenizer trained strictly on `1980..base_era_end`.

    Token IDs:
      - `0..255`: raw UTF-8 bytes (guarantees 100% lossless encoding of any future text, zero <unk>!)
      - `256`: `<|endoftext|>` (EOT)
      - `257..vocab_size-1`: learned BPE merges strictly from Base Era text
    """

    EOT_ID = 256
    FIRST_MERGE_ID = 257

    def __init__(
        self,
        merges: list[tuple[int, int]] | None = None,
        trained_years: list[int] | None = None,
        train_corpus_sha: str = "",
    ) -> None:
        self.merges: list[tuple[int, int]] = merges or []
        self.trained_years: list[int] = trained_years or []
        self.train_corpus_sha = train_corpus_sha
        self._merge_ranks: dict[tuple[int, int], int] = {pair: idx for idx, pair in enumerate(self.merges)}
        self._vocab_bytes: dict[int, bytes] = self._build_vocab_bytes()
        self._piece_cache: dict[str, tuple[int, ...]] = {}

    @property
    def vocab_size(self) -> int:
        return self.FIRST_MERGE_ID + len(self.merges)

    def _build_vocab_bytes(self) -> dict[int, bytes]:
        vb: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        vb[self.EOT_ID] = b""
        for idx, (a, b) in enumerate(self.merges):
            vb[self.FIRST_MERGE_ID + idx] = vb[a] + vb[b]
        return vb

    def token_byte_lengths(self) -> list[int]:
        """Return exact UTF-8 byte length for every token ID `0..vocab_size-1` (for exact BPB)."""
        return [len(self._vocab_bytes[i]) for i in range(self.vocab_size)]

    @classmethod
    def train_from_texts(
        cls,
        texts: Iterable[str],
        vocab_size: int = 512,
        trained_years: list[int] | None = None,
        max_chars: int = 2_000_000,
    ) -> "CausalBPETokenizer":
        """Train byte-level BPE merges deterministically from Base Era text chunks."""
        if vocab_size < cls.FIRST_MERGE_ID:
            raise ValueError(f"vocab_size must be >= {cls.FIRST_MERGE_ID}")
        if trained_years and max(trained_years) > BASE_ERA_END:
            raise PermissionError(
                f"Causal violation: tokenizer training year {max(trained_years)} > Base Era cutoff {BASE_ERA_END}."
            )

        num_merges = vocab_size - cls.FIRST_MERGE_ID
        hasher = hashlib.sha256()
        # Split on whitespace-preserving word chunks so merges don't cross arbitrary word boundaries
        word_counts: Counter[tuple[int, ...]] = Counter()
        total_chars = 0
        for txt in texts:
            if total_chars >= max_chars:
                break
            chunk = txt[: max_chars - total_chars]
            total_chars += len(chunk)
            hasher.update(chunk.encode("utf-8"))
            for piece in chunk.split(" "):
                if not piece:
                    continue
                b = (" " + piece).encode("utf-8")
                word_counts[tuple(b)] += 1

        merges: list[tuple[int, int]] = []
        for step in range(num_merges):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for seq, freq in word_counts.items():
                if len(seq) < 2:
                    continue
                for i in range(len(seq) - 1):
                    pair_counts[(seq[i], seq[i + 1])] += freq
            if not pair_counts:
                break
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < 2:
                break
            new_id = cls.FIRST_MERGE_ID + step
            merges.append(best_pair)

            # Apply merge across unique word sequences
            a, b = best_pair
            updated: Counter[tuple[int, ...]] = Counter()
            for seq, freq in word_counts.items():
                if a not in seq:
                    updated[seq] += freq
                    continue
                out: list[int] = []
                i = 0
                n = len(seq)
                while i < n:
                    if i < n - 1 and seq[i] == a and seq[i + 1] == b:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(seq[i])
                        i += 1
                updated[tuple(out)] += freq
            word_counts = updated

        return cls(
            merges=merges,
            trained_years=sorted(set(trained_years or [])),
            train_corpus_sha=hasher.hexdigest()[:16],
        )

    @classmethod
    def train_from_base_era(
        cls,
        data_dir: Path,
        vocab_size: int = 1024,
        base_era_end: int = BASE_ERA_END,
        max_chars: int = 2_000_000,
    ) -> "CausalBPETokenizer":
        """Strictly load ONLY `year=1980..base_era_end` `train` shards and train causal BPE."""
        if base_era_end > BASE_ERA_END:
            raise PermissionError(
                f"Causal violation: base_era_end={base_era_end} exceeds official Base Era cutoff {BASE_ERA_END}."
            )
        texts: list[str] = []
        years_used: list[int] = []
        for year in range(BASE_ERA_START, base_era_end + 1):
            docs = load_year_split(data_dir, year, "train")
            if docs:
                years_used.append(year)
                texts.extend(d.text for d in docs)
        if not texts:
            raise ValueError(f"No Base Era (1980..{base_era_end}) train shards found in {data_dir}.")
        return cls.train_from_texts(texts, vocab_size=vocab_size, trained_years=years_used, max_chars=max_chars)

    def _encode_piece(self, piece: str) -> tuple[int, ...]:
        cached = self._piece_cache.get(piece)
        if cached is not None:
            return cached
        ids = list(piece.encode("utf-8"))
        if not self._merge_ranks or len(ids) < 2:
            res = tuple(ids)
            if len(self._piece_cache) < 250_000:
                self._piece_cache[piece] = res
            return res
        merge_ranks = self._merge_ranks
        first_merge = self.FIRST_MERGE_ID
        n_merges = len(self.merges)
        while len(ids) >= 2:
            best_rank = n_merges
            best_pair: tuple[int, int] | None = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = merge_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            new_id = first_merge + best_rank
            merged: list[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i < n - 1 and ids[i] == a and ids[i + 1] == b:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        res = tuple(ids)
        if len(self._piece_cache) < 250_000:
            self._piece_cache[piece] = res
        return res

    def encode(self, text: str) -> list[int]:
        """Losslessly encode arbitrary UTF-8 text into token IDs (0..vocab_size-1)."""
        if not text:
            return []
        if not self._merge_ranks:
            return list(text.encode("utf-8"))
        out: list[int] = []
        encode_piece = self._encode_piece
        for piece in _ENCODE_PIECE_RE.findall(text):
            out.extend(encode_piece(piece))
        return out

    def decode(self, ids: Iterable[int]) -> str:
        raw = b"".join(self._vocab_bytes.get(int(i), b"") for i in ids if int(i) != self.EOT_ID)
        return raw.decode("utf-8", errors="replace")

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "chronicle-causal-bpe-v1",
            "vocab_size": self.vocab_size,
            "eot_id": self.EOT_ID,
            "trained_years": self.trained_years,
            "max_train_year": max(self.trained_years) if self.trained_years else None,
            "train_corpus_sha": self.train_corpus_sha,
            "merges": [[a, b] for a, b in self.merges],
            "token_byte_lengths": self.token_byte_lengths(),
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "CausalBPETokenizer":
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("format") not in ("chronicle-causal-bpe-v1", "cl-timemachine-causal-bpe-v1"):  # second: legacy tag in released tokenizers
            raise ValueError(f"Unsupported tokenizer format in {path}")
        merges = [(int(a), int(b)) for a, b in data.get("merges", [])]
        return cls(
            merges=merges,
            trained_years=[int(y) for y in data.get("trained_years", [])],
            train_corpus_sha=str(data.get("train_corpus_sha", "")),
        )
