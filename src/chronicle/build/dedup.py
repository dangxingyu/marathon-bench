"""High-recall vectorized Causal Deduplication v2: URL + Exact + 16x4 MinHash LSH + Paragraph Boilerplate Stripper."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import xxhash

from .hygiene import canonicalize_url

_MOD = np.uint64((1 << 32) - 5)  # Largest 32-bit prime
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _generate_hash_params(num_perm: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.integers(1, int(_MOD) - 1, size=(num_perm, 1), dtype=np.uint64)
    b = rng.integers(0, int(_MOD) - 1, size=(num_perm, 1), dtype=np.uint64)
    return a, b


def _shingle_hashes_np(text: str, shingle_size: int = 5, max_shingles: int = 2048) -> np.ndarray:
    """Extract 32-bit xxHash shingles uniformly across the ENTIRE document (not just prefix)."""
    tokens = _WORD_RE.findall(text.lower())
    n = len(tokens)
    if n == 0:
        return np.empty(0, dtype=np.uint64)
    if n < shingle_size:
        h = xxhash.xxh32_intdigest(" ".join(tokens).encode("utf-8"))
        return np.array([h], dtype=np.uint64)

    total_windows = n - shingle_size + 1
    step = max(1, total_windows // max_shingles)
    hashes = {
        xxhash.xxh32_intdigest(" ".join(tokens[i : i + shingle_size]).encode("utf-8"))
        for i in range(0, total_windows, step)
    }
    return np.fromiter(hashes, dtype=np.uint64, count=len(hashes))


class ParagraphBoilerplateStripper:
    """Dolma-style cross-document paragraph deduplicator: strips recurring site chrome/disclaimers."""

    def __init__(self, min_para_chars: int = 60, max_occurrences: int = 2) -> None:
        self.min_para_chars = min_para_chars
        self.max_occurrences = max_occurrences
        self._para_counts: Counter[int] = Counter()
        self.stripped_paragraphs = 0

    def clean_paragraphs(self, text: str) -> str:
        """Strip paragraphs that have already appeared >= `max_occurrences` times in earlier docs."""
        paras = text.split("\n\n")
        if len(paras) <= 1:
            return text
        kept: list[str] = []
        for p in paras:
            norm = " ".join(p.lower().split())
            if len(norm) < self.min_para_chars:
                kept.append(p)
                continue
            h = xxhash.xxh3_64_intdigest(norm.encode("utf-8"))
            if self._para_counts[h] >= self.max_occurrences:
                self.stripped_paragraphs += 1
                continue
            kept.append(p)
        return "\n\n".join(kept) if kept else text

    def commit(self, text: str) -> None:
        """Record paragraphs of a KEPT document (never called on budget-dropped docs!)."""
        seen_in_doc: set[int] = set()
        for p in text.split("\n\n"):
            norm = " ".join(p.lower().split())
            if len(norm) < self.min_para_chars:
                continue
            h = xxhash.xxh3_64_intdigest(norm.encode("utf-8"))
            if h not in seen_in_doc:
                seen_in_doc.add(h)
                self._para_counts[h] += 1


class CausalDeduplicator:
    """Three-stage URL + Exact + 16x4 Vectorized MinHash LSH deduplicator with two-phase commit.

    Key upgrades:
    - **16 bands × 4 rows (`num_perm=64`)**: boosts candidate recall at J=0.75 from ~57% to ~99.8%.
    - **Canonical URL dedup**: catches cross-source duplicates (`cc_news` vs `wayback` vs `gdelt`) immediately.
    - **Two-phase `check()` + `commit()`**: avoids poisoning the cross-year index with budget-dropped docs!
    """

    def __init__(
        self,
        num_perm: int = 64,
        num_bands: int = 16,
        jaccard_threshold: float = 0.75,
        shingle_size: int = 5,
        enable_near_dedup: bool = True,
    ) -> None:
        if num_perm % num_bands != 0:
            raise ValueError("num_perm must be divisible by num_bands")
        self.num_perm = num_perm
        self.num_bands = num_bands
        self.rows_per_band = num_perm // num_bands
        self.jaccard_threshold = jaccard_threshold
        self.shingle_size = shingle_size
        self.enable_near_dedup = enable_near_dedup

        self._a, self._b = _generate_hash_params(num_perm)
        self._url_seen: dict[int, int] = {}
        self._exact_seen: dict[int, int] = {}
        self._buckets: list[dict[int, list[int]]] = [defaultdict(list) for _ in range(num_bands)]
        self._sig_capacity = 4096
        self._sigs = np.empty((self._sig_capacity, num_perm), dtype=np.uint32)
        self._sig_years = np.empty(self._sig_capacity, dtype=np.int16)
        self._sig_count = 0
        self.repost_lag_years: Counter[int] = Counter()

    def _compute_signature(self, shingles: np.ndarray) -> np.ndarray:
        hashed = (self._a * shingles[np.newaxis, :] + self._b) % _MOD
        return hashed.min(axis=1).astype(np.uint32)

    def _band_keys(self, sig: np.ndarray) -> list[int]:
        r = self.rows_per_band
        return [xxhash.xxh3_64_intdigest(sig[b * r : (b + 1) * r].tobytes()) for b in range(self.num_bands)]

    def _append_sig(self, sig: np.ndarray, year: int) -> int:
        if self._sig_count >= self._sig_capacity:
            new_cap = self._sig_capacity * 2
            new_sigs = np.empty((new_cap, self.num_perm), dtype=np.uint32)
            new_sigs[: self._sig_count] = self._sigs[: self._sig_count]
            new_years = np.empty(new_cap, dtype=np.int16)
            new_years[: self._sig_count] = self._sig_years[: self._sig_count]
            self._sigs = new_sigs
            self._sig_years = new_years
            self._sig_capacity = new_cap
        idx = self._sig_count
        self._sigs[idx] = sig
        self._sig_years[idx] = year
        self._sig_count += 1
        return idx

    def prepare(self, text: str, url: str = "") -> tuple[int | None, int, np.ndarray | None, list[int]]:
        """Precompute URL hash, exact hash, MinHash signature, and LSH band keys."""
        canon_url = canonicalize_url(url)
        url_key = xxhash.xxh3_64_intdigest(canon_url.encode("utf-8")) if canon_url else None
        normalized = " ".join(text.lower().split())
        exact_key = xxhash.xxh3_64_intdigest(normalized.encode("utf-8"))

        sig: np.ndarray | None = None
        band_keys: list[int] = []
        if self.enable_near_dedup:
            shingles = _shingle_hashes_np(normalized, shingle_size=self.shingle_size)
            if shingles.size >= 3:
                sig = self._compute_signature(shingles)
                band_keys = self._band_keys(sig)
        return url_key, exact_key, sig, band_keys

    def is_duplicate(
        self,
        url_key: int | None,
        exact_key: int,
        sig: np.ndarray | None,
        band_keys: list[int],
        year: int = 0,
    ) -> str | None:
        """Check whether a prepared doc collides with any committed earlier doc (does NOT mutate index)."""
        if url_key is not None and url_key in self._url_seen:
            prev_y = self._url_seen[url_key]
            if year > 0 and prev_y > 0 and year >= prev_y:
                self.repost_lag_years[year - prev_y] += 1
            return "url"

        if exact_key in self._exact_seen:
            prev_y = self._exact_seen[exact_key]
            if year > 0 and prev_y > 0 and year >= prev_y:
                self.repost_lag_years[year - prev_y] += 1
            return "exact"

        if sig is not None and band_keys:
            candidates: set[int] = set()
            for b_idx, key in enumerate(band_keys):
                bucket = self._buckets[b_idx].get(key)
                if bucket:
                    candidates.update(bucket)
            if candidates:
                cand_arr = np.fromiter(candidates, dtype=np.int64, count=len(candidates))
                matches = (self._sigs[cand_arr] == sig).mean(axis=1)
                best_pos = int(np.argmax(matches))
                if float(matches[best_pos]) >= self.jaccard_threshold:
                    orig_year = int(self._sig_years[cand_arr[best_pos]])
                    if year > 0 and orig_year > 0 and year >= orig_year:
                        self.repost_lag_years[year - orig_year] += 1
                    return "near_minhash"
        return None

    def commit(
        self,
        url_key: int | None,
        exact_key: int,
        sig: np.ndarray | None,
        band_keys: list[int],
        year: int = 0,
    ) -> None:
        """Commit a KEPT document to the global causal dedup index."""
        if url_key is not None:
            self._url_seen[url_key] = year
        self._exact_seen[exact_key] = year
        if sig is not None and band_keys:
            doc_idx = self._append_sig(sig, year)
            for b_idx, key in enumerate(band_keys):
                bucket = self._buckets[b_idx][key]
                # Cap fanout to prevent quadratic blowup on boilerplate-heavy template bands
                if len(bucket) < 64:
                    bucket.append(doc_idx)

    def check_and_insert(self, text: str, year: int = 0, url: str = "") -> str | None:
        """Convenience single-step check + commit."""
        url_key, exact_key, sig, band_keys = self.prepare(text, url=url)
        hit = self.is_duplicate(url_key, exact_key, sig, band_keys, year=year)
        if hit is not None:
            return hit
        self.commit(url_key, exact_key, sig, band_keys, year=year)
        return None

    def save_state(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            sigs=self._sigs[: self._sig_count],
            years=self._sig_years[: self._sig_count],
            exact_keys=np.fromiter(self._exact_seen.keys(), dtype=np.uint64, count=len(self._exact_seen)),
            exact_years=np.fromiter(self._exact_seen.values(), dtype=np.int16, count=len(self._exact_seen)),
        )
