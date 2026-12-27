"""Build the Chronicle v1 weekly and daily tracks from mapped documents.

    python marathon_build.py VERSION

Inputs: docs/SOURCE/MONTH.jsonl.zst from marathon_map.py (reduce), and the
annual archive export archives/a2 (base-era shards and the causal tokenizer).

Steps, all deterministic:
1. One pass over every document of every source in time order (ties by
   group, text). Recurring paragraphs (>= 60 chars, seen in 2 earlier kept
   documents) are stripped, then URL / exact / MinHash near-duplicates of any
   earlier kept document are dropped. Decisions are final when a document
   arrives; later documents never change them. Both tracks share this pass.
2. Each group (thread, article URL, page, ticket, paper, question) goes to
   eval if hash("split:" + group) < EVAL_FRAC, else train. Both tracks use the
   same assignment, so a group is eval in both or train in both.
3. For each period, split and source: groups in ascending hash("select:" +
   group) order until the quota is full. A group contributes at most
   max(quota // 8, 1024) tokens; inside a larger group documents are sampled
   by hash, and a document that does not fit is cut at a UTF-8 boundary.
   Selection never looks at other periods and never moves documents between
   splits; a short source is left short and reported.
4. Selected documents are written in time order (Chronicle format: tokens,
   document index with time and source id, SHA-256 in the manifest).
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import xxhash
import zstandard as zstd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from chronicle.format import read_tokens, sha256, write_split  # noqa: E402
from marathon_map import ROOT as MAP_ROOT, get, keys  # noqa: E402
from store import digest, download, pack, read, unpack, write  # noqa: E402

SOURCES = ["hn", "ccnews", "gh", "wiki", "arxiv", "se"]
ARCHIVE_ID = len(SOURCES)
EVAL_FRAC = 0.4
HASH = xxhash.xxh3_64_intdigest
TRACKS = {
    "weekly": dict(start=date(2020, 1, 6), days=7, periods=261, base_years=range(1980, 2020), train=32768, eval=8192,
                   warmup=date(2019, 1, 7)),
    "daily": dict(start=date(2024, 1, 1), days=1, periods=731, base_years=range(1980, 2024), train=6144, eval=4096,
                  warmup=date(2023, 1, 2)),
}
# Warm-up year (v4): the 52 weeks before the stream, from the same six sources at weekly quotas,
# half="warmup". The base era alone (the annual archive) holds none of the stream's sources, so
# without it the first stream periods measure a change of domain, not of time.
WARMUP = dict(days=7, periods=52, train=32768, eval=8192)


def unit(h: str) -> float:
    return HASH(h.encode()) / 2**64


def epoch(d: date) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())


def load_docs():
    dctx = zstd.ZstdDecompressor()
    rows = []
    for s, source in enumerate(SOURCES):
        n = 0
        for key in sorted(k for k in keys(MAP_ROOT + f"docs/{source}/") if k.endswith(".jsonl.zst")):
            for line in dctx.decompress(get(key), max_output_size=1 << 34).splitlines():
                r = json.loads(line)
                rows.append((r["t"], r["g"], r["x"], r["u"], s))
                n += 1
        print("loaded", source, n, flush=True)
    rows.sort()
    return rows


def dedup(rows):
    from chronicle.build.dedup import CausalDeduplicator, ParagraphBoilerplateStripper

    strip, dd = ParagraphBoilerplateStripper(), CausalDeduplicator()
    kept, stats = [], defaultdict(Counter)
    for t, g, x, u, s in rows:
        st = stats[SOURCES[s]]
        st["in"] += 1
        x = strip.clean_paragraphs(x)
        # URL dedup only where a URL names one text: a re-crawled news article, or a GH issue/PR
        # opened again. Comment URLs differ only in their #fragment, which canonicalization strips.
        url = u if SOURCES[s] == "ccnews" or (SOURCES[s] == "gh" and "#" not in u) else ""
        prep = dd.prepare(x, url=url)
        why = dd.is_duplicate(*prep, year=datetime.fromtimestamp(t, timezone.utc).year)
        if why:
            st[why] += 1
            continue
        dd.commit(*prep, year=datetime.fromtimestamp(t, timezone.utc).year)
        strip.commit(x)
        st["kept"] += 1
        kept.append((t, g, x, s))
    return kept, {k: dict(v) for k, v in stats.items()}


_TOK = None


def _tokenizer():
    global _TOK
    if _TOK is None:
        from chronicle.build.tokenizer import CausalBPETokenizer

        _TOK = CausalBPETokenizer.load(Path("tokenizer.json"))
    return _TOK


GROUP_FRAC, GROUP_MIN = 8, 1024  # one group (thread, article, ticket) takes at most max(quota // 8, 1024) tokens
MIN_PIECE = 64  # never start a document with less room than this


def _utf8_safe(tok, ids):
    """Drop trailing tokens until the token bytes end on a whole UTF-8 character."""
    vb = tok._vocab_bytes
    while ids:
        tail = b"".join(vb[i] for i in ids[-4:])[-4:]
        i = len(tail) - 1
        while i >= 0 and tail[i] & 0xC0 == 0x80:
            i -= 1
        if i < 0:
            break
        lead = tail[i]
        need = 1 if lead < 0x80 else 2 if lead >> 5 == 6 else 3 if lead >> 4 == 14 else 4 if lead >> 3 == 30 else 1
        if len(tail) - i >= need:
            break
        ids = ids[:-1]
    return ids


def select(task):
    """One period: choose and tokenize documents for both splits. Returns arrays to write.

    Groups are visited in salted-hash order. A group contributes at most `group_cap`
    tokens; inside an oversized group, documents are hash-sampled (not taken from the
    start of a thread). Every document costs its tokens plus one EOT, and a document
    that does not fit is cut at a UTF-8 boundary instead of skipped.
    """
    track, pid, docs, quotas = task
    tok = _tokenizer()
    out, report = {}, {}
    for split in ("train", "eval"):
        quota = quotas[split]
        group_cap = max(quota // GROUP_FRAC, GROUP_MIN)
        chosen = []
        rep = {}
        for s, source in enumerate(SOURCES):
            mine = [d for d in docs if d[3] == s and d[4] == split]
            groups = defaultdict(list)
            for d in mine:
                groups[d[1]].append(d)
            total, n_docs, cut, per_group = 0, 0, 0, Counter()
            for g in sorted(groups, key=lambda g: (unit("select:" + g), g)):
                if quota - total < MIN_PIECE:
                    break
                members = sorted(groups[g], key=lambda d: (unit(f"doc:{g}:{d[0]}:{HASH(d[2].encode())}"), d[0]))
                for t, _, x, _, _ in members:
                    room = min(group_cap - per_group[g], quota - total) - 1
                    if room < MIN_PIECE:
                        break
                    ids = tok.encode(x)
                    if len(ids) > room:
                        ids = _utf8_safe(tok, ids[:room])
                        cut += 1
                    if not ids:
                        continue
                    chosen.append((t, g, ids, s))
                    total += len(ids) + 1
                    n_docs += 1
                    per_group[g] += len(ids) + 1
            shares = [v / total for v in per_group.values()] if total else []
            rep[source] = dict(
                candidates=len(mine), candidate_groups=len(groups), tokens=total, docs=n_docs, truncated=cut,
                groups=len(per_group), top_group_share=max(shares, default=0.0),
                effective_groups=(1 / sum(p * p for p in shares)) if shares else 0.0,
                fill=total / quota, zero_supply=not mine,
            )
        chosen.sort(key=lambda c: (c[0], c[1]))
        out[split] = chosen
        report[split] = rep
    return track, pid, out, report


# Weekly test (to 2025-01-05) and daily dev (2024) cover the same days. Their eval documents
# come from disjoint halves of the groups, so tuning on daily dev never scores weekly test text.
FIREWALL = (epoch(date(2024, 1, 1)), epoch(date(2025, 1, 6)))


def eligible(track, t, g, split):
    if split != "eval" or not FIREWALL[0] <= t < FIREWALL[1]:
        return True
    return (unit("track:" + g) < 0.5) == (track == "weekly")


def periods_of(spec, start=None):
    first = start or spec["start"]
    for i in range(spec["periods"]):
        day = first + timedelta(days=i * spec["days"])
        yield day.isoformat(), epoch(day), epoch(day + timedelta(days=spec["days"]))


def build_track(name, spec, kept, split_of, tok_meta, pool):
    root = Path(name)
    entries = []
    # Base era: the annual archive's year shards. Documents end at EOT; their
    # times are the year start (the archive does not carry per-document times).
    for y in spec["base_years"]:
        d = root / f"base-{y}"
        e = dict(id=f"base-{y}", dir=d.name, start=epoch(date(y, 1, 1)), end=epoch(date(y + 1, 1, 1)), half="base")
        for split in ("train", "eval"):
            tokens, vocab = read_tokens(Path("base") / f"year={y}" / f"{split}.bin")
            ends = np.flatnonzero(np.asarray(tokens) == 256)
            starts = np.r_[0, ends[:-1] + 1]
            docs = [np.asarray(tokens[a:b]) for a, b in zip(starts, ends)]
            e[split] = write_split(d, split, docs, [e["start"]] * len(docs), [ARCHIVE_ID] * len(docs), vocab)
        entries.append(e)
    plist = list(periods_of(spec))
    wlist = [(f"warmup-{pid}", a, b) for pid, a, b in periods_of(WARMUP, spec["warmup"])]
    assert wlist[-1][2] == plist[0][1], "the warm-up year must end where the stream starts"
    tasks = []
    times = [k[0] for k in kept]
    import bisect

    for (pid, a, b), quota in [(w, WARMUP) for w in wlist] + [(p, spec) for p in plist]:
        i, j = bisect.bisect_left(times, a), bisect.bisect_left(times, b)
        docs = [(t, g, x, s, split_of[g]) for t, g, x, s in kept[i:j] if eligible(name, t, g, split_of[g])]
        tasks.append((name, pid, docs, dict(train=quota["train"], eval=quota["eval"])))
    reports = {}
    half = len(plist) // 2
    for k, (_, pid, out, report) in enumerate(pool.map(select, tasks, chunksize=4)):
        _, a, b = (wlist + plist)[k]
        d = root / pid
        s_idx = k - len(wlist)
        e = dict(id=pid, dir=d.name, start=a, end=b, half="warmup" if s_idx < 0 else "dev" if s_idx < half else "test")
        for split in ("train", "eval"):
            chosen = out[split]
            e[split] = write_split(d, split, [c[2] for c in chosen], [c[0] for c in chosen], [c[3] for c in chosen], tok_meta["vocab_size"])
        entries.append(e)
        reports[pid] = report
    manifest = dict(
        track=name, version=VERSION, vocab_size=tok_meta["vocab_size"], token_byte_lengths=tok_meta["token_byte_lengths"],
        sources=SOURCES + ["archive"], tokenizer_sha256=digest("tokenizer.json"),
        quotas=dict(train=spec["train"], eval=spec["eval"]), eval_frac=EVAL_FRAC, context_rule="windows", context=1024,
        dev_periods=half, test_periods=len(plist) - half, warmup_periods=len(wlist), warmup_quotas=dict(train=WARMUP["train"], eval=WARMUP["eval"]),
        periods=entries,
    )
    (root / "manifest.json").write_text(json.dumps(manifest))
    (root / "fill.json").write_text(json.dumps(reports))
    return reports


def main(version):
    global VERSION
    VERSION = version
    prefix = f"marathon/chronicle-{version}"
    if read(prefix + "/complete.json"):
        print("already built")
        return
    annual = read("archives/a2/complete.json")
    unpack(annual["bins"], "base")
    download(annual["tokenizer"], "tokenizer.json")
    tok_meta = json.loads(Path("base/tokenizer_meta.json").read_text())
    tok_meta.setdefault("vocab_size", len(tok_meta["token_byte_lengths"]))
    rows = load_docs()
    kept, dstats = dedup(rows)
    del rows
    print("dedup", dstats, flush=True)
    split_of = {g: ("eval" if unit("split:" + g) < EVAL_FRAC else "train") for g in {k[1] for k in kept}}
    exports = {}
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 16) as pool:
        for name, spec in TRACKS.items():
            reports = build_track(name, spec, kept, split_of, tok_meta, pool)
            low = {s: sum(r[sp][s]["fill"] < 0.9 for p, r in reports.items() if not p.startswith("warmup-") for sp in ("train", "eval")) for s in SOURCES}
            print(name, "underfilled split-periods by source", low, flush=True)
            exports[name] = dict(bins=pack(Path(name), f"{prefix}/{name}.tar"), underfilled=low)
    write(prefix + "/dedup.json", dstats)
    write(prefix + "/complete.json", dict(version=version, revision=Path("revision").read_text().strip() if Path("revision").exists() else "", annual="archives/a2", **exports))


if __name__ == "__main__":
    main(sys.argv[1])
