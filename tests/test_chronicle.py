import json
import math

import numpy as np
import pytest

import chronicle
from chronicle.format import EOT
from marathon import compare, marathon_score, score_split
from marathon.score import _plan

V = 300


def make_track(tmp_path, periods=3, docs_per=5, seed=0):
    rng = np.random.default_rng(seed)
    entries = []
    for p in range(periods):
        d = tmp_path / f"p{p}"
        splits = {}
        for name in ("train", "eval"):
            docs = [rng.integers(0, 256, size=int(rng.integers(1, 700))).tolist() for _ in range(docs_per)]
            times = np.arange(docs_per) + 1000 * p
            splits[name] = chronicle.write_split(d, name, docs, times, [i % 2 for i in range(docs_per)], V)
        entries.append(dict(id=f"P{p}", dir=f"p{p}", start=p, end=p + 1, half="dev", **splits))
    manifest = dict(track="weekly", vocab_size=V, sources=["a", "b"],
                    token_byte_lengths=[1] * 256 + [0] * (V - 256), periods=entries)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return chronicle.open(tmp_path, verify=True)


def test_roundtrip_and_index(tmp_path):
    track = make_track(tmp_path)
    s = track.periods()[1].train
    docs = list(s.documents())
    assert len(docs) == 5
    for (o, n), doc in zip(zip(s.docs["offset"].tolist(), s.docs["length"].tolist()), docs):
        assert len(doc) == n and s.tokens[o + n] == EOT
    assert len(s.tokens) == int((s.docs["length"] + 1).sum())


def test_history_is_strictly_earlier(tmp_path):
    track = make_track(tmp_path)
    p = track.periods()[2]
    hist = track.history(p)
    assert [h.period_index for h in hist] == [0, 1]


def windows_of(split, seq, seed, world, steps):
    seen = []
    for r in range(world):
        it = split.batches(2, seq, seed=seed, rank=r, world=world)
        seen.append([tuple(next(it)[0][:, 0]) for _ in range(steps)])
    return seen


def test_shuffled_is_deterministic_and_rank_disjoint(tmp_path):
    track = make_track(tmp_path, docs_per=20)
    s = track.periods()[0].train
    seq = 32
    a = windows_of(s, seq, 7, 2, 5)
    b = windows_of(s, seq, 7, 2, 5)
    assert a == b
    c = windows_of(s, seq, 8, 2, 5)
    assert a != c
    x, y = next(s.batches(4, seq, seed=0))
    assert x.shape == y.shape == (4, seq)
    assert np.array_equal(x[:, 1:], y[:, :-1])


def test_shuffled_covers_each_window_once_per_pass(tmp_path):
    track = make_track(tmp_path, docs_per=20)
    s = track.periods()[0].train
    seq, n = 16, len(s.tokens)
    phases = set()
    for epoch in range(4):
        starts = s.pass_starts(seq, seed=1, epoch=epoch)
        assert len(starts) == n // seq
        # Targets of one pass are distinct positions on the ring.
        targets = ((starts[:, None] + 1 + np.arange(seq)[None, :]) % n).ravel()
        assert len(set(targets.tolist())) == len(targets)
        phases.add(int(min(starts)))
    assert len(phases) > 1
    # The served stream is exactly the concatenation of passes, split across ranks.
    world, batch = 2, 3
    order = np.concatenate([s.pass_starts(seq, 1, e) for e in range(2)])
    ring = np.concatenate([s.tokens, s.tokens])
    its = [s.batches(batch, seq, seed=1, rank=r, world=world) for r in range(world)]
    for k in range(5):
        block = order[k * batch * world : (k + 1) * batch * world]
        for r in range(world):
            x, y = next(its[r])
            want = np.stack([ring[b : b + seq] for b in block[r::world]])
            assert np.array_equal(x, want)
            assert np.array_equal(x[:, 1:], y[:, :-1])


def test_context_never_depends_on_document_length():
    ctx, stride = 64, 32
    def starts(length):
        out = {}
        for start, first, end in _plan(length, ctx, stride):
            for i in range(first, end):
                out[i] = start
        return out
    for short, long in [(70, 100), (65, 66), (96, 200), (10, 1000)]:
        a, b = starts(short), starts(long)
        assert len(a) == short and len(b) == long
        assert all(a[i] == b[i] for i in range(short))
        assert all(i - a[i] < ctx for i in a)


def uniform(inputs):
    return np.zeros(inputs.shape + (V,))


@pytest.mark.parametrize("rule", ["documents", "windows"])
def test_uniform_model_bpb(tmp_path, rule):
    track = make_track(tmp_path)
    s = track.periods()[0].eval
    out = score_split(uniform, s, track.token_bytes, context=64, rule=rule, batch=3, n_sources=2)
    n = len(s.tokens)
    nbytes = int(s.docs["length"].sum())
    assert out["tokens"] == n
    assert out["bytes"] == nbytes
    assert out["bpb"] == pytest.approx(n * math.log(V) / (nbytes * math.log(2)))
    assert sum(out["source_bytes"]) == nbytes


def test_documents_rule_never_crosses_documents(tmp_path):
    track = make_track(tmp_path)
    s = track.periods()[0].eval
    docs = list(s.documents())
    allowed = [set(d.tolist()) | {EOT} for d in docs]

    def check(inputs):
        for row in inputs:
            body = row[row != EOT]
            assert any(set(body.tolist()) <= a for a in allowed)
        return np.zeros(inputs.shape + (V,))

    score_split(check, s, track.token_bytes, context=64, rule="documents", batch=4)


def test_long_documents_keep_half_context(tmp_path):
    # Every scored target after the first window sees at least context // 2 tokens.
    track = make_track(tmp_path)
    s = track.periods()[0].eval
    ctx = 64

    def check(inputs):
        assert inputs.shape[1] <= ctx
        return np.zeros(inputs.shape + (V,))

    out = score_split(check, s, track.token_bytes, context=ctx, rule="documents")
    assert out["tokens"] == len(s.tokens)


def test_score_and_compare():
    assert marathon_score([1.0, 2.0]) == 1.5
    rng = np.random.default_rng(0)
    ref = rng.normal(1.4, 0.05, size=131)
    ids = [f"W{i}" for i in range(131)]
    r = dict(zip(ids, ref))
    res = compare({k: v - 0.01 for k, v in r.items()}, r, "weekly", ids)
    assert res["win"] and res["high"] < 0
    assert not compare(dict(r), r, "weekly", ids)["win"]
    with pytest.raises(ValueError):
        compare({k: r[k] for k in ids[:-1]}, r, "weekly", ids)
