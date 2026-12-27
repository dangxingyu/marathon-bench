"""Reference Marathon v1 baseline: base-era pretraining, then score-then-train over a Chronicle track.

    python train_marathon.py --root chronicle-v3/weekly --out run.json \
        --model small --replay 0.25 --ema 0.95

For each stream period t, in order: score eval(t) with `marathon.score_split`
(1,024-token windows, logits only), then train on train(t) for
`--passes` x len(train(t)) token-passes. A fraction `--replay` of every batch
comes from earlier train splits (never eval splits). With `--ema`, scoring uses
an exponential moving average of the weights, updated after every step.

The receipt (JSON) holds the configuration, per-period BPB with per-source
sums, token-passes per period, wall clock and the code revision.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

import chronicle  # noqa: E402
import marathon  # noqa: E402
from marathon.model import GPT, GPTConfig, build_optimizers  # noqa: E402


def revision() -> str:
    for p in (HERE / "revision",):
        if p.exists():
            return p.read_text().strip()
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:  # noqa: BLE001
        return ""


class Ring:
    """Shuffled windows over one token array (the official order, without per-period seeding)."""

    def __init__(self, tokens: np.ndarray, seq: int, seed: int):
        self.tokens, self.seq = tokens, seq
        self.rng = np.random.default_rng(seed)
        self.queue = np.zeros(0, dtype=np.int64)

    def take(self, k: int) -> np.ndarray:
        n = len(self.tokens)
        while len(self.queue) < k:
            phase = int(self.rng.integers(0, n))
            starts = (phase + self.seq * np.arange(n // self.seq)) % n
            self.queue = np.concatenate([self.queue, self.rng.permutation(starts)])
        out, self.queue = self.queue[:k], self.queue[k:]
        return out

    def batch(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        idx = (self.take(k)[:, None] + np.arange(self.seq + 1)[None, :]) % len(self.tokens)
        w = np.asarray(self.tokens[idx], dtype=np.int64)
        return w[:, :-1], w[:, 1:]


def to_dev(x: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(x).to(device, non_blocking=True)


def train_step(model, opts, x, y, lr_scale, base_lrs, bf16):
    for opt, lrs in zip(opts, base_lrs):
        for g, lr in zip(opt.param_groups, lrs):
            g["lr"] = lr * lr_scale
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        _, loss = model(x, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    for opt in opts:
        opt.step()
        opt.zero_grad(set_to_none=True)
    return float(loss.detach())


@torch.no_grad()
def ema_update(ema, model, decay):
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.lerp_(pm.detach(), 1.0 - decay)


def make_logits(model, device, bf16):
    @torch.no_grad()
    def logits(x: np.ndarray) -> np.ndarray:
        model.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            out, _ = model(to_dev(np.ascontiguousarray(x, dtype=np.int64), device))
        return out.float().cpu().numpy()

    return logits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Chronicle track directory (has manifest.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="small", choices=["tiny", "nano", "small", "medium", "large"])
    ap.add_argument("--optimizer", default="muon", choices=["muon", "adamw"])
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--base-tokens", type=float, default=0, help="base-era training tokens; 0 = one pass")
    ap.add_argument("--base-lr", type=float, default=5e-3)
    ap.add_argument("--base-ckpt", default="", help="load this base checkpoint if it exists, else train and save it")
    ap.add_argument("--lr", type=float, default=1e-3, help="stream learning rate (AdamW part; Muon uses 10x)")
    ap.add_argument("--passes", type=float, default=4.0, help="token-passes per period, in units of len(train(t))")
    ap.add_argument("--replay", type=float, default=0.0, help="fraction of each batch drawn from earlier train splits")
    ap.add_argument("--replay-kind", default="uniform", choices=["uniform", "recent"])
    ap.add_argument("--ema", type=float, default=0.0, help="score with an EMA of the weights, per-step decay (0 = off)")
    ap.add_argument("--warm-tokens", type=float, default=0, help="the last this-many base-budget tokens come from the warm-up year (six sources)")
    ap.add_argument("--stale", default="none", choices=["none", "history", "lag"],
                    help="diagnostic freshness controls (never official): history = every row from earlier stream train splits "
                         "(week 0: the warm-up year's train splits); lag = train on train(t - --lag), warm-up weeks before the stream. "
                         "Steps always come from the current len(train(t)).")
    ap.add_argument("--lag", type=int, default=1)
    ap.add_argument("--stream-optimizer", default=None, help="optimizer for the stream (default: --optimizer); the base phase always uses --optimizer")
    ap.add_argument("--stream-wd", type=float, default=None, help="override weight decay in every stream param group (default: the optimizer's own)")
    ap.add_argument("--freeze-after", type=int, default=0, help="diagnostic: stop training after this many stream periods (0 = never)")
    ap.add_argument("--ema-halflife", type=float, default=0.0, help="EMA half-life in periods; overrides --ema")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="only the first N stream periods (smoke tests)")
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    bf16 = True
    track = chronicle.open(args.root)
    token_bytes = track.token_bytes
    cfg = GPTConfig.from_preset(args.model, vocab_size=track.vocab_size, block_size=args.seq, arch_v2=True)
    model = GPT(cfg).to(device)
    n_params = model.num_parameters()
    fwd = model if args.no_compile else torch.compile(model)
    t0 = time.time()

    # ---- base era ----
    base = [p for p in track.periods("base")]
    warmyear = [p for p in track.periods("warmup")]
    base_tokens = sum(len(p.train.tokens) for p in base)
    ckpt = Path(args.base_ckpt) if args.base_ckpt else None
    base_info = {"periods": len(base), "tokens_available": int(base_tokens)}
    if ckpt and ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=device))
        base_info["loaded"] = str(ckpt)
    else:
        pool = np.concatenate([np.asarray(p.train.tokens, dtype=np.uint16) for p in base])
        ring = Ring(pool, args.seq, args.seed)
        target = args.base_tokens or base_tokens
        steps = max(1, int(target // (args.batch * args.seq)))  # a ceiling: never exceed the base budget
        warm_steps = int(args.warm_tokens // (args.batch * args.seq))
        if warm_steps:  # same schedule; the final steps draw from the warm-up year instead of the archive
            if not warmyear:
                raise SystemExit("--warm-tokens needs warm-up periods in the track (Chronicle v4+)")
            wpool = np.concatenate([np.asarray(p.train.tokens, dtype=np.uint16) for p in warmyear])
            wring = Ring(wpool, args.seq, args.seed + 1)
            base_info.update(warm_tokens_available=int(len(wpool)), warm_steps=warm_steps)
        opts = build_optimizers(model, args.optimizer, args.base_lr, bf16_ns=True, muon_wd=0.02)
        lrs = [[g["lr"] for g in o.param_groups] for o in opts]
        warm = min(200, steps // 10 + 1)
        for s in range(steps):
            scale = (s + 1) / warm if s < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
            x, y = (wring if s >= steps - warm_steps else ring).batch(args.batch)
            loss = train_step(fwd, opts, to_dev(x, device), to_dev(y, device), scale, lrs, bf16)
            if s % 200 == 0 or s == steps - 1:
                print(f"base step {s}/{steps} loss {loss:.4f} {time.time() - t0:.0f}s", flush=True)
        base_info.update(steps=steps, tokens_trained=steps * args.batch * args.seq)
        if ckpt:
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt)
    base_info["seconds"] = round(time.time() - t0, 1)
    held = [p for p in base[-4:] if len(p.eval.tokens)]
    if held:  # held-out base-era BPB: eval splits of the last base periods, never trained on
        rs = [marathon.score_split(make_logits(model, device, bf16), p.eval, token_bytes, context=args.seq) for p in held]
        base_info["heldout_bpb"] = float(sum(r["nats"] for r in rs) / (sum(r["bytes"] for r in rs) * math.log(2)))
        print(f"base held-out bpb {base_info['heldout_bpb']:.4f}", flush=True)
    # Held-out warm-up-year BPB: its eval splits are never trained on. Weekly only: the daily
    # warm-up year (2023) has the same eval shards as the start of the weekly test half.
    if warmyear and track.manifest.get("track") != "daily":
        rs = [marathon.score_split(make_logits(model, device, bf16), p.eval, token_bytes, context=args.seq) for p in warmyear[-8:]]
        base_info["warmup_heldout_bpb"] = float(sum(r["nats"] for r in rs) / (sum(r["bytes"] for r in rs) * math.log(2)))
        print(f"warm-up held-out bpb {base_info['warmup_heldout_bpb']:.4f}", flush=True)

    # ---- stream: score eval(t), then train on train(t) ----
    opts = build_optimizers(model, args.stream_optimizer or args.optimizer, args.lr, bf16_ns=True, muon_wd=0.02)
    if args.stream_wd is not None:
        for o in opts:
            for g in o.param_groups:
                g["weight_decay"] = args.stream_wd
    lrs = [[g["lr"] for g in o.param_groups] for o in opts]
    ema = copy.deepcopy(model).eval() if (args.ema or args.ema_halflife) else None
    scorer = ema if ema is not None else model
    stream = track.periods()
    stream = [p for p in stream if p.half not in ("base", "warmup")]
    if args.limit:
        stream = stream[: args.limit]
    rng = np.random.default_rng([args.seed, 7])
    n_src = len(track.sources)
    periods, t1 = [], time.time()
    for k, p in enumerate(stream):
        r = marathon.score_split(make_logits(scorer, device, bf16), p.eval, token_bytes, context=args.seq, n_sources=n_src)
        assert math.isfinite(r["bpb"]), f"non-finite BPB at {p.id}"
        model.train()
        n_train = len(p.train.tokens)
        steps = int(args.passes * n_train // (args.batch * args.seq))  # ceiling: replay rows count, never round up
        if args.freeze_after and k >= args.freeze_after:
            steps = 0
        decay = 0.5 ** (1.0 / (args.ema_halflife * steps)) if (args.ema_halflife and steps) else args.ema
        n_rep = int(round(args.replay * args.batch)) if k > 0 else 0
        hist = [q.train for q in stream[:k]]
        src_id = p.id
        if args.stale == "lag":
            j = k - args.lag
            src = stream[j] if j >= 0 else warmyear[j]  # negative j: the last warm-up weeks
            assert j >= 0 or len(warmyear) >= -j, "lag control needs the warm-up year"
            src_id, n_rep = src.id, 0
            fresh = src.train.batches(args.batch, args.seq, args.seed)
        elif args.stale == "history":
            if not hist:
                assert warmyear, "history control needs the warm-up year at week 0"
                hist = [q.train for q in warmyear]
            src_id, n_rep, fresh = "history", args.batch, None
        else:
            fresh = p.train.batches(args.batch - n_rep, args.seq, args.seed)
        if args.replay_kind == "recent" and hist:
            w = 1.0 / np.arange(len(hist), 0, -1)  # weight 1/age, age 1 = previous period
        else:
            w = np.array([len(h.tokens) for h in hist], dtype=float)
        w = w / w.sum() if len(hist) else w
        loss = float("nan")
        for _ in range(steps):
            if fresh is not None:
                x, y = next(fresh)
            if n_rep:
                xs, ys = ([x], [y]) if fresh is not None else ([], [])
                for j in rng.choice(len(hist), size=n_rep, p=w):
                    tok = hist[j].tokens
                    s0 = int(rng.integers(0, len(tok) - args.seq - 1))
                    win = np.asarray(tok[s0 : s0 + args.seq + 1], dtype=np.int64)
                    xs.append(win[None, :-1])
                    ys.append(win[None, 1:])
                x, y = np.concatenate(xs), np.concatenate(ys)
            loss = train_step(fwd, opts, to_dev(x, device), to_dev(y, device), 1.0, lrs, bf16)
            if ema is not None:
                ema_update(ema, model, decay)
        periods.append(dict(
            id=p.id, half=p.half, bpb=r["bpb"], nats=r["nats"], bytes=r["bytes"], tokens=r["tokens"],
            per_source={s: dict(nats=float(r["source_nats"][i]), bytes=int(r["source_bytes"][i])) for i, s in enumerate(track.sources) if r["source_bytes"][i] > 0} if "source_nats" in r else None,
            train_tokens=n_train, train_src=src_id, steps=steps, token_passes=steps * args.batch * args.seq, last_loss=(loss if steps else None),
        ))
        if k % 10 == 0 or k == len(stream) - 1:
            print(f"period {k} {p.id} {p.half} bpb {r['bpb']:.4f} loss {loss:.4f} {time.time() - t0:.0f}s", flush=True)

    def mean(half):
        v = [q["bpb"] for q in periods if q["half"] == half]
        return float(np.mean(v)) if v else None

    receipt = dict(
        benchmark="marathon-v1", track=track.name, chronicle=track.manifest.get("version"), root=args.root,
        config=vars(args), params=n_params, revision=revision(), hardware=torch.cuda.get_device_name(0),
        base=base_info, score_test=mean("test"), score_dev=mean("dev"),
        stream_seconds=round(time.time() - t1, 1), total_seconds=round(time.time() - t0, 1), periods=periods,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(receipt, indent=1))
    print("score test", receipt["score_test"], "dev", receipt["score_dev"], flush=True)


if __name__ == "__main__":
    main()
