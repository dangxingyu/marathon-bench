"""Audit Marathon v1 test receipts against test-run-manifest.json without printing test scores.

    AWS_PROFILE=cw PYTHONPATH=marin python3 reports/marathon-v1/audit_receipts.py [--scores]
"""
import json, math, sys
from pathlib import Path
from store import read

HERE = Path(__file__).parent
M = json.loads((HERE / "test-run-manifest.json").read_text())
# dev-only reference runs with the same recipe and parent (selection phase), for the reproduction check
DEV_REF = {
    # Selection runs submitted together raced the parent cache and some trained their own parent
    # (weekly s2026 frozen; daily s42 naive/replay). Each test job is matched to a dev run on the SAME
    # parent where one exists; otherwise only period 0 (scored before any training) is checked against
    # a same-parent run.
    "tm5-mt-w-frozen-s42": "tm5-mw-warm2-s42-frozen", "tm5-mt-w-frozen-s2026": "tm5-mw-warm2-s2026-fz52",
    "tm5-mt-w-naive-s42": "tm5-mlr-w-3e4-p2-s42", "tm5-mt-w-naive-s2026": "tm5-mlr-w-3e4-p2-s2026",
    "tm5-mt-w-replay-s42": "tm5-mrep-w-2e4-uni50-s42", "tm5-mt-w-replay-s2026": "tm5-mrep-w-2e4-uni50-s2026",
    "tm5-mt-d-frozen-s42": "tm5-md-frozen-s42", "tm5-mt-d-frozen-s2026": "tm5-md-frozen-s2026",
    "tm5-mt-d-naive-s42": "tm5-md-frozen-s42", "tm5-mt-d-naive-s2026": "tm5-md-lr-2e4-s2026",
    "tm5-mt-d-replay-s42": "tm5-md-rep-2e4-uni25-s42", "tm5-mt-d-replay-s2026": "tm5-md-rep-2e4-uni50-s2026",
}
FIRST_ONLY = {"tm5-mt-w-frozen-s2026", "tm5-mt-d-naive-s42", "tm5-mt-d-replay-s42"}
show = "--scores" in sys.argv
ok_all, done = True, 0
for j in M["jobs"]:
    r = read(f"marathon/runs/{M['chronicle']}/{j['track']}/{j['name']}.json")
    if not r:
        print(f"{j['name']:24s} pending"); continue
    done += 1
    ps, problems = r["periods"], []
    ids = [p["id"] for p in ps]
    if len(ps) != M["periods"][j["track"]]: problems.append(f"{len(ps)} periods")
    if len(set(ids)) != len(ids) or ids != sorted(ids, key=lambda i: [p for p in ps if p["id"] == i][0]["id"]): problems.append("ids not unique/ordered")
    halves = [p["half"] for p in ps]
    first_test = next((p["id"] for p in ps if p["half"] == "test"), None)
    if not first_test or M["first_test"][j["track"]] not in first_test: problems.append(f"first test {first_test}")
    if halves != sorted(halves, key=lambda h: h != "dev"): problems.append("dev/test interleaved")
    if any(not math.isfinite(p["bpb"]) for p in ps): problems.append("non-finite bpb")
    par = (r.get("parent") or {}).get("sha256")
    if par != M["parents"][f"{j['track']}-s{j['seed']}"]: problems.append(f"parent {par and par[:12]}")
    ref = read(f"marathon/runs/{M['chronicle']}/{j['track']}/{DEV_REF[j['name']]}.json")
    dev = [p["bpb"] for p in ps if p["half"] == "dev"]
    rdev = [p["bpb"] for p in ref["periods"]]
    gap = max(abs(a - b) for a, b in zip(dev, rdev)) if ref and j["name"] not in FIRST_ONLY else float("nan")
    if ref and abs(ref["base"]["heldout_bpb"] - r["base"]["heldout_bpb"]) > 1e-6: problems.append("reference on a different parent")
    if j["name"] not in FIRST_ONLY and (not ref or len(rdev) != len(dev) or abs(sum(dev) / len(dev) - sum(rdev) / len(rdev)) > 1e-3): problems.append(f"dev reproduction mean gap {abs(sum(dev)/len(dev)-sum(rdev)/len(rdev)):.5f}")
    if abs(ps[0]["bpb"] - ref["periods"][0]["bpb"]) > 1e-4: problems.append(f"first-period gap {abs(ps[0]['bpb']-ref['periods'][0]['bpb']):.5f}")
    ok_all &= not problems
    extra = f" test {r['score_test']:.4f}" if show else ""
    print(f"{j['name']:24s} {'OK ' if not problems else 'BAD'} dev {r['score_dev']:.4f} (ref max per-period gap {gap:.5f}){extra} {'; '.join(problems)}")
print(f"{done}/{len(M['jobs'])} receipts, {'all pass' if ok_all else 'PROBLEMS'}")
