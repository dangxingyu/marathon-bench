"""Preregistered Marathon v1 test analysis (reference-recipes.md, "Preregistered test analysis").

    AWS_PROFILE=cw PYTHONPATH=marin:src python3 reports/marathon-v1/analyze_test.py > reports/marathon-v1/test-results.md
"""
import json
from pathlib import Path
from store import read
from marathon.stats import compare, marathon_score

M = json.loads((Path(__file__).parent / "test-run-manifest.json").read_text())
R = {(j["track"], j["baseline"], j["seed"]): read(f"marathon/runs/{M['chronicle']}/{j['track']}/{j['name']}.json") for j in M["jobs"]}
EXPOSED = {"2023-11-06", "2023-11-13", "2023-11-20", "2023-11-27", "2023-12-04", "2023-12-11", "2023-12-18", "2023-12-25"}


def test(r, drop=()):
    return {p["id"]: p["bpb"] for p in r["periods"] if p["half"] == "test" and not any(d in p["id"] for d in drop)}


print("# Marathon v1 test results\n")
print("Nano class, Chronicle v4, two official parents per track (seeds 42 and 2026), runs from `test-run-manifest.json`; every receipt passed `audit_receipts.py`.\n")
print("## Marathon score (mean test BPB; lower is better)\n")
print("| baseline | weekly s42 | weekly s2026 | daily s42 | daily s2026 |\n|---|---|---|---|---|")
for b in ("frozen", "naive", "replay"):
    print(f"| {b} | " + " | ".join(f"{marathon_score(list(test(R[(t, b, s)]).values())):.4f}" for t in ("weekly", "daily") for s in (42, 2026)) + " |")
print("\n## Paired comparisons on the test half (compare(): mean difference, 95% block-bootstrap interval, win)\n")
print("| track | candidate vs reference | s42 | s2026 | track-level verdict (both seeds must win) |\n|---|---|---|---|---|")
for t in ("weekly", "daily"):
    for c, ref in (("naive", "frozen"), ("replay", "naive"), ("replay", "frozen")):
        cells, wins = [], []
        for s in (42, 2026):
            o = compare(test(R[(t, c, s)]), test(R[(t, ref, s)]), t)
            cells.append(f"{o['delta']:+.4f} [{o['low']:+.4f}, {o['high']:+.4f}] {'win' if o['win'] else 'no'}")
            wins.append(o["win"])
        verdict = "win" if all(wins) else ("mixed" if any(wins) else "no win")
        print(f"| {t} | {c} vs {ref} | {cells[0]} | {cells[1]} | {verdict} |")
print("\n## Sensitivity: weekly without the 8 weeks exposed to the daily diagnostic (2023-11-06 .. 2023-12-25)\n")
print("| candidate vs reference | s42 | s2026 |\n|---|---|---|")
for c, ref in (("naive", "frozen"), ("replay", "naive"), ("replay", "frozen")):
    cells = []
    for s in (42, 2026):
        o = compare(test(R[("weekly", c, s)], EXPOSED), test(R[("weekly", ref, s)], EXPOSED), "weekly")
        cells.append(f"{o['delta']:+.4f} [{o['low']:+.4f}, {o['high']:+.4f}] {'win' if o['win'] else 'no'}")
    print(f"| {c} vs {ref} | {cells[0]} | {cells[1]} |")
n = {t: len(test(R[(t, 'frozen', 42)])) for t in ("weekly", "daily")}
print(f"\nTest periods: weekly {n['weekly']}, daily {n['daily']}; sensitivity drops {len(EXPOSED)} weekly periods.")
