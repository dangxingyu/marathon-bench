"""Score Marathon receipts.

    python -m marathon.report runs/A.json                 dev and test score of one run
    python -m marathon.report runs/A.json runs/B.json     A against reference B on the test half

A receipt is the JSON written by train_marathon.py: one entry per period with
its id, half ("dev" or "test") and BPB. The score is the mean BPB over the
test half; a win needs a mean difference of at most -0.003 and a paired
block-bootstrap 95% interval below zero (marathon.stats.compare).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .stats import compare, marathon_score


def load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def half(receipt: dict, name: str) -> dict[str, float]:
    return {p["id"]: p["bpb"] for p in receipt["periods"] if p.get("half") == name}


def main(argv: list[str]) -> None:
    if not argv or len(argv) > 2:
        sys.exit(__doc__)
    runs = [load(p) for p in argv]
    for path, r in zip(argv, runs):
        dev, test = half(r, "dev"), half(r, "test")
        cells = [f"{k} {marathon_score(list(v.values())):.4f} ({len(v)} periods)" for k, v in (("dev", dev), ("test", test)) if v]
        print(f"{path}: " + ", ".join(cells))
    if len(runs) == 2:
        track = runs[0]["track"] if "track" in runs[0] else runs[0].get("manifest", {}).get("track")
        o = compare(half(runs[0], "test"), half(runs[1], "test"), track)
        print(f"test delta {o['delta']:+.4f}, 95% interval [{o['low']:+.4f}, {o['high']:+.4f}], {'win' if o['win'] else 'no win'}")


if __name__ == "__main__":
    main(sys.argv[1:])
