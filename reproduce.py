"""Reproduce a Marathon v1 reference baseline on one local GPU.

    python reproduce.py weekly naive --seed 42
    python reproduce.py daily replay --seed 2026 --limit 10      (first 10 stream periods only)

Downloads the track and the official parent (checked by SHA-256) into data/
and parents/, then runs train_marathon.py with the frozen recipe from
reports/marathon-v1/reference-recipes.md. The receipt goes to runs/.
Score it with: python -m marathon.report runs/NAME.json
"""

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from chronicle.hub import download_parent, download_track  # noqa: E402

PARENT = dict(model="nano", base_tokens=dict(weekly=124_969_502, daily=148_774_286), warm_tokens=20_000_000)
RECIPES = {
    ("weekly", "frozen"): ["--lr", "3e-4", "--passes", "0"],
    ("weekly", "naive"): ["--lr", "3e-4", "--passes", "2"],
    ("weekly", "replay"): ["--lr", "2e-4", "--passes", "4", "--replay", "0.5", "--replay-kind", "uniform"],
    ("daily", "frozen"): ["--lr", "2e-4", "--passes", "0"],
    ("daily", "naive"): ["--lr", "2e-4", "--passes", "4"],
    ("daily", "replay"): ["--lr", "2e-4", "--passes", "4", "--replay", "0.5", "--replay-kind", "uniform"],
}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("track", choices=["weekly", "daily"])
ap.add_argument("baseline", choices=["frozen", "naive", "replay"])
ap.add_argument("--seed", type=int, default=42, choices=[42, 2026])
ap.add_argument("--limit", type=int, default=0, help="only the first N stream periods")
a = ap.parse_args()

root = download_track(a.track, "data")
parent = download_parent(a.track, a.seed, "parents")
name = f"{a.track}-{a.baseline}-s{a.seed}" + (f"-first{a.limit}" if a.limit else "")
Path("runs").mkdir(exist_ok=True)
cmd = [sys.executable, "-u", str(Path(__file__).resolve().parent / "train_marathon.py"),
       "--root", str(root), "--out", f"runs/{name}.json", "--base-ckpt", str(parent),
       "--model", PARENT["model"], "--base-tokens", str(PARENT["base_tokens"][a.track]),
       "--warm-tokens", str(PARENT["warm_tokens"]), "--seed", str(a.seed), *RECIPES[(a.track, a.baseline)]]
if a.limit:
    cmd += ["--limit", str(a.limit)]
print(" ".join(cmd), flush=True)
sys.exit(subprocess.call(cmd))
