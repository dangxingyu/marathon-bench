"""Submit Chronicle v1 map, reduce and build jobs; resubmit what is not done.

    AWS_PROFILE=cw python3 marin/marathon_driver.py map|reduce|build [--dry]

Map jobs take batches of units and skip units whose done marker exists, so
re-running this script only redoes missing work.
"""

import subprocess
import sys

sys.path.insert(0, "marin")
import marathon_map as mm  # noqa: E402

CLUSTER = "cw-us-east-02a"
SUFFIX = __import__("os").environ.get("MM_SUFFIX", "")
VERSION = __import__("os").environ.get("MM_VERSION", "v2")
BATCH = dict(hn=10, ccnews=5, gh=4, wiki=10, arxiv=11, se=1)
RES = dict(hn=(4, 24, 40), ccnews=(4, 16, 40), gh=(4, 24, 60), wiki=(4, 24, 60), arxiv=(4, 32, 40), se=(4, 48, 200))
MONTHS = [f"{y}-{m:02d}" for y in range(2019, 2026) for m in range(1, 13) if (y, m) >= (2019, 12)]
PRE = __import__("os").environ.get("MM_PRE") == "1"  # v4 warm-up year: map 2019-01-01..2019-12-29
if PRE:
    mm.set_pre()
    MONTHS = [f"2019-{m:02d}" for m in range(1, 13)]


def submit(name, cpu, mem, disk, timeout, *args, dry=False):
    cmd = ["bash", "marin/marathon_submit.sh", name, CLUSTER, str(cpu), str(mem), str(disk), str(timeout), *args]
    print(" ".join(cmd), flush=True)
    if not dry:
        for _ in range(5):
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0:
                return
            print("  retry:", (r.stderr or r.stdout)[-200:], flush=True)


def done_units(source):
    out = set()
    for k in mm.keys(mm.ROOT + f"map/{source}/_done/"):
        out.add(k.rsplit("/", 1)[1][: -len(".json")])
    return out


def done_units_tagged(source):
    out = set()
    for k in mm.keys(mm.ROOT + f"map/{source}/_done{mm.TAG}/"):
        out.add(k.rsplit("/", 1)[1][: -len(".json")])
    return out


def main(stage, dry=False, only=None):
    import re

    if stage == "map":
        for source in only or ["arxiv", "hn", "ccnews", "gh", "se", "wiki"]:
            units = mm.units(source)
            done = done_units_tagged(source)
            todo = [u for u in units if re.sub(r"[^A-Za-z0-9._-]+", "_", u)[-120:] + mm.TAG not in done]
            print(source, len(units), "units", len(todo), "to do", flush=True)
            b = BATCH[source]
            cpu, mem, disk = RES[source]
            for i in range(0, len(todo), b):
                submit(f"tm5-mm-{source}{SUFFIX}-{i // b:03d}", cpu, mem, disk, 6 * 3600, "marathon_map", "mappre" if PRE else "map", source, *todo[i : i + b], dry=dry)
    elif stage == "reduce":
        for source in only or ["arxiv", "hn", "ccnews", "gh", "se", "wiki"]:
            submit(f"tm5-mr-{source}{SUFFIX}", 4, 32, 40, 4 * 3600, "marathon_map", "reduce", source, *MONTHS, dry=dry)
    elif stage == "build":
        submit(f"tm5-mb-{VERSION}{SUFFIX}", 32, 128, 200, 12 * 3600, "marathon_build", VERSION, "24", dry=dry)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0], dry="--dry" in sys.argv, only=args[1:] or None)
