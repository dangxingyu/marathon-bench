"""Conservative launch guard for this worker's eight H100s, including pending jobs."""

import json
import re
import sys


def slot(name):
    match = re.fullmatch(r"tm-g-slot([1-8])-[a-z0-9-]+", name)
    return int(match[1]) if match else None


def check(name, count, jobs):
    active = [j["job"] for j in jobs if j["job"].startswith(("tm-g", "tm-smoke"))]
    if not name.startswith(("tm-g", "tm-smoke")) or count not in {1, 2, 4, 8}:
        raise ValueError("Invalid GPU allocation")
    index = slot(name)
    if name.startswith("tm-g-slot") and (not index or count != 1):
        raise ValueError("Slots require one H100 and an index from 1 to 8")
    used = [slot(job) for job in active]
    if used and (not index or None in used or index in used or len(used) != len(set(used))):
        raise ValueError(f"GPU allocation conflict with {active}")


if __name__ == "__main__":
    check(sys.argv[1], int(sys.argv[2]), json.load(sys.stdin))
