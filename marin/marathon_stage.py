"""Stage byte prefixes of CC-NEWS WARCs and GH Archive hours to project storage.

Iris pods cannot resolve these hosts, so this runs on the login host and only
moves bytes (no parsing).

Per UTC day from 2019-12-30 to 2025-12-31:
  * CC-NEWS: two WARCs: the one whose start is nearest a morning hour (01,
    05 or 09 UTC) and one nearest an afternoon hour (13, 17 or 21 UTC), the
    hours chosen by a hash of the date. (Six per day was planned; the staging
    host's connections to CloudFront lost most SYNs, so v4 uses two.) From each, six 512 KiB byte ranges at evenly
    spaced offsets (0, 1/6, ..., 5/6 of the file). Every WARC record is its own
    gzip member, so the map stage decodes the complete records inside each
    range; records are spread over the whole file rather than the crawl's
    first minutes.
  * GH Archive: one complete hour, hour = first 8 bytes of sha256(date) mod 24. The hour files
    are a single gzip stream, so only a whole file samples the hour without
    a start-of-hour bias.

Usage: AWS_PROFILE=cw python3 marin/marathon_stage.py [ccnews|gh|both] [workers]
Re-running skips objects already staged.
"""

import datetime as dt
import gzip
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import boto3
from botocore.config import Config

from site_config import BUCKET, ROOT as _BASE  # marin/site_config.py
PREFIX = _BASE + "marathon/input/"
# STAGE_FIRST / STAGE_LAST (YYYY-MM-DD) override the span; v4 adds 2019-01-01..2019-12-29 for the warm-up year.
_env = __import__("os").environ
FIRST = dt.date.fromisoformat(_env.get("STAGE_FIRST", "2019-12-30"))
LAST = dt.date.fromisoformat(_env.get("STAGE_LAST", "2025-12-31"))
HOURS = (1, 5, 9, 13, 17, 21)
RANGE = 512 << 10
PIECES = 6
UA = {"User-Agent": "chronicle-stage/1.0"}
s3 = boto3.client("s3", config=Config(retries={"max_attempts": 10, "mode": "adaptive"}))


def backoff(k, stderr):
    """Seconds before retry k. data.commoncrawl.org answers its CloudFront rate limit with 403
    (not 429) and a block lasts minutes, so 403 waits up to 2 min per try (~17 min over 12
    tries) instead of 30 s. A missing object is 404 NoSuchKey."""
    return min(120 if b"403" in (stderr or b"") else 30, 2**k)


def get(url, start=None, size=None, tries=12, total=False):
    """Fetch with curl: Python's resolver order left connections hanging on
    unreachable CloudFront edges, while curl's happy-eyeballs connect at once."""
    import subprocess
    import tempfile

    for k in range(tries):
        with tempfile.NamedTemporaryFile() as head:
            cmd = ["curl", "-sS", "-f", "-L", "--connect-timeout", "60", "--max-time", "900",
                   "-A", UA["User-Agent"], "-D", head.name, url]
            if size:
                cmd[1:1] = ["-r", f"{start}-{start + size - 1}"]
            r = subprocess.run(cmd, capture_output=True)
            if r.returncode == 0:
                if total:
                    headers = open(head.name, "rb").read().decode(errors="replace").lower()
                    line = [h for h in headers.splitlines() if h.startswith("content-range:")][-1]
                    return r.stdout, int(line.rsplit("/", 1)[1])
                return r.stdout
        if k == tries - 1:
            raise RuntimeError(f"curl {r.returncode}: {r.stderr[-200:]!r}")
        print("retry", url, r.returncode, flush=True)
        time.sleep(backoff(k, r.stderr))


def get_ranges(url, spans, tries=12):
    """Several byte ranges of one URL over one reused connection (curl --next)."""
    import os
    import subprocess
    import tempfile

    for k in range(tries):
        with tempfile.TemporaryDirectory() as tmp:
            cmd = ["curl"]
            for i, (a, n) in enumerate(spans):
                if i:
                    cmd.append("--next")
                cmd += ["-sS", "-f", "--connect-timeout", "60", "--max-time", "900", "-A", UA["User-Agent"],
                        "-r", f"{a}-{a + n - 1}", "-o", os.path.join(tmp, str(i)), url]
            r = subprocess.run(cmd, capture_output=True)
            if r.returncode == 0:
                return [open(os.path.join(tmp, str(i)), "rb").read() for i in range(len(spans))]
        if k == tries - 1:
            raise RuntimeError(f"curl {r.returncode}: {r.stderr[-200:]!r}")
        print("retry", url, r.returncode, flush=True)
        time.sleep(backoff(k, r.stderr))


def days():
    d = FIRST
    while d <= LAST:
        yield d
        d += dt.timedelta(days=1)


def cc_jobs():
    months = sorted({(d.year, d.month) for d in days()})
    by_day = {}
    for y, m in months:
        raw = get(f"https://data.commoncrawl.org/crawl-data/CC-NEWS/{y}/{m:02d}/warc.paths.gz", tries=20)
        print("listed", y, m, flush=True)
        for path in gzip.decompress(raw).decode().split():
            stamp = dt.datetime.strptime(path.rsplit("/", 1)[1].split("-")[2], "%Y%m%d%H%M%S")
            by_day.setdefault(stamp.date(), []).append((stamp, path))
    jobs = []
    for d in days():
        files = sorted(by_day.get(d, []))
        k = int.from_bytes(__import__("hashlib").sha256(f"cc{d}".encode()).digest()[:8], "little")
        chosen = []
        hours = [HOURS[k % 3], HOURS[3 + (k // 3) % 3]]
        if d.year >= 2024:  # the daily track needs more supply: two more WARCs, one per half-day
            hours += [HOURS[(k + 1) % 3], HOURS[3 + (k // 3 + 1) % 3]]
        for h in hours:
            target = dt.datetime.combine(d, dt.time(h))
            rest = [f for f in files if f not in chosen]
            if rest:
                chosen.append(min(rest, key=lambda f: abs((f[0] - target).total_seconds())))
        for _, path in chosen:
            name = path.rsplit("/", 1)[1]
            jobs.append((f"ccnews/{d:%Y/%m}/{name}.r6", "https://data.commoncrawl.org/" + path, "ranges"))
    return jobs


def gh_hour(d):
    import hashlib

    return int.from_bytes(hashlib.sha256(f"{d:%Y-%m-%d}".encode()).digest()[:8], "little") % 24


def gh_jobs():
    jobs = []
    for d in days():
        h = gh_hour(d)
        jobs.append((f"gh/{d:%Y/%m}/{d:%Y-%m-%d}-{h}.json.gz", f"https://data.gharchive.org/{d:%Y-%m-%d}-{h}.json.gz", "whole"))
    return jobs


def existing(sub):
    keys = set()
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=PREFIX + sub):
        keys.update(o["Key"][len(PREFIX) :] for o in page.get("Contents", []))
    return keys


def stage(job):
    """CC-NEWS: one object per WARC holding six length-prefixed ranges. GH: the whole file."""
    key, url, how = job
    if how == "whole":
        # GH Archive has missing hours; fall back to the next hour of the same day.
        import subprocess

        day, hour = url.rsplit("/", 1)[1][: -len(".json.gz")].rsplit("-", 1)
        for o in range(24):
            h = (int(hour) + o) % 24
            cand = url.rsplit("/", 1)[0] + f"/{day}-{h}.json.gz"
            for _ in range(8):
                code = subprocess.run(["curl", "-s", "-o", "/dev/null", "-I", "-w", "%{http_code}", "--connect-timeout", "60", cand],
                                      capture_output=True, text=True).stdout
                if code in ("200", "404"):
                    break
                time.sleep(10)
            if code == "200":
                break
            if code != "404":
                raise RuntimeError(f"HEAD {cand} -> {code}")
        url, key = cand, key.rsplit("/", 1)[0] + f"/{day}-{h}.json.gz"
        body = get(url)
        meta = {"source-url": url, "range": "all", "planned-hour": hour}
    else:
        first, total = get(url, 0, RANGE, total=True)
        offsets = [0] + [total * j // PIECES for j in range(1, PIECES)]
        parts = [first] + get_ranges(url, [(off, RANGE) for off in offsets[1:]])
        body = b"".join(len(p).to_bytes(8, "little") + p for p in parts)
        meta = {"source-url": url, "offsets": ",".join(map(str, offsets)), "size": str(total)}
    s3.put_object(Bucket=BUCKET, Key=PREFIX + key, Body=body, Metadata=meta)
    return key, len(body)


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    jobs = []
    if which in ("ccnews", "both"):
        jobs += cc_jobs()
    if which in ("gh", "both"):
        jobs += gh_jobs()
    have = existing("ccnews/") | existing("gh/")
    todo = [j for j in jobs if j[0] not in have]
    print(f"{len(jobs)} objects, {len(todo)} to stage", flush=True)
    done = failed = 0
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(stage, j): j for j in todo}
        for f in as_completed(futures):
            try:
                f.result()
                done += 1
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print("FAIL", futures[f][1], type(exc).__name__, str(exc)[:100], flush=True)
            if (done + failed) % 200 == 0:
                print(time.strftime("%m-%d %H:%M:%S"), "done", done, "failed", failed, "of", len(todo), flush=True)
    print("finished", done, "failed", failed, flush=True)


if __name__ == "__main__":
    main()
