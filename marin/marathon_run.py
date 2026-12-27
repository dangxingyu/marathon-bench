"""Pod side of a Marathon v1 baseline run.

    python marin/marathon_run.py NAME VERSION TRACK -- TRAINER_ARGS...

Unpacks chronicle-VERSION/TRACK, reuses a cached base checkpoint from S3 when one
exists for the same (version, track, base args), runs train_marathon.py
and uploads the receipt to marathon/runs/VERSION/TRACK/NAME.json.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from store import download, read, unpack, upload, write

name, version, track = sys.argv[1:4]
rest = sys.argv[sys.argv.index("--") + 1 :]
expect = None  # --expect-parent SHA256: the cached parent must exist and match; never train a new one
if "--expect-parent" in rest:
    i = rest.index("--expect-parent")
    expect = rest[i + 1]
    del rest[i : i + 2]
done = f"marathon/runs/{version}/{track}/{name}.json"
if read(done):
    print("already done", done)
    sys.exit(0)
c = read(f"marathon/chronicle-{version}/complete.json")
root = Path("/tmp/chronicle") / track
unpack(c[track]["bins"], root)


def opt(flag, default):
    return rest[rest.index(flag) + 1] if flag in rest else default


base_key = "-".join([version, track, opt("--model", "small"), opt("--optimizer", "muon"), opt("--base-tokens", "0"),
                     opt("--base-lr", "5e-3"), opt("--seq", "1024"), opt("--batch", "32"), opt("--seed", "42")]
                    + ([f"warm{opt('--warm-tokens', '0')}"] if opt("--warm-tokens", "0") not in ("0", "0.0") else []))
base_key = f"marathon/base/{hashlib.sha256(base_key.encode()).hexdigest()[:16]}.pt"
local = Path("/tmp/base.pt")
meta = read(base_key + ".json")
if expect and (not meta or meta["sha256"] != expect):
    sys.exit(f"parent mismatch for {base_key}: expected {expect}, cache has {meta and meta['sha256']}")
if meta:
    download(meta, local)
out = Path("/tmp/receipt.json")
subprocess.run([sys.executable, "-u", "train_marathon.py", "--root", str(root), "--out", str(out),
                "--base-ckpt", str(local), *rest], check=True)
if not meta and local.exists():
    write(base_key + ".json", upload(local, base_key))
receipt = json.loads(out.read_text())
receipt["job"] = name
receipt["parent"] = meta or (read(base_key + ".json") if not expect else None)
write(done, receipt)
print("uploaded", done, "test", receipt["score_test"], "dev", receipt["score_dev"])
