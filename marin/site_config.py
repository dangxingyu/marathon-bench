"""Where Marathon keeps its objects: MARATHON_BUCKET and MARATHON_ROOT.

Read from the environment, else from marin/site.env (KEY=VALUE lines, not committed;
see marin/site.env.example). Submit scripts forward both to the pods with `iris job run -e`.
"""
import os
from pathlib import Path


def _file():
    f = Path(__file__).with_name("site.env")
    out = {}
    if f.exists():
        for line in f.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"')
    return out


_F = _file()
BUCKET = os.environ.get("MARATHON_BUCKET") or _F.get("MARATHON_BUCKET")
ROOT = os.environ.get("MARATHON_ROOT") or _F.get("MARATHON_ROOT")
if not BUCKET or not ROOT:
    raise SystemExit("Set MARATHON_BUCKET and MARATHON_ROOT (environment or marin/site.env; see marin/site.env.example).")
ROOT = ROOT.rstrip("/") + "/"
