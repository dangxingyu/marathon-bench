"""Project-private Iris storage. A completion object is put last."""

import hashlib
import json
import os
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

from site_config import BUCKET, ROOT  # noqa: E402  (marin/site_config.py)
s3 = boto3.client("s3")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(key):
    try:
        return json.loads(s3.get_object(Bucket=BUCKET, Key=ROOT + key)["Body"].read())
    except ClientError as exc:
        if exc.response["Error"]["Code"] in ("NoSuchKey", "404"):
            return None
        raise


def write(key, obj):
    s3.put_object(Bucket=BUCKET, Key=ROOT + key, Body=json.dumps(obj, indent=2).encode())


def upload(path, key):
    path = Path(path)
    s3.upload_file(str(path), BUCKET, ROOT + key)
    return {"key": key, "size": path.stat().st_size, "sha256": digest(path)}


def download(item, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    s3.download_file(BUCKET, ROOT + item["key"], str(path))
    if path.stat().st_size != item["size"] or digest(path) != item["sha256"]:
        raise ValueError(f"download mismatch: {path}")


def snapshot(prefixes, include=lambda name, year: True):
    """Freeze completed source-years. Empty years have metadata but no .zst."""
    from concurrent.futures import ThreadPoolExecutor

    keys = []
    for prefix in prefixes:
        for page in s3.get_paginator("list_objects_v2").paginate(
            Bucket=BUCKET, Prefix=ROOT + prefix + "/"
        ):
            for entry in page.get("Contents", []):
                key = entry["Key"][len(ROOT) :]
                if key.endswith(".json"):
                    source, year = key.split("/")[-2:]
                    if include(source, int(year[:-5])):
                        keys.append(key)
    with ThreadPoolExecutor(8) as pool:
        return [info for info in pool.map(read, sorted(keys)) if info["docs"]]


def stage(items, raw):
    from concurrent.futures import ThreadPoolExecutor

    def get(item):
        path = raw / f"year={item['year']}" / (item["source"] + ".jsonl.zst")
        download(item, path)

    if len(set((i["year"], i["source"]) for i in items)) != len(items):
        raise ValueError("duplicate source-year")
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(get, items))


def pack(folder, key):
    """Materialize base links for POSIX staging, hashing every export file."""
    import tarfile

    folder = Path(folder)
    files = {}
    path = folder.with_suffix(".tar")
    with tarfile.open(path, "w", dereference=True) as tar:
        for sub in sorted(folder.iterdir()):
            for p in sorted(sub.iterdir()) if sub.is_dir() else [sub]:
                name = str(p.relative_to(folder))
                files[name] = digest(p)
                tar.add(p, arcname=name, recursive=False)
    return {**upload(path, key), "files": files}


def unpack(item, folder):
    import tarfile

    folder = Path(folder)
    path = folder.with_suffix(".tar")
    download(item, path)
    with tarfile.open(path) as tar:
        tar.extractall(folder, filter="data")
    files = {str(p.relative_to(folder)): digest(p) for p in folder.rglob("*") if p.is_file()}
    if files != item["files"]:
        raise ValueError("export manifest mismatch")
