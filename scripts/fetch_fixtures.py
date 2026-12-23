#!/usr/bin/env python3
"""Fetch checksum-pinned regression fixtures from GitHub Release assets."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT / "tests" / "fixtures" / "manifest.json"
DEFAULT_DEST = ROOT / ".cache" / "fixtures"


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, expected: dict) -> bool:
    if not path.is_file() or path.stat().st_size != int(expected["size"]):
        return False
    return sha256_file(path) == expected["sha256"]


def fetch_asset(
    name: str,
    expected: dict,
    dest_dir: Path,
    base_url: str,
) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / name
    if verify_file(dest, expected):
        print(f"ok {name}")
        return dest
    url = base_url.rstrip("/") + "/" + name
    print(f"fetch {name} <- {url}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{name}.", dir=dest_dir)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=300) as resp:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        if not verify_file(tmp, expected):
            raise RuntimeError(f"checksum/size mismatch for {name}")
        os.chmod(tmp, 0o644)
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()
    return dest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument(
        "--base-url",
        default=None,
        help="override manifest base_url (may also use REALVIFORMER_FIXTURE_BASE_URL)",
    )
    parser.add_argument(
        "--asset",
        action="append",
        default=None,
        help="fetch only the named asset (repeatable)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="only verify assets already present in --dest",
    )
    args = parser.parse_args(argv)
    manifest = load_manifest(args.manifest)
    base_url = (
        args.base_url
        or os.getenv("REALVIFORMER_FIXTURE_BASE_URL")
        or manifest["base_url"]
    )
    assets = manifest["assets"]
    names = args.asset or sorted(assets)
    missing = [name for name in names if name not in assets]
    if missing:
        print(f"unknown asset(s): {', '.join(missing)}", file=sys.stderr)
        return 2
    try:
        for name in names:
            if args.check:
                if not verify_file(args.dest / name, assets[name]):
                    raise RuntimeError(f"missing or invalid fixture: {name}")
                print(f"ok {name}")
            else:
                fetch_asset(name, assets[name], args.dest, base_url)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
