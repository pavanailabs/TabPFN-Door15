"""Download the crates.io database dump and extract the tables we use.

The dump is rebuilt every day, so the file changes. The dump's own timestamp,
the archive's sha256 and the extracted file sizes are written to data/source.json.
"""

import argparse
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

URL = "https://static.crates.io/db-dump.tar.gz"
RAW = Path("data/raw")
ARCHIVE = RAW / "db-dump.tar.gz"
DUMP = RAW / "dump"

TABLES = [
    "crates",
    "versions",
    "dependencies",
    "crate_owners",
    "users",
    "teams",
    "categories",
    "keywords",
    "crates_categories",
    "crates_keywords",
]
EXTRA = ["schema.sql", "README.md", "metadata.json", "import.sql"]


def download(force=False):
    RAW.mkdir(parents=True, exist_ok=True)
    if ARCHIVE.exists() and not force:
        print(f"{ARCHIVE} exists, skipping download")
        return
    req = urllib.request.Request(URL, headers={"User-Agent": "db-dump-fetch/0.1"})
    tmp = ARCHIVE.with_suffix(".part")
    done = 0
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        while chunk := r.read(1 << 22):
            f.write(chunk)
            done += len(chunk)
            if done % (1 << 28) < (1 << 22):
                print(f"  {done / 1e9:.2f} / {total / 1e9:.2f} GB", flush=True)
    tmp.rename(ARCHIVE)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def extract():
    """Write the wanted members to flat file names under data/raw/dump."""
    DUMP.mkdir(parents=True, exist_ok=True)
    wanted = {f"{t}.csv" for t in TABLES} | set(EXTRA)
    found = {}
    with tarfile.open(ARCHIVE, "r:gz") as tar:
        for m in tar:
            name = Path(m.name).name
            if not m.isfile() or name not in wanted:
                continue
            out = DUMP / name
            src = tar.extractfile(m)
            with open(out, "wb") as f:
                while chunk := src.read(1 << 22):
                    f.write(chunk)
            found[name] = m.size
            print(f"  {name}: {m.size / 1e6:.1f} MB", flush=True)
    missing = wanted - set(found)
    if missing:
        print("not in the dump:", sorted(missing))
    return found


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="download again")
    args = ap.parse_args()
    download(args.force)
    files = extract()
    meta = json.loads((DUMP / "metadata.json").read_text())
    source = {
        "url": URL,
        "dump_timestamp": meta.get("timestamp"),
        "crates_io_commit": meta.get("crates_io_commit"),
        "archive_sha256": sha256(ARCHIVE),
        "archive_bytes": ARCHIVE.stat().st_size,
        "file_bytes": files,
    }
    Path("data/source.json").write_text(json.dumps(source, indent=2) + "\n")
    print(json.dumps(source, indent=2))
