"""Inspect or partially download the Lightning Pose CRIM13 dataset from figshare.

The dataset is a single ~4.8 GB zip (figshare article 24993384, file 44031672).
figshare redirects to a short-lived (10 s) signed URL that supports HTTP range
requests, so this script reads the zip's central directory remotely and
extracts only the members it needs, without downloading the whole archive.

Usage:
    python crim13_download.py list                 # print members and sizes
    python crim13_download.py sample OUT_DIR [--split ood] [--n-frames 50] [--video]
    python crim13_download.py full OUT_DIR         # download whole zip (4.8 GB)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import random
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

DOWNLOAD_URL = "https://ndownloader.figshare.com/files/44031672"
ZIP_MD5 = "bdd3afa69c7a387e22070af03bd1ea6f"
BLOCK = 1 << 20  # 1 MiB read granularity
USER_AGENT = "crim13-download/0.1"


def _get(start: int, end: int) -> bytes:
    """GET bytes [start, end] inclusive; re-resolves the signed URL each call."""
    req = urllib.request.Request(DOWNLOAD_URL, headers={"Range": f"bytes={start}-{end}", "User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        if resp.status != 206:
            raise RuntimeError(f"Server ignored range request (HTTP {resp.status})")
        return resp.read()


def _total_size() -> int:
    req = urllib.request.Request(DOWNLOAD_URL, headers={"Range": "bytes=0-0", "User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return int(resp.headers["Content-Range"].rsplit("/", 1)[1])


class RemoteFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests, with a block cache."""

    def __init__(self) -> None:
        self.size = _total_size()
        self.pos = 0
        self._cache: dict[int, bytes] = {}
        self.bytes_fetched = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def _block(self, idx: int) -> bytes:
        if idx not in self._cache:
            start = idx * BLOCK
            end = min(start + BLOCK, self.size) - 1
            self._cache[idx] = _get(start, end)
            self.bytes_fetched += end - start + 1
            if len(self._cache) > 64:  # bound memory
                self._cache.pop(next(iter(self._cache)))
        return self._cache[idx]

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        out = bytearray()
        while n > 0:
            idx, off = divmod(self.pos, BLOCK)
            chunk = self._block(idx)[off : off + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def cmd_list(_args) -> None:
    rf = RemoteFile()
    with zipfile.ZipFile(rf) as zf:
        infos = zf.infolist()
        for info in infos:
            print(f"{info.file_size:>14,d}  {info.filename}")
        print(
            f"\n{len(infos)} members, {_human(sum(i.file_size for i in infos))} uncompressed, archive {_human(rf.size)}"
        )
    print(f"fetched {_human(rf.bytes_fetched)} to read the index", file=sys.stderr)


def _safe_target(out_dir: Path, member: str) -> Path:
    """Reject absolute paths and '..' so a member can't escape out_dir."""
    parts = PurePosixPath(member).parts
    if PurePosixPath(member).is_absolute() or ".." in parts:
        raise ValueError(f"Unsafe path in archive: {member}")
    return out_dir.joinpath(*parts)


def _extract(zf: zipfile.ZipFile, member: str, out_dir: Path) -> None:
    target = _safe_target(out_dir, member)
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with zf.open(member) as src, open(target, "wb") as dst:
        shutil.copyfileobj(src, dst)


def cmd_sample(args) -> None:
    """Download the label CSVs of one split plus N of their labeled frames."""
    out_dir = Path(args.out_dir)
    split = {"ood": "OOD", "ind": "InD"}[args.split]
    root = PurePosixPath("crim13")
    labels = str(root / f"labels_{split}.csv")
    rf = RemoteFile()
    with zipfile.ZipFile(rf) as zf:
        names = set(zf.namelist())
        _extract(zf, labels, out_dir)
        print(f"labels: {labels}")

        # Lightning Pose / DLC-style CSV: 3 header rows (scorer, bodyparts,
        # coords); the first column is the image path relative to crim13/.
        # Only labeled frames are fetched, not the +/-2 context frames.
        with open(_safe_target(out_dir, labels), newline="") as f:
            rows = list(csv.reader(f))[3:]
        frames = [str(root / row[0]) for row in rows]
        unknown = [fr for fr in frames if fr not in names]
        if unknown:
            sys.exit(f"{len(unknown)} label paths not in archive, e.g. {unknown[0]}")
        random.Random(args.seed).shuffle(frames)
        picked = frames[: args.n_frames]
        for i, name in enumerate(picked, 1):
            _extract(zf, name, out_dir)
            print(f"[{i}/{len(picked)}] {name}")

        # One unlabeled video of the same split, for the fps measurement.
        if args.video:
            video = sorted(n for n in names if n.startswith(f"crim13/videos_{split}/") and n.endswith(".mp4"))[0]
            _extract(zf, video, out_dir)
            print(f"video: {video}")
    print(f"done: {len(picked)} frames, fetched {_human(rf.bytes_fetched)} -> {out_dir}")


def cmd_full(args) -> None:
    out = Path(args.out_dir) / "crim13.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    md5 = hashlib.md5()
    req = urllib.request.Request(DOWNLOAD_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp, open(out, "wb") as dst:
        while chunk := resp.read(BLOCK):
            dst.write(chunk)
            md5.update(chunk)
    if md5.hexdigest() != ZIP_MD5:
        sys.exit(f"MD5 mismatch for {out}: {md5.hexdigest()} != {ZIP_MD5}")
    print(f"saved and verified {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(func=cmd_list)
    s = sub.add_parser("sample")
    s.add_argument("out_dir")
    s.add_argument("--split", choices=["ood", "ind"], default="ood")
    s.add_argument("--n-frames", type=int, default=50)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--video", action="store_true", help="also fetch one ~17 MB video")
    s.set_defaults(func=cmd_sample)
    f = sub.add_parser("full")
    f.add_argument("out_dir")
    f.set_defaults(func=cmd_full)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
