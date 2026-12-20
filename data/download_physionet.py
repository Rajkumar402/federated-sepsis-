"""Download the public PhysioNet/CinC Challenge 2019 ICU sepsis dataset.

Uses PhysioNet's public open-access S3 HTTPS endpoint (no credentials or AWS CLI
required) to download `training_setA` (20,336 patients) and `training_setB`
(20,000 patients) in parallel, with automatic fallback to PhysioNet's HTTPS
index (`physionet.org/files/challenge-2019/1.0.0/training/`).

Supports `--max-patients` so you can grab a balanced real-data subset from
both hospital systems (A & B) in seconds instead of downloading all 40,336 files.

Examples:
    python data/download_physionet.py --max-patients 3000
    python data/download_physionet.py --sets A B
"""

from __future__ import annotations

import argparse
import re
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DATA_RAW_DIR

S3_BUCKET_URL = "https://physionet-open.s3.amazonaws.com"
PHYSIONET_FILES_URL = "https://physionet.org/files/challenge-2019/1.0.0/training"
USER_AGENT = "sepsis-fed-downloader/1.0"


def _http_get_text(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _list_psv_s3(set_key: str, limit: int | None = None) -> List[Tuple[str, str]]:
    """List (filename, url) pairs from PhysioNet's public S3 bucket XML API."""
    prefix = f"challenge-2019/1.0.0/training/training_set{set_key}/"
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    token: str | None = None
    items: List[Tuple[str, str]] = []

    while True:
        params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        url = f"{S3_BUCKET_URL}/?{urllib.parse.urlencode(params)}"
        xml_text = _http_get_text(url)
        root = ET.fromstring(xml_text)

        for contents in root.findall("s3:Contents", ns):
            key_el = contents.find("s3:Key", ns)
            if key_el is None or not key_el.text or not key_el.text.endswith(".psv"):
                continue
            fname = key_el.text.rsplit("/", 1)[-1]
            items.append((fname, f"{S3_BUCKET_URL}/{key_el.text}"))
            if limit is not None and len(items) >= limit:
                return items

        is_trunc = root.find("s3:IsTruncated", ns)
        next_tok = root.find("s3:NextContinuationToken", ns)
        if is_trunc is not None and is_trunc.text == "true" and next_tok is not None and next_tok.text:
            token = next_tok.text
        else:
            break

    return items


def _list_psv_physionet_html(set_key: str, limit: int | None = None) -> List[Tuple[str, str]]:
    """Fallback listing from PhysioNet's versioned HTTPS directory index."""
    base = f"{PHYSIONET_FILES_URL}/training_set{set_key}"
    html = _http_get_text(f"{base}/")
    fnames = sorted(set(re.findall(r'href="([A-Za-z0-9_.-]+\.psv)"', html)))
    if limit is not None:
        fnames = fnames[:limit]
    return [(fn, f"{base}/{fn}") for fn in fnames]


def _list_set_files(set_key: str, limit: int | None = None) -> List[Tuple[str, str]]:
    try:
        items = _list_psv_s3(set_key, limit=limit)
        if items:
            print(f"[training_set{set_key}] listed {len(items)} files via physionet-open S3")
            return items
    except Exception as exc:
        print(f"[training_set{set_key}] S3 listing failed ({exc}); trying physionet.org HTTPS index...")

    items = _list_psv_physionet_html(set_key, limit=limit)
    if not items:
        raise RuntimeError(
            f"Could not list training_set{set_key} files. Try one of:\n"
            f"  aws s3 sync --no-sign-request s3://physionet-open/challenge-2019/1.0.0/training/ data/raw_physionet/\n"
            f"  wget -r -N -c -np https://physionet.org/files/challenge-2019/1.0.0/training/\n"
            f"  or download manually from https://physionet.org/content/challenge-2019/1.0.0/training/"
        )
    print(f"[training_set{set_key}] listed {len(items)} files via physionet.org HTTPS")
    return items


def _download_one(url: str, dst: Path, timeout: int = 30) -> bool:
    if dst.exists() and dst.stat().st_size > 0:
        return False  # skipped (already downloaded)
    tmp = dst.with_suffix(".psv.part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    tmp.write_bytes(data)
    tmp.replace(dst)
    return True


def download_sets(
    output_dir: Path,
    sets: List[str],
    max_patients: int | None = None,
    workers: int = 16,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    per_set_limit = (
        max(1, (max_patients + len(sets) - 1) // len(sets))
        if (max_patients is not None and max_patients > 0)
        else None
    )

    for key in sets:
        folder_name = f"training_set{key}"
        target_dir = output_dir / folder_name
        target_dir.mkdir(parents=True, exist_ok=True)

        existing = sorted(target_dir.glob("*.psv"))
        if per_set_limit is not None and len(existing) >= per_set_limit:
            print(f"[{folder_name}] already have {len(existing)} .psv files (>= {per_set_limit}), skipping.")
            continue

        items = _list_set_files(key, limit=per_set_limit)
        total = len(items)
        downloaded = 0
        skipped = 0
        failed = 0

        print(f"[{folder_name}] downloading up to {total} files with {workers} threads -> {target_dir}")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {
                ex.submit(_download_one, url, target_dir / fname): fname
                for fname, url in items
            }
            for idx, fut in enumerate(as_completed(futures), start=1):
                try:
                    if fut.result():
                        downloaded += 1
                    else:
                        skipped += 1
                except Exception as exc:
                    failed += 1
                    if failed <= 5:
                        print(f"\n  warning: failed {futures[fut]}: {exc}")
                if idx % 100 == 0 or idx == total:
                    print(
                        f"\r  [{folder_name}] {idx}/{total} done "
                        f"(new={downloaded}, skipped={skipped}, failed={failed})",
                        end="",
                        flush=True,
                    )
        print()
        if downloaded == 0 and skipped == 0:
            raise RuntimeError(f"Failed to download any files for {folder_name}.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download PhysioNet 2019 sepsis dataset.")
    parser.add_argument("--output-dir", type=Path, default=DATA_RAW_DIR)
    parser.add_argument(
        "--sets",
        nargs="+",
        choices=("A", "B"),
        default=["A", "B"],
        help="Which public challenge training sets to download (A and/or B).",
    )
    parser.add_argument(
        "--max-patients",
        type=int,
        default=None,
        help="Download at most N patients total (split evenly across selected sets).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Number of concurrent HTTPS download threads.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    download_sets(
        output_dir=args.output_dir,
        sets=args.sets,
        max_patients=args.max_patients,
        workers=args.workers,
    )
