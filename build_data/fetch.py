"""Fetch the official files at the revisions listed in sources.json."""

import argparse
import json
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = Path(__file__).with_name("sources.json")


def download(job):
    url, path, proxy, overwrite = job
    if path.exists() and not overwrite:
        print(f"cached {path.relative_to(ROOT)}", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": proxy, "https": proxy})
    ) if proxy else urllib.request.build_opener()
    request = urllib.request.Request(url, headers={"User-Agent": "CAM-RAG-data/0.1"})
    partial = path.with_name(path.name + ".part")
    try:
        with opener.open(request, timeout=90) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    print(f"downloaded {path.relative_to(ROOT)} ({path.stat().st_size:,} bytes)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", "ramdocs", "condambigqa", "conditionalqa", "situatedqa", "faitheval"], default="all")
    parser.add_argument("--proxy", help="Explicit HTTP proxy; otherwise use the system proxy settings")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true", help="Download again instead of reusing local files")
    args = parser.parse_args()
    sources = json.loads(SOURCES.read_text(encoding="utf-8"))
    jobs = []
    for dataset, config in sources.items():
        if args.dataset not in ("all", dataset):
            continue
        variants = config["subsets"] if dataset == "faitheval" else {"": {"revision": config["revision"]}}
        for subset, variant in variants.items():
            base = config["base_url"].format(revision=variant["revision"], subset=subset)
            for file in config["files"]:
                jobs.append((base + file, ROOT / "data" / "raw" / dataset / subset / file, args.proxy, args.overwrite))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(download, jobs))


if __name__ == "__main__":
    main()
