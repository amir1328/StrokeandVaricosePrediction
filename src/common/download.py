import argparse
import os
import sys
from pathlib import Path
from typing import Optional

import requests


def download_file(url: str, dest_path: str, chunk_size: int = 1 << 20) -> None:
    Path(dest_path).parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        written = 0
        with open(dest_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    written += len(chunk)
    print(f"Downloaded {written} bytes to {dest_path}")


def main(args: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Download helper for datasets")
    parser.add_argument("--url", type=str, required=True, help="Source URL to download")
    parser.add_argument(
        "--out", type=str, required=True, help="Destination file path for the download"
    )
    ns = parser.parse_args(args=args)
    try:
        download_file(ns.url, ns.out)
    except Exception as e:
        print(f"Download failed: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())


