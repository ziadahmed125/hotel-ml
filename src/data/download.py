"""Downloads H2.csv from the mirror given in the project specification."""
from pathlib import Path
from urllib.request import urlretrieve

from src.config import ROOT


def download_h2(url: str, raw_path: str, force: bool = False) -> Path:
    dest = ROOT / raw_path
    if dest.exists() and not force:
        print(f"Already downloaded: {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}")
    urlretrieve(url, dest)
    print(f"Saved to {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest
