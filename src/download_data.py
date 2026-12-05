"""Download the five raw CSVs into data/raw (skips the ones already there).

They come from the public copy of the Kaggle dataset "Football Data from Transfermarkt"
(https://www.kaggle.com/datasets/davidcariboo/player-scores), about 60 MB compressed.

    python src/download_data.py
"""
import gzip
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
import config as C  # noqa: E402


def main():
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in C.RAW_TABLES:
        target = C.RAW_DIR / f"{name}.csv"
        if target.exists():
            print(f"{target.name} already there")
            continue
        url = C.RAW_URL.format(name=name)
        print(f"Downloading {url}")
        gz = target.with_suffix(".csv.gz")
        urllib.request.urlretrieve(url, gz)
        with gzip.open(gz, "rb") as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
        gz.unlink()
    print("Raw data ready in", C.RAW_DIR)


if __name__ == "__main__":
    main()
