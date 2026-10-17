"""Descarga y lectura de los bulk data de Scryfall.

Scryfall pide no hacer scraping carta a carta: los bulk data se regeneran a diario
y contienen todas las cartas en todos los idiomas.
https://scryfall.com/docs/api/bulk-data
"""

import argparse
import gzip
import json
from collections.abc import Iterator
from pathlib import Path

import requests
from tqdm import tqdm

from mtgforge.paths import RAW_DIR

BULK_API = "https://api.scryfall.com/bulk-data"
HEADERS = {"User-Agent": "mtgforge/0.2", "Accept": "application/json"}
BULK_TYPES = ("oracle_cards", "all_cards", "unique_artwork", "art_tags")


def bulk_path(kind: str, raw_dir: Path = RAW_DIR) -> Path:
    return raw_dir / f"{kind}.jsonl.gz"


def download_bulk(kind: str, raw_dir: Path = RAW_DIR, force: bool = False) -> Path:
    dest = bulk_path(kind, raw_dir)
    if dest.exists() and not force:
        print(f"{dest} ya existe (usa --force para volver a descargar)")
        return dest

    meta = requests.get(f"{BULK_API}/{kind}", headers=HEADERS, timeout=30)
    meta.raise_for_status()
    url = meta.json()["jsonl_download_uri"]

    raw_dir.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with requests.get(url, headers=HEADERS, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with (
            open(tmp, "wb") as f,
            tqdm(total=total, unit="B", unit_scale=True, desc=kind) as bar,
        ):
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)
    return dest


def iter_cards(path: Path) -> Iterator[dict]:
    """Itera un fichero .jsonl.gz de Scryfall sin cargarlo entero en memoria."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "kinds", nargs="*", default=["oracle_cards", "all_cards"], choices=BULK_TYPES
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for kind in args.kinds:
        download_bulk(kind, force=args.force)


if __name__ == "__main__":
    main()
