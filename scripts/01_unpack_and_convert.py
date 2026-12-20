"""Unpack Kaggle zip (if needed) and convert CSVs to parquet."""

from __future__ import annotations

import zipfile
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
ZIP_PATH = RAW / "nfl-big-data-bowl-2027.zip"

CSV_FILES = [
    "players.csv",
    "combine_results.csv",
    "combine_tracking.csv",
    "player_career_successes.csv",
    "player_play.csv",
    "games.csv",
    "game_tracking_2023.csv",
    "game_tracking_2024.csv",
    "game_tracking_2025.csv",
]


def unpack() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    missing = [name for name in CSV_FILES if not (RAW / name).exists()]
    if not missing:
        print("All CSVs already present.")
        return
    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"Missing {ZIP_PATH} and CSVs: {missing}")
    print(f"Unpacking {ZIP_PATH} ...")
    with zipfile.ZipFile(ZIP_PATH) as zf:
        zf.extractall(RAW)
    # Kaggle sometimes nests files under the competition folder.
    nested = RAW / "nfl-big-data-bowl-2027"
    if nested.is_dir():
        for p in nested.iterdir():
            target = RAW / p.name
            if not target.exists():
                p.replace(target)
    still_missing = [name for name in CSV_FILES if not (RAW / name).exists()]
    if still_missing:
        raise FileNotFoundError(f"After unpack, missing: {still_missing}")
    print("Unpack complete.")


def convert() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for name in CSV_FILES:
        src = RAW / name
        dst = PROCESSED / name.replace(".csv", ".parquet")
        if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
            print(f"skip {dst.name}")
            continue
        print(f"convert {name} -> {dst.name}")
        lf = pl.scan_csv(
            src,
            infer_schema_length=10_000,
            ignore_errors=True,
            null_values=["NA", "NaN", "nan", ""],
        )
        lf.sink_parquet(dst, compression="zstd")
        print(f"  wrote {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    unpack()
    convert()
