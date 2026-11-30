"""Paths and loaders for the competition data. All paths are relative to the project root."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TRAIN_CSV = RAW / "training.csv"
TEST_CSV = RAW / "test.csv"
SAMPLE_CSV = RAW / "sample-solution.csv"
TRAIN_IMG_DIR = RAW / "images" / "training"
TEST_IMG_DIR = RAW / "images" / "validation"  # Kaggle names the released test images "validation"
SPLITS_CSV = ROOT / "data" / "splits" / "folds.csv"


def read_csv(path) -> pd.DataFrame:
    # The Kaggle CSVs start with a hidden byte-order mark (BOM); "utf-8-sig" removes it.
    return pd.read_csv(path, encoding="utf-8-sig")


def load_train() -> pd.DataFrame:
    """Training labels with a 'path' column pointing at each image."""
    df = read_csv(TRAIN_CSV)
    df["path"] = df["Image"].map(lambda f: str(TRAIN_IMG_DIR / f))
    return df


def load_folds() -> pd.DataFrame:
    """Training labels merged with the saved cross-validation fold numbers."""
    df = load_train()
    folds = read_csv(SPLITS_CSV)
    out = df.merge(folds, on="Image", how="left", validate="one_to_one")
    if out["fold"].isna().any():
        raise RuntimeError("Some training images have no fold. Re-run scripts/make_splits.py")
    out["fold"] = out["fold"].astype(int)
    return out
