"""Predict the test set and write a Kaggle submission CSV (columns exactly: Image,Age).

Usage (from the project root, after train_final.py):
  python scripts/predict.py --config configs/best.yaml --out submissions/submission.csv

Rows follow test.csv order. If a test image has not been released yet (its file is
missing from images/validation/), its row gets the training-mean placeholder and a
warning is printed. On the final day, all 96 images must be present (use --require-all).
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import ROOT, TEST_CSV, TEST_IMG_DIR, load_train, read_csv  # noqa: E402
from src.pipeline import load_config, predict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/best.yaml")
    ap.add_argument("--out", default="submissions/submission.csv")
    ap.add_argument("--require-all", action="store_true", help="fail if any test image is missing")
    a = ap.parse_args()
    cfg = load_config(ROOT / a.config)

    test = read_csv(TEST_CSV)
    present = test.Image.map(lambda f: (TEST_IMG_DIR / f).exists()).values
    n_missing = int((~present).sum())
    if n_missing and a.require_all:
        sys.exit(f"ERROR: {n_missing} test images are missing from {TEST_IMG_DIR}. Download the final release first.")

    model = joblib.load(ROOT / "checkpoints" / f"{cfg['name']}.joblib")
    ages = np.full(len(test), np.nan)
    try:
        ages[present] = predict(model, test.Image[present], cfg)
    except KeyError as e:
        sys.exit(f"ERROR: {e}\nNew test images need embeddings first: bash scripts/extract_all.sh")
    fill = float(load_train().Age.mean())
    if n_missing:
        ages[~present] = fill
        print(f"WARNING: {n_missing} of {len(test)} test images not released yet -> placeholder {fill:.2f}")

    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"Image": test.Image, "Age": np.round(ages, 4)}).to_csv(out, index=False)
    print(f"wrote {out.relative_to(ROOT)}: {len(test)} rows ({int(present.sum())} predicted, {n_missing} placeholder)")
    print(f"predicted ages: min {ages[present].min():.1f}, mean {ages[present].mean():.1f}, max {ages[present].max():.1f}")


if __name__ == "__main__":
    main()
