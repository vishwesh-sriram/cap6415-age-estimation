"""Blend two models' out-of-fold predictions: pred = w * A + (1 - w) * B.

Reports (1) each model alone, (2) a fixed 50/50 average (no fitting at all), and
(3) a nested-CV weight: for each fold, w is chosen on the other 4 folds only and then
applied to the held-out fold, so the reported score is not flattered.
Both files must be out-of-fold predictions on the SAME saved split (data/splits/folds.csv).

Usage (from the project root):
  python scripts/blend_oof.py data/cache/oof_A.npy data/cache/oof_B.npy
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_folds  # noqa: E402
from src.metrics import rmse  # noqa: E402

W_GRID = np.round(np.arange(0, 1.01, 0.05), 2)


def main():
    a_path, b_path = sys.argv[1], sys.argv[2]
    A, B = np.load(a_path), np.load(b_path)
    df = load_folds()
    y, fold = df.Age.values.astype(float), df.fold.values
    print(f"A = {Path(a_path).stem}: {rmse(y, A):.3f}")
    print(f"B = {Path(b_path).stem}: {rmse(y, B):.3f}")
    print(f"error correlation A vs B: {np.corrcoef(A - y, B - y)[0, 1]:.3f}")
    print(f"fixed 50/50 average: {rmse(y, (A + B) / 2):.3f}   per fold "
          f"{[round(rmse(y[fold == k], ((A + B) / 2)[fold == k]), 2) for k in range(5)]}")
    nested = np.zeros(len(y))
    ws = []
    for k in range(5):
        tr = fold != k
        w = min(W_GRID, key=lambda w: rmse(y[tr], w * A[tr] + (1 - w) * B[tr]))
        ws.append(float(w))
        nested[fold == k] = w * A[fold == k] + (1 - w) * B[fold == k]
    print(f"nested-CV weight on A per fold {ws}: {rmse(y, nested):.3f}")


if __name__ == "__main__":
    main()
