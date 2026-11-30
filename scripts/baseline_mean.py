"""Baseline 0: always predict the average training age.

For each fold: compute the mean age of the other 4 folds, predict that one number
for every image in the held-out fold, then score all out-of-fold predictions.
Any real model must beat this number, otherwise it has learned nothing.

Run from the project root:  python scripts/baseline_mean.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import ROOT, load_folds  # noqa: E402
from src.metrics import rmse  # noqa: E402


def main():
    df = load_folds()
    oof = np.zeros(len(df))
    for k in sorted(df.fold.unique()):
        tr, va = df.fold != k, df.fold == k
        oof[va.values] = df.loc[tr, "Age"].mean()
        print(f"fold {k}: predict {df.loc[tr, 'Age'].mean():.2f} -> RMSE {rmse(df.loc[va, 'Age'], oof[va.values]):.3f}")
    score = rmse(df.Age, oof)
    print(f"Out-of-fold RMSE (mean baseline): {score:.3f}")
    out = ROOT / "results" / "experiments.csv"
    if not out.exists():
        out.write_text("experiment,cv_rmse,notes\n")
    lines = out.read_text().splitlines()
    lines = [line for line in lines if not line.startswith("baseline_mean,")]
    lines.append(f"baseline_mean,{score:.4f},predict train-fold mean age; 5-fold stratified seed 42")
    out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
