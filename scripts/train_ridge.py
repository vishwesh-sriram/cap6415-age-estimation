"""Model 1: frozen embeddings -> Ridge regression, scored with the fixed 5-fold split.

Ridge regression is linear regression ("age = weighted sum of the embedding numbers +
constant") with a penalty that keeps the weights small. The penalty strength
(alpha) is chosen INSIDE each training fold by RidgeCV, using leave-one-out
cross-validation, so the held-out fold never influences any choice. Scores are
therefore honest.

Usage (from the project root):
  python scripts/train_ridge.py --features clip_l14
  python scripts/train_ridge.py --features clip_l14 dinov2_b14     # concatenate both
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import ROOT, load_folds  # noqa: E402
from src.embeddings import load_cached  # noqa: E402
from src.metrics import rmse  # noqa: E402

AGE_MIN, AGE_MAX = 4, 103  # range observed in the training labels
ALPHAS = np.logspace(-1, 5, 25)


def load_features(names, feature_sets):
    """Stack cached embeddings for the given image names, in order."""
    blocks = []
    for fs in feature_sets:
        cached_names, feats = load_cached(fs)
        idx = {n: i for i, n in enumerate(cached_names)}
        blocks.append(feats[[idx[n] for n in names]])
    return np.concatenate(blocks, axis=1)


def log_result(name, score, notes):
    out = ROOT / "results" / "experiments.csv"
    lines = [ln for ln in out.read_text().splitlines() if not ln.startswith(name + ",")]
    lines.append(f"{name},{score:.4f},{notes}")
    out.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", nargs="+", required=True)
    a = ap.parse_args()

    df = load_folds()
    X = load_features(list(df.Image), a.features)
    y = df.Age.values.astype(float)
    print(f"features={'+'.join(a.features)}  X shape={X.shape}")

    oof = np.zeros(len(y))
    for k in range(5):
        tr, va = (df.fold != k).values, (df.fold == k).values
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))
        model.fit(X[tr], y[tr])
        oof[va] = np.clip(model.predict(X[va]), AGE_MIN, AGE_MAX)
        print(f"  fold {k}: alpha={model[-1].alpha_:.3g}  RMSE={rmse(y[va], oof[va]):.3f}")

    score = rmse(y, oof)
    fold_scores = [rmse(y[(df.fold == k).values], oof[(df.fold == k).values]) for k in range(5)]
    print(f"Out-of-fold RMSE: {score:.3f}  (fold std {np.std(fold_scores):.3f})")

    # Error by age band, to see where the model struggles
    bands = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 110)]
    for lo, hi in bands:
        m = (y >= lo) & (y < hi)
        print(f"  ages {lo:>3}-{hi - 1:<3}: n={m.sum():3d}  RMSE={rmse(y[m], oof[m]):.2f}  mean error={np.mean(oof[m] - y[m]):+.2f}")

    name = "ridge_" + "+".join(a.features)
    np.save(ROOT / "data" / "cache" / f"oof_{name}.npy", oof)
    log_result(name, score, f"StandardScaler+RidgeCV(LOO alpha) on frozen embeddings; clip to [{AGE_MIN},{AGE_MAX}]")


if __name__ == "__main__":
    main()
