"""Phase 4: compare regression "heads" and improvement tricks on frozen embeddings.

A "head" is the small model that turns an embedding into an age:
  ridge         straight-line (linear) model
  kernel_ridge  ridge with an RBF kernel, which can bend to fit curved relationships
  svr           support vector regression with an RBF kernel, which ignores errors smaller than epsilon

Options (each can be switched on or off to measure its effect):
  --flip-train  also train on mirrored copies of the training images (doubles the data)
  --tta         test-time augmentation: average the predictions for the image and its mirror
Every run also reports three post-processing variants, all fitted without peeking:
  raw       the head's prediction (clipped to [4, 103])
  lin-cal   + a linear correction  y = a + b*pred, fitted on inner out-of-fold predictions
  iso-cal   + an isotonic (monotone step) correction, fitted the same way
and the same three "snapped" to the nearest age in the training label set.

No-leak design (nested cross-validation): for each outer fold, hyperparameters are
chosen by GridSearchCV on the other 4 folds only (GroupKFold keeps an image and its
mirror together), and the calibration curve is fitted on predictions for those 4 folds
only. The outer fold is touched only for scoring.

Usage (from the project root):
  python scripts/cv_heads.py --head svr --features clip_l14 dinov2_b14 clip_l14_agetext --flip-train --tta
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import ROOT, load_folds  # noqa: E402
from src.features import build  # noqa: E402
from src.metrics import rmse  # noqa: E402

AGE_MIN, AGE_MAX = 4, 103


def make_search(head: str, n_features: int):
    """Pipeline (scale X -> head), with y standardised too, plus its hyperparameter grid."""
    if head == "ridge":
        est, grid = Ridge(), {"alpha": np.logspace(0, 5, 16)}
    elif head == "kernel_ridge":
        est, grid = KernelRidge(kernel="rbf"), {"alpha": [0.003, 0.01, 0.03, 0.1, 0.3],
                                                "gamma": [g / n_features for g in (0.0625, 0.125, 0.25, 0.5, 1)]}
    elif head == "svr":
        est, grid = SVR(kernel="rbf"), {"C": [1, 3, 10, 30], "epsilon": [0.05, 0.1, 0.2],
                                        "gamma": [g / n_features for g in (0.5, 1, 2)]}
    else:
        raise ValueError(head)
    model = TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), est), transformer=StandardScaler())
    grid = {f"regressor__{est.__class__.__name__.lower()}__{k}": v for k, v in grid.items()}
    return GridSearchCV(model, grid, cv=GroupKFold(n_splits=5), scoring="neg_root_mean_squared_error", n_jobs=-1)


def snap(pred, allowed):
    allowed = np.asarray(sorted(allowed))
    return allowed[np.abs(pred[:, None] - allowed[None, :]).argmin(1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True, choices=["ridge", "kernel_ridge", "svr"])
    ap.add_argument("--features", nargs="+", required=True)
    ap.add_argument("--flip-train", action="store_true")
    ap.add_argument("--tta", action="store_true")
    a = ap.parse_args()
    t0 = time.time()

    df = load_folds()
    names = list(df.Image)
    X = build(names, a.features)
    Xf = build(names, a.features, flip=True) if (a.flip_train or a.tta) else None
    y = df.Age.values.astype(float)
    gid = np.arange(len(y))  # group id = image index, so an image and its mirror stay together

    variants = ["raw", "lin-cal", "iso-cal"]
    oof = {v: np.zeros(len(y)) for v in variants}
    params = []
    for k in range(5):
        tr, va = np.where(df.fold != k)[0], np.where(df.fold == k)[0]
        Xtr, ytr, gtr = X[tr], y[tr], gid[tr]
        if a.flip_train:
            Xtr, ytr, gtr = np.vstack([Xtr, Xf[tr]]), np.concatenate([ytr, ytr]), np.concatenate([gtr, gtr])

        search = make_search(a.head, X.shape[1])
        search.fit(Xtr, ytr, groups=gtr)
        params.append({k2.split("__")[-1]: v for k2, v in search.best_params_.items()})
        best = search.best_estimator_

        def predict(model, rows):
            p = model.predict(X[rows])
            if a.tta:
                p = (p + model.predict(Xf[rows])) / 2
            return np.clip(p, AGE_MIN, AGE_MAX)

        pv = predict(best, va)

        # Inner out-of-fold predictions on the 4 training folds, used only to fit the calibration curves
        inner = cross_val_predict(best, Xtr, ytr, groups=gtr, cv=GroupKFold(n_splits=5))
        inner = np.clip(inner[: len(tr)] if not a.flip_train else (inner[: len(tr)] + inner[len(tr):]) / 2, AGE_MIN, AGE_MAX)
        lin = LinearRegression().fit(inner[:, None], y[tr])
        iso = IsotonicRegression(out_of_bounds="clip").fit(inner, y[tr])

        oof["raw"][va] = pv
        oof["lin-cal"][va] = np.clip(lin.predict(pv[:, None]), AGE_MIN, AGE_MAX)
        oof["iso-cal"][va] = iso.predict(pv)
        print(f"  fold {k}: raw {rmse(y[va], pv):.3f}  lin-cal {rmse(y[va], oof['lin-cal'][va]):.3f}  "
              f"iso-cal {rmse(y[va], oof['iso-cal'][va]):.3f}  params {params[-1]}")

    allowed = sorted(set(y))  # the 26 ages seen in training
    tag = f"{a.head}_{'+'.join(a.features)}{'_fliptrain' if a.flip_train else ''}{'_tta' if a.tta else ''}"
    print(f"\n{tag}  ({time.time() - t0:.0f}s)")
    print(f"{'variant':10s} {'RMSE':>7s} {'snapped':>8s}")
    out = ROOT / "results" / "experiments.csv"
    lines = out.read_text().splitlines()
    for v in variants:
        s_raw, s_snap = rmse(y, oof[v]), rmse(y, snap(oof[v], allowed))
        print(f"{v:10s} {s_raw:7.3f} {s_snap:8.3f}")
        name = f"{tag}_{v}"
        lines = [ln for ln in lines if not ln.startswith(name + ",")]
        lines.append(f"{name},{s_raw:.4f},nested 5x5 CV; snapped={s_snap:.4f}")
        np.save(ROOT / "data" / "cache" / f"oof_{name}.npy", oof[v])
    out.write_text("\n".join(lines) + "\n")

    best_v = min(variants, key=lambda v: rmse(y, oof[v]))
    p = oof[best_v]
    print(f"\nerror by age band ({best_v}):")
    for lo, hi in [(0, 20), (20, 40), (40, 60), (60, 80), (80, 110)]:
        m = (y >= lo) & (y < hi)
        print(f"  ages {lo:>3}-{hi - 1:<3}: RMSE {rmse(y[m], p[m]):.2f}  mean error {np.mean(p[m] - y[m]):+.2f}")


if __name__ == "__main__":
    main()
