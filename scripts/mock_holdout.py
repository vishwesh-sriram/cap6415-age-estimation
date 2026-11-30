"""Mock submission: prove the final pipeline works end-to-end on images with known ages.

Trains with the final pipeline on folds 1-4 only, saves the model to disk, loads it
back, predicts fold 0, writes a CSV in submission format, validates it, and scores it.
The score should match fold 0 of the cross-validation for the same config (same
procedure), which confirms that inference uses identical preprocessing.

Usage (from the project root):  python scripts/mock_holdout.py --config configs/best.yaml
"""
import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import ROOT, load_folds  # noqa: E402
from src.metrics import rmse  # noqa: E402
from src.pipeline import fit, load_config, predict  # noqa: E402
from src.validate import check_submission  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/best.yaml")
    ap.add_argument("--fold", type=int, default=0)
    a = ap.parse_args()
    cfg = load_config(ROOT / a.config)

    df = load_folds()
    tr, ho = df[df.fold != a.fold], df[df.fold == a.fold]
    model, params = fit(tr.Image, tr.Age, cfg)
    path = ROOT / "checkpoints" / f"mock_fold{a.fold}.joblib"
    joblib.dump(model, path)
    model = joblib.load(path)  # use the reloaded copy, exactly like predict.py does

    sub = pd.DataFrame({"Image": ho.Image.values, "Age": predict(model, ho.Image, cfg)})
    out = ROOT / "submissions" / f"mock_fold{a.fold}.csv"
    sub.to_csv(out, index=False)
    sub = pd.read_csv(out)
    problems = check_submission(sub, ho[["Image"]].assign(Age=45).reset_index(drop=True))
    print(f"trained on {len(tr)} images, params {params}; held out fold {a.fold} ({len(ho)} images)")
    print(f"mock CSV {out.relative_to(ROOT)}: {'PASS' if not problems else 'FAIL ' + str(problems)}")
    print(f"mock hold-out RMSE: {rmse(ho.Age, sub.Age):.3f}")


if __name__ == "__main__":
    main()
