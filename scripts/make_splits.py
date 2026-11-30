"""Create the fixed 5-fold cross-validation split used by EVERY experiment.

Why cross-validation: with only 424 labelled images, a single 20% hold-out
(about 85 images) gives a noisy score. Instead the data is cut into 5 equal parts
("folds"); each model is trained 5 times, each time scored on the one fold it did
not see. Every image is predicted exactly once by a model that never trained on it
(an "out-of-fold" prediction).

Stratified by age: each fold gets about the same number of images of every age.
No grouping is needed: the audit found no duplicate or near-duplicate images.

Output: data/splits/folds.csv with columns Image,fold (image IDs only, no labels).
Run from the project root:  python scripts/make_splits.py
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import SPLITS_CSV, load_train  # noqa: E402

SEED = 42
N_FOLDS = 5


def main():
    df = load_train()
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    df["fold"] = -1
    for k, (_, val_idx) in enumerate(skf.split(df, df["Age"])):
        df.loc[val_idx, "fold"] = k
    assert (df["fold"] >= 0).all()
    SPLITS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df[["Image", "fold"]].sort_values("Image").to_csv(SPLITS_CSV, index=False)

    print(f"Saved {SPLITS_CSV.relative_to(SPLITS_CSV.parents[2])} (seed={SEED}, folds={N_FOLDS})")
    print("Images per fold:", df.fold.value_counts().sort_index().to_dict())
    print("Mean age per fold:", df.groupby("fold").Age.mean().round(1).to_dict())
    per = pd.crosstab(df.Age, df.fold)
    print(f"Images of each age per fold: min {per.values.min()}, max {per.values.max()}")


if __name__ == "__main__":
    main()
