"""Checks that the saved cross-validation split is complete and leak-free."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import SPLITS_CSV, TRAIN_CSV, load_folds  # noqa: E402

pytestmark = pytest.mark.skipif(not (SPLITS_CSV.exists() and TRAIN_CSV.exists()),
                                reason="needs data/raw and data/splits (run scripts/make_splits.py)")


def test_every_image_in_exactly_one_fold():
    df = load_folds()
    assert df.Image.is_unique
    assert set(df.fold) == {0, 1, 2, 3, 4}


def test_folds_balanced_and_stratified():
    df = load_folds()
    sizes = df.fold.value_counts()
    assert sizes.max() - sizes.min() <= 1
    # every age appears in every fold
    assert (df.groupby("Age").fold.nunique() == 5).all()
