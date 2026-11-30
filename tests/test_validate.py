import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.validate import check_submission  # noqa: E402

SAMPLE = pd.DataFrame({"Image": ["a.jpg", "b.jpg", "c.jpg"], "Age": [45, 45, 45]})


def good():
    return pd.DataFrame({"Image": ["a.jpg", "b.jpg", "c.jpg"], "Age": [10.5, 52.0, 90.0]})


def test_good_file_passes():
    assert check_submission(good(), SAMPLE) == []


def test_wrong_column_names():
    bad = good().rename(columns={"Age": "age"})
    assert check_submission(bad, SAMPLE)


def test_missing_row():
    assert any("row count" in p for p in check_submission(good().iloc[:2], SAMPLE))


def test_duplicate_id():
    bad = good()
    bad.loc[2, "Image"] = "a.jpg"
    assert any("duplicate" in p for p in check_submission(bad, SAMPLE))


def test_blank_and_infinite_values():
    bad = good()
    bad.loc[0, "Age"] = np.nan
    assert any("blank" in p for p in check_submission(bad, SAMPLE))
    bad.loc[0, "Age"] = np.inf
    assert any("infinite" in p for p in check_submission(bad, SAMPLE))


def test_out_of_range():
    bad = good()
    bad.loc[0, "Age"] = 150
    assert any("outside" in p for p in check_submission(bad, SAMPLE))
