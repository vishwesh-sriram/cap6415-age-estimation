"""Checks a submission CSV against the official sample before it is uploaded.

Returns a list of problems; an empty list means the file passed.
"""
import numpy as np
import pandas as pd

from src.heads import AGE_MAX, AGE_MIN


def check_submission(sub: pd.DataFrame, sample: pd.DataFrame) -> list:
    problems = []
    if list(sub.columns) != ["Image", "Age"]:
        problems.append(f"columns must be exactly ['Image', 'Age'], got {list(sub.columns)}")
        return problems
    if len(sub) != len(sample):
        problems.append(f"row count {len(sub)} != sample {len(sample)}")
    if sub.Image.duplicated().any():
        problems.append(f"duplicate image IDs: {sub.Image[sub.Image.duplicated()].tolist()[:5]}")
    missing = set(sample.Image) - set(sub.Image)
    extra = set(sub.Image) - set(sample.Image)
    if missing:
        problems.append(f"{len(missing)} sample IDs missing, e.g. {sorted(missing)[:3]}")
    if extra:
        problems.append(f"{len(extra)} unknown IDs, e.g. {sorted(extra)[:3]}")
    if not missing and not extra and len(sub) == len(sample) and list(sub.Image) != list(sample.Image):
        problems.append("rows are not in the same order as the sample (not required by RMSE, but kept identical)")
    age = pd.to_numeric(sub.Age, errors="coerce")
    if age.isna().any():
        problems.append(f"{int(age.isna().sum())} Age values are blank or not numbers")
    elif not np.isfinite(age).all():
        problems.append("Age contains infinite values")
    elif age.min() < AGE_MIN or age.max() > AGE_MAX:
        problems.append(f"Age outside [{AGE_MIN}, {AGE_MAX}]: min {age.min()}, max {age.max()}")
    return problems
