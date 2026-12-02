"""Sanity check for the final day: compare two submission CSVs row by row.

The 48 test images released early appear in both the practice draft and the final file.
Their predictions should be almost identical (re-extraction on the GPU can change the
last decimals), so a large difference means something went wrong (wrong images, wrong
model, rows shuffled). Rows that were placeholders in the old file are reported separately.

Usage (from the project root):
  python scripts/compare_submissions.py submissions/draft_2026-11-30_v3_face.csv submissions/final.csv
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import read_csv  # noqa: E402

TOLERANCE = 0.5  # years; anything bigger on a shared image is suspicious


def main():
    old, new = read_csv(sys.argv[1]), read_csv(sys.argv[2])
    if list(old.Image) != list(new.Image):
        sys.exit("FAIL: the two files do not list the same images in the same order")
    placeholder = old.Age.round(4).duplicated(keep=False).values  # the train-mean filler repeats
    shared = ~placeholder
    diff = np.abs(old.Age.values - new.Age.values)
    print(f"images with real predictions in both files: {shared.sum()}")
    print(f"  max |difference| = {diff[shared].max():.3f} years, mean = {diff[shared].mean():.3f}")
    print(f"previously placeholder rows: {placeholder.sum()} "
          f"(new predictions range {new.Age[placeholder].min():.1f}-{new.Age[placeholder].max():.1f}, "
          f"{new.Age[placeholder].round(4).nunique()} distinct values)")
    if diff[shared].max() > TOLERANCE:
        sys.exit(f"WARNING: a shared image changed by more than {TOLERANCE} years - investigate before submitting")
    if new.Age[placeholder].round(4).nunique() < placeholder.sum() // 2:
        sys.exit("WARNING: many new rows share one value - are the new test images really present?")
    print("PASS: shared predictions agree and the new rows look like real predictions")


if __name__ == "__main__":
    main()
