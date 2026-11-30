"""Validate a submission CSV before uploading it to Kaggle.

Usage (from the project root):
  python scripts/validate_submission.py submissions/submission.csv
Exit code 0 = PASS, 1 = FAIL (problems are listed).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import SAMPLE_CSV, read_csv  # noqa: E402
from src.validate import check_submission  # noqa: E402


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python scripts/validate_submission.py <submission.csv>")
    path = Path(sys.argv[1])
    sub = pd.read_csv(path, encoding="utf-8-sig")
    problems = check_submission(sub, read_csv(SAMPLE_CSV))
    raw_head = path.read_text().splitlines()[0]
    print(f"file: {path}  rows: {len(sub)}  header line: {raw_head!r}")
    if problems:
        print("FAIL:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print(f"PASS: columns Image,Age; {len(sub)} unique IDs matching the sample in the same order; "
          f"ages {sub.Age.min():.2f}-{sub.Age.max():.2f}, no blanks")


if __name__ == "__main__":
    main()
