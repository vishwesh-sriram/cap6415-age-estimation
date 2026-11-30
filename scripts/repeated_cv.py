"""Repeated cross-validation: run scripts/cv_heads.py on 4 different 5-fold splits and average.

One split can be lucky or unlucky by about 0.1 RMSE, so every adopt/reject decision
is made on the mean over splits, together with how many splits the change won.

Usage (from the project root; any cv_heads.py options after --):
  python scripts/repeated_cv.py -- --head kernel_ridge --block-weight equal --features clip_l14 siglip2_so400m
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [None, 1, 2, 3]  # None = the saved split (seed 42)


def main():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    scores = []
    for seed in SEEDS:
        cmd = [sys.executable, str(ROOT / "scripts" / "cv_heads.py"), *args]
        if seed is not None:
            cmd += ["--split-seed", str(seed)]
        out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        if out.returncode != 0:
            sys.exit(out.stderr[-2000:])
        raw = float(re.search(r"^raw\s+([\d.]+)", out.stdout, re.M).group(1))
        scores.append(raw)
        print(f"  split {'42' if seed is None else seed}: raw RMSE {raw:.3f}", flush=True)
    print(f"MEAN over {len(scores)} splits: {sum(scores) / len(scores):.3f}   scores {[round(s, 3) for s in scores]}")


if __name__ == "__main__":
    main()
