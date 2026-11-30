"""5-fold cross-validation of the fine-tuned network (same saved folds as every other model).

Usage (from the project root):
  python scripts/finetune_cv.py --folds 0 --epochs 2           # smoke test: one fold, two epochs
  python scripts/finetune_cv.py --epochs 12                     # full CV (about 30-60 min on an M4)
Writes data/cache/oof_<tag>.npy (out-of-fold predictions) and appends to results/experiments.csv
only when all 5 folds were run.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import ROOT, TRAIN_IMG_DIR, load_folds  # noqa: E402
from src.finetune import train_and_predict  # noqa: E402
from src.heads import clip_ages  # noqa: E402
from src.metrics import rmse  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--source", default="face", choices=["face", "full"])
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr-backbone", type=float, default=2e-5)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    cfg = dict(timm_name="vit_base_patch14_dinov2.lvd142m", img_size=a.img_size, batch_size=a.batch_size,
               epochs=a.epochs, lr_backbone=a.lr_backbone, lr_head=a.lr_head, weight_decay=0.05, seed=a.seed)

    df = load_folds()
    img_dir = ROOT / "data" / "cache" / "faces" if a.source == "face" else TRAIN_IMG_DIR
    paths = np.array([str(img_dir / n) for n in df.Image])
    y = df.Age.values.astype(float)
    tag = f"ft_dinov2b_{a.source}_{a.img_size}_e{a.epochs}" + (f"_lrb{a.lr_backbone:g}" if a.lr_backbone != 2e-5 else "")
    oof = np.full(len(y), np.nan)
    logs = {}
    t0 = time.time()
    for k in a.folds:
        tr, va = (df.fold != k).values, (df.fold == k).values
        print(f"fold {k}: train {tr.sum()}  validate {va.sum()}", flush=True)
        pred, hist, _ = train_and_predict(paths[tr], y[tr], paths[va], cfg, log=lambda m: print(m, flush=True))
        oof[va] = clip_ages(pred)
        logs[k] = hist
        print(f"  fold {k} validation RMSE: {rmse(y[va], oof[va]):.3f}   (elapsed {time.time() - t0:.0f}s)", flush=True)

    done = ~np.isnan(oof)
    print(f"\n{tag}: RMSE on {done.sum()} out-of-fold images = {rmse(y[done], oof[done]):.3f}  total {time.time() - t0:.0f}s")
    (ROOT / "results" / f"{tag}_log.json").write_text(json.dumps({"config": cfg, "folds": logs}, indent=1))
    if done.all():
        np.save(ROOT / "data" / "cache" / f"oof_{tag}.npy", oof)
        out = ROOT / "results" / "experiments.csv"
        lines = [ln for ln in out.read_text().splitlines() if not ln.startswith(tag + ",")]
        lines.append(f"{tag},{rmse(y, oof):.4f},fine-tuned DINOv2-B on {a.source} {a.img_size}px; fixed {a.epochs} epochs; saved split")
        out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
