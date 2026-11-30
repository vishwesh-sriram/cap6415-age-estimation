"""Compute and cache embeddings for all training images and all released test images.

Usage (from the project root):
  python scripts/extract_embeddings.py --model clip_l14
  python scripts/extract_embeddings.py --model dinov2_b14 --hflip   # mirrored copies, for test-time augmentation

Output: data/cache/emb_<model>[_flip].npz (git-ignored; it can be regenerated at any time).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import TEST_CSV, TEST_IMG_DIR, TRAIN_IMG_DIR, load_train, read_csv  # noqa: E402
from src.embeddings import CACHE_DIR, cache_path, extract, get_device  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["clip_l14", "siglip2_so400m", "dinov2_b14", "dinov2_l14"])
    ap.add_argument("--hflip", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args()

    train = load_train()
    test_ids = [f for f in read_csv(TEST_CSV).Image if (TEST_IMG_DIR / f).exists()]
    names = list(train.Image) + test_ids
    paths = [str(TRAIN_IMG_DIR / f) for f in train.Image] + [str(TEST_IMG_DIR / f) for f in test_ids]
    print(f"device={get_device()}  model={a.model}  hflip={a.hflip}  images={len(paths)} "
          f"({len(train)} train + {len(test_ids)} released test)")

    t = time.time()
    feats = extract(a.model, paths, batch_size=a.batch_size, hflip=a.hflip)
    dt = time.time() - t
    if not np.isfinite(feats).all():
        raise RuntimeError("Embeddings contain NaN/inf - check the device or model")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path(a.model, a.hflip), names=np.array(names), feats=feats.astype(np.float32))
    print(f"saved {cache_path(a.model, a.hflip).name}: shape {feats.shape}, {dt:.1f}s ({dt / len(paths) * 1000:.0f} ms/image)")


if __name__ == "__main__":
    main()
