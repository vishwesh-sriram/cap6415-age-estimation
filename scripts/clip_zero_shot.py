"""CLIP text-prompt features: compare each image with sentences like "a photo of a 51-year-old person".

Why this fits the task: the images were generated FROM text prompts containing the
age. CLIP was trained to match images with text, so how well an image matches
"a photo of a 51-year-old person" is a direct, task-shaped signal.

Two outputs:
  1. Zero-shot age (no training at all): a softmax-weighted average of candidate ages.
  2. A "similarity profile" feature set (one similarity per candidate age), cached as
     data/cache/emb_clip_l14_agetext.npz so train_ridge.py can use it like any embedding.

Usage (from the project root, after extract_embeddings.py --model clip_l14):
  python scripts/clip_zero_shot.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_folds  # noqa: E402
from src.embeddings import CACHE_DIR, OPENCLIP_MODELS, get_device, load_cached, load_openclip  # noqa: E402
from src.metrics import rmse  # noqa: E402

CANDIDATE_AGES = np.arange(1, 111)  # a generic range, NOT the 26 training values, to avoid baking in labels
TEMPLATES = [
    "a photo of a {}-year-old person.",
    "a portrait photo of a {} year old.",
    "a close-up photo of the face of a {}-year-old.",
    "a {} year old person.",
]


@torch.no_grad()
def text_embeddings(name):
    device = get_device()
    model, _, tok = load_openclip(name, device)
    per_age = []
    for a in CANDIDATE_AGES:
        t = model.encode_text(tok([tpl.format(a) for tpl in TEMPLATES]).to(device)).float()
        t = t / t.norm(dim=-1, keepdim=True)
        m = t.mean(0)  # average over templates ("prompt ensembling")
        per_age.append((m / m.norm()).cpu().numpy())
    return np.stack(per_age)  # (110, 768)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="clip_l14", choices=list(OPENCLIP_MODELS))
    name = ap.parse_args().model
    names, img = load_cached(name)  # already unit-length
    T = text_embeddings(name)
    np.save(CACHE_DIR / f"{name}_age_text.npy", T)  # reused by src/features.py (e.g. for mirrored images)
    sims = img @ T.T  # cosine similarity, shape (n_images, 110)
    np.savez(CACHE_DIR / f"emb_{name}_agetext.npz", names=names, feats=sims.astype(np.float32))

    df = load_folds()
    idx = {n: i for i, n in enumerate(names)}
    S = sims[[idx[n] for n in df.Image]]
    y = df.Age.values
    for temp in [50, 100, 200]:
        p = np.exp(temp * (S - S.max(1, keepdims=True)))
        p /= p.sum(1, keepdims=True)
        zs = p @ CANDIDATE_AGES
        print(f"zero-shot (softmax temperature {temp}): RMSE {rmse(y, zs):.3f}, corr {np.corrcoef(y, zs)[0, 1]:.3f}")
    print(f"saved similarity features: {S.shape[1]} per image")


if __name__ == "__main__":
    main()
