"""Build model input matrices from cached embeddings.

Feature set names:
  clip_l14          CLIP image embedding (768)
  dinov2_b14        DINOv2 CLS + mean-patch embedding (1536)
  <model>_agetext  similarity (CLIP or SigLIP) to "a photo of a N-year-old person", N=1..110 (110)
Append _face to any name (e.g. siglip2_so400m_face, siglip2_so400m_face_agetext) for face-crop features.
flip=True returns the same features computed on left-right mirrored images.
"""
import numpy as np

from src.embeddings import CACHE_DIR, load_cached


def _one(name: str, flip: bool):
    if name.endswith("_agetext"):
        base = name[: -len("_agetext")]
        names, img = load_cached(base, hflip=flip)
        model = base[: -len("_face")] if base.endswith("_face") else base  # face crops reuse the model's text embeddings
        T = np.load(CACHE_DIR / f"{model}_age_text.npy")  # written by scripts/clip_zero_shot.py --model <model>
        return names, img @ T.T
    return load_cached(name, hflip=flip)


def build(names, feature_sets, flip: bool = False, return_blocks: bool = False):
    """Return an (n_images, n_features) matrix in the order of `names`
    (plus the list of block widths if return_blocks=True)."""
    blocks = []
    for fs in feature_sets:
        cached_names, feats = _one(fs, flip)
        idx = {n: i for i, n in enumerate(cached_names)}
        missing = [n for n in names if n not in idx]
        if missing:
            raise KeyError(f"{len(missing)} images missing from cache '{fs}' (flip={flip}); re-run extraction")
        blocks.append(feats[[idx[n] for n in names]])
    X = np.concatenate(blocks, axis=1).astype(np.float64)
    return (X, [b.shape[1] for b in blocks]) if return_blocks else X
