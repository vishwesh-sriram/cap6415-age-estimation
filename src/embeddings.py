"""Turn images into embeddings (fixed-length lists of numbers) with frozen pretrained models.

"Frozen" means the pretrained model is used as-is and never trained. Each image goes
in, and a vector describing it comes out. Those vectors are cached on disk, so the
slow part runs only once.

Models (licences checked against Kaggle rule 6c, which requires OSI licences that allow commercial use):
  clip_l14        OpenAI CLIP ViT-L/14 via open_clip             (MIT)         -> 768 numbers
  siglip2_so400m  Google SigLIP 2 SO400M/16 @384 via open_clip   (Apache-2.0)  -> 1152 numbers
  dinov2_b14      Meta DINOv2 ViT-B/14 via timm                  (Apache-2.0)  -> 1536 numbers (CLS + mean patch)
  dinov2_l14      Meta DINOv2 ViT-L/14 via timm                  (Apache-2.0)  -> 2048 numbers (CLS + mean patch)
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data import ROOT

CACHE_DIR = ROOT / "data" / "cache"


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")  # Apple GPU
    if torch.cuda.is_available():
        return torch.device("cuda")  # NVIDIA GPU (e.g. Kaggle)
    return torch.device("cpu")


# Image-text models from open_clip: name -> (architecture, pretrained tag)
OPENCLIP_MODELS = {
    "clip_l14": ("ViT-L-14", "openai"),                         # OpenAI CLIP, MIT
    "siglip2_so400m": ("ViT-SO400M-16-SigLIP2-384", "webli"),   # Google SigLIP 2, Apache-2.0
}
# Self-supervised image models from timm: name -> timm model id
DINO_MODELS = {
    "dinov2_b14": "vit_base_patch14_dinov2.lvd142m",   # Meta DINOv2 ViT-B/14, Apache-2.0
    "dinov2_l14": "vit_large_patch14_dinov2.lvd142m",  # Meta DINOv2 ViT-L/14, Apache-2.0
}


def load_openclip(name: str, device):
    import open_clip
    arch, tag = OPENCLIP_MODELS[name]
    model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=tag)
    return model.to(device).eval(), preprocess, open_clip.get_tokenizer(arch)


def load_model(name: str, device):
    """Return (model, preprocess, embed_fn). embed_fn maps an image batch tensor to features."""
    if name in OPENCLIP_MODELS:
        model, preprocess, _ = load_openclip(name, device)

        def embed(x):
            f = model.encode_image(x)
            return f / f.norm(dim=-1, keepdim=True)  # unit length, the standard for CLIP-style models
        return model, preprocess, embed

    if name in DINO_MODELS:
        import timm
        model = timm.create_model(DINO_MODELS[name], pretrained=True, num_classes=0)
        model = model.to(device).eval()
        cfg = timm.data.resolve_data_config({}, model=model)
        preprocess = timm.data.create_transform(**cfg)

        def embed(x):
            tok = model.forward_features(x)                    # (batch, 1 + reg + patches, 768)
            cls = tok[:, 0]
            patches = tok[:, model.num_prefix_tokens:].mean(1)  # average over image patches
            return torch.cat([cls, patches], dim=1)
        return model, preprocess, embed

    raise ValueError(f"Unknown model name: {name}")


@torch.no_grad()
def extract(name: str, paths, batch_size: int = 16, hflip: bool = False) -> np.ndarray:
    """Embed every image path. If hflip=True, mirror images left-right first."""
    device = get_device()
    model, preprocess, embed = load_model(name, device)
    out = []
    for i in range(0, len(paths), batch_size):
        imgs = []
        for p in paths[i:i + batch_size]:
            im = Image.open(p).convert("RGB")
            if hflip:
                im = im.transpose(Image.FLIP_LEFT_RIGHT)
            imgs.append(preprocess(im))
        x = torch.stack(imgs).to(device)
        out.append(embed(x).float().cpu().numpy())
    return np.concatenate(out)


def cache_path(name: str, hflip: bool = False) -> Path:
    return CACHE_DIR / f"emb_{name}{'_flip' if hflip else ''}.npz"


def load_cached(name: str, hflip: bool = False):
    """Return (image_names, features) from the cache file."""
    z = np.load(cache_path(name, hflip), allow_pickle=False)
    return z["names"], z["feats"]
