"""Fine-tuning: retrain a pretrained network end-to-end to output an age.

Difference from the frozen-feature models: there the pretrained network never
changes and only a small regression head is fitted. Here every weight of the network
is nudged slightly (a small learning rate) so its internal features adapt to *prompt
age*, while the newly added head learns faster (a larger learning rate).

Model:  DINOv2 ViT-B/14 (timm, Apache-2.0) at 224x224 -> [CLS ; mean patch] (1536)
        -> LayerNorm -> Linear -> 1 number (standardised age)
Loss:   mean squared error on the standardised age (age - mean) / std
Optim:  AdamW, backbone lr 2e-5, head lr 1e-3, weight decay 0.05,
        1 warm-up epoch, then cosine decay; fixed number of epochs (no peeking at
        the validation fold to pick an epoch, so the CV score stays honest)
Shapes: images (batch, 3, 224, 224) -> tokens (batch, 1 + 256 patches, 768) -> (batch, 1536) -> (batch,)
"""
import math
import random
import time

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from src.embeddings import get_device

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet normalisation used by DINOv2


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class AgeImages(Dataset):
    def __init__(self, paths, ages, train: bool, size: int):
        self.paths, self.ages = list(paths), np.asarray(ages, dtype=np.float32)
        if train:  # mild augmentation: small zoom/shift and lighting change; no mirroring (it hurt earlier)
            self.tf = T.Compose([T.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
                                 T.ColorJitter(0.1, 0.1, 0.05), T.ToTensor(), T.Normalize(MEAN, STD)])
        else:
            self.tf = T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.ages[i]


class AgeRegressor(nn.Module):
    def __init__(self, timm_name: str, size: int):
        super().__init__()
        self.backbone = timm.create_model(timm_name, pretrained=True, num_classes=0, img_size=size)
        d = self.backbone.num_features
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Dropout(0.1), nn.Linear(2 * d, 1))

    def forward(self, x):
        tok = self.backbone.forward_features(x)
        feat = torch.cat([tok[:, 0], tok[:, self.backbone.num_prefix_tokens:].mean(1)], dim=1)
        return self.head(feat).squeeze(1)


def train_and_predict(train_paths, train_ages, eval_paths, cfg, log=print):
    """Train on (train_paths, train_ages); return predicted ages for eval_paths and a per-epoch log."""
    seed_everything(cfg["seed"])
    device = get_device()
    mu, sd = float(np.mean(train_ages)), float(np.std(train_ages))
    y_std = (np.asarray(train_ages, dtype=np.float32) - mu) / sd

    tr = DataLoader(AgeImages(train_paths, y_std, True, cfg["img_size"]), batch_size=cfg["batch_size"],
                    shuffle=True, num_workers=0, drop_last=True)
    ev = DataLoader(AgeImages(eval_paths, np.zeros(len(eval_paths)), False, cfg["img_size"]),
                    batch_size=32, shuffle=False, num_workers=0)

    model = AgeRegressor(cfg["timm_name"], cfg["img_size"]).to(device)
    opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": cfg["lr_backbone"]},
                             {"params": model.head.parameters(), "lr": cfg["lr_head"]}],
                            weight_decay=cfg["weight_decay"])
    steps = cfg["epochs"] * len(tr)
    warm = len(tr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    loss_fn = nn.MSELoss()

    history = []
    for ep in range(cfg["epochs"]):
        model.train()
        t, total = time.time(), 0.0
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(y)
        train_rmse_years = math.sqrt(total / (len(tr) * cfg["batch_size"])) * sd
        history.append({"epoch": ep + 1, "train_rmse_years": round(train_rmse_years, 3), "seconds": round(time.time() - t, 1)})
        log(f"    epoch {ep + 1}/{cfg['epochs']}: train RMSE {train_rmse_years:.2f} years ({time.time() - t:.0f}s)")

    model.eval()
    preds = []
    with torch.no_grad():
        for x, _ in ev:
            preds.append(model(x.to(device)).float().cpu().numpy())
    return np.concatenate(preds) * sd + mu, history, model
