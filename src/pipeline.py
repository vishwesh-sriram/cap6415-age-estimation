"""Final train/predict pipeline. The same functions are used for the mock hold-out test and the real submission."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import yaml

from src.features import build
from src.heads import clip_ages, make_search


def load_config(path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def fit(names, ages, cfg):
    """Fit the configured head on the given training images. Returns (model, chosen_params)."""
    np.random.seed(cfg["seed"])
    X, blocks = build(list(names), cfg["features"], return_blocks=True)
    search = make_search(cfg["head"], X.shape[1], blocks, cfg.get("block_weight", "none"))
    search.fit(X, np.asarray(ages, dtype=float), groups=np.arange(len(ages)))
    params = {k.split("__")[-1]: float(v) for k, v in search.best_params_.items()}
    return search.best_estimator_, params


def predict(model, names, cfg) -> np.ndarray:
    X = build(list(names), cfg["features"])
    return clip_ages(model.predict(X))


def save_model(model, path: Path, info: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    info = dict(info, model_path=str(path.name), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return info


def write_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")
