"""Train the final model on ALL 424 labelled images and save it.

Usage (from the project root):
  python scripts/train_final.py --config configs/best.yaml
Outputs:
  checkpoints/<name>.joblib          trained model (git-ignored)
  results/final_model_info.json      config, chosen hyperparameters, versions, file hash
"""
import argparse
import platform
import sys
import time
from pathlib import Path

import sklearn
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import ROOT, load_train  # noqa: E402
from src.pipeline import fit, load_config, save_model, write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/best.yaml")
    a = ap.parse_args()
    cfg = load_config(ROOT / a.config)

    df = load_train()
    t = time.time()
    model, params = fit(df.Image, df.Age, cfg)
    info = save_model(model, ROOT / "checkpoints" / f"{cfg['name']}.joblib", {
        "config": cfg, "chosen_params": params, "n_train": len(df), "train_seconds": round(time.time() - t, 1),
        "python": platform.python_version(), "machine": platform.machine(),
        "sklearn": sklearn.__version__, "torch": torch.__version__,
    })
    write_json(info, ROOT / "results" / "final_model_info.json")
    print(f"trained {cfg['name']} on {len(df)} images in {info['train_seconds']}s; params {params}")
    print(f"saved checkpoints/{info['model_path']}  sha256={info['sha256'][:16]}...")


if __name__ == "__main__":
    main()
