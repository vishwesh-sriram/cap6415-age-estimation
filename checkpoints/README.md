# Checkpoints

Trained model files (`*.joblib`) are **not** stored in Git because they contain features derived from the
competition images, and those images may not be redistributed.

Recreate the final model with:

```bash
bash scripts/extract_all.sh          # pretrained-model embeddings (about 15 min on an Apple M4)
python scripts/train_final.py --config configs/best.yaml
```

`results/final_model_info.json` records the SHA-256 hash of the model file produced on the author's machine.
