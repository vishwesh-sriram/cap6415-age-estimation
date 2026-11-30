#!/usr/bin/env bash
# Compute every cached embedding the final model needs. Safe to re-run: it overwrites the cache.
# Run from the project root inside the cap6415 environment:  bash scripts/extract_all.sh
set -euo pipefail
python scripts/extract_embeddings.py --model clip_l14
python scripts/extract_embeddings.py --model dinov2_b14
python scripts/extract_embeddings.py --model dinov2_l14 --batch-size 8
python scripts/extract_embeddings.py --model siglip2_so400m --batch-size 8
python scripts/clip_zero_shot.py --model clip_l14          # also writes CLIP age-text features
python scripts/clip_zero_shot.py --model siglip2_so400m    # also writes SigLIP 2 age-text features
echo "All embeddings extracted."
