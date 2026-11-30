#!/usr/bin/env bash
# Compute every cached input the final model needs. Safe to re-run: it overwrites the cache.
# Run from the project root inside the cap6415 environment:  bash scripts/extract_all.sh
# On the final day, run it again after the remaining test images are added to data/raw/images/validation/.
set -euo pipefail
# 1) full-image embeddings
python scripts/extract_embeddings.py --model clip_l14
python scripts/extract_embeddings.py --model dinov2_b14
python scripts/extract_embeddings.py --model dinov2_l14 --batch-size 8
python scripts/extract_embeddings.py --model siglip2_so400m --batch-size 8
python scripts/clip_zero_shot.py --model clip_l14          # CLIP age-text features
python scripts/clip_zero_shot.py --model siglip2_so400m    # SigLIP 2 age-text features
# 2) face crops (OpenCV YuNet) and face-crop embeddings
python scripts/make_face_crops.py
python scripts/extract_embeddings.py --model clip_l14 --source face --batch-size 8
python scripts/extract_embeddings.py --model dinov2_b14 --source face --batch-size 8
python scripts/extract_embeddings.py --model dinov2_l14 --source face --batch-size 8
python scripts/extract_embeddings.py --model siglip2_so400m --source face --batch-size 8
echo "All embeddings extracted."
