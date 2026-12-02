# Reproducibility check: clean rerun from a fresh GitHub copy

**Date:** 2026-12-02, 12:18–12:42 IST (24 minutes in total).
**What was done:** the repository was cloned from GitHub (`vishwesh-sriram/cap6415-age-estimation`, commit `fd893c1`)
into an empty folder, so it contained no cached features, no trained model and no submissions. Only the
inputs that are deliberately not in Git were supplied:
- the Kaggle data (`data/raw/`, linked to the original download, read only);
- the YuNet face detector, copied and checked against its SHA-256 from `checkpoints/README.md` (`8f2383e4…`).

Then the README §5 steps were run unchanged: `pytest`, `bash scripts/extract_all.sh`, the v3 `cv_heads.py`
command, `mock_holdout.py`, `train_final.py`, `predict.py`, `validate_submission.py`.

**Hardware and software:** Apple M4 (MPS GPU), macOS 26.5, Python 3.11.18, the `cap6415` environment
(`requirements-lock.txt`). The pretrained weights came from the local download cache (`~/.cache`), so they
were not re-downloaded.

## Results

| Check | Original run | Clean rerun | Match |
|---|---|---|---|
| Unit tests | 13 passed | 13 passed | ✅ |
| Embeddings (CLIP-L, DINOv2-L, SigLIP 2 face, DINOv2-L face) | — | max absolute difference **0.0** | ✅ identical |
| Faces found | 471 of 472 (1 fallback) | 471 of 472 (1 fallback) | ✅ |
| v3 CV RMSE, saved split | 4.474 | **4.474** | ✅ |
| v3 per-fold RMSE | 4.382 / 4.712 / 4.670 / 4.303 / 4.281 | 4.382 / 4.712 / 4.670 / 4.303 / 4.281 | ✅ |
| Mock hold-out (train folds 1–4, predict fold 0) | 4.382 | **4.382** | ✅ |
| Final model file SHA-256 | `a262527133d2f82d…` | `a262527133d2f82d…` | ✅ identical file |
| Submission CSV (48 released test images) | `draft_2026-11-30_v3_face.csv` | `clean_rerun.csv` | ✅ identical (max difference 0.000 years) |

**Conclusion:** on the same machine, the pipeline reproduces bit for bit from a fresh copy of the repository.

**Tolerance on other hardware:** GPU kernels differ between Apple MPS, CUDA and CPU, so embeddings can differ in the
last decimal places on another machine. The regression stage is deterministic. We expect CV RMSE within about
±0.01 of 4.474 on different hardware; this was **not** tested on a second machine.

**Not covered by this check:** a brand-new Python environment built from `requirements.txt`, and re-downloading the
pretrained weights. Both use pinned versions (`requirements-lock.txt`; the weights are the fixed `openai`, `webli`
and `lvd142m` releases named in README §7).
