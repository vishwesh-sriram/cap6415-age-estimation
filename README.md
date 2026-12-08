# CAP6415 Competition 1: Generative Prompt Age Estimation

**Author:** Vishwesh Sriram (solo) · **Course:** CAP6415 Computer Vision, Fall 2026 · **Platform:** Kaggle (private classroom competition)

Predict the **age written in the text prompt** that an open-source image generator was given when it created each portrait. Note that this is *not* the apparent age: a portrait generated for "51" can look 75. The metric is **RMSE** (root mean squared error, in years; lower is better).

> **Status (2026-12-02):** best 5-fold cross-validation RMSE **4.474** on the saved split (repeated-CV mean **4.580** over 4 splits). Practice public-leaderboard score **5.12** with the final model v3 (5.38 with the earlier v1). The final private-leaderboard score is still pending. See [Results](#results).

---

## 1. Approach in one picture

```mermaid
flowchart LR
    A[Portrait 640x640] --> B[Full image]
    A --> C[YuNet face detector] --> D[Tight face crop 448x448]
    B --> E1[CLIP ViT-L/14]
    B --> E2[SigLIP 2 SO400M]
    B --> E3[DINOv2 ViT-B/14]
    B --> E4[DINOv2 ViT-L/14]
    D --> F1[CLIP ViT-L/14]
    D --> F2[SigLIP 2 SO400M]
    D --> F3[DINOv2 ViT-B/14]
    D --> F4[DINOv2 ViT-L/14]
    E1 --> T1[Age-text similarity<br/>'a photo of a N-year-old person', N=1..110]
    E2 --> T2[Age-text similarity]
    E1 & E2 & E3 & E4 & F1 & F2 & F3 & F4 & T1 & T2 --> S[Standardise and weight<br/>each block equally]
    S --> K[Kernel ridge regression<br/>RBF kernel]
    K --> P[Predicted age, clipped to 4-103]
```

1. **Frozen pretrained models** (never trained by us) turn each image into an *embedding*, a fixed-length list of numbers describing it. Four models run on the **full image** and the same four on a **tight face crop**.
2. Because the images were generated *from text*, the two image-text models (CLIP and SigLIP 2) also score how well each image matches the sentences "a photo of a *N*-year-old person" for N = 1…110. These **age-text similarity** profiles are extra features.
3. The ten feature blocks are standardised and **re-weighted so every block has equal influence**. Otherwise the 2048-number DINOv2-L block would drown out the 110-number age-text block.
4. **Kernel ridge regression** with an RBF kernel (a smooth, non-linear regression) maps the features to an age. Its two hyperparameters are chosen by 5-fold grid search on the training data only.

Total compute on an Apple M4 laptop: about 25 min of embedding extraction (one-off, cached) and about 5 s to train the final regressor.

## 2. Data

| | Count | Notes |
|---|---|---|
| Labelled training images | 424 | `training.csv` (`Image,Age`), all 640×640 RGB JPEG |
| Distinct ages | 26 | 4, 7, 10, …, 97, 103 (13–19 images each, about uniform) |
| Test images | 96 | 48 released so far (public half); 48 more are released about 24 h before the deadline |

Data audit (`scripts/audit_data.py` → `results/data_audit.md`): no corrupt files, no exact or near duplicates (minimum perceptual-hash distance 31/256), no unlabelled files. Every file carries EXIF/XMP metadata, but it has been scrubbed by the organisers (all dates are 2000-01-01, identical layout), and **metadata is never used**. The competition data is **not** included in this repository (licence: "Subject to Competition Rules").

![Age distribution](results/age_distribution.png)

## 3. Validation protocol

* **5-fold stratified cross-validation** (`scripts/make_splits.py`, seed 42, saved to `data/splits/folds.csv`): every image is predicted exactly once by a model that never saw it (an "out-of-fold" prediction). Every age appears in every fold.
* **Nested** selection: hyperparameters and calibration curves are chosen *inside* each training fold, so the held-out fold is used only for scoring.
* **Repeated CV for decisions**: one split can be lucky by about 0.1 RMSE, so every adopt/reject decision was re-checked on 4 different splits (seeds 42, 1, 2, 3; `scripts/repeated_cv.py`) and adopted only if it won on all 4.
* The public leaderboard (48 images) is used as a sanity check only, never for tuning.

### Fine-tuning experiment (documented, not in the final model)
`src/finetune.py` fine-tunes DINOv2 ViT-B/14 end-to-end on the face crops (224 px; LayerNorm + Linear head on [CLS; mean patch]; MSE on the standardised age; AdamW with backbone lr 2e-5 or 4e-5 and head lr 1e-3; warm-up + cosine; mild crop/colour augmentation; fixed 12 or 20 epochs; about 35 s/epoch on the M4). Reproduce with `python scripts/finetune_cv.py --epochs 20 --lr-backbone 4e-5` and `python scripts/blend_oof.py <oof_v3> <oof_ft>`.

## 4. Results

### 4.1 Ablation (what each step contributed)
All rows are real runs. "Saved split" = seed-42 folds; "repeated" = mean over 4 splits.

| # | Model / change | CV RMSE (saved split) | Repeated-CV mean |
|---|---|---|---|
| 0 | Predict the training mean (about 52) | 29.490 | |
| 1 | CLIP zero-shot (no training, text prompts only) | 10.842 | |
| 2 | Ridge on DINOv2-B embeddings | 5.950 | |
| 3 | Ridge on CLIP + DINOv2-B + CLIP age-text | 5.396 | |
| 4 | → kernel ridge instead of ridge | 5.192 | |
| 5 | + DINOv2-L and SigLIP 2 (+ SigLIP 2 age-text): six full-image blocks | 4.792 | 4.849 |
| 6 | + equal block weighting (v2) | 4.725 | 4.772 |
| 7 | + face-crop embeddings from all four models (**v3, current final**) | **4.474** | **4.580** |
| 8 | v3 blended 80/20 with fine-tuned DINOv2-B (20 epochs; experiment, **not adopted**) | 4.395 | |

### 4.2 Things that did **not** help (tested, rejected)
| Idea | Result | Decision |
|---|---|---|
| Mirror-image test-time augmentation | 5.192 → 5.317 | rejected (hurts) |
| Training on mirrored copies too | 5.192 → 5.291 | rejected |
| Snapping predictions to the 26 known ages | worse in every setting (e.g. 4.792 → 4.907) | rejected |
| Isotonic / linear calibration of predictions | helped on only 2 of 4 splits (mean −0.02) | rejected (inconsistent) |
| Averaging kernel ridge + SVR on the same features | 5.192 → 5.201 (errors 0.978 correlated) | rejected |
| Face-crop age-text features | 4.580 → 4.655 | rejected |
| Fine-tuned DINOv2-B alone (12 / 20 epochs) | 5.404 / 5.375 | weaker alone than the frozen-feature model |
| Blend v3 + fine-tuned DINOv2-B (weight 0.8 chosen by nested CV) | 4.474 → 4.395, better on 4/5 folds | **not adopted**: evidence from a single split only; adds non-deterministic GPU training to the final pipeline. v3 kept for simplicity and exact reproducibility |

### 4.3 Error analysis (v3, out-of-fold)
| True age band | RMSE (years) | Mean error |
|---|---|---|
| 0–19 | 2.92 | +0.95 |
| 20–39 | 2.77 | −0.05 |
| 40–59 | 3.55 | +0.71 |
| 60–79 | 5.77 | +1.64 (too old) |
| 80–103 | 5.85 | −2.38 (too young) |

*(Corrected 2026-12-02: an earlier version of this table showed the linearly calibrated variant, which was not adopted. These are the final v3 model's uncalibrated predictions, as reproduced in `notebooks/01_data_and_results.ipynb`.)*

Errors are smallest for children and young adults and roughly double after 60, where the model "shrinks" predictions toward the middle. Visual age cues saturate in old age, and the generator's rendering of "64" vs "72" vs "85" overlaps.

### 4.4 Leaderboard
| Date (IST) | Submission | Public RMSE | Notes |
|---|---|---|---|
| 2026-11-30 | v1 (six full-image blocks, kernel ridge) | **5.38** | practice; 48 placeholder rows for unreleased images, which were evidently not scored |
| 2026-12-02 | v3 (final model: 10 blocks incl. face crops, equal block weights) | **5.12** | practice on the same 48 released images; improvement of 0.26 matches the CV improvement (0.32) |
| 2026-12-08 | **final**: v3 on all 96 test images (`submissions/final.csv`) | **5.12** (10th public) | same public score as expected (the public 48 predictions are unchanged); the private score on the 48 images released on Dec 8 decides the ranking |

## 5. Reproduce

Tested on macOS 26.5 / Apple M4 (24 GB), Python 3.11.18 (native arm64), PyTorch 2.15 with the MPS (Apple GPU) backend. A CUDA GPU or the CPU also works (slower on CPU).

```bash
# 1. environment (conda shown; any Python 3.11 venv works)
conda create -n cap6415 python=3.11 -y      # on Apple silicon with an Intel conda: CONDA_SUBDIR=osx-arm64 conda create ...
conda activate cap6415
pip install -r requirements.txt             # exact versions of everything: requirements-lock.txt

# 2. data: download from the Kaggle competition's Data tab and place it as
#    data/raw/training.csv, data/raw/test.csv, data/raw/sample-solution.csv,
#    data/raw/images/training/*.jpg, data/raw/images/validation/*.jpg

# 3. face detector (MIT licence): see checkpoints/README.md for the download command and SHA-256

# 4. checks and data audit
pytest -q                                   # 13 tests
python scripts/audit_data.py
python scripts/make_splits.py               # recreates data/splits/folds.csv (already committed)

# 5. features (downloads about 6 GB of pretrained weights into ~/.cache on first run)
bash scripts/extract_all.sh

# 6. reproduce the headline CV score (expect 4.474 on the saved split)
python scripts/cv_heads.py --head kernel_ridge --block-weight equal --features \
  clip_l14 dinov2_b14 dinov2_l14 clip_l14_agetext siglip2_so400m siglip2_so400m_agetext \
  dinov2_b14_face clip_l14_face siglip2_so400m_face dinov2_l14_face

# 7. final model -> submission -> validation
python scripts/mock_holdout.py              # end-to-end check on fold 0 (expect 4.382)
python scripts/train_final.py --config configs/best.yaml
python scripts/predict.py --config configs/best.yaml --out submissions/submission.csv --require-all
python scripts/validate_submission.py submissions/submission.csv
# (final day: follow docs/FINAL_DAY.md)
```

**Determinism:** the regression stage is deterministic (same inputs → same numbers; the mock hold-out reproduced CV fold 0 exactly). Embedding extraction on GPU can differ in the last decimal places across hardware; differences of about ±0.01 RMSE are expected. The final model's SHA-256 is recorded in `results/final_model_info.json`. **Verified 2026-12-02:** a fresh clone of this repository reproduced the CV score, the mock hold-out, the model file hash and the submission exactly (`results/reproducibility.md`).

## 6. Repository layout

```
configs/best.yaml          final model configuration (frozen)
src/                       library code
  data.py                  paths and CSV loading (handles the BOM in the Kaggle CSVs)
  metrics.py               RMSE
  embeddings.py            frozen pretrained models -> cached embeddings
  features.py              assemble feature blocks (full image, face crop, age-text)
  heads.py                 ridge / kernel ridge / SVR + equal block weighting
  pipeline.py              final fit / predict
  finetune.py              end-to-end fine-tuning (experiment)
  validate.py              submission CSV checks
scripts/                   runnable steps (each file starts with a usage note)
notebooks/01_data_and_results.ipynb  data analysis, ablation chart, error analysis (run after step 6 of §5)
tests/                     unit tests (metric, splits, validator, block weighting)
results/                   audit report, experiment log, model info, plots
data/splits/folds.csv      the fixed CV split (image IDs and fold numbers only)
submissions/               validated submission files
checkpoints/README.md      how to obtain or recreate weights (no weights committed)
docs/FINAL_DAY.md          step-by-step checklist for the final test-image release
docs/SUBMISSION_CHECKLIST.md  every course deliverable and where its evidence is
PROJECT_STATUS.md          detailed lab notebook of every step and decision
```

## 7. Third-party models, code and licences

Kaggle rule 6c requires open-source licences that allow commercial use. All components comply:

| Component | Use | Licence |
|---|---|---|
| OpenAI CLIP ViT-L/14 (via open_clip) | frozen image and text embeddings | MIT |
| Google SigLIP 2 SO400M/16 @384 (`timm/ViT-SO400M-16-SigLIP2-384`, via open_clip) | frozen image and text embeddings | Apache-2.0 |
| Meta DINOv2 ViT-B/14 and ViT-L/14 (via timm) | frozen embeddings; ViT-B also fine-tuned | Apache-2.0 |
| OpenCV + YuNet face detector | face crops | Apache-2.0 / MIT |
| PyTorch, timm, open_clip, scikit-learn, NumPy, pandas, Pillow | libraries | BSD / Apache-2.0 / MIT |

No external age datasets were used. No hand labelling of test images (Kaggle rule 4b).

## 8. AI-use disclosure

As required by the competition rules ("Any use of AI needs to be disclosed"):
This project was developed with **Claude Code (Anthropic)** as a tutor and coding assistant. Claude Code explained the concepts, proposed experiments, wrote most of the code, ran experiments on the author's machine, and kept the lab notebook (`PROJECT_STATUS.md`). The author directed the work, approved every installation, download and Kaggle submission, ran the submissions personally, and reviewed the results. Commits made with Claude Code carry a `Co-Authored-By: Claude` trailer in the Git history. *(Author: please edit this paragraph so that it accurately describes your own contribution.)*

## 9. Limitations

* Only 424 labelled images; CV scores have a fold-to-fold spread of about ±0.25, and the public leaderboard (48 images) about ±0.4.
* About 25 configurations were compared on the same folds, so the best CV score is mildly optimistic (selection bias). Repeated CV reduces, but does not remove, this.
* Ages 60+ remain hard (RMSE about 5.8).
* One training image has no detectable face; it falls back to the full image.

## 10. References

* A. Radford et al., "Learning Transferable Visual Models From Natural Language Supervision" (CLIP), ICML 2021.
* M. Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision", TMLR 2024.
* M. Tschannen et al., "SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features", 2025.
* W. Wu, H. Peng, S. Yu, "YuNet: A Tiny Millisecond-level Face Detector", Machine Intelligence Research, 2023.
* G. Ilharco et al., OpenCLIP; R. Wightman, PyTorch Image Models (timm); F. Pedregosa et al., scikit-learn, JMLR 2011.
* B. Schölkopf, A. Smola, *Learning with Kernels* (kernel ridge regression), MIT Press, 2002.
