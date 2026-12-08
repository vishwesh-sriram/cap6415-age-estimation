# PROJECT_STATUS — CAP6415 Competition 1: Generative Prompt Age Estimation

_Last updated: 2026-12-08 (final.csv submitted, public 5.12, 10th; repository public; private score pending)_

**Project location:** `~/Projects/cap6415-age-estimation` (outside iCloud). **Environment:** `conda activate cap6415`.

## Confirmed facts (from brief pages 1–7, Kaggle screenshots and the user)
- Solo entrant. User has **joined** the competition. User says **AI assistance is permitted**.
- Task: predict the age written in the image-generation prompt (not necessarily the apparent age). Metric: RMSE, lower is better.
- Submission CSV: header `Image,Age`. The local `sample-solution.csv` matches `test.csv` order exactly (96 rows, every Age = 45 as a placeholder).
- Course marks: documentation 10, reproducibility 10, complexity 10, leaderboard 20. Rank-to-marks conversion is unknown.
- Course deadline stated as 2026-12-08. Exact cutoff time and timezone **not yet verified**.
- Public leaderboard snapshot 2026-11-30: 4.76, 4.85, 4.88, 5.33, 5.72, 6.36, 6.87, 7.70. About 50% public / 50% private.

## Competition Rules tab (screenshot, 2026-11-30)
User has **accepted the rules**. Competition-specific rules:
1. Register only with the Kaggle account tied to the student's FAU email address. → User must confirm their Kaggle account uses their FAU email.
2. Teams of two must notify the instructor; only the captain enters. → Not relevant (solo).
3. **Any use of AI must be disclosed.** → README needs an "AI use disclosure" section describing how Claude Code was used.
Nothing on this page bans pretrained models or external data.

## Kaggle Foundational Rules (read in full from screenshots, sections 1–18)
These override the competition rules if the two conflict. The parts that affect us:
- **No clause bans pretrained models or external data.** There is no "External Data and Tools" section.
- **6c (open source):** any open-source code used in the model must have an OSI-approved licence that allows commercial use (MIT, Apache-2.0, BSD and similar). → Use only such libraries and weights, record each licence in the README, and **avoid "non-commercial" models** (for example InsightFace models).
- **4b:** no hand labelling or human guessing of validation or test images. → We never look at test images to estimate ages; predictions come from the model only.
- **5a:** one Kaggle account only. **5d/6a:** no private sharing of code with other students; public sharing on Kaggle forums is allowed.
- **14a:** the submission must be your own work. Together with the course rule, AI help must be disclosed.
- **3a:** the deadline timezone is the participant's responsibility.
- **7a/18e:** the final ranking uses the **private leaderboard only**. **18a:** which test images are public and which are private is not revealed.

## Data tab (screenshot)
475 files, 28.79 MB = 472 JPGs + 3 CSVs, which is exactly what is in this folder, so **the local copy is complete**. The page calls the training file `train.csv`; the real file is `training.csv`. Licence: "Subject to Competition Rules", so the data must not be put on GitHub.

## Submissions tab (screenshot)
0 submissions so far. "Select up to **1** submission that will count towards your final leaderboard score; if none is selected, Kaggle auto-selects from your best scoring." The daily submission limit is not shown on this page.

## Data audit (read-only, run 2026-11-30 on this Mac)
| Item | Result |
|---|---|
| `training.csv` | 424 rows, columns `Image,Age`, 424 unique IDs, no missing ages |
| `images/training/` | 424 JPGs, each matching one label row exactly |
| Ages | Integers 4–103, **only 26 distinct values**, about 13–19 images each (close to uniform) |
| Age stats | mean 52.14, std 29.52, median 55 |
| `test.csv` | 96 IDs, no overlap with training |
| `images/validation/` | 48 JPGs, all listed in `test.csv`. The other 48 test images are **not present yet** (probably the private half, released later) |
| Image format | All 472 images are 640×640 RGB. None corrupt |
| CSV encoding | Files start with a UTF-8 BOM (code must read them with `encoding="utf-8-sig"`) |
| Visual check (3 images) | Single-person portraits. One image labelled 51 looks much older, which confirms prompt age ≠ apparent age |

Mean-age baseline on the training set itself: RMSE ≈ 29.5 (not a validation score yet).

## Machine
MacBook, Apple M4, 24 GB RAM, macOS 26.5.1, 301 GB free disk. Python 3.11.7 (Anaconda), PyTorch 2.2.2 with Apple-GPU (MPS) support, git 2.50.1, Homebrew. Kaggle CLI is not installed. Internet access to PyPI works.
The Anaconda "base" environment is inconsistent (transformers 5.4 needs torch ≥ 2.4 but torch is 2.2.2), so we will **not** use it for the project. A fresh, separate environment is used instead.

### Workspace (set up 2026-11-30, verified)
- Folder `~/Projects/cap6415-age-estimation` with `data/raw/` (copied from iCloud; `diff`/`cmp` confirmed it is byte-identical), plus `configs/ src/ scripts/ notebooks/ tests/ results/ docs/`.
- **Root cause found:** `/opt/anaconda3` is an **Intel (x86_64) Anaconda** running under Rosetta, so pip could only install the old torch 2.2.2. Fix: created the env with `CONDA_SUBDIR=osx-arm64` so it is **native arm64**.
- Env `cap6415`: Python 3.11.18 (arm64), torch 2.15.0, torchvision 0.29.2, timm 1.0.31, open_clip 4.2.2, scikit-learn 1.9.1, pandas 3.1.1, numpy 2.4.6, Pillow 13.0.0, pytest 9.2.0. Apple GPU (MPS) available = True. Smoke test: 20 matrix multiplies took CPU 0.22 s vs GPU 0.12 s; the training CSV and an image load correctly.
- Exact versions are frozen in `requirements-lock.txt` (54 packages).
Note: this project folder is inside **iCloud Drive**. That is fine for code, but large files (virtual environments, cached models) should not live here.

## Open questions / blockers
1. ~~Pretrained weights~~: RESOLVED. Allowed if OSI-licensed and commercial use is permitted (rule 6c).
2. Submission limits: CONFIRMED from the Submit dialog (2026-11-30 ~15:15 IST): **1 submission per day**, resetting about 00:00 UTC (05:30 IST). The final choice is 1 selected submission. **Keep the final day's slot for the real submission.**
3. Exact deadline time and timezone. **The Mac's clock is set to UTC+05:30 (India Standard Time)**, so the Kaggle deadline (usually shown in UTC) must be converted to local time. When will the remaining 48 test images be released?
4. Is the 26-value age set in training the same set used for the test labels? (This affects whether rounding to allowed values helps; it has to be checked on validation first.)
5. Leaderboard-to-marks conversion (ask the professor if needed).

## Decisions
- Competition 1 only. No work on Competitions 2–4 unless there is a strong reason later.

## Completed
- [x] Read brief, inspected folder, audited data (read-only), detected hardware.
- [x] Read the Competition and Foundational rules, and the Data and Submissions tabs.
- [x] Created the project folder outside iCloud, copied the data, built the native arm64 env and verified it.
- [x] `git init` (branch main) and a `.gitignore` that excludes data/raw, images, weights and secrets. First commit `659c7f0` (2026-11-30) by Vishwesh Sriram <vsriram2025@fau.edu> (repo-level git config). Commits carry a Claude co-author trailer, which also supports AI-use disclosure.
- [x] `src/metrics.py` RMSE with 4 unit tests, plus `tests/test_splits.py` (2 tests). `pytest`: 6 passed.
- [x] `scripts/audit_data.py` → `results/data_audit.md` and `results/age_distribution.png`. Findings: no corrupt files, 0 exact duplicates, 0 near duplicates (dHash ≤10/256; the closest pair is 31). Metadata is scrubbed, identical across files, and never used.
- [x] `scripts/make_splits.py` → `data/splits/folds.csv`: 5-fold StratifiedKFold by age, seed 42, folds of 85/85/85/85/84, every age present in every fold (2–4 images each). No grouping needed (no near duplicates). No separate final hold-out: with 424 images, out-of-fold CV is the main judge of models.

## Next action
- User: confirm the Kaggle account is registered with vsriram2025@fau.edu (competition rule 1).
- User: send the exact deadline from Overview → Timeline.
- **DECISION (user, 2026-11-30): keep v3 as the final model.** The fine-tune blend (CV 4.395) is documented as an experiment but not adopted: the evidence is from 1 split only, and v3 is simpler, fully deterministic, and faster on the final day. `configs/best.yaml` (v3) is now frozen.
- User: edit the README §8 AI-use disclosure in their own words.
- Next: GitHub account + private repository + push (Phase 5); optional v3 practice upload after 05:30 IST; final-day runbook.
- User: confirm the Kaggle account uses the FAU email.
- User (later): find the exact deadline time on the Overview page.

## Submission pipeline (built 2026-11-30)
- `configs/best.yaml` (kr_all6: six feature blocks, kernel ridge, no calibration). `src/pipeline.py` (fit/predict), `src/heads.py` (shared with CV), `src/validate.py`.
- `scripts/extract_all.sh` → `scripts/train_final.py` → `scripts/predict.py` → `scripts/validate_submission.py`. `scripts/mock_holdout.py` is the end-to-end mock.
- **Mock hold-out (train folds 1–4, save, reload, predict fold 0): RMSE 4.779, identical to CV fold 0 → inference preprocessing matches training.** Mock CSV passed validation.
- Final model trained on all 424 images in 3.3 s; params alpha 0.03, gamma 4.37e-5; `checkpoints/kr_all6.joblib` sha256 beacdf41e41306b2… (full hash in `results/final_model_info.json`).
- Draft `submissions/draft_2026-11-30_kr_all6.csv`: 96 rows, 48 predicted (range 6.3–98.9, mean 47.7) + 48 placeholders (52.14) for unreleased images. Validator PASS. `--require-all` correctly refuses while images are missing.
- Unknown: whether Kaggle accepts decimal ages (the sample uses integers); the practice submission will tell us.
- Tests: 12 passed (metric 4, splits 2, validator 6).

## Experiment log (real results only)
| Experiment | 5-fold OOF RMSE | Notes |
|---|---|---|
| baseline_mean | 29.490 | predict the training-fold mean age (about 52) for every image |
| clip_zero_shot (temperature 50) | 10.842 | no training; CLIP similarity to "a photo of a N-year-old person", N = 1..110; correlation 0.959 |
| ridge_clip_l14_agetext | 6.381 | Ridge on 110 CLIP age-text similarities |
| ridge_dinov2_b14 | 5.950 | DINOv2 ViT-B/14 (CLS + mean patch, 1536-d, 518px) |
| ridge_clip_l14 | 5.980 | CLIP ViT-L/14 OpenAI image embedding (768-d) |
| ridge_clip_l14+clip_l14_agetext | 5.957 | |
| ridge_clip_l14+dinov2_b14 | 5.427 | |
| **ridge_clip_l14+dinov2_b14+clip_l14_agetext** | **5.396** | current best; fold std 0.163 |

### Phase 4 ablation (features = clip_l14 + dinov2_b14 + clip_l14_agetext; nested 5×5 CV via `scripts/cv_heads.py`)
| Variant | OOF RMSE | Snapped to 26 ages |
|---|---|---|
| ridge raw | 5.430 | 5.519 |
| ridge + isotonic calibration | 5.344 | 5.553 |
| **kernel ridge (RBF) raw** | **5.192** | 5.306 |
| kernel ridge + isotonic calibration | 5.184 | 5.298 |
| kernel ridge + flip TTA | 5.317 | 5.404 |
| kernel ridge + flip-train + flip TTA | 5.291 | 5.338 |
| SVR (RBF) raw | 5.267 | 5.386 |
| SVR + linear calibration | 5.237 | 5.190 |
| SVR + flip-train + TTA, isotonic | 5.240 | 5.345 |
| average of kernel ridge + SVR | 5.201 | |
| average of kernel ridge + SVR + ridge | 5.219 | |

### Larger backbones (kernel ridge, nested 5×5 CV; downloads approved by the user 2026-11-30)
New models: DINOv2 ViT-L/14 (timm, Apache-2.0, 2048-d, 367 s for 472 images) and SigLIP 2 SO400M/16 @384 (open_clip `ViT-SO400M-16-SigLIP2-384`/webli, Apache-2.0, 1152-d, 2.7 GB download). SigLIP 2 needed the `transformers` + `sentencepiece` tokenizer libraries, which were installed into the env (an initial run failed without them). SigLIP 2 zero-shot: RMSE 10.89, correlation 0.952.
| Features | OOF RMSE (raw) | Snapped |
|---|---|---|
| dinov2_l14 | 5.444 | 5.550 |
| siglip2_so400m_agetext | 5.295 | 5.315 |
| siglip2_so400m | 5.060 | 5.258 |
| clip + dinov2_l14 + clip_agetext | 5.121 | 5.233 |
| siglip2 + siglip2_agetext | 4.977 | 5.123 |
| clip + dinov2_b14 + dinov2_l14 + clip_agetext | 5.075 | 5.216 |
| siglip2 + siglip2_agetext + dinov2_b14 + dinov2_l14 | 4.864 | 5.022 |
| clip + dinov2_b14 + dinov2_l14 + clip_agetext + siglip2 | 4.807 | 4.903 |
| **all six blocks** (clip, dinov2_b14, dinov2_l14, clip_agetext, siglip2, siglip2_agetext) | **4.792** | 4.907 |
| all six + isotonic calibration | 4.708 | 4.835 |
| all six + linear calibration | 4.779 | 4.892 |

Best per-fold (raw): 4.78 / 4.87 / 5.11 / 4.83 / 4.33. By age band: 3.37 / 3.22 / 3.81 / 5.74 / 6.13 (80+ mean error −1.65). Caveat: about 20 configurations have now been compared on the same folds, so the best score is slightly optimistic (selection bias).

### Block weighting (all six blocks, kernel ridge; `--block-weight`)
After standardisation, big blocks (DINOv2-L: 2048 columns) dominated the RBF distance over small ones (age-text: 110). `BlockWeighter` rescales each block. Because single-split differences were within noise, the comparison was **repeated on 4 different 5-fold splits** (seeds 42, 1, 2, 3; `--split-seed`):
| Weighting | seed 42 | seed 1 | seed 2 | seed 3 | **mean** |
|---|---|---|---|---|---|
| none | 4.792 | 4.827 | 4.802 | 4.976 | 4.849 |
| sqrt | 4.734 | 4.750 | 4.757 | 4.904 | 4.786 |
| **equal** | **4.725** | 4.719 | 4.765 | 4.880 | **4.772** |
| equal + isotonic | 4.688 | 4.744 | 4.692 | 4.885 | 4.752 |
Decision: **adopt equal weighting** (better than none on 4/4 splits, about −0.08). Isotonic calibration helps on only 2/4 splits (mean −0.02), so it is **not adopted** (too small and inconsistent). SVR with equal weighting: 4.762 (not better).
Config v2 `kr_all6_bweq`: mock hold-out RMSE 4.504 (= CV fold 0) ✓; final model sha256 07cb82efebabc84c…; new draft `submissions/draft_2026-11-30_kr_all6_bweq.csv` validated (predictions moved by 0.65 years on average vs v1). Not submitted. Tests: 13 passed.

### Face crops (user approved the OpenCV + YuNet install, 2026-11-30)
`opencv-python-headless` 5.1.0 (Apache-2.0) + YuNet `face_detection_yunet_2023mar.onnx` (MIT, sha256 8f2383e4…). `scripts/make_face_crops.py`: face found in 471/472 images (1 falls back to the full image: eva4d3o0.jpg; 4 images have more than one face, and the most confident is used). The first margin of 1.8 gave crops equal to the whole image for 269/472, because the portraits are already close-ups → **tightened to 1.15** (median crop 420 px, resized to 448).
Single blocks, kernel ridge, saved split: full → face
| Model | Full image | Face crop |
|---|---|---|
| DINOv2-B | 5.680 | **4.863** |
| DINOv2-L | 5.444 | 4.903 |
| CLIP L/14 | 5.575 | 5.132 |
| SigLIP 2 | **5.060** | 5.153 |
| CLIP / SigLIP age-text on faces | | 5.453 / 5.457 |
Repeated CV (`scripts/repeated_cv.py`, equal block weighting):
| Setup | Splits 42 / 1 / 2 / 3 | Mean |
|---|---|---|
| A: v2, six full-image blocks | 4.725 / 4.719 / 4.765 / 4.880 | 4.772 |
| B: A + DINOv2-B face | 4.584 / 4.615 / 4.663 / 4.758 | 4.655 |
| C: A + DINOv2-B, CLIP, SigLIP face | 4.503 / 4.541 / 4.699 / 4.714 | 4.614 |
| D: C + face age-text (×2) | 4.532 / 4.587 / 4.745 / 4.755 | 4.655 |
| **E: C + DINOv2-L face (config v3)** | **4.474 / 4.514 / 4.648 / 4.683** | **4.580** |
E beats A and C on 4/4 splits → adopted. Face age-text hurts (D), so it is not used.
v3 by age band: 2.81 / 2.83 / 3.56 / 5.89 / 5.73 (0–19 … 80+); mean errors 60–79 +1.74, 80+ −2.08. **Correction 2026-12-02:** these band numbers were printed by `cv_heads.py` for its best *variant*, which on that run was the linearly calibrated one (4.466, not adopted). The final v3 (uncalibrated, 4.474) gives 2.92 / 2.77 / 3.55 / 5.77 / 5.85, mean errors +0.95 / −0.05 / +0.71 / +1.64 / −2.38. README §4.3 fixed.
Mock hold-out 4.382 = CV fold 0 ✓. Final model `kr_full6_face4_bweq` (alpha 0.03, gamma 0.025), sha256 a262527133d2f82d…. Draft `submissions/draft_2026-11-30_v3_face.csv` validated, not submitted. `scripts/extract_all.sh` now includes the face steps.

### Fine-tuning experiment 1 (2026-11-30; `src/finetune.py`, `scripts/finetune_cv.py`)
DINOv2 ViT-B/14 fine-tuned end-to-end on face crops at 224 px; head = LayerNorm + Dropout(0.1) + Linear on [CLS; mean patch]; MSE on the standardised age; AdamW (backbone lr 2e-5, head 1e-3, weight decay 0.05); 1 warm-up epoch + cosine; batch 16; mild augmentation (RandomResizedCrop 0.85–1, ColorJitter 0.1/0.1/0.05; no flip); **fixed 12 epochs** (no epoch picked on the validation fold). Apple M4 MPS, float32, about 38 s/epoch, 38.6 min for 5 folds.
| | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | OOF |
|---|---|---|---|---|---|---|
| fine-tuned DINOv2-B (face) | 5.183 | 5.763 | 5.478 | 5.425 | 5.145 | **5.404** |
| v3 kernel ridge (saved split) | 4.382 | 4.712 | 4.670 | 4.303 | 4.281 | 4.474 |
| blend 0.85·v3 + 0.15·FT (weight chosen per fold on the other 4: 0.85/0.80/0.85/0.85/0.85) | 4.304 | 4.686 | 4.633 | 4.248 | 4.255 | **4.431** |
| fixed 50/50 blend | 4.41 | 4.90 | 4.78 | 4.45 | 4.42 | 4.598 |
Error correlation v3 vs FT = 0.745 (vs 0.978 between two heads on the same features) → genuinely different mistakes. The blend improves **all 5 folds**, but only by 0.04. The fine-tuned model is better than v3 at ages 60–79 (5.42 vs 5.77) and worse elsewhere. Training RMSE was still about 5.2 years at epoch 12, about the same as validation → **under-trained**, so more epochs or a higher lr may help. Not yet in the final config (a fine-tune on all 424 images plus inference would need to be added to the pipeline).

### Fine-tuning experiment 2: 20 epochs, backbone lr 4e-5 (otherwise identical); 59.6 min with caffeinate
| | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | OOF |
|---|---|---|---|---|---|---|
| FT e20 lr 4e-5 alone | 5.200 | 6.260 | 5.258 | 5.054 | 5.001 | **5.375** |
| blend 0.8·v3 + 0.2·FT (nested weights 0.80/0.75/0.80/0.80/0.80) | 4.237 | 4.743 | 4.551 | 4.186 | 4.190 | **4.395** |
| v3 alone | 4.382 | 4.712 | 4.670 | 4.303 | 4.281 | 4.474 |
Training RMSE at the last epoch ≈ 3.8 years (vs ≈ 5.2 in experiment 1), so the model now fits the training images better; validation alone is about the same (5.375 vs 5.404). Error correlation with v3 = 0.689. The blend beats v3 on 4/5 folds (fold 1 slightly worse), −0.079 overall; it helps ages 40–79 (60–79: 5.77 → 5.44). Averaging FT runs 1 and 2 before blending: 4.406 (no extra gain). Repeated CV was not run (about 1 h per split).

Conclusions from the first Phase 4 table: (1) a non-linear head helps (5.43 → 5.19); (2) **mirroring hurts**; (3) calibration gains (≤0.01) are within fold noise (per-fold std ≈0.2), so the default stays raw; (4) snapping hurts on average; (5) heads are almost interchangeable (error correlation 0.978), so averaging heads gives nothing. Gains must come from features.
Kernel ridge chosen parameters: alpha 0.03–0.1, gamma 0.25/d (inside the grid, not at its edges).

All rows of the Phase 3 table except the zero-shot one use StandardScaler + RidgeCV (alpha chosen by leave-one-out inside each training fold), with predictions clipped to [4, 103]. Embedding time on the M4 GPU: DINOv2 108 s and CLIP 155 s for 472 images.
Error by age band (best model): RMSE 4.4 / 3.6 / 4.8 / 6.6 / 6.6 for 0–19 / 20–39 / 40–59 / 60–79 / 80+; mean errors +1.2 / −0.2 / +0.6 / +2.3 / −3.3.

## Kaggle submissions (real)
| # | Date (IST) | File | Public score | Public rank (at that time) | Notes |
|---|---|---|---|---|---|
| 1 | 2026-11-30 ~15:20 | draft_2026-11-30_kr_all6.csv | **5.38** | 5th of the visible entries | practice; 48 predicted + 48 placeholder rows; not selected as final |
| 2 | 2026-12-02 | draft_2026-11-30_v3_face.csv | **5.12** | not recorded | v3 (frozen final model) on the 48 released images; 48 placeholder rows; not selected as final |
| 3 | 2026-12-08 evening | final.csv (iCloud copy FINAL_submission_v3_all96.csv) | **5.12** | 10th (reported by the author) | **final submission**: v3 on all 96 test images; public score unchanged as expected; private score pending |

What submission 1 tells us:
- Kaggle **accepts decimal ages** (the file had 4 decimals).
- The placeholder rows (error RMS about 29.5) **are evidently not in the public score**: even a few of them would push the RMSE far above 5.38. So the public leaderboard is (essentially) the 48 released images, and the **private leaderboard = the 48 unreleased images**. The released 48 tell us nothing about the private score beyond being a second sample.
- Public 5.38 vs CV 4.79: with only 48 images, the public RMSE has a standard error of roughly 0.4, and the CV best is also optimistic after about 20 comparisons. So the gap is consistent with noise plus selection bias. **Model choices stay CV-driven, not leaderboard-driven.**

What submission 2 tells us (reported by the author):
- v3 improved the public score from 5.38 to **5.12** (-0.26) on the same 48 images. CV predicted an improvement too (saved split 4.792 -> 4.474, -0.32), so the leaderboard agrees with CV in direction and roughly in size.
- The public score is still above CV (5.12 vs 4.47). As before, 48 images give a standard error of about 0.4, so this gap is within noise. No model change is made because of it; v3 stays frozen.

Every CV score is also appended by the scripts to `results/experiments.csv`.

## 2026-12-02: Phase 6 preparation
- Re-validated `submissions/draft_2026-11-30_v3_face.csv` (PASS: 96 rows, ages 4.89-98.59). It has real predictions for the 48 released test images; the other 48 rows are the training-mean placeholder (52.14). The author uploaded it on 2026-12-02: public **5.12**. A copy was placed in the iCloud folder for easy upload.
- Wrote `docs/FINAL_DAY.md` (step-by-step checklist for when the last 48 test images are released) and `scripts/compare_submissions.py` (checks that the 48 early images keep almost the same predictions and that the new rows are real predictions). Tested: the image-count command prints 48 today; all 13 unit tests pass.
- GitHub: account **vishwesh-sriram** created (FAU email) after an earlier temporary signup block. Signed in with `gh auth login --web`; the token is in the macOS Keychain. `~/.config` on this Mac is owned by root, so `gh` keeps its settings in `~/.gh-config` (`export GH_CONFIG_DIR` added to `~/.zshrc`; backup `~/.zshrc.backup-2026-12-02`). Git uses `gh` as its credential helper for this repository only.
- Repository: https://github.com/vishwesh-sriram/cap6415-age-estimation, **private**, branch `main`, 16 commits pushed and verified (remote head = local head a03acd2). Checked before upload: no images, weights, secrets or Kaggle data in any commit. Plan: keep private until the competition closes (it contains test predictions), invite the professor if required, then make it public after Dec 8.
- Still needed from the author: exact deadline from Overview → Timeline; confirm the Kaggle account uses the FAU email; rewrite README §8 (AI-use disclosure) in their own words.

## 2026-12-02: Course deliverables prepared
- Read the course brief again for the required deliverables; wrote `docs/SUBMISSION_CHECKLIST.md` (each requirement, its evidence, who does it).
- Added `notebooks/01_data_and_results.ipynb` (saved with outputs): data overview, face detection, ablation chart, v3 out-of-fold scatter, error by age band, 10 worst predictions, leaderboard history. Installed nbformat 5.11.1, nbclient 0.11.0, ipykernel 7.4.0 (author approved); `requirements.txt` and `requirements-lock.txt` updated.
- **Clean rerun** from a fresh GitHub clone (commit fd893c1): 13 tests pass; embeddings identical (max difference 0.0); CV 4.474 with identical per-fold scores; mock hold-out 4.382; model SHA-256 identical (a262527133d2f82d…); submission CSV identical. 24 minutes on the M4. Report: `results/reproducibility.md`.
- Created `results/leaderboard/` for screenshots, and an iCloud folder "Course submission" (GitHub link, checklist, practice CSV clearly named NOT_FINAL, screenshots folder, source-code ZIP).
- Still the author's: leaderboard screenshots; course-portal instructions and exact deadline; professor access; README §8 in own words; final Kaggle submission when the last 48 images are released.

## 2026-12-08: Final day
- Kaggle Overview (screenshot ~17:15 IST): competition closes in "17 hours" (about 10:00-10:30 IST on Dec 9; exact minute not verified). Evaluation: RMSE. Overview text: up to 4 public submissions, private scored once; test images released 24 h before the deadline.
- The Kaggle data download of Dec 8 was byte-identical to the Nov 30 data (still 48 test images). The final test set was on the Data tab as "TEST SET - FAU OneDrive link"; the author downloaded `GenerativePromptAgeEstimation-testset.zip` (48 JPGs in `test/`).
- Checks before use: exactly the 48 test IDs that were missing; no overlap with the released 48 or with training names; all 640x640 RGB and readable. Copied into `data/raw/images/validation/` (now 96/96). Old features backed up to `data/cache/pre_final_backup/`.
- `bash scripts/extract_all.sh` on 520 images (about 24 min; log `results/final_extract_2026-12-08.log`). Face found in all 48 new images (min score 0.68). Embeddings of the 472 earlier images unchanged (max difference 3e-7).
- CV re-check 4.474 (unchanged). `train_final.py`: same model file (SHA-256 a262527133d2f82d…). `predict.py --require-all`: 96 predicted, 0 placeholder. `validate_submission.py`: PASS. `compare_submissions.py` vs the 5.12 draft: the 48 earlier images identical (max difference 0.000), 48 new rows with 48 distinct values (7.5-96.7, mean 49.3): PASS.
- Public leaderboard snapshot (author's download, 11:51 UTC): 31 teams, best 4.34; the author's 5.12 is about 10th-11th.
- `submissions/final.csv` copied to iCloud "Course submission/kaggle/FINAL_submission_v3_all96.csv". Uploaded by the author on 2026-12-08: public **5.12**, 10th. Selection as the final submission to be confirmed with a screenshot.
- 2026-12-08 evening: the TA asked by email for the GitHub link (cc Dr. Adzic) and for the repository to be **public**. Before switching, the repository was scanned again: no passwords, tokens, Kaggle images or personal data (the author's FAU email appears in commit metadata). The author chose to make it public immediately, accepting that `submissions/final.csv` is visible while Kaggle is still open (~14 h left). Visibility changed to **PUBLIC**; an anonymous request returns HTTP 200.
