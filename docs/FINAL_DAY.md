# Final-day runbook

Use this when Kaggle releases the remaining 48 test images (about 24 hours before the deadline).
The model is frozen (`configs/best.yaml`, v3). The only work on the final day is to compute features
for the new images, predict, check and submit. **No new experiments on the final day.**

Run every command from the project root with the environment active:

```bash
cd ~/Projects/cap6415-age-estimation
```

```bash
conda activate cap6415
```

## 1. Get the new images

1. On the competition's **Data** tab, download the updated data. (In 2026 the final test set was **not** in the Kaggle download: it was a separate "TEST SET – FAU OneDrive link" on the Data tab, a ZIP with a `test/` folder of 48 JPGs.)
2. Look at where the new images are. If they are in a new folder (for example `images/test/`), copy those
   `.jpg` files into `data/raw/images/validation/`. Do **not** delete or rename the existing 48 images.
3. If the download includes a new `test.csv` or `sample-solution.csv`, compare it with ours before
   replacing anything (it should still list the same 96 image IDs).

Check: this should print **96**.

```bash
python -c "from src.data import *; t=read_csv(TEST_CSV); print(sum((TEST_IMG_DIR/f).exists() for f in t.Image))"
```

## 2. Keep the Mac awake and plugged in

Extraction runs four large networks on about 520 images twice (full image and face crop). Plug in the
charger. `caffeinate -i` stops the Mac sleeping while the command runs.

## 3. Recompute every feature (all images, including the new 48)

```bash
python -m pytest -q
```

Expect: all tests pass.

```bash
caffeinate -i bash scripts/extract_all.sh
```

Expect: it ends with `All embeddings extracted.` and each step prints
`... images=520 (424 train + 96 released test)`. Check `results/face_detection.csv`: the new images
should have faces detected, like the old ones.

## 4. Retrain the frozen model and predict

```bash
python scripts/train_final.py --config configs/best.yaml
```

```bash
python scripts/predict.py --config configs/best.yaml --out submissions/final.csv --require-all
```

```bash
python scripts/validate_submission.py submissions/final.csv
```

Expect: `PASS: ...` and 96 rows. `--require-all` stops with an error if any image is still missing.

## 5. Sanity check against the practice draft

```bash
python scripts/compare_submissions.py submissions/draft_2026-11-30_v3_face.csv submissions/final.csv
```

Expect: `PASS`. The 48 early images should change by well under 0.5 years. The 48 new rows should
contain many different ages, not one repeated placeholder.

## 6. Submit (the author does this, after approving it)

1. Kaggle → **Submit Prediction** → upload `submissions/final.csv`. This uses the day's one submission.
2. On **Submissions**, tick **Select** for this submission so it is the one that counts on the private
   leaderboard. If nothing is selected, Kaggle picks automatically, which may not be this file.
3. Screenshot the public score and the selection, and save it for the README.

## 7. Record it

- Add the public score to README §4.4 and `PROJECT_STATUS.md`.
- Commit the code and docs (never the images or `data/` folder) and push to GitHub.

## If something goes wrong

| Symptom | Likely cause | Fix |
|---|---|---|
| `N test images are missing` | New images not copied into `images/validation/` | Repeat step 1 |
| `face crops missing` | `make_face_crops.py` failed or skipped images | Re-run `bash scripts/extract_all.sh` and read the first error |
| Out of memory during extraction | Batch too large | Lower `--batch-size` in `scripts/extract_all.sh` (for example 4) |
| `compare_submissions` warns about shared images | Wrong model or files | Stop and investigate before submitting |
| Running out of time | — | The practice draft is a valid fallback, but its 48 new rows are placeholders and would score badly |
