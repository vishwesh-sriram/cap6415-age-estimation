# Course submission checklist (CAP6415 Competition 1)

Source of the requirements: the course brief (grading: GitHub repository and documentation 10, reproducibility 10,
solution complexity 10, leaderboard 20) and its section 11 checklist. ✅ = done and verified, ⏳ = waiting,
👤 = the author must do it personally.

## 1. What has to be handed in

| Deliverable | Where | Status |
|---|---|---|
| Final Kaggle submission (CSV `Image,Age`, all 96 test images), **selected** as the final entry | Kaggle → Submissions | ⏳ needs the last 48 test images; follow `docs/FINAL_DAY.md` |
| GitHub repository with code and documentation | https://github.com/vishwesh-sriram/cap6415-age-estimation | ✅ created and pushed (private until the competition closes) |
| Professor can open the repository | GitHub → Settings → Collaborators, or make it public after the deadline | 👤 ask how the professor wants access |
| Course-portal submission (repository link and anything else the portal asks for) | course portal | 👤 check the portal's instructions and deadline |

## 2. Repository contents the brief asks for

| Item | File(s) | Status |
|---|---|---|
| README: problem, data, analysis, architecture, preprocessing, training, metric, experiments, reproduction, leaderboard evidence, references | `README.md` | ✅ (§8 AI disclosure: 👤 rewrite in your own words) |
| Exact dependencies | `requirements.txt` (direct), `requirements-lock.txt` (every package) | ✅ |
| Configuration | `configs/best.yaml` (frozen final model v3) | ✅ |
| Source code | `src/` | ✅ |
| Reproduction scripts | `scripts/` (each starts with a usage note) | ✅ |
| Notebook (data analysis, results) | `notebooks/01_data_and_results.ipynb` (saved with outputs) | ✅ |
| Tests | `tests/` (13 tests, all passing) | ✅ |
| Results, scores and graphs | `results/` (`experiments.csv`, `data_audit.md`, `age_distribution.png`, `final_model_info.json`) | ✅ |
| Weight instructions (no weights committed) | `checkpoints/README.md` | ✅ |
| Permitted outputs | `submissions/` (validated CSVs) | ✅ |
| Secrets and restricted data excluded | `.gitignore`; checked every file and every commit before upload | ✅ |
| Leaderboard evidence (screenshots) | `results/leaderboard/` | 👤 add screenshots (see below) |

## 3. Reproducibility

| Item | Evidence | Status |
|---|---|---|
| Package versions, hardware, seeds | README §5, `requirements-lock.txt`, `configs/best.yaml` (seed 42) | ✅ |
| Saved split | `data/splits/folds.csv` | ✅ |
| Final model hash | `results/final_model_info.json` | ✅ |
| Clean rerun from a fresh copy of the GitHub repository | `results/reproducibility.md`: CV 4.474, mock hold-out 4.382, identical model hash and predictions | ✅ 2026-12-02 |

## 4. Complexity and analysis

| Item | Where | Status |
|---|---|---|
| Baseline vs advanced models; ablation table | README §4.1, notebook §3 | ✅ |
| Rejected ideas with evidence | README §4.2 | ✅ |
| Error analysis by age band and worst cases | README §4.3, notebook §4 | ✅ |
| Fine-tuning experiment (documented, not adopted) | README §3, `src/finetune.py`, `scripts/finetune_cv.py` | ✅ |

## 5. Leaderboard evidence: what to screenshot

Save each as a PNG in `results/leaderboard/` and tell Claude so it can be committed:
1. `2026-12-02_submissions.png`: Kaggle → **Submissions** tab showing both practice scores (5.38 and 5.12).
2. `final_submission_selected.png`: after the final upload, the Submissions tab with the final file **selected**.
3. `final_private_leaderboard.png`: the private leaderboard after the competition closes.

Do not include anything showing passwords, tokens or other students' private information.

## 6. Final-day order (summary)

1. Download the last 48 test images → `docs/FINAL_DAY.md` steps 1–5.
2. 👤 Upload `submissions/final.csv` (needs your explicit go-ahead), then **select** it as the final submission.
3. Screenshot (item 2 above), record the score in README §4.4 and `PROJECT_STATUS.md`, commit and push.
4. 👤 Course portal: submit the repository link before the cutoff; make sure the professor can open it.
