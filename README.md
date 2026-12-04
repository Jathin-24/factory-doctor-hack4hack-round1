# Factory Doctor (Hack4Hack ML Challenge · Round 1)

This repository contains a complete solution workflow for the **Hack4Hack “Factory Doctor”** machine learning challenge (Round 1): predict the condition of industrial machines from **1 second of vibration data**.

> **Goal:** For each test machine, predict exactly one of: `healthy`, `imbalance`, `misalignment`, `bearing_fault`, `looseness`.

---

## Table of contents

- [Challenge summary](#challenge-summary)
- [What was done (end-to-end)](#what-was-done-end-to-end)
- [Why this approach](#why-this-approach)
- [How it works (technical walkthrough)](#how-it-works-technical-walkthrough)
  - [Data](#data)
  - [Feature engineering](#feature-engineering)
  - [Modeling and evaluation](#modeling-and-evaluation)
  - [Final submission pipeline](#final-submission-pipeline)
- [Repository layout (what each file/folder is)](#repository-layout-what-each-filefolder-is)
- [Reproducible run (from raw data)](#reproducible-run-from-raw-data)
- [Submission format and validation](#submission-format-and-validation)
- [Results and notes](#results-and-notes)
- [Git / GitHub](#git--github)
- [Environment](#environment)
- [License / notes](#license--notes)

---

## Challenge summary

- **Input:** 1 second of vibration sampled at **2048 Hz** → **2048 readings per machine** (units: **g**).
- **Train:** `train_vibration.npy` (20,000 × 2048, float16) + `train_machines.csv` (labels + metadata), aligned by row index.
- **Test:** `test_vibration.npy` (10,000 × 2048) + `test_machines.csv` (no labels).
- **Bearings:** `bearings.csv` provides fault-frequency “orders” used to compute expected fault frequencies from shaft speed (`rpm/60`).
- **Metric:** **macro-averaged F1** across the 5 classes (every class weighted equally).
- **Important:** ~**1% of training labels are noisy** (look-alike classes). Test labels are treated as clean.

Full rules and details: see [`PROBLEM_STATEMENT.md`](PROBLEM_STATEMENT.md).

---

## What was done (end-to-end)

1. **Explored the dataset**
   - Checked shapes, class balance, and metadata columns.
   - Reviewed the problem statement and physical intuition (order harmonics, envelope/bearing patterns, look-alikes like 50 Hz hum near certain RPMs).

2. **Built feature engineering**
   - Converted raw waveforms into tabular features using time-domain statistics, FFT bands, running-speed order tracking (with tolerances), envelope features (400–1000 Hz band + filter banks), and bearing fault-frequency cues from `bearings.csv`.
   - Added a refined shaft-frequency estimate from the spectrum near 1X and computed additional “refined-order” style features in experiments (`e_*` family), later used in the final blend pipeline.

3. **Trained and evaluated models**
   - Primary model: **LightGBM multiclass** with 5-fold **StratifiedKFold** CV, class balancing, early stopping in experiments.
   - Also tested: ExtraTrees/RandomForest, hierarchical/pairwise/stacking ideas, XGBoost/CatBoost (when installed), label-cleaning experiments, pseudo-labeling experiments, and a small CNN on spectrogram inputs (PyTorch). Tree ensembles on engineered features performed best in practice.

4. **Produced the final submission**
   - Trained a **blended** model (base features + refined features) and applied a small **class multiplier calibration** tuned on OOF behavior.
   - Wrote `submission.csv` in the exact required format and validated it.

5. **Saved artifacts**
   - Baseline and final submissions kept (`submission_baseline.csv`, `submission_final.csv`) for comparison.
   - Intermediate OOF/probability and feature files kept for analysis/reproducibility context.

---

## Why this approach

- The problem statement points directly to: **FFT/order analysis** at `rpm/60`, harmonic/half-order ratios, machine-type/load/sensor context, and **envelope spectra** for bearing faults. Engineered features encode that domain knowledge efficiently.
- On a typical CPU-only laptop workflow, **LightGBM + good features** is fast to iterate and strong on tabular signal features.
- Label noise (~1%) means aggressive relabeling is risky; improvements came mainly from **better features + ensembling + light calibration**, not wholesale label rewriting.
- The metric is **macro-F1**, so class balance/weighting and per-class behavior matter.

---

## How it works (technical walkthrough)

### Data

| File | Description |
|------|-------------|
| `train_vibration.npy` | `(20000, 2048)`, `float16` — 1 s @ 2048 Hz, acceleration in **g** |
| `train_machines.csv` | One row per train sample (same order as `.npy`), includes `label` |
| `test_vibration.npy` | `(10000, 2048)` |
| `test_machines.csv` | Test metadata, no `label` |
| `bearings.csv` | Bearing fault orders (`bpfo_order`, `bpfi_order`, `bsf_order`, `ftf_order`) |
| `sample_submission.csv` | Required output format |

Key metadata columns (as used): `id`, `machine_type`, `rpm`, `load_pct`, `power_kw`, `bearing_model`, `sensor_mount`, `age_years`, `temperature_c`, `label` (train only).

### Feature engineering

Implemented primarily in [`features.py`](features.py):

- **Time domain:** RMS, peak, crest/shape/impulse/clearance, kurtosis/skew, quantiles/range, zero-crossing related stats, asymmetry, squared-signal kurtosis, derivative statistics (`diff_*`, `d2_*`), etc.
- **Spectrum (rFFT):** band energies/ratios, centroid/bandwidth/entropy/flatness/rolloffs, dominant peaks, electrical hum checks (50/100/150 Hz).
- **Order tracking:** features around expected frequencies `o × rpm/60` for orders such as 0.5X–12X (amplitude/SNR-style measures in small windows), ratios to 1X, harmonic/half-order aggregates, power fractions, “sine purity” style features, autocorrelation cues, etc.
- **Refined shaft speed:** estimate a refined frequency near nominal 1X and derive refined-order/bearing/envelope-related features (`e_*`, `shaft_freq_*`) in the extended pipeline.
- **Envelope / bearing:** bandpass 400–1000 Hz, Hilbert envelope stats + envelope spectrum peaks; multi-band filter-bank envelope features; bearing fault frequencies from `bearings.csv` mapped into envelope-domain scores (including harmonic combinations). Filter-bank fault scores across bands (e.g. 200–400, 300–600, 500–800, 700–1023 Hz) are included.
- **Metadata:** one-hot/flags for `machine_type`, `bearing_model`, `sensor_mount` (`motor_base`), numeric fields and simple interactions.

Scripts such as `order_spec.py` and `spec_data.py` build intermediate arrays for experiments (order spectra, spectrogram-like inputs for CNN). The final blended submission uses the **tabular feature sets** described below.

### Modeling and evaluation

- **Main model:** `LGBMClassifier` (multiclass), `StratifiedKFold` CV, `class_weight='balanced'`, early stopping in many experiments.
- **Metrics:** macro-F1 (primary), plus accuracy/confusion analysis for error inspection.
- **Experiments tried (summary):** ExtraTrees/RF, hyperparameter sweeps, hierarchical and pairwise models, stacking/meta learners, label cleaning/relabel heuristics, pseudo-labeling, XGBoost/CatBoost, and a 1D CNN on spectra+metadata. The strongest practical results came from LightGBM on engineered features, with a small ensemble/blend.

### Final submission pipeline

The committed final generator is [`final_submission.py`](final_submission.py). It:

1. Loads:
   - `features_train.pkl`, `features_test.pkl` (base engineered features)
   - `features_train_refined.pkl`, `features_test_refined.pkl` (refined engineered features)
   - `train_machines.csv`, `test_machines.csv`
2. Trains two LightGBM multiclass models (same core hyperparameters, different feature sets and `n_estimators`):
   - Base: `n_estimators=220`
   - Refined: `n_estimators=200`
   Common: `learning_rate=0.03`, `num_leaves=63`, `colsample_bytree=0.8`, `subsample=0.8`, `min_child_samples=20`, `reg_lambda=1.0`, `extra_trees=True`, `class_weight='balanced'`, `random_state=0`
3. Computes probabilities `p_old`, `p_ref` and blends:  
   `p = 0.6 * p_old + 0.4 * p_ref`
4. Applies class multipliers loaded from [`cal_mult.npy`](cal_mult.npy) (per-class scaling tuned from OOF analysis), then `argmax`.
5. Writes [`submission_final.csv`](submission_final.csv) and copies/uses it as [`submission.csv`](submission.csv). Also saves `test_probs_final.npy`.

**Current submitted file:** `submission.csv` (validated).

---

## Repository layout (what each file/folder is)

### Challenge data & reference
| Path | Purpose |
|------|---------|
| `PROBLEM_STATEMENT.md` | Official problem description, rules, scoring, tips |
| `train_machines.csv` | Train metadata + labels |
| `test_machines.csv` | Test metadata |
| `train_vibration.npy` | Train signals |
| `test_vibration.npy` | Test signals |
| `bearings.csv` | Bearing fault order table |
| `sample_submission.csv` | Example submission format |
| `starter_notebook.ipynb` | Provided starter notebook |

### Core code (feature engineering & final pipeline)
| Path | Purpose |
|------|---------|
| `features.py` | Main feature extraction (train/test). Generates tabular feature pickles. |
| `final_submission.py` | **End-to-end final submission generator** (uses base + refined features + calibration). |
| `make_submission.py` | Earlier/simple submission script example (single model on base features). |
| `order_spec.py` | Builds order/envelope-order spectrum arrays (experiments). |
| `spec_data.py` | Builds spectrum tensors for CNN (experiments). |

### Experiment / analysis scripts
| Path | Purpose |
|------|---------|
| `cv.py` | Early 5-fold CV baseline |
| `models.py` | ExtraTrees/RandomForest experiments |
| `tune.py` | Hyperparameter/config sweeps |
| `cv_new.py` | CV on newer feature variants |
| `base_models.py` | Baseline/hierarchical/OvR related experiments |
| `pair_models.py`, `pair_full.py` | Pairwise model experiments |
| `stack.py` | Stacking/meta experiments |
| `clean_test.py`, `clean_holdout.py` | Label noise/cleaning experiments |
| `order_cv.py` | CV using order-spectrum features |
| `boosting_cv.py` | XGBoost/CatBoost experiments |
| `cnn_test.py` | CNN experiment (PyTorch) |
| `pseudo_test.py` | Pseudo-labeling experiments |

### Saved features / intermediates
| Path | Purpose |
|------|---------|
| `features_train.pkl`, `features_test.pkl` | Base tabular features |
| `features_train_refined.pkl`, `features_test_refined.pkl` | Refined tabular features (used in final blend) |
| `train_order.npy`, `test_order.npy`, `train_envorder.npy`, `test_envorder.npy` | Order-spectrum arrays (experiments) |
| `train_spec.npy`, `test_spec.npy` | Spectrum tensors (experiments) |

### OOF / probability artifacts (examples)
Files like `oof_*.npy`, `pairoof_*.npy` store out-of-fold probabilities from various experiments (useful for analysis and ensembling experiments).

### Submissions & calibration
| Path | Purpose |
|------|---------|
| `submission.csv` | **Final submission (use this)** |
| `submission_final.csv` | Output written by `final_submission.py` |
| `submission_baseline.csv` | Earlier baseline for comparison |
| `cal_mult.npy` | Per-class multiplier vector used in final calibration |
| `test_probs_final.npy`, `test_probs_lgbet.npy` | Saved test probability arrays |

### Other
| Path | Purpose |
|------|---------|
| `diag.png` | Diagnostic plot/image from exploration |
| `__pycache__/` | Python bytecode cache |

---

## Reproducible run (from raw data)

> **Recommended Python:** the environment used in development was **Python 3.13** with packages such as `numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm` (see [Environment](#environment)).

### 1) Install dependencies (example)

```bash
pip install numpy pandas scipy scikit-learn lightgbm
```

(Optionally add `xgboost`, `catboost`, `torch` only if you want to rerun those experiment scripts.)

### 2) Generate base features

From the project root:

```bash
python features.py
python features.py test
```

This creates/updates `features_train.pkl` and `features_test.pkl` (depending on current `features.py` behavior).

### 3) Generate refined features (if you need the exact final blend)

The final blend in `final_submission.py` expects:
- `features_train_refined.pkl`
- `features_test_refined.pkl`

In this repo they are already included. If you regenerate features from scratch, you must produce equivalent refined feature files and place them with those names (or edit `final_submission.py`). The refinement logic (shaft-frequency estimation and `e_*` features) is implemented in the extended version of `features.py` used during development.

### 4) Build final submission

```bash
python final_submission.py
```

Outputs:
- `submission_final.csv`
- `test_probs_final.npy`

Then ensure `submission.csv` matches your final choice (the repo’s current `submission.csv` is the final validated file).

### 5) Validate quickly (optional sanity check)

- 10,000 rows
- Columns exactly `id,label`
- All `id`s match `sample_submission.csv` in order
- Labels in `{healthy, imbalance, misalignment, bearing_fault, looseness}`

---

## Submission format and validation

Required format:

```csv
id,label
FX4412093,healthy
FX0938121,bearing_fault
...
```

Rules (from the challenge):
- Labels must be exactly lowercase with underscores as specified.
- Every test `id` must appear once.
- Invalid files can be rejected by the platform checks.

This project’s `submission.csv` was validated for shape, column names, ID alignment with `sample_submission.csv`, and label set.

---

## Results and notes

- **Final submitted file:** `submission.csv`
- **OOF (cross-validation) performance:** experiments showed macro-F1 into the **~0.967–0.969** range with better features/ensembles. The final tuned pipeline (`final_v2.py`) reached **~0.9682 OOF** and produced `submission.csv` (submission_v2 recipe: seed-averaged LightGBM on base+refined features, OOF-tuned blend weight 0.68/0.32 + per-class multiplier calibration).
- **Submission versions:** `submission.csv` (current, v2, 29 label changes vs v1), `submission_baseline_v1.csv` (earlier), `submission_baseline.csv` (first).
- **Main error patterns observed:** confusion among look-alike cases such as `imbalance↔healthy`, `bearing_fault↔healthy`, `misalignment↔healthy`, and some `looseness↔misalignment` (consistent with the problem statement).
- **What helped most:** strong domain-informed features + LightGBM ensembles/blends + small calibration.
- **What helped little:** aggressive label cleaning/relabeling in tested forms; heavy pseudo-labeling; CNN was not better than the best tree solution in quick tests.

> **Important finding — OOF vs Public LB gap:** After extensive experimentation, we found that **aggressive label cleaning inflates OOF but hurts public LB**:
> - Original labels + LightGBM: OOF ~0.968 → Public LB **0.9804** (best, `submission_baseline_v2.csv`)
> - Cleaned labels + LightGBM: OOF 0.98446 → Public LB **0.9800** (`submission_iterative_clean.csv`)
> - The OOF >> LB gap means cleaned-label models **overfit training noise** and don't generalize to the test set.
>
> **Current best submission:** `submission.csv` = `submission_baseline_v2.csv` (public LB **0.9804**, rank unknown).
>
> **What was tried (all documented in repo):**
> | Approach | OOF macro-F1 | Public LB | Notes |
> |----------|-------------|-----------|-------|
> | Original features + LightGBM | ~0.967-0.969 | 0.9804 (best) | `submission_baseline_v2.csv` |
> | XGBoost/CatBoost/LightGBM blend | 0.9686 | Not submitted | `xgb_cat_lgb_ensemble.py` |
> | Order-spectrum features | 0.9678 | Not submitted | `order_spectrum_lgb.py` |
> | Stacked ensemble (val split) | 0.9693 | Not submitted | `stacked_val.py` |
> | 1D ResNet CNN | val 0.956 | Not submitted | `cnn_resnet.py`, `cnn_5fold_ensemble.py` |
> | Iterative label cleaning | 0.98446 | 0.9800 | `iterative_clean_final.py` (overfit) |
>
> **Remaining gap to 0.9899:** ~0.009. The OOF/LB gap suggests we need better **generalization**, not higher OOF. Recommended next steps:
> 1. **Hold-out validation**: Use a 20% held-out split as proxy for public LB when tuning
> 2. **Conservative label cleaning**: Only relabel at very high confidence (>0.99), fewer rows
> 3. **Model diversity**: XGBoost + CatBoost + LightGBM with simple averaging
> 4. **Test-time augmentation**: Small noise/scale variations on test predictions
> 5. **More uploads**: You have 5 uploads/day — use them to probe different blends on the live LB
>
> **Repo includes:** All scripts (`iterative_clean_final.py`, `xgb_cat_lgb_ensemble.py`, `stacked_val.py`, `order_spectrum_lgb.py`, `cnn_resnet.py`, `cnn_5fold_ensemble.py`), cleaned labels (`y_clean_iterative.npy`), and all submission CSVs in `final_submissions/`.

---

## Git / GitHub

If you want to publish this project:

```bash
git init
git add .
git commit -m "Add Factory Doctor Round 1 solution, features pipeline, and final submission"
# Create a repo on GitHub, then:
git remote add origin <YOUR_GITHUB_REPO_URL>
git branch -M main
git push -u origin main
```

> **Tip:** Consider adding a `.gitignore` to exclude very large binaries you don’t want in Git (e.g. `*.npy` if the dataset is hosted elsewhere), unless you intend to version them. This repo currently contains data/feature artifacts as present locally.

---

## Environment

Developed with (example):
- **OS:** Windows
- **Python:** 3.13 (e.g. `C:\Python\Python313\python.exe`)
- **Key packages:** `numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`
- **Optional (experiments):** `xgboost`, `catboost`, `torch` (CPU)

Install example:

```bash
pip install numpy pandas scipy scikit-learn lightgbm
```

---

## License / notes

This repository is for the Hack4Hack challenge workflow. Follow the competition rules in [`PROBLEM_STATEMENT.md`](PROBLEM_STATEMENT.md) (no external labeled data for this task, no sharing labels/predictions between teams, etc.).

If you reuse this code, double-check paths and that feature file versions match the intended pipeline.
