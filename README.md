# Credit Card Fraud Detection Pipeline
### Rethinking GAN-Based Oversampling: Adaptive Cost-Sensitive Learning Alone Suffices for Imbalanced Fraud Detection

This folder contains the full, reproducible code pipeline behind the paper. All results reported in the paper (Tables III–VI, Figures 1–7) were generated directly by these scripts against the real dataset — nothing is hand-edited or simulated.

## Files, in the order they were run

### 1. `fraud_pipeline.py` — Main pipeline
Trains and evaluates all four ablation models:
- **M1** — Baseline LightGBM (`is_unbalance=True`)
- **M2** — CTGAN oversampling + LightGBM
- **M3** — Adaptive cost-harmonized learning (CHL) + LightGBM *(best-performing model)*
- **M4** — Hybrid: CTGAN + CHL + LightGBM

For each model it:
- Trains on an 80/20 stratified train/test split
- Selects the **F2-optimal decision threshold** independently per model (avoids the threshold-mismatch problem common in this literature — see paper Section III-C)
- Produces confusion matrices, ROC curves, PR curves, feature importance plots
- Runs a **McNemar significance test** between model pairs
- Saves all metrics to `results_summary.json` and `results_table.csv`

**Run:**
```bash
python fraud_pipeline.py --data fraud_test.csv --outdir results
```

### 2. `tune_m4_hyperparameter_search.py` — Hyperparameter search
Used once, before the final run, to select the LightGBM hyperparameters (`num_leaves`, `learning_rate`, `n_estimators`, `reg_lambda`) used uniformly across all four models in the paper. Searches CTGAN oversampling ratio and `is_unbalance` on/off jointly with model capacity, evaluated on a validation split carved out of the training data (test set never touched during tuning). This is what surfaced the core finding: cost-sensitive weighting alone (M3) beats the CTGAN-augmented hybrid once hyperparameters are tuned fairly for every model.

**Run:**
```bash
python tune_m4_hyperparameter_search.py
```
(Edit `DATA_PATH` at the top of the file first.)

### 3. `multiseed_validation.py` — Robustness check
Re-runs M1, M3, and M4 across 5 independent train/test splits (seeds 42, 7, 123, 2024, 99) to confirm the M3 finding isn't an artifact of one particular data split. This produced Table VI in the paper. Result: M3 beat M1 in 5/5 seeds and M4 in 4/5 seeds.

**Run:**
```bash
python multiseed_validation.py
```
(Edit `DATA_PATH` at the top of the file first.)

## Requirements

```bash
pip install lightgbm ctgan scikit-learn pandas numpy scipy matplotlib
```

Tested with: `lightgbm==4.7.0`, `ctgan==0.12.1`

## Dataset

`fraud_test.csv` (555,719 rows, 2,145 fraud, 0.386% fraud rate) — not included here due to size; expected columns:
```
trans_date_trans_time, cc_num, merchant, category, amt, first, last, gender,
street, city, state, zip, lat, long, city_pop, job, dob, trans_num,
unix_time, merch_lat, merch_long, is_fraud
```

## Key methodological notes for review

- **Every model's confusion matrix and Precision/Recall/F1/F2 are computed at that model's own F2-optimal threshold**, not a shared default 0.5. This is what fixed an internal inconsistency in an earlier draft where confusion-matrix counts didn't reconcile with the reported metrics.
- **LightGBM hyperparameters are held identical across all four models** (Table II in the paper) so that no model gets an unfair tuning advantage — this is what overturned the original hypothesis that the CTGAN+CHL hybrid (M4) would be strongest.
- **Final headline result:** M3 (cost-sensitive weighting alone) — F2 = 0.9070, AUC-PR = 0.9474 — significantly beats the baseline (McNemar χ² = 21.25, p = 4.0×10⁻⁶) and is statistically indistinguishable from, or better than, the CTGAN hybrid across 5 random seeds.
