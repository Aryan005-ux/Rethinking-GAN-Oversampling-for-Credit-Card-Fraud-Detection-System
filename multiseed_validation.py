"""
Multi-seed validation: re-runs the M1/M3/M4 comparison across several
random train/test splits, to check whether the "CHL alone is best" finding
is robust or an artifact of one particular split.
"""
import time
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import fbeta_score, precision_score, recall_score, f1_score, average_precision_score
import warnings
warnings.filterwarnings("ignore")

from fraud_pipeline import (
    load_and_engineer, FEATURE_COLS, f2_optimal_threshold,
    compute_chl_weights, train_lgbm, ctgan_oversample, mcnemar_test
)

SEEDS = [42, 7, 123, 2024, 99]
DATA_PATH = "/mnt/user-data/uploads/fraud_test.csv"

df = load_and_engineer(DATA_PATH)
X = df[FEATURE_COLS].copy()
y = df["is_fraud"].copy()

all_results = []

for seed in SEEDS:
    print(f"\n{'='*60}\nSEED = {seed}\n{'='*60}", flush=True)
    t_seed = time.time()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )

    # M1: Baseline
    m1 = train_lgbm(X_train, y_train, is_unbalance=True)
    p1 = m1.predict_proba(X_test)[:, 1]
    t1, _ = f2_optimal_threshold(y_test, p1)
    pred1 = (p1 >= t1).astype(int)
    f2_1 = fbeta_score(y_test, pred1, beta=2)

    # M3: CHL alone
    w = compute_chl_weights(X_train["amt"])
    m3 = train_lgbm(X_train, y_train, sample_weight=w, is_unbalance=False)
    p3 = m3.predict_proba(X_test)[:, 1]
    t3, _ = f2_optimal_threshold(y_test, p3)
    pred3 = (p3 >= t3).astype(int)
    f2_3 = fbeta_score(y_test, pred3, beta=2)

    # M4: Hybrid (CTGAN + CHL) -- the slow one due to CTGAN training
    X_aug, y_aug, _ = ctgan_oversample(X_train, y_train, seed=seed)
    w_aug = compute_chl_weights(X_aug["amt"])
    m4 = train_lgbm(X_aug, y_aug, sample_weight=w_aug, is_unbalance=False)
    p4 = m4.predict_proba(X_test)[:, 1]
    t4, _ = f2_optimal_threshold(y_test, p4)
    pred4 = (p4 >= t4).astype(int)
    f2_4 = fbeta_score(y_test, pred4, beta=2)

    mc_1_3 = mcnemar_test(y_test.values, pred1, pred3)
    mc_1_4 = mcnemar_test(y_test.values, pred1, pred4)
    mc_3_4 = mcnemar_test(y_test.values, pred3, pred4)

    row = {
        "seed": seed,
        "M1_precision": precision_score(y_test, pred1), "M1_recall": recall_score(y_test, pred1),
        "M1_f1": f1_score(y_test, pred1), "M1_f2": f2_1, "M1_aucpr": average_precision_score(y_test, p1),
        "M3_precision": precision_score(y_test, pred3), "M3_recall": recall_score(y_test, pred3),
        "M3_f1": f1_score(y_test, pred3), "M3_f2": f2_3, "M3_aucpr": average_precision_score(y_test, p3),
        "M4_precision": precision_score(y_test, pred4), "M4_recall": recall_score(y_test, pred4),
        "M4_f1": f1_score(y_test, pred4), "M4_f2": f2_4, "M4_aucpr": average_precision_score(y_test, p4),
        "M3_beats_M1": f2_3 > f2_1, "M3_beats_M4": f2_3 > f2_4,
        "mcnemar_p_M1_M3": mc_1_3["p_value"], "mcnemar_p_M1_M4": mc_1_4["p_value"], "mcnemar_p_M3_M4": mc_3_4["p_value"],
    }
    all_results.append(row)
    print(f"M1 F2={f2_1:.4f} | M3 F2={f2_3:.4f} | M4 F2={f2_4:.4f} "
          f"| M3>M1: {row['M3_beats_M1']} (p={mc_1_3['p_value']:.2e}) "
          f"| M3>M4: {row['M3_beats_M4']} (p={mc_3_4['p_value']:.2e}) "
          f"[{time.time()-t_seed:.0f}s]", flush=True)

results_df = pd.DataFrame(all_results)
results_df.to_csv("/home/claude/multiseed_results.csv", index=False)

print("\n" + "="*60)
print("SUMMARY ACROSS SEEDS")
print("="*60)
print(results_df[["seed", "M1_f2", "M3_f2", "M4_f2", "M3_beats_M1", "M3_beats_M4"]].to_string(index=False))
print(f"\nM3 F2 mean={results_df['M3_f2'].mean():.4f} std={results_df['M3_f2'].std():.4f}")
print(f"M1 F2 mean={results_df['M1_f2'].mean():.4f} std={results_df['M1_f2'].std():.4f}")
print(f"M4 F2 mean={results_df['M4_f2'].mean():.4f} std={results_df['M4_f2'].std():.4f}")
print(f"M3 beat M1 in {results_df['M3_beats_M1'].sum()}/{len(SEEDS)} seeds")
print(f"M3 beat M4 in {results_df['M3_beats_M4'].sum()}/{len(SEEDS)} seeds")

with open("/home/claude/multiseed_summary.json", "w") as f:
    json.dump({
        "seeds": SEEDS,
        "M1_f2_mean": float(results_df["M1_f2"].mean()), "M1_f2_std": float(results_df["M1_f2"].std()),
        "M3_f2_mean": float(results_df["M3_f2"].mean()), "M3_f2_std": float(results_df["M3_f2"].std()),
        "M4_f2_mean": float(results_df["M4_f2"].mean()), "M4_f2_std": float(results_df["M4_f2"].std()),
        "M3_beats_M1_count": int(results_df["M3_beats_M1"].sum()),
        "M3_beats_M4_count": int(results_df["M3_beats_M4"].sum()),
        "n_seeds": len(SEEDS),
    }, f, indent=2)
print("\nSaved: multiseed_results.csv, multiseed_summary.json")
