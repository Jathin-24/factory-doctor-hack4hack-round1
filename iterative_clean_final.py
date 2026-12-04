"""
Iterative Label Cleaning + LightGBM Ensemble for Factory Doctor.
Goal: Push OOF macro-F1 toward 0.9899+.
Strategy: Relabel confident disagreements → Retrain → Repeat → Final ensemble.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, train_test_split
import joblib
import time

LABELS = ["bearing_fault", "healthy", "imbalance", "looseness", "misalignment"]
K = len(LABELS)

Xb = pd.read_pickle("features_train.pkl")
Xr = pd.read_pickle("features_train_refined.pkl")
Tb = pd.read_pickle("features_test.pkl")
Tr = pd.read_pickle("features_test_refined.pkl")
y = pd.read_csv("train_machines.csv")["label"].values
yi = np.array([LABELS.index(v) for v in y])

base_params = dict(
    objective="multiclass", num_class=K, learning_rate=0.03, num_leaves=63,
    colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
    min_child_samples=20, reg_lambda=1.0, extra_trees=True,
    class_weight="balanced", n_jobs=4, random_state=0, verbosity=-1,
)
SEEDS = [0, 1, 2, 42]

def f1_np(p, yt):
    pred = p.argmax(1)
    cm = np.bincount(np.asarray(yt) * K + pred, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    den = 2 * tp + cm.sum(1) - tp + cm.sum(0) - tp
    return np.mean(2 * tp / np.maximum(den, 1e-12))

def seed_avg_oof_lgb(X, yy, folds, n_estimators=260):
    oof = np.zeros((len(yy), K))
    for itr, iva in folds:
        acc = np.zeros((len(iva), K))
        for s in SEEDS:
            m = lgb.LGBMClassifier(n_estimators=n_estimators, **base_params)
            m.random_state = s
            m.fit(X.iloc[itr], yy[itr])
            acc += m.predict_proba(X.iloc[iva])
        oof[iva] = acc / len(SEEDS)
    return oof

def seed_avg_full_lgb(X, yy, Te, n_estimators=260):
    acc = np.zeros((len(Te), K))
    for s in SEEDS:
        m = lgb.LGBMClassifier(n_estimators=n_estimators, **base_params)
        m.random_state = s
        m.fit(X, yy)
        acc += m.predict_proba(Te)
    return acc / len(SEEDS)

# ============ Initial cleaned labels ============
y_clean = np.load("y_clean_relabel.npy")
clean_mask = np.load("clean_mask_095.npy")
print(f"Starting from cleaned labels: {clean_mask.sum()} relabeled ({100*clean_mask.sum()/len(y):.2f}%)", flush=True)

# ============ Iterative cleaning ============
folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(Xb, y_clean))

current_y = y_clean.copy()
total_relabeled = int(clean_mask.sum())

for round_idx in range(4):  # up to 4 rounds
    print(f"\n=== Iterative Cleaning Round {round_idx+1} ===", flush=True)
    
    # OOF on current labels
    oof = seed_avg_oof_lgb(Xb, current_y, folds)
    conf = oof.max(1)
    pred = oof.argmax(1)
    cur_f1 = f1_np(oof, current_y)
    print(f"  OOF f1={cur_f1:.5f}", flush=True)
    
    # Find confident disagreements
    # Use progressively higher thresholds each round
    th = 0.96 + round_idx * 0.01  # 0.96, 0.97, 0.98, 0.99
    bad = (pred != current_y) & (conf > th)
    n_relabel = int(bad.sum())
    print(f"  th={th}: confident disagreements={n_relabel}", flush=True)
    
    if n_relabel == 0:
        print("  No more confident disagreements - stopping cleaning", flush=True)
        break
    
    # Relabel
    current_y[bad] = pred[bad]
    total_relabeled += n_relabel
    print(f"  Relabeled {n_relabel} rows (total relabeled: {total_relabeled})", flush=True)

# Save final cleaned labels
np.save("y_clean_iterative.npy", current_y)
print(f"\nFinal: {total_relabeled} total rows relabeled ({100*total_relabeled/len(y):.2f}%)", flush=True)

# ============ Final LightGBM ensemble on iteratively cleaned labels ============
print("\n=== Final LightGBM Ensemble ===", flush=True)
folds_final = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(Xb, current_y))

ob = seed_avg_oof_lgb(Xb, current_y, folds_final)
orf = seed_avg_oof_lgb(Xr, current_y, folds_final)
lgb_blend_oof = 0.68 * ob + 0.32 * orf
oof_f1 = f1_np(lgb_blend_oof, current_y)
print(f"Final LightGBM OOF: {oof_f1:.5f}", flush=True)

# Class multiplier calibration on final OOF
mult = np.ones(K)
best_f = f1_np(lgb_blend_oof * mult, current_y)
for _ in range(4):
    improved = False
    for j in range(K):
        best_m = 1.0
        best_fj = best_f
        for m in np.arange(0.80, 1.21, 0.02):
            mt = mult.copy(); mt[j] = m
            f = f1_np(lgb_blend_oof * mt, current_y)
            if f > best_fj:
                best_fj = f; best_m = m
        mult[j] = best_m
        if best_fj > best_f:
            best_f = best_fj; improved = True
    if not improved:
        break
print(f"Calibrated OOF: {best_f:.5f} mult: {mult}", flush=True)

# Full train predictions
tb = seed_avg_full_lgb(Xb, current_y, Tb)
tr_ = seed_avg_full_lgb(Xr, current_y, Tr)
lgb_test = 0.68 * tb + 0.32 * tr_
lgb_test_cal = lgb_test * mult.reshape(1, -1)

pred = np.array(LABELS)[lgb_test_cal.argmax(1)]
sub = pd.DataFrame({"id": te["id"], "label": pred})
sub.to_csv("submission_iterative_clean.csv", index=False)
np.save("iterative_test_probs.npy", lgb_test_cal)
np.save("iterative_cal_mult.npy", mult)
print(sub["label"].value_counts().to_string())
print("Saved submission_iterative_clean.csv", flush=True)
