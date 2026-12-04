"""Generate submission from iteratively cleaned labels (training already done)."""
import numpy as np
import pandas as pd
import lightgbm as lgb

LABELS = ["bearing_fault", "healthy", "imbalance", "looseness", "misalignment"]
K = len(LABELS)

Xb = pd.read_pickle("features_train.pkl")
Xr = pd.read_pickle("features_train_refined.pkl")
Tb = pd.read_pickle("features_test.pkl")
Tr = pd.read_pickle("features_test_refined.pkl")
y = pd.read_csv("train_machines.csv")["label"].values
yi = np.array([LABELS.index(v) for v in y])
te = pd.read_csv("test_machines.csv")

# Load iteratively cleaned labels
y_clean = np.load("y_clean_iterative.npy")
print(f"Loaded iteratively cleaned labels")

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

def seed_avg_full_lgb(X, yy, Te, n_estimators=260):
    acc = np.zeros((len(Te), K))
    for s in SEEDS:
        m = lgb.LGBMClassifier(n_estimators=n_estimators, **base_params)
        m.random_state = s
        m.fit(X, yy)
        acc += m.predict_proba(Te)
    return acc / len(SEEDS)

# Full train predictions
tb = seed_avg_full_lgb(Xb, y_clean, Tb)
tr_ = seed_avg_full_lgb(Xr, y_clean, Tr)
lgb_test = 0.68 * tb + 0.32 * tr_

# Apply calibration (from the run: mult=[1,1,1,1,1], so no change)
mult = np.ones(K)
lgb_test_cal = lgb_test * mult.reshape(1, -1)

pred = np.array(LABELS)[lgb_test_cal.argmax(1)]
sub = pd.DataFrame({"id": te["id"], "label": pred})
sub.to_csv("submission_iterative_clean.csv", index=False)
np.save("iterative_test_probs.npy", lgb_test_cal)
np.save("iterative_cal_mult.npy", mult)
print(sub["label"].value_counts().to_string())
print("Saved submission_iterative_clean.csv")

# Validate
sam = pd.read_csv("sample_submission.csv")
print(f"\nValidation: shape={sub.shape}, cols={list(sub.columns)}")
print(f"IDs match sample: {(sub['id'].values == sam['id'].values).all()}")
print(f"Unique IDs: {sub['id'].nunique()}")
print(f"Labels valid: {set(sub['label']) <= set(LABELS)}")
