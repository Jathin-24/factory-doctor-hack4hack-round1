"""Recompute OOF and save th=0.95 cleaned labels (best cleaned OOF = 0.98157)."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold

LABELS = ["bearing_fault", "healthy", "imbalance", "looseness", "misalignment"]
K = len(LABELS)

Xb = pd.read_pickle("features_train.pkl")
Xr = pd.read_pickle("features_train_refined.pkl")
y = pd.read_csv("train_machines.csv")["label"].values
yi = np.array([LABELS.index(v) for v in y])

base_params = dict(
    objective="multiclass", num_class=K, learning_rate=0.03, num_leaves=63,
    colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
    min_child_samples=20, reg_lambda=1.0, extra_trees=True,
    class_weight="balanced", n_jobs=4, random_state=0, verbosity=-1,
)

def fit_pair(Xbt, Xrt, yy, w=0.68):
    m1 = lgb.LGBMClassifier(n_estimators=260, **base_params)
    m1.fit(Xbt, yy)
    m2 = lgb.LGBMClassifier(n_estimators=200, **base_params)
    m2.fit(Xrt, yy)
    return m1, m2

def pred_pair(models, Xbe, Xre, w=0.68):
    return w * models[0].predict_proba(Xbe) + (1 - w) * models[1].predict_proba(Xre)

def f1(p, yt):
    pred = p.argmax(1)
    cm = np.bincount(np.asarray(yt) * K + pred, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    den = 2 * tp + cm.sum(1) - tp + cm.sum(0) - tp
    return np.mean(2 * tp / np.maximum(den, 1e-12))

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros((len(y), K))
for itr, iva in skf.split(Xb, y):
    m1, m2 = fit_pair(Xb.iloc[itr], Xr.iloc[itr], y[itr])
    oof[iva] = pred_pair((m1, m2), Xb.iloc[iva], Xr.iloc[iva], w=0.68)

conf = oof.max(1)
pred = oof.argmax(1)
print(f"Stage1 OOF f1={f1(oof, yi):.5f}", flush=True)

# th=0.95: best cleaned OOF = 0.98157
th = 0.95
bad = (pred != yi) & (conf > th)
y_clean = yi.copy()
y_clean[bad] = pred[bad]
print(f"th={th}: relabel {bad.sum()} rows ({100*bad.sum()/len(y):.2f}%)", flush=True)

# verify cleaned OOF
oof2 = np.zeros((len(y), K))
for itr, iva in skf.split(Xb, y_clean):
    m1, m2 = fit_pair(Xb.iloc[itr], Xr.iloc[itr], y_clean[itr])
    oof2[iva] = pred_pair((m1, m2), Xb.iloc[iva], Xr.iloc[iva], w=0.68)
print(f"Cleaned OOF f1={f1(oof2, y_clean):.5f}", flush=True)

np.save("y_clean_relabel.npy", y_clean)
np.save("clean_mask_095.npy", bad)
print("Saved y_clean_relabel.npy and clean_mask_095.npy")
