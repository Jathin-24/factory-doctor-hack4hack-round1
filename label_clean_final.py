"""Aggressive label cleaning + retrain on cleaned data."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import f1_score
import lightgbm as lgb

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


def fit_pair(Xbt, Xrt, yy, n1=260, n2=200):
    m1 = lgb.LGBMClassifier(n_estimators=n1, **base_params)
    m1.fit(Xbt, yy)
    m2 = lgb.LGBMClassifier(n_estimators=n2, **base_params)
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


# ---- Stage 1: OOF on full data to find noisy labels ----
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros((len(y), K))
for itr, iva in skf.split(Xb, y):
    m1, m2 = fit_pair(Xb.iloc[itr], Xr.iloc[itr], y[itr])
    oof[iva] = pred_pair((m1, m2), Xb.iloc[iva], Xr.iloc[iva], w=0.68)

oof_f1 = f1(oof, yi)
conf = oof.max(1)
pred = oof.argmax(1)
print(f"Stage1 OOF f1={oof_f1:.5f}", flush=True)

# ---- Stage 2: relabel confident disagreements ----
for th in [0.95, 0.97, 0.98, 0.99, 0.995]:
    bad = (pred != yi) & (conf > th)
    if bad.sum() == 0:
        continue
    y_clean = yi.copy()
    y_clean[bad] = pred[bad]
    print(f"th={th}: relabel {bad.sum()} rows", flush=True)

    # retrain OOF on cleaned labels
    oof2 = np.zeros((len(y), K))
    for itr, iva in skf.split(Xb, y_clean):
        m1, m2 = fit_pair(Xb.iloc[itr], Xr.iloc[itr], y_clean[itr])
        oof2[iva] = pred_pair((m1, m2), Xb.iloc[iva], Xr.iloc[iva], w=0.68)
    print(f"  cleaned OOF f1={f1(oof2, y_clean):.5f}", flush=True)

# ---- Stage 3: relabel best threshold on full data ----
best_th = 0.98
bad = (pred != yi) & (conf > best_th)
y_final = yi.copy()
y_final[bad] = pred[bad]
print(f"\nFinal: relabeled {bad.sum()} rows ({100*bad.sum()/len(y):.2f}%)", flush=True)

# save cleaned labels for downstream
np.save("y_clean_relabel.npy", y_final)
np.save("clean_mask.npy", bad)
print("saved y_clean_relabel.npy, clean_mask.npy")

# retrain final models on cleaned data
m1, m2 = fit_pair(Xb, Xr, y_final)
# save them for test prediction
import joblib
joblib.dump(m1, "lgb_base_clean.joblib")
joblib.dump(m2, "lgb_refined_clean.joblib")
print("saved clean models")
