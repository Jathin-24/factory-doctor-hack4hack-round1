"""
Order-spectrum features + LightGBM on original labels.
Goal: Better bearing fault detection using full order spectrum (0.1-16X).
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
import warnings
warnings.filterwarnings('ignore')

LABELS = ["bearing_fault", "healthy", "imbalance", "looseness", "misalignment"]
K = len(LABELS)

Xb = pd.read_pickle("features_train.pkl")
Xr = pd.read_pickle("features_train_refined.pkl")
Tb = pd.read_pickle("features_test.pkl")
Tr = pd.read_pickle("features_test_refined.pkl")
y = pd.read_csv("train_machines.csv")["label"].values
yi = np.array([LABELS.index(v) for v in y])
te = pd.read_csv("test_machines.csv")

# Load order spectrum features
O_tr = np.load("train_order.npy")      # (20000, 796)
OE_tr = np.load("train_envorder.npy")  # (20000, 796)
O_te = np.load("test_order.npy")       # (10000, 796)
OE_te = np.load("test_envorder.npy")   # (10000, 796)

# Pool order features (max pool every 5 orders -> 160 features each)
def pool_orders(arr, pool_size=5):
    n, m = arr.shape
    m2 = m // pool_size * pool_size
    return arr[:, :m2].reshape(n, -1, pool_size).max(2)

Op_tr = pool_orders(O_tr)      # (20000, 159)
OEp_tr = pool_orders(OE_tr)    # (20000, 159)
Op_te = pool_orders(O_te)      # (10000, 159)
OEp_te = pool_orders(OE_te)    # (10000, 159)

# Combine with base features
X_comb = pd.concat([Xb.reset_index(drop=True),
                    pd.DataFrame(Op_tr, columns=[f'op{i}' for i in range(Op_tr.shape[1])]),
                    pd.DataFrame(OEp_tr, columns=[f'oep{i}' for i in range(OEp_tr.shape[1])])], axis=1)

T_comb = pd.concat([Tb.reset_index(drop=True),
                    pd.DataFrame(Op_te, columns=[f'op{i}' for i in range(Op_te.shape[1])]),
                    pd.DataFrame(OEp_te, columns=[f'oep{i}' for i in range(OEp_te.shape[1])])], axis=1)

print(f"Combined features: {X_comb.shape}", flush=True)

def f1_np(p, yt):
    pred = p.argmax(1)
    cm = np.bincount(np.asarray(yt) * K + pred, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    den = 2 * tp + cm.sum(1) - tp + cm.sum(0) - tp
    return np.mean(2 * tp / np.maximum(den, 1e-12))

lgb_params = dict(objective="multiclass", num_class=K, learning_rate=0.03, num_leaves=63,
    colsample_bytree=0.8, subsample=0.8, subsample_freq=1, min_child_samples=20,
    reg_lambda=1.0, extra_trees=True, class_weight="balanced", n_jobs=4, random_state=0, verbosity=-1)

def seed_avg_oof(X, yy, folds, seeds=[0,1,2,42]):
    oof = np.zeros((len(yy), K))
    for itr, iva in folds:
        acc = np.zeros((len(iva), K))
        for s in seeds:
            m = lgb.LGBMClassifier(n_estimators=260, **lgb_params)
            m.random_state = s
            m.fit(X.iloc[itr], yy[itr])
            acc += m.predict_proba(X.iloc[iva])
        oof[iva] = acc / len(seeds)
    return oof

def seed_avg_full(X, yy, Te, seeds=[0,1,2,42]):
    acc = np.zeros((len(Te), K))
    for s in seeds:
        m = lgb.LGBMClassifier(n_estimators=260, **lgb_params)
        m.random_state = s
        m.fit(X, yy)
        acc += m.predict_proba(Te)
    return acc / len(seeds)

# 5-fold CV
folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X_comb, y))

print("LightGBM on combined features (original labels)...", flush=True)
oof = seed_avg_oof(X_comb, y, folds)
f1 = f1_np(oof, yi)
print(f"Combined features OOF: {f1:.5f}", flush=True)

# Full train
print("Training full model...", flush=True)
te_pred = seed_avg_full(X_comb, y, T_comb)
pred = np.array(LABELS)[te_pred.argmax(1)]
sub = pd.DataFrame({"id": te["id"], "label": pred})
sub.to_csv("submission_order_spectrum.csv", index=False)
print(sub["label"].value_counts().to_dict())
print("Saved submission_order_spectrum.csv")
