"""
Stacked ensemble with held-out validation for generalization check.
Goal: Find blend that maximizes validation F1 (proxy for public LB).
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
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

def f1_np(p, yt):
    pred = p.argmax(1)
    cm = np.bincount(np.asarray(yt) * K + pred, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    den = 2 * tp + cm.sum(1) - tp + cm.sum(0) - tp
    return np.mean(2 * tp / np.maximum(den, 1e-12))

# Split into train/validation for generalization check
Xtr, Xva, ytr, yva = train_test_split(Xb, y, test_size=0.2, stratify=y, random_state=42)
Xtr_r, Xva_r, _, _ = train_test_split(Xr, y, test_size=0.2, stratify=y, random_state=42)
ytr_i = np.array([LABELS.index(v) for v in ytr])
yva_i = np.array([LABELS.index(v) for v in yva])

print(f"Train: {len(Xtr)}, Val: {len(Xva)}", flush=True)

# ============ Train 3 boosters ============
print("\nTraining LightGBM...", flush=True)
lgb_params = dict(objective="multiclass", num_class=K, learning_rate=0.03, num_leaves=63,
    colsample_bytree=0.8, subsample=0.8, subsample_freq=1, min_child_samples=20,
    reg_lambda=1.0, extra_trees=True, class_weight="balanced", n_jobs=4, random_state=0, verbosity=-1)

m_lgb = lgb.LGBMClassifier(n_estimators=260, **lgb_params)
m_lgb.fit(Xtr, ytr)
lgb_va = m_lgb.predict_proba(Xva)
lgb_te = m_lgb.predict_proba(Tb)
print(f"  LightGBM val F1: {f1_np(lgb_va, yva_i):.5f}", flush=True)

print("Training XGBoost...", flush=True)
m_xgb = xgb.XGBClassifier(objective='multi:softprob', num_class=K, n_estimators=500,
    learning_rate=0.05, max_depth=6, min_child_weight=1, subsample=0.8,
    colsample_bytree=0.8, reg_lambda=1.0, tree_method='hist', n_jobs=4,
    random_state=0, eval_metric='mlogloss', verbosity=0)
m_xgb.fit(Xtr, ytr_i, eval_set=[(Xva, yva_i)], verbose=False)
xgb_va = m_xgb.predict_proba(Xva)
xgb_te = m_xgb.predict_proba(Tb)
print(f"  XGBoost val F1: {f1_np(xgb_va, yva_i):.5f}", flush=True)

print("Training CatBoost...", flush=True)
m_cat = CatBoostClassifier(loss_function='MultiClass', iterations=500, learning_rate=0.05,
    depth=6, l2_leaf_reg=3.0, random_seed=0, thread_count=4, verbose=0,
    auto_class_weights='Balanced', bootstrap_type='Bernoulli', subsample=0.8)
m_cat.fit(Xtr, ytr_i, eval_set=(Xva, yva_i), use_best_model=True, verbose=0)
cat_va = m_cat.predict_proba(Xva)
cat_te = m_cat.predict_proba(Tb)
print(f"  CatBoost val F1: {f1_np(cat_va, yva_i):.5f}", flush=True)

# ============ Stacking: Logistic Regression meta-learner ============
print("\nStacking with Logistic Regression meta-learner...", flush=True)
va_meta = np.column_stack([lgb_va, xgb_va, cat_va])
# Scale
sc = StandardScaler()
va_meta_s = sc.fit_transform(va_meta)
meta_lr = LogisticRegression(max_iter=2000, C=1.0)
meta_lr.fit(va_meta_s, yva_i)
lr_va = meta_lr.predict_proba(sc.transform(va_meta_s))
lr_te = meta_lr.predict_proba(sc.transform(np.column_stack([lgb_te, xgb_te, cat_te])))
print(f"  LR stack val F1: {f1_np(lr_va, yva_i):.5f}", flush=True)

# ============ Simple average ============
avg_va = (lgb_va + xgb_va + cat_va) / 3
print(f"  Simple average val F1: {f1_np(avg_va, yva_i):.5f}", flush=True)

# ============ Weighted average search ============
print("\nWeighted average search...", flush=True)
best = (-1, None)
for w1 in np.arange(0.0, 1.01, 0.05):
    for w2 in np.arange(0.0, 1.01 - w1, 0.05):
        w3 = 1 - w1 - w2
        if w3 < -1e-9:
            continue
        p = w1 * lgb_va + w2 * xgb_va + w3 * cat_va
        f = f1_np(p, yva_i)
        if f > best[0]:
            best = (f, (w1, w2, w3))
print(f"Best weighted val F1: {best[0]:.5f} weights={best[1]}", flush=True)

wl, wx, wc = best[1]
avg_test = wl * lgb_te + wx * xgb_te + wc * cat_te
pred = np.array(LABELS)[avg_test.argmax(1)]
sub = pd.DataFrame({"id": te["id"], "label": pred})
sub.to_csv("submission_stacked_val.csv", index=False)
print(sub["label"].value_counts().to_dict())
print("Saved submission_stacked_val.csv")

print(f"\n=== SUMMARY (validation F1 as proxy for public LB) ===")
print(f"LightGBM val: {f1_np(lgb_va, yva_i):.5f}")
print(f"XGBoost val: {f1_np(xgb_va, yva_i):.5f}")
print(f"CatBoost val: {f1_np(cat_va, yva_i):.5f}")
print(f"LR stack val: {f1_np(lr_va, yva_i):.5f}")
print(f"Best weighted val: {best[0]:.5f}")
print(f"Public LB target: ~0.9804 (current best)")
