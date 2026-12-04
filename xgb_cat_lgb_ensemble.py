"""
XGBoost + CatBoost + LightGBM ensemble on ORIGINAL labels.
Goal: Better generalization (less overfitting than cleaned-label approach).
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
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

def f1_np(p, yt):
    pred = p.argmax(1)
    cm = np.bincount(np.asarray(yt) * K + pred, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    den = 2 * tp + cm.sum(1) - tp + cm.sum(0) - tp
    return np.mean(2 * tp / np.maximum(den, 1e-12))

# ============ LightGBM ============
lgb_params = dict(
    objective="multiclass", num_class=K, learning_rate=0.03, num_leaves=63,
    colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
    min_child_samples=20, reg_lambda=1.0, extra_trees=True,
    class_weight="balanced", n_jobs=4, random_state=0, verbosity=-1,
)

def lgb_oof(X, yy, folds):
    oof = np.zeros((len(yy), K))
    for itr, iva in folds:
        m = lgb.LGBMClassifier(n_estimators=260, **lgb_params)
        m.fit(X.iloc[itr], yy[itr])
        oof[iva] = m.predict_proba(X.iloc[iva])
    return oof

def lgb_full(X, yy, Te):
    m = lgb.LGBMClassifier(n_estimators=260, **lgb_params)
    m.fit(X, yy)
    return m.predict_proba(Te)

# ============ XGBoost ============
def xgb_oof(X, yy, folds):
    oof = np.zeros((len(yy), K))
    for itr, iva in folds:
        m = xgb.XGBClassifier(
            objective='multi:softprob', num_class=K, n_estimators=500,
            learning_rate=0.05, max_depth=6, min_child_weight=1,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            tree_method='hist', n_jobs=4, random_state=0,
            eval_metric='mlogloss', early_stopping_rounds=50,
            verbosity=0)
        m.fit(X.iloc[itr], yi[itr],
              eval_set=[(X.iloc[iva], yi[iva])], verbose=False)
        oof[iva] = m.predict_proba(X.iloc[iva])
    return oof

def xgb_full(X, yy, Te):
    m = xgb.XGBClassifier(
        objective='multi:softprob', num_class=K, n_estimators=500,
        learning_rate=0.05, max_depth=6, min_child_weight=1,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        tree_method='hist', n_jobs=4, random_state=0,
        eval_metric='mlogloss', verbosity=0)
    m.fit(X, yi)
    return m.predict_proba(Te)

# ============ CatBoost ============
def cat_oof(X, yy, folds):
    oof = np.zeros((len(yy), K))
    for itr, iva in folds:
        m = CatBoostClassifier(
            loss_function='MultiClass', iterations=500, learning_rate=0.05,
            depth=6, l2_leaf_reg=3.0, random_seed=0, thread_count=4,
            verbose=0, early_stopping_rounds=50,
            auto_class_weights='Balanced', bootstrap_type='Bernoulli',
            subsample=0.8)
        m.fit(X.iloc[itr], yi[itr], eval_set=(X.iloc[iva], yi[iva]),
              use_best_model=True, verbose=0)
        oof[iva] = m.predict_proba(X.iloc[iva])
    return oof

def cat_full(X, yy, Te):
    m = CatBoostClassifier(
        loss_function='MultiClass', iterations=500, learning_rate=0.05,
        depth=6, l2_leaf_reg=3.0, random_seed=0, thread_count=4,
        verbose=0, auto_class_weights='Balanced', bootstrap_type='Bernoulli',
        subsample=0.8)
    m.fit(X, yi, verbose=0)
    return m.predict_proba(Te)

# ============ 5-Fold CV ============
print("Running 5-fold CV on ORIGINAL labels...", flush=True)
folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(Xb, y))

print("  LightGBM...", flush=True)
lgb_o = lgb_oof(Xb, y, folds)
print(f"  LightGBM OOF: {f1_np(lgb_o, yi):.5f}", flush=True)

print("  XGBoost...", flush=True)
xgb_o = xgb_oof(Xb, y, folds)
print(f"  XGBoost OOF: {f1_np(xgb_o, yi):.5f}", flush=True)

print("  CatBoost...", flush=True)
cat_o = cat_oof(Xb, y, folds)
print(f"  CatBoost OOF: {f1_np(cat_o, yi):.5f}", flush=True)

# ============ Blend search ============
print("\n=== Blend search ===", flush=True)
best = (-1, None)
for w_lgb in np.arange(0.0, 1.01, 0.1):
    for w_xgb in np.arange(0.0, 1.01 - w_lgb, 0.1):
        w_cat = 1 - w_lgb - w_xgb
        if w_cat < -1e-9:
            continue
        p = w_lgb * lgb_o + w_xgb * xgb_o + w_cat * cat_o
        f = f1_np(p, yi)
        if f > best[0]:
            best = (f, (w_lgb, w_xgb, w_cat))
print(f"Best blend (lgb,xgb,cat): {best[0]:.5f} weights={best[1]}", flush=True)

wl, wx, wc = best[1]

# Full train predictions
print("\nTraining full models...", flush=True)
lgb_t = lgb_full(Xb, y, Tb)
xgb_t = xgb_full(Xb, y, Tb)
cat_t = cat_full(Xb, y, Tb)

ptest = wl * lgb_t + wx * xgb_t + wc * cat_t
pred = np.array(LABELS)[ptest.argmax(1)]
sub = pd.DataFrame({"id": te["id"], "label": pred})
sub.to_csv("submission_xgb_cat_lgb.csv", index=False)
np.save("xgb_cat_lgb_test_probs.npy", ptest)
print(sub["label"].value_counts().to_dict())
print("Saved submission_xgb_cat_lgb.csv")

print(f"\n=== SUMMARY ===")
print(f"LightGBM OOF: {f1_np(lgb_o, yi):.5f}")
print(f"XGBoost OOF: {f1_np(xgb_o, yi):.5f}")
print(f"CatBoost OOF: {f1_np(cat_o, yi):.5f}")
print(f"Blend OOF: {best[0]:.5f}")
