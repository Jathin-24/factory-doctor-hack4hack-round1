import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
import lightgbm as lgb

LABELS = ["bearing_fault", "healthy", "imbalance", "looseness", "misalignment"]
K = len(LABELS)
LIDX = np.array([LABELS.index(v) for v in LABELS])  # [0,1,2,3,4]

Xb = pd.read_pickle("features_train.pkl")
Xr = pd.read_pickle("features_train_refined.pkl")
y = pd.read_csv("train_machines.csv")["label"].values

base_params = dict(
    objective="multiclass", num_class=K, learning_rate=0.03, num_leaves=63,
    colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
    min_child_samples=20, reg_lambda=1.0, extra_trees=True,
    class_weight="balanced", n_jobs=4, random_state=0, verbosity=-1,
)


def fit_pair(Xbt, Xrt, yy, n1=220, n2=200):
    m1 = lgb.LGBMClassifier(n_estimators=n1, **base_params)
    m1.fit(Xbt, yy)
    m2 = lgb.LGBMClassifier(n_estimators=n2, **base_params)
    m2.fit(Xrt, yy)
    return m1, m2


def pred_pair(models, Xbe, Xre):
    return 0.6 * models[0].predict_proba(Xbe) + 0.4 * models[1].predict_proba(Xre)


def f1(p, ytrue_idx):
    pred = p.argmax(1)
    cm = np.bincount(np.asarray(ytrue_idx) * K + pred, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    den = 2 * tp + cm.sum(1) - tp + cm.sum(0) - tp
    return np.mean(2 * tp / np.maximum(den, 1e-12))


for seed in [123, 456]:
    pool_idx, eval_idx = train_test_split(np.arange(len(y)), test_size=0.2,
                                          stratify=y, random_state=seed)
    Xbp, Xrp = Xb.iloc[pool_idx], Xr.iloc[pool_idx]
    Xbe, Xre = Xb.iloc[eval_idx], Xr.iloc[eval_idx]
    yp = y[pool_idx]
    ye = y[eval_idx]
    yei = np.array([LABELS.index(v) for v in ye])

    skf = StratifiedKFold(5, shuffle=True, random_state=seed + 1)
    oof = np.zeros((len(yp), K))
    for fold, (itr, iva) in enumerate(skf.split(Xbp, yp)):
        m1, m2 = fit_pair(Xbp.iloc[itr], Xrp.iloc[itr], yp[itr])
        oof[iva] = pred_pair((m1, m2), Xbp.iloc[iva], Xrp.iloc[iva])

    ypi = np.array([LABELS.index(v) for v in yp])
    pool_f1 = f1(oof, ypi)

    base_models = fit_pair(Xbp, Xrp, yp)
    pe = pred_pair(base_models, Xbe, Xre)
    clean_eval = (pe.argmax(1) == yei) & (pe.max(1) > 0.99)
    print(f"\nseed {seed}: pool OOF={pool_f1:.5f} baseline eval={f1(pe, yei):.5f} clean_n={clean_eval.sum()}", flush=True)

    for th in [0.98, 0.99, 0.995]:
        bad = (oof.argmax(1) != ypi) & (oof.max(1) > th)
        keep = ~bad
        mc1, mc2 = fit_pair(Xbp[keep], Xrp[keep], yp[keep])
        pc = pred_pair((mc1, mc2), Xbe, Xre)
        clean_f = f1(pc[clean_eval], yei[clean_eval]) if clean_eval.sum() > 0 else float("nan")
        print(f"drop th={th} n={bad.sum()} all={f1(pc, yei):.5f} clean={clean_f:.5f}", flush=True)
