import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import lightgbm as lgb

X = pd.read_pickle('features_train.pkl')
T = pd.read_pickle('features_test.pkl')
y = pd.read_csv('train_machines.csv')['label'].values
labels = sorted(np.unique(y))
K = len(labels)

params = dict(objective='multiclass', num_class=K, n_estimators=260,
              learning_rate=0.03, num_leaves=63, colsample_bytree=0.8,
              subsample=0.8, subsample_freq=1, min_child_samples=20,
              reg_lambda=1.0, extra_trees=True, class_weight='balanced',
              n_jobs=4, random_state=0, verbosity=-1)


def fit_pred(Xtr, ytr, Xva, w=None):
    m = lgb.LGBMClassifier(**params)
    m.fit(Xtr, ytr, sample_weight=w)
    return m.predict_proba(Xva)


def score(p, yy):
    return f1_score(yy, np.array(labels)[p.argmax(1)], average='macro')


for seed in [123, 456]:
    pool_idx, eval_idx = train_test_split(np.arange(len(y)), test_size=0.2,
                                          stratify=y, random_state=seed)
    Xp, yp = X.iloc[pool_idx].reset_index(drop=True), y[pool_idx]
    Xe, ye = X.iloc[eval_idx].reset_index(drop=True), y[eval_idx]
    pt = fit_pred(Xp, yp, T)
    pe = fit_pred(Xp, yp, Xe)
    clean = (np.array(labels)[pe.argmax(1)] == ye) & (pe.max(1) > 0.99)
    print(f'\nseed {seed}: baseline all={score(pe, ye):.5f} clean={score(pe[clean], ye[clean]):.5f} clean_n={clean.sum()}')
    for th in [0.95, 0.98, 0.99]:
        sel = pt.max(1) > th
        Xa = pd.concat([Xp, T[sel]], ignore_index=True)
        ya = np.r_[yp, np.array(labels)[pt[sel].argmax(1)]]
        for wt in [0.3, 0.5, 1.0]:
            w = np.r_[np.ones(len(Xp)), np.full(sel.sum(), wt)]
            p = fit_pred(Xa, ya, Xe, w)
            print(f'pseudo th={th} n={sel.sum()} w={wt}: all={score(p, ye):.5f} clean={score(p[clean], ye[clean]):.5f}', flush=True)
