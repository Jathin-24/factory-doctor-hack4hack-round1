import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
import lightgbm as lgb

X = pd.read_pickle('features_train.pkl')
y = pd.read_csv('train_machines.csv')['label'].values
labels = sorted(np.unique(y))
skf = StratifiedKFold(5, shuffle=True, random_state=42)
splits = list(skf.split(X, y))

pairs = [
    ('healthy', 'imbalance'),
    ('healthy', 'bearing_fault'),
    ('healthy', 'misalignment'),
    ('healthy', 'looseness'),
    ('looseness', 'misalignment'),
    ('bearing_fault', 'looseness'),
]

for a, b in pairs:
    t0 = time.time()
    mask = (y == a) | (y == b)
    idx_all = np.where(mask)[0]
    idxset = set(idx_all.tolist())
    oof = np.full(len(y), np.nan)
    iters = []
    for fold, (itr0, iva0) in enumerate(splits):
        itr = np.array([i for i in itr0 if i in idxset])
        iva = np.array([i for i in iva0 if i in idxset])
        if len(iva) == 0:
            continue
        ytr = (y[itr] == a).astype(int)
        yva = (y[iva] == a).astype(int)
        m = lgb.LGBMClassifier(objective='binary', n_estimators=2000, learning_rate=0.03,
                               num_leaves=63, colsample_bytree=0.8, subsample=0.8,
                               subsample_freq=1, min_child_samples=20, reg_lambda=1.0,
                               extra_trees=True, class_weight='balanced', n_jobs=4,
                               random_state=fold, verbosity=-1)
        m.fit(X.iloc[itr], ytr, eval_set=[(X.iloc[iva], yva)],
              eval_metric='binary_logloss',
              callbacks=[lgb.early_stopping(120, verbose=False)])
        oof[iva] = m.predict_proba(X.iloc[iva])[:, 1]
        iters.append(m.best_iteration_)
    pred = np.where(oof > 0.5, a, b)
    valid = ~np.isnan(oof)
    f1 = f1_score(y[valid], pred[valid], average='macro')
    print(f'{a}-{b}: f1={f1:.5f} iters={iters} time={time.time()-t0:.0f}s', flush=True)
    np.save(f'oof_pair_{a}__{b}.npy', oof)
