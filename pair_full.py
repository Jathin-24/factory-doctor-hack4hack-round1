import time
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb

X = pd.read_pickle('features_train.pkl')
y = pd.read_csv('train_machines.csv')['label'].values
labels = sorted(np.unique(y))
skf = StratifiedKFold(5, shuffle=True, random_state=42)
splits = list(skf.split(X, y))

for a, b in combinations(labels, 2):
    t0 = time.time()
    mask = (y == a) | (y == b)
    itr_base = np.where(mask)[0]
    idxset = set(itr_base.tolist())
    oof = np.full(len(y), np.nan)
    iters = []
    for fold, (itr0, iva0) in enumerate(splits):
        itr = np.array([i for i in itr0 if i in idxset])
        iva_pair = np.array([i for i in iva0 if i in idxset])
        if len(itr) == 0:
            continue
        ytr = (y[itr] == a).astype(int)
        yva = (y[iva_pair] == a).astype(int)
        m = lgb.LGBMClassifier(objective='binary', n_estimators=2000, learning_rate=0.03,
                               num_leaves=63, colsample_bytree=0.8, subsample=0.8,
                               subsample_freq=1, min_child_samples=20, reg_lambda=1.0,
                               extra_trees=True, class_weight='balanced', n_jobs=4,
                               random_state=fold, verbosity=-1)
        m.fit(X.iloc[itr], ytr, eval_set=[(X.iloc[iva_pair], yva)],
              eval_metric='binary_logloss',
              callbacks=[lgb.early_stopping(120, verbose=False)])
        # predict every row in this validation fold, not just the two classes
        oof[iva0] = m.predict_proba(X.iloc[iva0])[:, 1]
        iters.append(m.best_iteration_)
    np.save(f'pairoof_{a}__{b}.npy', oof)
    print(f'{a}-{b}: iters={iters} time={time.time()-t0:.0f}s', flush=True)
