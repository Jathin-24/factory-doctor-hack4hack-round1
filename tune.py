import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
import lightgbm as lgb

X = pd.read_pickle('features_train.pkl')
y = pd.read_csv('train_machines.csv')['label'].values
labels = sorted(np.unique(y))
pri = np.array([(y == c).mean() for c in labels])
cw_bal = {c: len(y) / (len(labels) * (y == c).sum()) for c in labels}
cw_sqrt = {c: 1.0 / np.sqrt((y == c).mean()) for c in labels}
# normalize custom weights to mean 1
mean_w = np.mean([cw_sqrt[c] for c in labels])
cw_sqrt = {c: v / mean_w for c, v in cw_sqrt.items()}

configs = {
    'base': dict(learning_rate=0.03, num_leaves=63, colsample_bytree=0.8,
                 min_child_samples=20, class_weight='balanced'),
    'small': dict(learning_rate=0.03, num_leaves=31, colsample_bytree=0.5,
                  min_child_samples=10, class_weight='balanced'),
    'large': dict(learning_rate=0.02, num_leaves=127, colsample_bytree=0.6,
                  min_child_samples=30, class_weight='balanced'),
    'reg': dict(learning_rate=0.05, num_leaves=63, colsample_bytree=0.5,
                min_child_samples=40, reg_lambda=5.0, class_weight='balanced'),
    'noweight': dict(learning_rate=0.03, num_leaves=63, colsample_bytree=0.8,
                     min_child_samples=20, class_weight=None),
    'sqrtweight': dict(learning_rate=0.03, num_leaves=63, colsample_bytree=0.8,
                       min_child_samples=20, class_weight=cw_sqrt),
    'ova': dict(learning_rate=0.03, num_leaves=63, colsample_bytree=0.8,
                min_child_samples=20, class_weight='balanced', objective='multiclassova'),
    'extratrees': dict(learning_rate=0.03, num_leaves=63, colsample_bytree=0.8,
                       min_child_samples=20, class_weight='balanced', extra_trees=True),
    'deep': dict(learning_rate=0.02, num_leaves=255, colsample_bytree=0.6,
                 min_child_samples=50, reg_lambda=2.0, class_weight='balanced'),
    'shallow': dict(learning_rate=0.04, num_leaves=15, colsample_bytree=0.7,
                    min_child_samples=20, class_weight='balanced'),
}
skf = StratifiedKFold(4, shuffle=True, random_state=42)
splits = list(skf.split(X, y))
for name, cfg in configs.items():
    t0 = time.time()
    scores = []
    iters = []
    for fold, (itr, iva) in enumerate(splits):
        obj = 'multiclassova' if cfg.get('objective') == 'multiclassova' else 'multiclass'
        kw = dict(objective=obj, num_class=len(labels), n_estimators=3000,
                  subsample=0.8, subsample_freq=1, reg_lambda=1.0,
                  n_jobs=4, random_state=fold, verbosity=-1)
        kw.update(cfg)
        m = lgb.LGBMClassifier(**kw)
        m.fit(X.iloc[itr], y[itr], eval_set=[(X.iloc[iva], y[iva])],
              eval_metric='multi_logloss',
              callbacks=[lgb.early_stopping(120, verbose=False)])
        p = m.predict_proba(X.iloc[iva])
        s = f1_score(y[iva], np.array(labels)[p.argmax(1)], average='macro')
        scores.append(s)
        iters.append(m.best_iteration_)
    print(f'{name:12s} mean={np.mean(scores):.5f} folds={[round(s,4) for s in scores]} iters={iters} time={time.time()-t0:.0f}s', flush=True)
