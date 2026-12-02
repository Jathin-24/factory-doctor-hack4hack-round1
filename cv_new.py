import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
import lightgbm as lgb

X = pd.read_pickle('features_train.pkl')
y = pd.read_csv('train_machines.csv')['label'].values
labels = sorted(np.unique(y))

configs = {
    'new_et': dict(extra_trees=True, learning_rate=0.03, num_leaves=63,
                   colsample_bytree=0.8, min_child_samples=20),
    'new_plain': dict(extra_trees=False, learning_rate=0.03, num_leaves=63,
                      colsample_bytree=0.8, min_child_samples=20),
}

skf = StratifiedKFold(5, shuffle=True, random_state=42)
splits = list(skf.split(X, y))

for name, cfg in configs.items():
    t0 = time.time()
    oof = np.zeros((len(y), len(labels)))
    iters = []
    for fold, (itr, iva) in enumerate(splits):
        kw = dict(objective='multiclass', num_class=len(labels), n_estimators=3000,
                  subsample=0.8, subsample_freq=1, reg_lambda=1.0,
                  class_weight='balanced', n_jobs=4, random_state=fold, verbosity=-1)
        kw.update(cfg)
        m = lgb.LGBMClassifier(**kw)
        m.fit(X.iloc[itr], y[itr], eval_set=[(X.iloc[iva], y[iva])],
              eval_metric='multi_logloss',
              callbacks=[lgb.early_stopping(120, verbose=False)])
        oof[iva] = m.predict_proba(X.iloc[iva])
        iters.append(m.best_iteration_)
        pred = np.array(labels)[oof[iva].argmax(1)]
        print(f'  {name} fold{fold} iter={m.best_iteration_} f1={f1_score(y[iva], pred, average="macro"):.5f}', flush=True)
    pred = np.array(labels)[oof.argmax(1)]
    print(f'{name}: OOF macroF1={f1_score(y, pred, average="macro"):.5f} acc={(pred == y).mean():.5f} iters={iters} time={time.time()-t0:.0f}s', flush=True)
    np.save(f'oof_{name}.npy', oof)
