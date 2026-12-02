import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
import xgboost as xgb
from catboost import CatBoostClassifier

X = pd.read_pickle('features_train.pkl')
y = pd.read_csv('train_machines.csv')['label'].values
labels = sorted(np.unique(y))
yidx = np.array([labels.index(v) for v in y])
K = len(labels)

skf = StratifiedKFold(3, shuffle=True, random_state=42)
splits = list(skf.split(X, y))
cw = np.array([len(y) / (K * (y == c).sum()) for c in labels])
sw = cw[yidx]

for name in ['xgb', 'cat']:
    t0 = time.time()
    oof = np.zeros((len(y), K))
    for fold, (itr, iva) in enumerate(splits):
        if name == 'xgb':
            m = xgb.XGBClassifier(
                objective='multi:softprob', num_class=K, n_estimators=3000,
                learning_rate=0.03, max_depth=6, min_child_weight=1,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                tree_method='hist', n_jobs=4, random_state=fold,
                eval_metric='mlogloss', early_stopping_rounds=100)
            m.fit(X.iloc[itr], yidx[itr], sample_weight=sw[itr],
                  eval_set=[(X.iloc[iva], yidx[iva])], verbose=False)
            oof[iva] = m.predict_proba(X.iloc[iva])
            bi = m.best_iteration
        else:
            m = CatBoostClassifier(
                loss_function='MultiClass', iterations=3000, learning_rate=0.05,
                depth=6, l2_leaf_reg=3.0, random_seed=fold, thread_count=4,
                verbose=0, early_stopping_rounds=100,
                auto_class_weights='Balanced', bootstrap_type='Bernoulli',
                subsample=0.8)
            m.fit(X.iloc[itr], yidx[itr], eval_set=(X.iloc[iva], yidx[iva]),
                  use_best_model=True)
            oof[iva] = m.predict_proba(X.iloc[iva])
            bi = m.get_best_iteration()
        pred = oof[iva].argmax(1)
        print(f'  {name} fold{fold} iter={bi} f1={f1_score(yidx[iva], pred, average="macro"):.5f}', flush=True)
    pred = oof.argmax(1)
    print(f'{name}: f1={f1_score(yidx, pred, average="macro"):.5f} acc={(pred == yidx).mean():.5f} time={time.time()-t0:.0f}s', flush=True)
    np.save(f'oof_3f_{name}.npy', oof)
