import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
import lightgbm as lgb

X = pd.read_pickle('features_train.pkl')
y = pd.read_csv('train_machines.csv')['label'].values
labels = sorted(np.unique(y))
O = np.load('train_order.npy')
OE = np.load('train_envorder.npy')


def pool(a, k=5):
    n, m = a.shape
    m2 = m // k * k
    return a[:, :m2].reshape(n, -1, k).max(2)


Op = pool(O)
OEp = pool(OE)
print('base', X.shape, 'pooled', Op.shape, OEp.shape)

variants = {
    'base': X,
    'order': pd.concat([X.reset_index(drop=True),
                        pd.DataFrame(Op, columns=[f'o{i}' for i in range(Op.shape[1])]),
                        pd.DataFrame(OEp, columns=[f'e{i}' for i in range(OEp.shape[1])])], axis=1),
    'order_only': pd.concat([X[['rpm', 'load_pct', 'power_kw', 'age_years', 'temperature_c',
                                'motor_base', 'shaft_hz']].reset_index(drop=True),
                             pd.DataFrame(Op, columns=[f'o{i}' for i in range(Op.shape[1])]),
                             pd.DataFrame(OEp, columns=[f'e{i}' for i in range(OEp.shape[1])])], axis=1),
}

skf = StratifiedKFold(3, shuffle=True, random_state=42)
splits = list(skf.split(X, y))
for name, Xv in variants.items():
    t0 = time.time()
    oof = np.zeros((len(y), 5))
    for fold, (itr, iva) in enumerate(splits):
        m = lgb.LGBMClassifier(objective='multiclass', num_class=5, n_estimators=2000,
                               learning_rate=0.03, num_leaves=63, colsample_bytree=0.8,
                               subsample=0.8, subsample_freq=1, min_child_samples=20,
                               reg_lambda=1.0, extra_trees=True, class_weight='balanced',
                               n_jobs=4, random_state=fold, verbosity=-1)
        m.fit(Xv.iloc[itr], y[itr], eval_set=[(Xv.iloc[iva], y[iva])],
              eval_metric='multi_logloss',
              callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[iva] = m.predict_proba(Xv.iloc[iva])
    pred = np.array(labels)[oof.argmax(1)]
    print(f'{name}: f1={f1_score(y, pred, average="macro"):.5f} acc={(pred == y).mean():.5f} time={time.time()-t0:.0f}s', flush=True)
    np.save(f'oof_3f_{name}.npy', oof)
