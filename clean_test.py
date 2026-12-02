import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import f1_score
import lightgbm as lgb

X = pd.read_pickle('features_train.pkl')
y = pd.read_csv('train_machines.csv')['label'].values
labels = sorted(np.unique(y))

pool_idx, eval_idx = train_test_split(np.arange(len(y)), test_size=0.2,
                                      stratify=y, random_state=123)
Xp, yp = X.iloc[pool_idx].reset_index(drop=True), y[pool_idx]
Xe, ye = X.iloc[eval_idx].reset_index(drop=True), y[eval_idx]

params = dict(objective='multiclass', num_class=len(labels), n_estimators=220,
              learning_rate=0.03, num_leaves=63, colsample_bytree=0.8,
              subsample=0.8, subsample_freq=1, min_child_samples=20,
              reg_lambda=1.0, class_weight='balanced', n_jobs=4,
              random_state=0, verbosity=-1)


def fit_pred(Xtr, ytr, Xva):
    m = lgb.LGBMClassifier(**params)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xva)


def score(p, yy):
    return f1_score(yy, np.array(labels)[p.argmax(1)], average='macro')


# OOF predictions inside the pool only (for label cleaning)
skf = StratifiedKFold(5, shuffle=True, random_state=7)
oof = np.zeros((len(yp), len(labels)))
for tr, va in skf.split(Xp, yp):
    oof[va] = fit_pred(Xp.iloc[tr], yp[tr], Xp.iloc[va])
print('pool OOF:', score(oof, yp), flush=True)

# baseline trained on full noisy pool
p = fit_pred(Xp, yp, Xe)
print('baseline eval:', score(p, ye), flush=True)

pred = np.array(labels)[oof.argmax(1)]
conf = oof.max(1)
for mode in ['drop', 'relabel']:
    for th in [0.8, 0.9, 0.95, 0.98, 0.99]:
        bad = (pred != yp) & (conf > th)
        Xc = Xp.copy()
        yc = yp.copy()
        if mode == 'drop':
            Xc = Xp.loc[~bad].reset_index(drop=True)
            yc = yp[~bad]
        else:
            yc[bad] = pred[bad]
        pc = fit_pred(Xc, yc, Xe)
        print(f'{mode} th={th}: n_changed={bad.sum()} eval_f1={score(pc, ye):.5f}', flush=True)
