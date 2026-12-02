import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import lightgbm as lgb

X = pd.read_pickle('features_train.pkl')
tr = pd.read_csv('train_machines.csv')
y = tr['label'].values
labels = sorted(np.unique(y))

t0 = time.time()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros((len(y), len(labels)), dtype=np.float64)
for fold, (itr, iva) in enumerate(skf.split(X, y)):
    model = lgb.LGBMClassifier(
        objective='multiclass', num_class=len(labels),
        n_estimators=3000, learning_rate=0.03, num_leaves=63,
        colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
        min_child_samples=20, reg_lambda=1.0, class_weight='balanced',
        n_jobs=4, random_state=fold, verbosity=-1,
    )
    model.fit(X.iloc[itr], y[itr], eval_set=[(X.iloc[iva], y[iva])],
              eval_metric='multi_logloss',
              callbacks=[lgb.early_stopping(150, verbose=False)])
    p = model.predict_proba(X.iloc[iva])
    oof[iva] = p
    pred = model.classes_[p.argmax(1)]
    print(f'fold {fold}: best_iter={model.best_iteration_} macroF1={f1_score(y[iva], pred, average="macro"):.5f} acc={(pred == y[iva]).mean():.5f}', flush=True)

pred = np.array(labels)[oof.argmax(1)]
print('OOF macro F1:', f1_score(y, pred, average='macro'))
print('OOF acc:', (pred == y).mean())
print(classification_report(y, pred, digits=4))
print(confusion_matrix(y, pred, labels=labels))
np.save('oof_probs.npy', oof)
print('elapsed', time.time() - t0)
