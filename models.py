import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, classification_report
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

X = pd.read_pickle('features_train.pkl')
y = pd.read_csv('train_machines.csv')['label'].values
labels = sorted(np.unique(y))
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
splits = list(skf.split(X, y))


def run(name, fit_predict):
    t0 = time.time()
    oof = np.zeros((len(y), len(labels)))
    for fold, (itr, iva) in enumerate(splits):
        p = fit_predict(X.iloc[itr], y[itr], X.iloc[iva], y[iva], fold)
        oof[iva] = p
        pred = np.array(labels)[p.argmax(1)]
        print(f'  fold {fold}: f1={f1_score(y[iva], pred, average="macro"):.5f}', flush=True)
    pred = np.array(labels)[oof.argmax(1)]
    print(f'{name}: OOF macro F1={f1_score(y, pred, average="macro"):.5f} acc={(pred == y).mean():.5f} time={time.time()-t0:.1f}s')
    np.save(f'oof_{name}.npy', oof)
    print(classification_report(y, pred, digits=4))
    return oof


def et_fit(Xtr, ytr, Xva, yva, fold):
    m = ExtraTreesClassifier(n_estimators=600, max_features='sqrt', min_samples_leaf=1,
                             class_weight='balanced', n_jobs=4, random_state=fold)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xva)


def rf_fit(Xtr, ytr, Xva, yva, fold):
    m = RandomForestClassifier(n_estimators=500, max_features='sqrt', min_samples_leaf=1,
                               class_weight='balanced_subsample', n_jobs=4, random_state=fold)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xva)


if __name__ == '__main__':
    run('et', et_fit)
    run('rf', rf_fit)
