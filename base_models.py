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


def lgb_fit(Xtr, ytr, Xva, yva, fold, objective='multiclass', num_class=None, tag=''):
    kw = dict(objective=objective, n_estimators=3000, learning_rate=0.03,
              num_leaves=63, colsample_bytree=0.8, subsample=0.8,
              subsample_freq=1, min_child_samples=20, reg_lambda=1.0,
              extra_trees=True, n_jobs=4, random_state=fold, verbosity=-1)
    if objective == 'multiclass':
        kw['num_class'] = num_class
        kw['class_weight'] = 'balanced'
        metric = 'multi_logloss'
    else:
        kw['class_weight'] = 'balanced'
        metric = 'binary_logloss'
    m = lgb.LGBMClassifier(**kw)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric=metric,
          callbacks=[lgb.early_stopping(120, verbose=False)])
    return m.predict_proba(Xva), m.best_iteration_


def run(name, objective='multiclass', classes=None, mask=None, pos_label=None):
    t0 = time.time()
    if classes is None:
        classes = labels
    classes = list(classes)
    nout = 1 if objective == 'binary' else len(classes)
    oof = np.zeros((len(y), nout))
    oof[:] = np.nan
    if mask is None:
        idxs = np.arange(len(y))
    else:
        idxs = np.where(mask)[0]
    idxset = set(idxs.tolist())
    for fold, (itr0, iva0) in enumerate(splits):
        itr = np.array([i for i in itr0 if i in idxset])
        iva = np.array([i for i in iva0 if i in idxset])
        if len(iva) == 0:
            continue
        Xtr, Xva = X.iloc[itr], X.iloc[iva]
        if objective == 'binary':
            if pos_label is None:
                ytr = (y[itr] != 'healthy').astype(int)
                yva = (y[iva] != 'healthy').astype(int)
            else:
                ytr = (y[itr] == pos_label).astype(int)
                yva = (y[iva] == pos_label).astype(int)
        else:
            cls_to_i = {c: i for i, c in enumerate(classes)}
            ytr = np.array([cls_to_i[c] for c in y[itr]])
            yva = np.array([cls_to_i[c] for c in y[iva]])
        p, bi = lgb_fit(Xtr, ytr, Xva, yva, fold, objective,
                        num_class=len(classes) if objective == 'multiclass' else None, tag=name)
        if objective == 'binary':
            oof[iva, 0] = p[:, 1]
        else:
            oof[iva, :len(classes)] = p
        pred = (p[:, 1] > 0.5).astype(int) if objective == 'binary' else p.argmax(1)
        f1 = f1_score(yva, pred, average='macro')
        print(f'  {name} fold{fold} iter={bi} f1={f1:.4f}', flush=True)
    np.save(f'oof_{name}.npy', oof)
    if objective == 'multiclass':
        valid = ~np.isnan(oof[:, 0])
        pred = np.array(classes)[oof[valid].argmax(1)]
        print(f'{name}: OOF macroF1={f1_score(y[valid], pred, average="macro"):.5f}', flush=True)
    print(f'{name} done in {time.time()-t0:.0f}s', flush=True)
    return oof


if __name__ == '__main__':
    run('lgbet')
    run('bin_hf', objective='binary')
    run('fault4', classes=['imbalance', 'misalignment', 'bearing_fault', 'looseness'],
        mask=np.array([v != 'healthy' for v in y]))
    for c in labels:
        run('ovr_' + c, objective='binary', pos_label=c)
