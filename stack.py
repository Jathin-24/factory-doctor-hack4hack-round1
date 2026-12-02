import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

X = pd.read_pickle('features_train.pkl')
y = pd.read_csv('train_machines.csv')['label'].values
labels = sorted(np.unique(y))
skf = StratifiedKFold(5, shuffle=True, random_state=42)
splits = list(skf.split(X, y))

M = {}
for name in ['lgbet', 'probs', 'et', 'rf', 'bin_hf', 'fault4'] + ['ovr_' + c for c in labels]:
    fn = f'oof_{name}.npy'
    if os.path.exists(fn):
        M[name] = np.load(fn)
        print(name, M[name].shape)

# Build meta feature matrix from model probabilities
cols = []
names = []
for name, P in M.items():
    if name == 'fault4':
        # fault probabilities, zero for healthy
        Q = np.nan_to_num(P, nan=0.0)
        for j, c in enumerate(['imbalance', 'misalignment', 'bearing_fault', 'looseness']):
            cols.append(Q[:, j])
            names.append(f'{name}_{c}')
    elif P.shape[1] == 1:
        p = P[:, 0]
        cols.append(p)
        names.append(f'{name}_p')
    else:
        for j, c in enumerate(labels):
            cols.append(P[:, j])
            names.append(f'{name}_{c}')

meta = pd.DataFrame(np.column_stack(cols), columns=names)
print('meta shape', meta.shape)

# hierarchical combination from bin_hf + fault4
if 'bin_hf' in M and 'fault4' in M:
    pf = M['bin_hf'][:, 0]
    f4 = np.nan_to_num(M['fault4'], nan=0.0)
    f4sum = f4.sum(1, keepdims=True)
    f4n = np.divide(f4, f4sum, out=np.full_like(f4, 0.25), where=f4sum > 0)
    hier = np.zeros((len(y), 5))
    hier[:, 0] = 1 - pf
    for j, c in enumerate(['imbalance', 'misalignment', 'bearing_fault', 'looseness']):
        hier[:, labels.index(c)] = pf * f4n[:, j]
    for j, c in enumerate(labels):
        meta[f'hier_{c}'] = hier[:, j]
    print('hier OOF', f1_score(y, np.array(labels)[hier.argmax(1)], average='macro'))


def evaluate_meta(model, add_raw=False, tag=''):
    Xm = meta.copy()
    if add_raw:
        raw_cols = ['bp_rms_ratio', 'o1p0_logn', 'o2p0_logn', 'o2p0_r1', 'kurtosis',
                    'sine_purity', 'o1_power_frac', 'bearing_score', 'env_peak_snr',
                    'rms', 'crest', 'hum_50_snr', 'o0p5_snr', 'h410_sum_r1',
                    'machine_type', 'sensor_mount']
        # machine_type/sensor_mount are not in X; skip categorical
        raw_cols = [c for c in raw_cols if c in X.columns]
        Xm = pd.concat([Xm, X[raw_cols].reset_index(drop=True)], axis=1)
    oof = np.zeros((len(y), 5))
    for fold, (itr, iva) in enumerate(splits):
        m = model(fold)
        m.fit(Xm.iloc[itr], y[itr])
        oof[iva] = m.predict_proba(Xm.iloc[iva])
    pred = np.array(labels)[oof.argmax(1)]
    print(f'{tag}: OOF macroF1={f1_score(y, pred, average="macro"):.5f} acc={(pred == y).mean():.5f}')
    np.save(f'oof_meta_{tag}.npy', oof)
    return oof


if __name__ == '__main__':
    from sklearn.preprocessing import StandardScaler as SS

    class LR:
        def __init__(self, fold):
            self.fold = fold
        def fit(self, Xtr, ytr):
            self.sc = SS()
            Z = self.sc.fit_transform(Xtr)
            self.m = LogisticRegression(C=1.0, max_iter=2000, n_jobs=4)
            self.m.fit(Z, ytr)
            return self
        def predict_proba(self, Xva):
            return self.m.predict_proba(self.sc.transform(Xva))

    def lgbm_meta(fold):
        return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                                  min_child_samples=40, colsample_bytree=0.7,
                                  subsample=0.8, subsample_freq=1, reg_lambda=5,
                                  class_weight='balanced', extra_trees=True,
                                  n_jobs=4, random_state=fold, verbosity=-1)

    evaluate_meta(LR, tag='lr')
    evaluate_meta(LR, add_raw=True, tag='lr_raw')
    evaluate_meta(lgbm_meta, tag='lgbm')
    evaluate_meta(lgbm_meta, add_raw=True, tag='lgbm_raw')
