import numpy as np
import pandas as pd
import lightgbm as lgb

tr = pd.read_csv('train_machines.csv')
te = pd.read_csv('test_machines.csv')
y = tr['label'].values
labels = sorted(np.unique(y))

base = dict(objective='multiclass', num_class=len(labels),
            learning_rate=0.03, num_leaves=63, colsample_bytree=0.8,
            subsample=0.8, subsample_freq=1, min_child_samples=20,
            reg_lambda=1.0, extra_trees=True, class_weight='balanced',
            n_jobs=4, random_state=0, verbosity=-1)

def fit_proba(Xtr, Xte, n_estimators):
    m = lgb.LGBMClassifier(n_estimators=n_estimators, **base)
    m.fit(Xtr, y)
    return m.predict_proba(Xte)

Xold = pd.read_pickle('features_train.pkl')
Told = pd.read_pickle('features_test.pkl')
Xref = pd.read_pickle('features_train_refined.pkl')
Tref = pd.read_pickle('features_test_refined.pkl')

p_old = fit_proba(Xold, Told, 220)
p_ref = fit_proba(Xref, Tref, 200)
p = 0.6 * p_old + 0.4 * p_ref

# class-specific calibration tuned on 5-fold OOF probabilities
mult = np.load('cal_mult.npy')
p = p * mult[None, :]
pred = np.array(labels)[p.argmax(1)]

sub = pd.DataFrame({'id': te['id'], 'label': pred})
sub.to_csv('submission_final.csv', index=False)
np.save('test_probs_final.npy', p)
print(sub['label'].value_counts().to_string())
print('saved submission_final.csv', sub.shape)
