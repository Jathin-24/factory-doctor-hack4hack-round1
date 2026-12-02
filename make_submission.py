import numpy as np
import pandas as pd
import lightgbm as lgb

X = pd.read_pickle('features_train.pkl')
T = pd.read_pickle('features_test.pkl')
tr = pd.read_csv('train_machines.csv')
te = pd.read_csv('test_machines.csv')
y = tr['label'].values
labels = sorted(np.unique(y))

model = lgb.LGBMClassifier(objective='multiclass', num_class=len(labels),
                           n_estimators=260, learning_rate=0.03, num_leaves=63,
                           colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
                           min_child_samples=20, reg_lambda=1.0, extra_trees=True,
                           class_weight='balanced', n_jobs=4, random_state=0, verbosity=-1)
model.fit(X, y)
p = model.predict_proba(T)
pred = np.array(labels)[p.argmax(1)]
sub = pd.DataFrame({'id': te['id'], 'label': pred})
sub.to_csv('submission.csv', index=False)
print(sub['label'].value_counts())
print('saved submission.csv', sub.shape)
np.save('test_probs_lgbet.npy', p)
