"""Final v2 submission: seed-averaged LightGBM on base+refined features,
OOF-tuned blend weight + per-class multiplier calibration, retrained on all data."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
import lightgbm as lgb

LABELS = ["bearing_fault", "healthy", "imbalance", "looseness", "misalignment"]
K = len(LABELS)
SEEDS = [0, 1, 2, 42]
FOLDS = 3


def lgb_params(seed: int):
    return dict(
        objective="multiclass", num_class=K,
        n_estimators=260, learning_rate=0.03, num_leaves=63,
        colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
        min_child_samples=20, reg_lambda=1.0, extra_trees=True,
        class_weight="balanced", n_jobs=4, random_state=seed, verbosity=-1,
    )


def seed_avg_oof(X: pd.DataFrame, y: np.ndarray, folds):
    oof = np.zeros((len(y), K))
    for itr, iva in folds:
        acc = np.zeros((len(iva), K))
        for s in SEEDS:
            m = lgb.LGBMClassifier(**lgb_params(s))
            m.fit(X.iloc[itr], y[itr])
            acc += m.predict_proba(X.iloc[iva])
        acc /= len(SEEDS)
        oof[iva] = acc
    return oof


def seed_avg_full(X: pd.DataFrame, y: np.ndarray, Te: pd.DataFrame):
    acc = np.zeros((len(Te), K))
    for s in SEEDS:
        m = lgb.LGBMClassifier(**lgb_params(s))
        m.fit(X, y)
        acc += m.predict_proba(Te)
    return acc / len(SEEDS)


def f1(p, yt):
    pred = p.argmax(1)
    cm = np.bincount(np.asarray(yt) * K + pred, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    den = 2 * tp + cm.sum(1) - tp + cm.sum(0) - tp
    return np.mean(2 * tp / np.maximum(den, 1e-12))


def main():
    Xb = pd.read_pickle("features_train.pkl")
    Xr = pd.read_pickle("features_train_refined.pkl")
    Tb = pd.read_pickle("features_test.pkl")
    Tr = pd.read_pickle("features_test_refined.pkl")
    y = pd.read_csv("train_machines.csv")["label"].values
    yi = np.array([LABELS.index(v) for v in y])
    te = pd.read_csv("test_machines.csv")

    folds = list(StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=42).split(Xb, y))
    print("Computing seed-averaged OOF...", flush=True)
    ob = seed_avg_oof(Xb, y, folds)
    orf = seed_avg_oof(Xr, y, folds)
    print("OOF base:", f1(ob, yi), " refined:", f1(orf, yi), flush=True)

    # Tune blend weight
    best = (-1, None)
    for w in np.arange(0.3, 0.81, 0.02):
        p = w * ob + (1 - w) * orf
        f = f1(p, yi)
        if f > best[0]:
            best = (float(f), float(w))
    print("best blend weight:", best, flush=True)
    w, = [best[1]]
    p = w * ob + (1 - w) * orf

    # Coordinate-tune per-class multipliers on OOF
    mult = np.ones(K)
    best_f = f1(p * mult, yi)
    improved = True
    rounds = 0
    while improved and rounds < 3:
        improved = False
        rounds += 1
        for j in range(K):
            cur = mult.copy()
            bj = (-1, 1.0)
            for m in np.arange(0.80, 1.21, 0.02):
                cur[j] = m
                f = f1(p * cur, yi)
                if f > bj[0]:
                    bj = (f, m)
            mult[j] = bj[1]
            if bj[0] > best_f + 1e-6:
                best_f = bj[0]
                improved = True
    print("tuned OOF f1:", f1(p * mult, yi), " mult:", mult, flush=True)

    # Retrain full data + write submission
    fb = seed_avg_full(Xb, y, Tb)
    fr = seed_avg_full(Xr, y, Tr)
    ptest = w * fb + (1 - w) * fr
    ptest = ptest * mult.reshape(1, -1)
    pred = np.array(LABELS)[ptest.argmax(1)]
    sub = pd.DataFrame({"id": te["id"], "label": pred})
    sub.to_csv("submission_v2.csv", index=False)
    np.save("test_probs_v2.npy", ptest)
    np.save("v2_cal.npy", np.r_[w, mult])
    print(sub["label"].value_counts().to_string())
    print("saved submission_v2.csv")


if __name__ == "__main__":
    main()
