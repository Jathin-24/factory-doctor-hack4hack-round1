#!/usr/bin/env python
"""
Generate the final Factory Doctor submission (Round 1).

This script reproduces the final blended pipeline:
- Trains LightGBM on base features (features_train.pkl / features_test.pkl)
- Trains LightGBM on refined features (features_train_refined.pkl / features_test_refined.pkl)
- Blends probabilities (0.6 * base + 0.4 * refined)
- Applies class multipliers from cal_mult.npy
- Writes submission.csv (and submission_final.csv)

Usage (from repo root):
    python generate_submission.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb


LABELS = ["bearing_fault", "healthy", "imbalance", "looseness", "misalignment"]


def _fit_lgbm(Xtr: pd.DataFrame, y: np.ndarray, n_estimators: int) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(LABELS),
        n_estimators=n_estimators,
        learning_rate=0.03,
        num_leaves=63,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        min_child_samples=20,
        reg_lambda=1.0,
        extra_trees=True,
        class_weight="balanced",
        n_jobs=4,
        random_state=0,
        verbosity=-1,
    )
    model.fit(Xtr, y)
    return model


def main() -> None:
    root = Path(__file__).resolve().parent

    X_train = pd.read_pickle(root / "features_train.pkl")
    T_test = pd.read_pickle(root / "features_test.pkl")
    X_ref = pd.read_pickle(root / "features_train_refined.pkl")
    T_ref = pd.read_pickle(root / "features_test_refined.pkl")

    y = pd.read_csv(root / "train_machines.csv")["label"].values
    te = pd.read_csv(root / "test_machines.csv")

    cal = np.load(root / "cal_mult.npy")  # shape (5,)
    if cal.shape != (len(LABELS),):
        raise ValueError(f"cal_mult.npy must have shape ({len(LABELS)},), got {cal.shape}")

    # Base features
    m_old = _fit_lgbm(X_train, y, n_estimators=220)
    p_old = m_old.predict_proba(T_test)

    # Refined features
    m_ref = _fit_lgbm(X_ref, y, n_estimators=200)
    p_ref = m_ref.predict_proba(T_ref)

    p = 0.6 * p_old + 0.4 * p_ref
    p = p * cal.reshape(1, -1)

    pred_idx = p.argmax(axis=1)
    pred = np.array(LABELS, dtype=object)[pred_idx]

    sub = pd.DataFrame({"id": te["id"], "label": pred})
    out_final = root / "submission_final.csv"
    out_main = root / "submission.csv"
    sub.to_csv(out_final, index=False)
    sub.to_csv(out_main, index=False)
    np.save(root / "test_probs_final.npy", p)

    print("Label distribution:")
    print(sub["label"].value_counts().to_string())
    print(f"\nWrote: {out_final}")
    print(f"Wrote: {out_main}")


if __name__ == "__main__":
    main()
