"""
push_high_score.py
Factory Doctor — high-score pipeline for Colab.

Improvements over final_blend_cnn.py:
1. Proper 5-fold CNN OOF (no train-prediction leakage in blend search)
2. Multi-seed CNN ensemble (seeds [0,1,2,42])
3. Spectrum-based LightGBM for model diversity
4. Class multiplier calibration on final blended OOF
5. TTA for both CNN OOF and test predictions
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import f1_score
import os, warnings
warnings.filterwarnings('ignore')

LABELS = ["bearing_fault", "healthy", "imbalance", "looseness", "misalignment"]
LABEL2ID = {v: i for i, v in enumerate(LABELS)}
K = len(LABELS)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}", flush=True)

torch.set_num_threads(4)
torch.manual_seed(0)
np.random.seed(0)

SEEDS = [0, 1, 2, 42]
FOLDS = 5
CNN_EPOCHS = 20
TTA_MODES = [None, 'noise', 'scale_up', 'scale_down']


# ============ Model ============
class ResNet1D(nn.Module):
    def __init__(self, meta_dim):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, 15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(3, stride=2, padding=1),
        )
        self.b1 = nn.Sequential(
            nn.Conv1d(32, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 64, 7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(64),
        )
        self.s1 = nn.Conv1d(32, 64, 1, stride=2, bias=False)
        self.b2 = nn.Sequential(
            nn.Conv1d(64, 128, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 128, 5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(128),
        )
        self.s2 = nn.Conv1d(64, 128, 1, stride=2, bias=False)
        self.b3 = nn.Sequential(
            nn.Conv1d(128, 256, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(256), nn.ReLU(),
            nn.Conv1d(256, 256, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(256),
        )
        self.s3 = nn.Conv1d(128, 256, 1, stride=2, bias=False)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(0.3)
        self.head = nn.Sequential(
            nn.Linear(256 + meta_dim, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, K),
        )

    def forward(self, x, m):
        h0 = self.stem(x)
        h1 = F.relu(self.b1(h0) + self.s1(h0))
        h2 = F.relu(self.b2(h1) + self.s2(h1))
        h3 = F.relu(self.b3(h2) + self.s3(h2))
        h = self.pool(h3).squeeze(-1)
        h = torch.cat([h, m], dim=1)
        h = self.drop(h)
        return self.head(h)


# ============ Dataset ============
class VibDS(Dataset):
    def __init__(self, X, y_idx, meta, augment=False, tta_mode=None):
        self.X = X; self.y = y_idx; self.meta = meta
        self.augment = augment; self.tta_mode = tta_mode

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx].copy()
        if self.augment:
            x = x * (0.95 + 0.10 * np.random.rand())
            x = x + 0.01 * np.random.randn(*x.shape).astype(np.float32)
            x = np.roll(x, np.random.randint(0, 64))
        elif self.tta_mode == 'noise':
            x = x + 0.01 * np.random.randn(*x.shape).astype(np.float32)
        elif self.tta_mode == 'scale_up':
            x = x * 1.02
        elif self.tta_mode == 'scale_down':
            x = x * 0.98
        return (torch.tensor(x, dtype=torch.float32).unsqueeze(0),
                torch.tensor(self.meta[idx], dtype=torch.float32),
                torch.tensor(self.y[idx], dtype=torch.long))


# ============ Meta features ============
def build_meta(df):
    nums = df[['rpm', 'load_pct', 'power_kw', 'age_years', 'temperature_c']].values.astype(np.float32)
    nums[:, 0] /= 1000.0
    nums[:, 1] /= 100.0
    nums[:, 2] /= 100.0
    nums[:, 3] /= 20.0
    nums[:, 4] /= 100.0
    cats = []
    for col, vals in [('machine_type', ['pump', 'fan', 'compressor', 'conveyor_motor']),
                      ('bearing_model', ['6205', '6206', '6305', '6308', 'NU206', '22310']),
                      ('sensor_mount', ['bearing_housing', 'motor_base'])]:
        for v in vals:
            cats.append((df[col].values == v).astype(np.float32)[:, None])
    return np.hstack([nums] + cats).astype(np.float32)


# ============ Spectrum features for diversity model ============
def build_spectrum_features(X, df):
    """Lightweight FFT band + order features (no CNN needed)."""
    S = np.abs(np.fft.rfft(X, axis=1)) ** 2
    feats = {}
    bands = [0, 50, 100, 200, 400, 800, 1025]
    for a, b in zip(bands[:-1], bands[1:]):
        feats[f'spec_{a}_{b}'] = np.log(S[:, a:b].sum(1) + 1e-9)
    rpm = df['rpm'].values / 60.0
    for h in [0.5, 1, 2, 3, 4, 5, 6, 8, 10]:
        center = h * rpm
        for k in range(-2, 3):
            idx = np.clip((center + k).astype(int), 0, 1023)
            feats[f'order_{h}_{k}'] = np.log(S[np.arange(len(X)), idx] + 1e-9)
    meta_num = df[['rpm', 'load_pct', 'power_kw', 'age_years', 'temperature_c']].values.astype(np.float32)
    for i, cname in enumerate(['rpm', 'load_pct', 'power_kw', 'age_years', 'temperature_c']):
        feats[cname] = meta_num[:, i]
    for col in ['machine_type', 'bearing_model', 'sensor_mount']:
        for v in df[col].unique():
            feats[f'{col}_{v}'] = (df[col].values == v).astype(np.float32)
    return pd.DataFrame(feats)


# ============ Metrics ============
def f1_macro(p, yt):
    pred = p.argmax(1)
    cm = np.bincount(np.asarray(yt) * K + pred, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    den = 2 * tp + cm.sum(1) - tp + cm.sum(0) - tp
    return np.mean(2 * tp / np.maximum(den, 1e-12))


# ============ LightGBM helpers ============
base_params = dict(
    objective="multiclass", num_class=K, learning_rate=0.03, num_leaves=63,
    colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
    min_child_samples=20, reg_lambda=1.0, extra_trees=True,
    class_weight="balanced", n_jobs=4, random_state=0, verbosity=-1,
)


def seed_avg_oof(X, yy, folds, params, seeds):
    oof = np.zeros((len(yy), K))
    for itr, iva in folds:
        acc = np.zeros((len(iva), K))
        for s in seeds:
            p = params.copy()
            p['random_state'] = s
            m = lgb.LGBMClassifier(n_estimators=260, **p)
            m.fit(X.iloc[itr], yy[itr])
            acc += m.predict_proba(X.iloc[iva])
        oof[iva] = acc / len(seeds)
    return oof


def seed_avg_full(X, yy, Te, params, seeds):
    acc = np.zeros((len(Te), K))
    for s in seeds:
        p = params.copy()
        p['random_state'] = s
        m = lgb.LGBMClassifier(n_estimators=260, **p)
        m.fit(X, yy)
        acc += m.predict_proba(Te)
    return acc / len(seeds)


# ============ CNN train / predict ============
def train_cnn(Xtr, ytr, Mtr, seed=0, epochs=CNN_EPOCHS, batch=128, lr=1.5e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xtr_t, Xva_t, ytr_t, yva_t, Mtr_t, Mva_t = train_test_split(
        Xtr, ytr, Mtr, test_size=0.15, stratify=ytr, random_state=seed)
    train_ds = VibDS(Xtr_t, ytr_t, Mtr_t, augment=True)
    va_ds = VibDS(Xva_t, yva_t, Mva_t, augment=False)
    tl = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=0)
    vl = DataLoader(va_ds, batch_size=256, shuffle=False, num_workers=0)
    model = ResNet1D(Mtr.shape[1]).to(device)
    class_w = torch.tensor([len(ytr_t) / (K * (ytr_t == i).sum()) for i in range(K)],
                           dtype=torch.float32).to(device)
    crit = nn.CrossEntropyLoss(weight=class_w, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_state = None
    best_f1 = 0
    for epoch in range(epochs):
        model.train()
        for xb, mb, yb in tl:
            xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb, mb), yb)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        probs = []
        with torch.no_grad():
            for xb, mb, yb in vl:
                xb, mb = xb.to(device), mb.to(device)
                probs.append(F.softmax(model(xb, mb), dim=1).cpu().numpy())
        pv = np.vstack(probs)
        f = f1_score(yva_t, pv.argmax(1), average='macro')
        if f > best_f1:
            best_f1 = f
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def predict_cnn_tta(model, X, meta, batch=256, modes=TTA_MODES):
    model.eval()
    all_p = None
    for mode in modes:
        ds = VibDS(X, np.zeros(len(X)), meta, tta_mode=mode)
        dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0)
        ps = []
        with torch.no_grad():
            for xb, mb, yb in dl:
                xb, mb = xb.to(device), mb.to(device)
                ps.append(F.softmax(model(xb, mb), dim=1).cpu().numpy())
        p = np.vstack(ps)
        all_p = p if all_p is None else all_p + p
    return all_p / len(modes)


# ============ Main ============
def main():
    # ---- Load data ----
    Xb = pd.read_pickle("features_train.pkl")
    Xr = pd.read_pickle("features_train_refined.pkl")
    Tb = pd.read_pickle("features_test.pkl")
    Tr = pd.read_pickle("features_test_refined.pkl")
    tr = pd.read_csv("train_machines.csv")
    te = pd.read_csv("test_machines.csv")
    y = tr["label"].values
    yi = np.array([LABEL2ID[v] for v in y])

    # ---- Use cleaned labels if available ----
    if os.path.exists("y_clean_relabel.npy"):
        y_clean = np.load("y_clean_relabel.npy")
        print(f"Loaded cleaned labels: {(y_clean != yi).sum()} relabeled", flush=True)
    else:
        y_clean = yi.copy()
        print("No cleaned labels found; using original labels", flush=True)
    yi_clean = y_clean.astype(int) if y_clean.dtype.kind in 'iu' else np.array([LABEL2ID[v] for v in y_clean])

    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=42)
    folds = list(skf.split(Xb, y_clean))

    # ---- LightGBM OOF on cleaned labels ----
    print("LightGBM OOF (base + refined)...", flush=True)
    ob = seed_avg_oof(Xb, yi_clean, folds, base_params, SEEDS)
    orf = seed_avg_oof(Xr, yi_clean, folds, base_params, SEEDS)
    lgb_blend_oof = 0.68 * ob + 0.32 * orf
    print(f"  base={f1_macro(ob, yi_clean):.5f} refined={f1_macro(orf, yi_clean):.5f} "
          f"blend={f1_macro(lgb_blend_oof, yi_clean):.5f}", flush=True)

    # ---- Spectrum model OOF (diversity) ----
    print("Building spectrum features...", flush=True)
    Xraw_train = np.load('train_vibration.npy').astype(np.float32)
    Xraw_test = np.load('test_vibration.npy').astype(np.float32)
    spec_tr = build_spectrum_features(Xraw_train, tr)
    spec_te = build_spectrum_features(Xraw_test, te)
    spec_oof = seed_avg_oof(spec_tr, yi_clean, folds, base_params, SEEDS)
    print(f"  spectrum OOF={f1_macro(spec_oof, yi_clean):.5f}", flush=True)

    # ---- Proper 5-fold CNN OOF (multi-seed, TTA) ----
    print("CNN 5-fold OOF (multi-seed + TTA)...", flush=True)
    Xraw = (Xraw_train - Xraw_train.mean(1, keepdims=True)) / (Xraw_train.std(1, keepdims=True) + 1e-6)
    meta_tr = build_meta(tr)
    cnn_oof = np.zeros((len(yi_clean), K))
    for fold_idx, (itr, iva) in enumerate(folds):
        print(f"  fold {fold_idx + 1}/{FOLDS}", flush=True)
        fold_probs = []
        for seed in SEEDS:
            model = train_cnn(Xraw[itr], yi_clean[itr], meta_tr[itr], seed=seed,
                              epochs=CNN_EPOCHS, batch=128)
            p_val = predict_cnn_tta(model, Xraw[iva], meta_tr[iva])
            fold_probs.append(p_val)
        cnn_oof[iva] = np.mean(fold_probs, axis=0)
    print(f"  CNN OOF={f1_macro(cnn_oof, yi_clean):.5f}", flush=True)

    # ---- Blend weight search on proper OOF (NO leakage) ----
    print("Searching blend weights on proper OOF...", flush=True)
    best = (-1.0, None)
    for w_lgb in np.arange(0.0, 1.01, 0.05):
        for w_cnn in np.arange(0.0, 1.01 - w_lgb, 0.05):
            w_spec = 1.0 - w_lgb - w_cnn
            p = w_lgb * lgb_blend_oof + w_cnn * cnn_oof + w_spec * spec_oof
            s = w_lgb + w_cnn + w_spec
            if s > 0:
                p = p / s
            f = f1_macro(p, yi_clean)
            if f > best[0]:
                best = (f, (w_lgb, w_cnn, w_spec))
    wl, wc, ws = best[1]
    print(f"Best blend OOF: {best[0]:.5f} weights (lgb,cnn,spec)={best[1]}", flush=True)

    # ---- Class multiplier calibration on blended OOF ----
    blended_oof = wl * lgb_blend_oof + wc * cnn_oof + ws * spec_oof
    s = wl + wc + ws
    if s > 0:
        blended_oof = blended_oof / s
    mult = np.ones(K)
    best_f = f1_macro(blended_oof * mult, yi_clean)
    for _ in range(4):
        improved = False
        for j in range(K):
            best_m = 1.0
            best_fj = best_f
            for m in np.arange(0.85, 1.16, 0.01):
                mt = mult.copy()
                mt[j] = m
                f = f1_macro(blended_oof * mt, yi_clean)
                if f > best_fj:
                    best_fj = f
                    best_m = m
            mult[j] = best_m
            if best_fj > best_f:
                best_f = best_fj
                improved = True
        if not improved:
            break
    print(f"Calibrated OOF: {best_f:.5f} mult={mult}", flush=True)

    # ---- Final test predictions ----
    print("Final test predictions...", flush=True)
    tb = seed_avg_full(Xb, yi_clean, Tb, base_params, SEEDS)
    trf = seed_avg_full(Xr, yi_clean, Tr, base_params, SEEDS)
    lgb_test = 0.68 * tb + 0.32 * trf

    spec_test = seed_avg_full(spec_tr, yi_clean, spec_te, base_params, SEEDS)

    Xraw_te = (Xraw_test - Xraw_test.mean(1, keepdims=True)) / (Xraw_test.std(1, keepdims=True) + 1e-6)
    meta_te = build_meta(te)

    cnn_test_probs = []
    for seed in SEEDS:
        model = train_cnn(Xraw, yi_clean, meta_tr, seed=seed, epochs=CNN_EPOCHS, batch=128)
        p_te = predict_cnn_tta(model, Xraw_te, meta_te)
        cnn_test_probs.append(p_te)
    cnn_test = np.mean(cnn_test_probs, axis=0)

    ptest = wl * lgb_test + wc * cnn_test + ws * spec_test
    s = wl + wc + ws
    if s > 0:
        ptest = ptest / s
    ptest = ptest * mult.reshape(1, -1)
    pred = np.array(LABELS)[ptest.argmax(1)]

    sub = pd.DataFrame({"id": te["id"], "label": pred})
    sub.to_csv("submission_push_high.csv", index=False)
    print(sub["label"].value_counts().to_string())
    print("Saved submission_push_high.csv", flush=True)


if __name__ == "__main__":
    main()
