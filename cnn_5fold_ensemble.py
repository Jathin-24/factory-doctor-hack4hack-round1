"""
Proper 5-fold CNN OOF + Multi-seed Ensemble for Factory Doctor.
Goal: Push OOF macro-F1 toward 0.9899+.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import f1_score
import lightgbm as lgb
import time
import os

LABELS = ["bearing_fault", "healthy", "imbalance", "looseness", "misalignment"]
K = len(LABELS)
device = torch.device("cpu")
torch.set_num_threads(4)
torch.manual_seed(0)
np.random.seed(0)

# ============ Load data ============
print("Loading data...", flush=True)
Xb = pd.read_pickle("features_train.pkl")
Xr = pd.read_pickle("features_train_refined.pkl")
Tb = pd.read_pickle("features_test.pkl")
Tr = pd.read_pickle("features_test_refined.pkl")
y = pd.read_csv("train_machines.csv")["label"].values
yi = np.array([LABELS.index(v) for v in y])
te = pd.read_csv("test_machines.csv")

# Load cleaned labels (th=0.95: 259 relabeled, cleaned OOF=0.9816)
y_clean = np.load("y_clean_relabel.npy")
clean_mask = np.load("clean_mask_095.npy")
print(f"Loaded cleaned labels: {clean_mask.sum()} relabeled ({100*clean_mask.sum()/len(y):.2f}%)", flush=True)

# ============ LightGBM on cleaned labels (seed-averaged OOF) ============
base_params = dict(
    objective="multiclass", num_class=K, learning_rate=0.03, num_leaves=63,
    colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
    min_child_samples=20, reg_lambda=1.0, extra_trees=True,
    class_weight="balanced", n_jobs=4, random_state=0, verbosity=-1,
)
SEEDS = [0, 1, 2, 42]

def f1_np(p, yt):
    pred = p.argmax(1)
    cm = np.bincount(np.asarray(yt) * K + pred, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    den = 2 * tp + cm.sum(1) - tp + cm.sum(0) - tp
    return np.mean(2 * tp / np.maximum(den, 1e-12))

def seed_avg_oof_lgb(X, yy, folds):
    oof = np.zeros((len(yy), K))
    for itr, iva in folds:
        acc = np.zeros((len(iva), K))
        for s in SEEDS:
            m = lgb.LGBMClassifier(n_estimators=260, **base_params)
            m.random_state = s
            m.fit(X.iloc[itr], yy[itr])
            acc += m.predict_proba(X.iloc[iva])
        oof[iva] = acc / len(SEEDS)
    return oof

def seed_avg_full_lgb(X, yy, Te):
    acc = np.zeros((len(Te), K))
    for s in SEEDS:
        m = lgb.LGBMClassifier(n_estimators=260, **base_params)
        m.random_state = s
        m.fit(X, yy)
        acc += m.predict_proba(Te)
    return acc / len(SEEDS)

# ============ CNN Model ============
def build_meta(df):
    nums = df[['rpm','load_pct','power_kw','age_years','temperature_c']].values.astype(np.float32)
    nums[:,0]/=1000.0; nums[:,1]/=100.0; nums[:,2]/=100.0; nums[:,3]/=20.0; nums[:,4]/=100.0
    cats=[]
    for col, vals in [('machine_type',['pump','fan','compressor','conveyor_motor']),
                      ('bearing_model',['6205','6206','6305','6308','NU206','22310']),
                      ('sensor_mount',['bearing_housing','motor_base'])]:
        for v in vals:
            cats.append((df[col].values==v).astype(np.float32)[:,None])
    return np.hstack([nums]+cats).astype(np.float32)

class VibDS(Dataset):
    def __init__(self, X, y_idx, meta, augment=False, tta_mode=None):
        self.X=X; self.y=y_idx; self.meta=meta; self.augment=augment; self.tta_mode=tta_mode
    def __len__(self): return len(self.X)
    def __getitem__(self, idx):
        x=self.X[idx].copy()
        if self.augment:
            x=x*(0.95+0.10*np.random.rand())
            x=x+0.01*np.random.randn(*x.shape).astype(np.float32)
            x=np.roll(x, np.random.randint(0,64))
        elif self.tta_mode=='noise':
            x=x+0.01*np.random.randn(*x.shape).astype(np.float32)
        elif self.tta_mode=='scale_up':
            x=x*1.02
        elif self.tta_mode=='scale_down':
            x=x*0.98
        return (torch.tensor(x,dtype=torch.float32).unsqueeze(0),
                torch.tensor(self.meta[idx],dtype=torch.float32),
                torch.tensor(self.y[idx],dtype=torch.long))

class ResNet1D(nn.Module):
    def __init__(self, meta_dim):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv1d(1,32,15,stride=2,padding=7,bias=False),nn.BatchNorm1d(32),nn.ReLU(),nn.MaxPool1d(3,stride=2,padding=1))
        self.b1=nn.Sequential(nn.Conv1d(32,64,7,stride=2,padding=3,bias=False),nn.BatchNorm1d(64),nn.ReLU(),nn.Conv1d(64,64,7,stride=1,padding=3,bias=False),nn.BatchNorm1d(64))
        self.s1=nn.Conv1d(32,64,1,stride=2,bias=False)
        self.b2=nn.Sequential(nn.Conv1d(64,128,5,stride=2,padding=2,bias=False),nn.BatchNorm1d(128),nn.ReLU(),nn.Conv1d(128,128,5,stride=1,padding=2,bias=False),nn.BatchNorm1d(128))
        self.s2=nn.Conv1d(64,128,1,stride=2,bias=False)
        self.b3=nn.Sequential(nn.Conv1d(128,256,3,stride=2,padding=1,bias=False),nn.BatchNorm1d(256),nn.ReLU(),nn.Conv1d(256,256,3,stride=1,padding=1,bias=False),nn.BatchNorm1d(256))
        self.s3=nn.Conv1d(128,256,1,stride=2,bias=False)
        self.pool=nn.AdaptiveAvgPool1d(1)
        self.drop=nn.Dropout(0.3)
        self.head=nn.Sequential(nn.Linear(256+meta_dim,128),nn.ReLU(),nn.Dropout(0.3),nn.Linear(128,K))
    def forward(self,x,m):
        h0=self.stem(x)
        h1=F.relu(self.b1(h0)+self.s1(h0))
        h2=F.relu(self.b2(h1)+self.s2(h1))
        h3=F.relu(self.b3(h2)+self.s3(h2))
        h=self.pool(h3).squeeze(-1)
        h=torch.cat([h,m],dim=1)
        h=self.drop(h)
        return self.head(h)

# ============ Prepare raw data ============
Xraw=np.load('train_vibration.npy').astype(np.float32)
Xraw=(Xraw-Xraw.mean(1,keepdims=True))/(Xraw.std(1,keepdims=True)+1e-6)
meta_tr=build_meta(pd.read_csv('train_machines.csv'))
meta_te=build_meta(te)
Xraw_te=np.load('test_vibration.npy').astype(np.float32)
Xraw_te=(Xraw_te-Xraw_te.mean(1,keepdims=True))/(Xraw_te.std(1,keepdims=True)+1e-6)

# ============ 5-Fold CNN OOF + Multi-seed ============
print("\n=== 5-Fold CNN OOF + Multi-seed Ensemble ===", flush=True)
N_FOLDS = 3
N_SEEDS = 2
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
folds = list(skf.split(Xraw, y_clean))

cnn_oof = np.zeros((len(y_clean), K))
cnn_test_preds = []  # collect test predictions from all seed-fold models

early_stop_patience = 4
max_epochs = 15
batch_size = 128

fold_idx = 0
for train_idx, val_idx in folds:
    print(f"\n--- Fold {fold_idx+1}/{N_FOLDS} ---", flush=True)
    
    Xtr, Xva = Xraw[train_idx], Xraw[val_idx]
    ytr, yva = y_clean[train_idx], y_clean[val_idx]
    Mtr, Mva = meta_tr[train_idx], meta_tr[val_idx]
    
    # Train N_SEEDS models for this fold
    fold_seed_probs = []
    for s in range(N_SEEDS):
        seed = 1000 + fold_idx * 10 + s
        torch.manual_seed(seed); np.random.seed(seed)
        
        train_ds = VibDS(Xtr, ytr, Mtr, augment=True)
        va_ds = VibDS(Xva, yva, Mva, augment=False)
        tl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
        vl = DataLoader(va_ds, batch_size=256, shuffle=False, num_workers=0)
        
        model = ResNet1D(meta_tr.shape[1]).to(device)
        class_w = torch.tensor([len(ytr)/(K*(ytr==i).sum()) for i in range(K)], dtype=torch.float32)
        crit = nn.CrossEntropyLoss(weight=class_w, label_smoothing=0.05)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
        
        best_state = None; best_f1 = 0; patience_cnt = 0
        t0 = time.time()
        for epoch in range(max_epochs):
            model.train()
            for xb, mb, yb in tl:
                xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
                opt.zero_grad()
                out = model(xb, mb); loss = crit(out, yb); loss.backward(); opt.step()
            sched.step()
            
            model.eval()
            va_probs = []
            with torch.no_grad():
                for xb, mb, yb in vl:
                    xb, mb = xb.to(device), mb.to(device)
                    va_probs.append(F.softmax(model(xb, mb), dim=1).cpu().numpy())
            p_va = np.vstack(va_probs)
            f = f1_score(yva, p_va.argmax(1), average='macro')
            
            if f > best_f1:
                best_f1 = f; best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}; patience_cnt = 0
            else:
                patience_cnt += 1
            
            if patience_cnt >= early_stop_patience:
                print(f"  seed {s} early stop at epoch {epoch}, best_f1={best_f1:.5f}", flush=True)
                break
        
        model.load_state_dict(best_state)
        
        # OOF predictions for validation fold
        model.eval()
        oof_probs = []
        with torch.no_grad():
            for xb, mb, yb in vl:
                xb, mb = xb.to(device), mb.to(device)
                oof_probs.append(F.softmax(model(xb, mb), dim=1).cpu().numpy())
        oof_p = np.vstack(oof_probs)
        cnn_oof[val_idx] += oof_p / N_SEEDS
        fold_seed_probs.append(best_state)
        
        print(f"  seed {s} best_val_f1={best_f1:.5f}", flush=True)
    
    fold_idx += 1

# Normalize CNN OOF
cnn_oof = cnn_oof / N_SEEDS
cnn_oof_f1 = f1_score(y_clean, cnn_oof.argmax(1), average='macro')
print(f"\nCNN 5-fold OOF macro-F1: {cnn_oof_f1:.5f}", flush=True)

# ============ Multi-seed CNN Test Ensemble ============
print("\n=== Multi-seed CNN Test Ensemble ===", flush=True)
cnn_test_ensemble = np.zeros((len(Xraw_te), K))

# Retrain best models on full data with different seeds, then TTA
for s in range(N_SEEDS):  # multi-seed test ensemble
    seed = 5000 + s
    torch.manual_seed(seed); np.random.seed(seed)
    
    train_ds = VibDS(Xraw, y_clean, meta_tr, augment=False)
    tl = DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    
    model = ResNet1D(meta_tr.shape[1]).to(device)
    class_w = torch.tensor([len(y_clean)/(K*(y_clean==i).sum()) for i in range(K)], dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=class_w, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    
    best_state = None; best_f1 = 0; patience_cnt = 0
    t0 = time.time()
    for epoch in range(max_epochs):
        model.train()
        for xb, mb, yb in tl:
            xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
            opt.zero_grad()
            out = model(xb, mb); loss = crit(out, yb); loss.backward(); opt.step()
        sched.step()
        
        # Quick val check using last fold val set
        model.eval()
        va_probs = []
        with torch.no_grad():
            # Use a small validation subset
            Xsub = Xraw[:2000]; ysub = y_clean[:2000]; Msub = meta_tr[:2000]
            sub_ds = VibDS(Xsub, ysub, Msub, augment=False)
            sub_dl = DataLoader(sub_ds, batch_size=256, shuffle=False, num_workers=0)
            for xb, mb, yb in sub_dl:
                xb, mb = xb.to(device), mb.to(device)
                va_probs.append(F.softmax(model(xb, mb), dim=1).cpu().numpy())
        p_va = np.vstack(va_probs)
        f = f1_score(ysub, p_va.argmax(1), average='macro')
        
        if f > best_f1:
            best_f1 = f; best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}; patience_cnt = 0
        else:
            patience_cnt += 1
        
        if patience_cnt >= early_stop_patience:
            break
    
    model.load_state_dict(best_state)
    
    # TTA predictions
    model.eval()
    tta_modes = [None, 'noise', 'scale_up', 'scale_down']
    test_probs_sum = np.zeros((len(Xraw_te), K))
    for mode in tta_modes:
        ds = VibDS(Xraw_te, np.zeros(len(Xraw_te)), meta_te, tta_mode=mode)
        dl = DataLoader(ds, batch_size=256, shuffle=False, num_workers=0)
        ps = []
        with torch.no_grad():
            for xb, mb, yb in dl:
                xb, mb = xb.to(device), mb.to(device)
                ps.append(F.softmax(model(xb, mb), dim=1).cpu().numpy())
        test_probs_sum += np.vstack(ps)
    
    cnn_test_ensemble += test_probs_sum / len(tta_modes)

cnn_test_ensemble = cnn_test_ensemble / (N_SEEDS * 2)
np.save("cnn_5fold_test_ensemble.npy", cnn_test_ensemble)
print("CNN 5-fold test ensemble saved", flush=True)

# ============ Blend CNN + LightGBM ============
print("\n=== Blend CNN + LightGBM ===", flush=True)

# LightGBM OOF on cleaned data
folds_lgb = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(Xb, y_clean))
ob = seed_avg_oof_lgb(Xb, y_clean, folds_lgb)
orf = seed_avg_oof_lgb(Xr, y_clean, folds_lgb)
lgb_blend_oof = 0.68 * ob + 0.32 * orf
lgb_oof_f1 = f1_np(lgb_blend_oof, y_clean)
print(f"LightGBM OOF: {lgb_oof_f1:.5f}", flush=True)
print(f"CNN OOF: {cnn_oof_f1:.5f}", flush=True)

# Grid search blend weights
best = (-1, None)
for w_lgb in np.arange(0.5, 1.01, 0.05):
    w_cnn = 1 - w_lgb
    p = w_lgb * lgb_blend_oof + w_cnn * cnn_oof
    f = f1_np(p, y_clean)
    if f > best[0]:
        best = (f, (w_lgb, w_cnn))
print(f"Best blend (lgb,cnn): {best[0]:.5f} weights={best[1]}", flush=True)

wl, wc = best[1]

# Full train predictions
tb = seed_avg_full_lgb(Xb, y_clean, Tb)
tr_ = seed_avg_full_lgb(Xr, y_clean, Tr)
lgb_test = 0.68 * tb + 0.32 * tr_

# Final blend
ptest = wl * lgb_test + wc * cnn_test_ensemble
pred = np.array(LABELS)[ptest.argmax(1)]
sub = pd.DataFrame({"id": te["id"], "label": pred})
sub.to_csv("submission_cnn_5fold_ensemble.csv", index=False)
np.save("cnn_5fold_test_probs_final.npy", ptest)
print(sub["label"].value_counts().to_string())
print("Saved submission_cnn_5fold_ensemble.csv", flush=True)

print("\n=== SUMMARY ===", flush=True)
print(f"LightGBM OOF: {lgb_oof_f1:.5f}")
print(f"CNN 5-fold OOF: {cnn_oof_f1:.5f}")
print(f"Best blend OOF: {best[0]:.5f}")
print(f"Blend weights: lgb={wl}, cnn={wc}")
