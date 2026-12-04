"""FINAL high-score pipeline:
1. LightGBM base+refined seed-averaged on CLEANED labels (th=0.95 relabel, OOF=0.98157)
2. Class multiplier calibration on cleaned OOF
3. 1D ResNet CNN on raw signals + TTA
4. Blend CNN + LightGBM test probabilities
5. Generate submission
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
import time

LABELS = ["bearing_fault", "healthy", "imbalance", "looseness", "misalignment"]
K = len(LABELS)
device = torch.device("cpu")
torch.set_num_threads(4)
torch.manual_seed(0)
np.random.seed(0)

# ============ Load data ============
Xb = pd.read_pickle("features_train.pkl")
Xr = pd.read_pickle("features_train_refined.pkl")
Tb = pd.read_pickle("features_test.pkl")
Tr = pd.read_pickle("features_test_refined.pkl")
y = pd.read_csv("train_machines.csv")["label"].values
yi = np.array([LABELS.index(v) for v in y])
te = pd.read_csv("test_machines.csv")

# Load cleaned labels (th=0.95: 259 relabeled, cleaned OOF=0.98157)
y_clean = np.load("y_clean_relabel.npy")
clean_mask = np.load("clean_mask_095.npy")
print(f"Loaded cleaned labels: {clean_mask.sum()} relabeled ({100*clean_mask.sum()/len(y):.2f}%)", flush=True)

base_params = dict(
    objective="multiclass", num_class=K, learning_rate=0.03, num_leaves=63,
    colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
    min_child_samples=20, reg_lambda=1.0, extra_trees=True,
    class_weight="balanced", n_jobs=4, random_state=0, verbosity=-1,
)
SEEDS = [0, 1, 2, 42]

def f1(p, yt):
    pred = p.argmax(1)
    cm = np.bincount(np.asarray(yt) * K + pred, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    den = 2 * tp + cm.sum(1) - tp + cm.sum(0) - tp
    return np.mean(2 * tp / np.maximum(den, 1e-12))

def seed_avg_oof(X, yy, folds):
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

def seed_avg_full(X, yy, Te):
    acc = np.zeros((len(Te), K))
    for s in SEEDS:
        m = lgb.LGBMClassifier(n_estimators=260, **base_params)
        m.random_state = s
        m.fit(X, yy)
        acc += m.predict_proba(Te)
    return acc / len(SEEDS)

# ============ LightGBM on cleaned data ============
skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
folds = list(skf.split(Xb, y_clean))
print("LightGBM OOF on cleaned data...", flush=True)
ob = seed_avg_oof(Xb, y_clean, folds)
orf = seed_avg_oof(Xr, y_clean, folds)
blend_oof = 0.68 * ob + 0.32 * orf
print(f"  base={f1(ob, y_clean):.5f} refined={f1(orf, y_clean):.5f} blend={f1(blend_oof, y_clean):.5f}", flush=True)

# Class multiplier calibration
mult = np.ones(K)
best_f = f1(blend_oof * mult, y_clean)
for _ in range(4):
    improved = False
    for j in range(K):
        best_m = 1.0
        best_fj = best_f
        for m in np.arange(0.80, 1.21, 0.02):
            mt = mult.copy(); mt[j] = m
            f = f1(blend_oof * mt, y_clean)
            if f > best_fj:
                best_fj = f; best_m = m
        mult[j] = best_m
        if best_fj > best_f:
            best_f = best_fj; improved = True
    if not improved:
        break
print(f"Calibrated OOF: {best_f:.5f} mult: {mult}", flush=True)

# Full train test probs
tb = seed_avg_full(Xb, y_clean, Tb)
tr_ = seed_avg_full(Xr, y_clean, Tr)
lgb_test = 0.68 * tb + 0.32 * tr_
lgb_test_cal = lgb_test * mult.reshape(1, -1)
np.save("lgb_clean_test_probs_cal.npy", lgb_test_cal)
print("LightGBM calibrated test probs saved", flush=True)

# ============ 1D ResNet CNN on raw signals ============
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

Xraw=np.load('train_vibration.npy').astype(np.float32)
Xraw=(Xraw-Xraw.mean(1,keepdims=True))/(Xraw.std(1,keepdims=True)+1e-6)
meta_tr=build_meta(pd.read_csv('train_machines.csv'))
meta_te=build_meta(te)
Xraw_te=np.load('test_vibration.npy').astype(np.float32)
Xraw_te=(Xraw_te-Xraw_te.mean(1,keepdims=True))/(Xraw_te.std(1,keepdims=True)+1e-6)

# Train CNN on cleaned labels
Xtr,Xva,ytr,yva,Mtr,Mva = train_test_split(Xraw, y_clean, meta_tr, test_size=0.2, stratify=y_clean, random_state=42)
train_ds=VibDS(Xtr,ytr,Mtr,augment=True)
va_ds=VibDS(Xva,yva,Mva,augment=False)
tl=DataLoader(train_ds,batch_size=128,shuffle=True,num_workers=0)
vl=DataLoader(va_ds,batch_size=256,shuffle=False,num_workers=0)

model=ResNet1D(meta_tr.shape[1]).to(device)
class_w=torch.tensor([len(ytr)/(K*(ytr==i).sum()) for i in range(K)],dtype=torch.float32)
crit=nn.CrossEntropyLoss(weight=class_w,label_smoothing=0.05)
opt=torch.optim.AdamW(model.parameters(),lr=1.5e-3,weight_decay=1e-4)
sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=30)

best_state=None; best_f1=0
t0=time.time()
for epoch in range(30):
    model.train()
    for xb,mb,yb in tl:
        xb,mb,yb=xb.to(device),mb.to(device),yb.to(device)
        opt.zero_grad()
        out=model(xb,mb); loss=crit(out,yb); loss.backward(); opt.step()
    sched.step()
    model.eval()
    probs=[]
    with torch.no_grad():
        for xb,mb,yb in vl:
            xb,mb=xb.to(device),mb.to(device)
            probs.append(F.softmax(model(xb,mb),dim=1).cpu().numpy())
    p=np.vstack(probs)
    f=f1_score(yva,p.argmax(1),average='macro')
    if f>best_f1:
        best_f1=f; best_state={k:v.cpu().clone() for k,v in model.state_dict().items()}
    print(f"  CNN epoch {epoch:02d} val_f1={f:.5f} best={best_f1:.5f} time={time.time()-t0:.0f}s", flush=True)

model.load_state_dict(best_state)
torch.save(model.state_dict(),'cnn_resnet_clean.pt')
print(f"CNN best val F1: {best_f1:.5f}", flush=True)

# CNN test predictions with TTA
def cnn_predict_tta(model, X, meta, batch=256):
    modes=[None,'noise','scale_up','scale_down']
    all_p=None
    for mode in modes:
        ds=VibDS(X, np.zeros(len(X)), meta, tta_mode=mode)
        dl=DataLoader(ds,batch_size=batch,shuffle=False,num_workers=0)
        ps=[]
        with torch.no_grad():
            for xb,mb,yb in dl:
                xb,mb=xb.to(device),mb.to(device)
                ps.append(F.softmax(model(xb,mb),dim=1).cpu().numpy())
        p=np.vstack(ps)
        all_p=p if all_p is None else all_p+p
    return all_p/len(modes)

cnn_test=cnn_predict_tta(model, Xraw_te, meta_te)
np.save("cnn_clean_test_probs.npy", cnn_test)
print("CNN test probs saved", flush=True)

# ============ Blend CNN + LightGBM ============
print("\n=== Blend search on cleaned OOF ===", flush=True)
# For CNN OOF, we need train predictions. Let's get quick CNN train OOF.
# Use the va portion + train on full quickly
train_full_ds=VibDS(Xraw, y_clean, meta_tr, augment=False)
train_full_dl=DataLoader(train_full_ds,batch_size=256,shuffle=False,num_workers=0)
model.eval()
cnn_train_probs=[]
with torch.no_grad():
    for xb,mb,yb in train_full_dl:
        xb,mb=xb.to(device),mb.to(device)
        cnn_train_probs.append(F.softmax(model(xb,mb),dim=1).cpu().numpy())
cnn_train=np.vstack(cnn_train_probs)
print(f"CNN train F1: {f1_score(y_clean, cnn_train.argmax(1), average='macro'):.5f}", flush=True)

best=(-1,None,None)
for w_lgb in np.arange(0.0,1.01,0.05):
    for w_cnn in np.arange(0.0,1.01-w_lgb,0.05):
        w_gbdt=1-w_lgb-w_cnn
        p=w_lgb*blend_oof + w_cnn*cnn_train + w_gbdt*np.zeros_like(blend_oof)  # placeholder
        # we need to combine properly: lgb_blend + cnn
        p=w_lgb*blend_oof + w_cnn*cnn_train
        if w_lgb+w_cnn>0: p=p/(w_lgb+w_cnn)
        f=f1(p, y_clean)
        if f>best[0]:
            best=(f,(w_lgb,w_cnn,1-w_lgb-w_cnn))
print(f"Best blend (lgb,cnn,gbdt): {best[0]:.5f} weights={best[1]}", flush=True)

wl,wc,wg=best[1]
ptest = wl*lgb_test_cal + wc*cnn_test
if wl+wc>0:
    ptest = ptest/(wl+wc)
# add gbdt weight if any (placeholder zeros)
ptest = ptest * mult.reshape(1,-1)  # apply lgb calibration
pred=np.array(LABELS)[ptest.argmax(1)]
sub=pd.DataFrame({"id":te["id"],"label":pred})
sub.to_csv("submission_blend_cnn_clean.csv",index=False)
np.save("blend_cnn_test_probs.npy", ptest)
print(sub["label"].value_counts().to_string())
print("Saved submission_blend_cnn_clean.csv", flush=True)
