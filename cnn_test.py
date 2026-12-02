import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

torch.set_num_threads(4)
torch.manual_seed(0)
np.random.seed(0)

X = np.load('train_spec.npy')
meta = pd.read_csv('train_machines.csv')
y = meta['label'].values
labels = sorted(np.unique(y))
yidx = np.array([labels.index(v) for v in y])

# metadata matrix
nums = meta[['rpm', 'load_pct', 'power_kw', 'age_years', 'temperature_c']].values.astype(np.float32)
nums[:, 0] /= 1000.0; nums[:, 1] /= 100.0; nums[:, 2] /= 100.0
nums[:, 3] /= 20.0; nums[:, 4] /= 100.0
cats = []
for col, vals in [('machine_type', ['pump', 'fan', 'compressor', 'conveyor_motor']),
                  ('bearing_model', ['6205', '6206', '6305', '6308', 'NU206', '22310']),
                  ('sensor_mount', ['bearing_housing', 'motor_base'])]:
    for v in vals:
        cats.append((meta[col].values == v).astype(np.float32)[:, None])
M = np.hstack([nums] + cats).astype(np.float32)

Xtr, Xva, Mtr, Mva, ytr, yva = train_test_split(
    X, M, yidx, test_size=0.2, stratify=yidx, random_state=42)

# standardize spectrum channels using training stats
mu = Xtr.mean(axis=(0, 2), keepdims=True)
sd = Xtr.std(axis=(0, 2), keepdims=True) + 1e-6
Xtr = (Xtr - mu) / sd
Xva = (Xva - mu) / sd
mmu = Mtr.mean(0, keepdims=True); msd = Mtr.std(0, keepdims=True) + 1e-6
Mtr = (Mtr - mmu) / msd; Mva = (Mva - mmu) / msd

class Net(nn.Module):
    def __init__(self, meta_dim):
        super().__init__()
        def block(cin, cout, k):
            return nn.Sequential(
                nn.Conv1d(cin, cout, k, padding=k // 2, bias=False),
                nn.BatchNorm1d(cout), nn.GELU())
        self.b1 = block(2, 32, 9)
        self.b2 = block(32, 64, 7)
        self.b3 = block(64, 128, 5)
        self.b4 = block(128, 256, 3)
        self.pool = nn.MaxPool1d(2)
        self.drop = nn.Dropout(0.25)
        self.head = nn.Sequential(
            nn.Linear(512 + meta_dim, 256), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(256, 5))

    def forward(self, x, m):
        h = self.pool(self.b1(x))
        h = self.pool(self.b2(h))
        h = self.pool(self.b3(h))
        h = self.b4(h)
        h = torch.cat([h.mean(-1), h.max(-1).values], dim=1)
        h = torch.cat([h, m], dim=1)
        return self.head(self.drop(h))

device = torch.device('cpu')
model = Net(M.shape[1]).to(device)
class_w = torch.tensor([len(ytr) / (5 * (ytr == i).sum()) for i in range(5)], dtype=torch.float32)
crit = nn.CrossEntropyLoss(weight=class_w, label_smoothing=0.05)
opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)

Xtr_t = torch.tensor(Xtr); Xva_t = torch.tensor(Xva)
Mtr_t = torch.tensor(Mtr); Mva_t = torch.tensor(Mva)
ytr_t = torch.tensor(ytr, dtype=torch.long); yva_t = torch.tensor(yva, dtype=torch.long)
bs = 128
best_f1 = 0; best_epoch = -1
t0 = time.time()
for epoch in range(30):
    model.train()
    perm = torch.randperm(len(Xtr_t))
    tot = 0.0
    for i in range(0, len(perm), bs):
        idx = perm[i:i + bs]
        xb = Xtr_t[idx].clone()
        # augmentation: amplitude scaling + small noise
        scale = (0.9 + 0.2 * torch.rand(len(idx), 1, 1))
        xb = xb * scale + 0.02 * torch.randn_like(xb)
        mb = Mtr_t[idx] + 0.01 * torch.randn_like(Mtr_t[idx])
        yb = ytr_t[idx]
        opt.zero_grad()
        out = model(xb, mb)
        loss = crit(out, yb)
        loss.backward()
        opt.step()
        tot += loss.item() * len(idx)
    sched.step()
    model.eval()
    with torch.no_grad():
        p = model(Xva_t, Mva_t).softmax(1).numpy()
    f1 = f1_score(yva, p.argmax(1), average='macro')
    if f1 > best_f1:
        best_f1 = f1; best_epoch = epoch; torch.save(model.state_dict(), 'cnn_best.pt')
    print(f'epoch {epoch:02d} loss={tot/len(Xtr_t):.4f} val_f1={f1:.5f} best={best_f1:.5f} time={time.time()-t0:.0f}s', flush=True)
print('best', best_f1, 'epoch', best_epoch)
