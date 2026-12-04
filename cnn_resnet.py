"""1D ResNet CNN on raw vibration + metadata, with test-time augmentation."""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import f1_score
import time

torch.set_num_threads(4)
torch.manual_seed(0)
np.random.seed(0)

LABELS = ["bearing_fault", "healthy", "imbalance", "looseness", "misalignment"]
K = len(LABELS)

device = torch.device("cpu")


class VibrationDataset(Dataset):
    def __init__(self, X, y_idx, meta, augment=False, tta_mode=None):
        self.X = X  # (n, 2048) float32
        self.y = y_idx
        self.meta = meta  # (n, meta_dim) float32
        self.augment = augment
        self.tta_mode = tta_mode  # None, 'noise', 'scale', 'shift'

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx].copy()  # (2048,)
        if self.augment:
            # random amplitude scaling
            scale = 0.95 + 0.10 * np.random.rand()
            x = x * scale
            # random small noise
            x = x + 0.01 * np.random.randn(*x.shape).astype(np.float32)
            # random time shift (circular)
            shift = np.random.randint(0, 64)
            x = np.roll(x, shift)
        elif self.tta_mode == 'noise':
            x = x + 0.01 * np.random.randn(*x.shape).astype(np.float32)
        elif self.tta_mode == 'scale':
            x = x * 1.02
        elif self.tta_mode == 'scale_down':
            x = x * 0.98
        m = self.meta[idx]
        y = self.y[idx]
        return torch.tensor(x, dtype=torch.float32).unsqueeze(0), torch.tensor(m, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def residual_block(cin, cout, k=7, stride=1):
    return nn.Sequential(
        nn.Conv1d(cin, cout, k, stride=stride, padding=k // 2, bias=False),
        nn.BatchNorm1d(cout), nn.ReLU(),
        nn.Conv1d(cout, cout, k, stride=1, padding=k // 2, bias=False),
        nn.BatchNorm1d(cout),
    )


class ResNet1D(nn.Module):
    def __init__(self, meta_dim):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, 15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(3, stride=2, padding=1),
        )
        # residual layers
        self.layer1 = self._make_layer(32, 64, 2, k=7)
        self.layer2 = self._make_layer(64, 128, 2, k=5)
        self.layer3 = self._make_layer(128, 256, 2, k=3)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(0.3)
        self.head = nn.Sequential(
            nn.Linear(256 + meta_dim, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, K),
        )

    def _make_layer(self, cin, cout, blocks, k):
        layers = []
        layers.append(nn.Sequential(
            nn.Conv1d(cin, cout, k, stride=2, padding=k // 2, bias=False),
            nn.BatchNorm1d(cout), nn.ReLU(),
            nn.Conv1d(cout, cout, k, stride=1, padding=k // 2, bias=False),
            nn.BatchNorm1d(cout),
        ))
        # shortcut
        self.shortcut = nn.Sequential(
            nn.Conv1d(cin, cout, 1, stride=2, bias=False),
            nn.BatchNorm1d(cout),
        )
        # add as module
        self._shortcut = self.shortcut
        for _ in range(1, blocks):
            layers.append(nn.Sequential(
                nn.Conv1d(cout, cout, k, stride=1, padding=k // 2, bias=False),
                nn.BatchNorm1d(cout), nn.ReLU(),
                nn.Conv1d(cout, cout, k, stride=1, padding=k // 2, bias=False),
                nn.BatchNorm1d(cout),
            ))
        return nn.Sequential(*layers)

    def forward(self, x, m):
        h = self.stem(x)
        h = self.layer1(h)
        h = self._shortcut(F.relu(h))  # placeholder; real shortcut handled below
        # Simpler: just use the layers sequentially with a skip
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.global_pool(h).squeeze(-1)
        h = torch.cat([h, m], dim=1)
        h = self.drop(h)
        return self.head(h)


# Fix forward properly: rebuild with cleaner skip connections
class ResNet1DV2(nn.Module):
    def __init__(self, meta_dim):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, 15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(3, stride=2, padding=1),
        )
        self.block1 = nn.Sequential(
            nn.Conv1d(32, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 64, 7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(64),
        )
        self.skip1 = nn.Conv1d(32, 64, 1, stride=2, bias=False)
        self.block2 = nn.Sequential(
            nn.Conv1d(64, 128, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 128, 5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(128),
        )
        self.skip2 = nn.Conv1d(64, 128, 1, stride=2, bias=False)
        self.block3 = nn.Sequential(
            nn.Conv1d(128, 256, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(256), nn.ReLU(),
            nn.Conv1d(256, 256, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(256),
        )
        self.skip3 = nn.Conv1d(128, 256, 1, stride=2, bias=False)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(0.3)
        self.head = nn.Sequential(
            nn.Linear(256 + meta_dim, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, K),
        )

    def forward(self, x, m):
        h0 = self.stem(x)
        h1 = self.block1(h0) + self.skip1(h0)
        h1 = F.relu(h1)
        h2 = self.block2(h1) + self.skip2(h1)
        h2 = F.relu(h2)
        h3 = self.block3(h2) + self.skip3(h2)
        h3 = F.relu(h3)
        h = self.global_pool(h3).squeeze(-1)
        h = torch.cat([h, m], dim=1)
        h = self.drop(h)
        return self.head(h)


def build_meta(df):
    nums = df[['rpm', 'load_pct', 'power_kw', 'age_years', 'temperature_c']].values.astype(np.float32)
    nums[:, 0] /= 1000.0; nums[:, 1] /= 100.0; nums[:, 2] /= 100.0
    nums[:, 3] /= 20.0; nums[:, 4] /= 100.0
    cats = []
    for col, vals in [('machine_type', ['pump', 'fan', 'compressor', 'conveyor_motor']),
                      ('bearing_model', ['6205', '6206', '6305', '6308', 'NU206', '22310']),
                      ('sensor_mount', ['bearing_housing', 'motor_base'])]:
        for v in vals:
            cats.append((df[col].values == v).astype(np.float32)[:, None])
    M = np.hstack([nums] + cats).astype(np.float32)
    return M


def train_cnn(X_raw, y_idx, meta, epochs=25, batch=128, lr=1.5e-3, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr, Xva, ytr, yva, Mtr, Mva = train_test_split(
        X_raw, y_idx, meta, test_size=0.2, stratify=y_idx, random_state=seed)

    train_ds = VibrationDataset(Xtr, ytr, Mtr, augment=True)
    va_ds = VibrationDataset(Xva, yva, Mva, augment=False)
    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=batch, shuffle=False, num_workers=0)

    model = ResNet1DV2(meta.shape[1]).to(device)
    class_w = torch.tensor([len(ytr) / (K * (ytr == i).sum()) for i in range(K)], dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=class_w, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_state = None; best_f1 = 0
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        for xb, mb, yb in train_loader:
            xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
            opt.zero_grad()
            out = model(xb, mb)
            loss = crit(out, yb)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        all_p = []
        with torch.no_grad():
            for xb, mb, yb in va_loader:
                xb, mb = xb.to(device), mb.to(device)
                out = model(xb, mb)
                all_p.append(F.softmax(out, dim=1).cpu().numpy())
        p = np.vstack(all_p)
        f1 = f1_score(yva, p.argmax(1), average='macro')
        if f1 > best_f1:
            best_f1 = f1; best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(f"  epoch {epoch:02d} val_f1={f1:.5f} best={best_f1:.5f} time={time.time()-t0:.0f}s", flush=True)

    model.load_state_dict(best_state)
    return model


def predict_cnn(model, X_raw, meta, batch=256, tta_modes=None):
    if tta_modes is None:
        tta_modes = [None]
    model.eval()
    ds_list = [VibrationDataset(X_raw, np.zeros(len(X_raw)), meta, tta_mode=m) for m in tta_modes]
    loaders = [DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0) for ds in ds_list]
    all_p = None
    for loader in loaders:
        probs = []
        with torch.no_grad():
            for xb, mb, yb in loader:
                xb, mb = xb.to(device), mb.to(device)
                out = model(xb, mb)
                probs.append(F.softmax(out, dim=1).cpu().numpy())
        p = np.vstack(probs)
        all_p = p if all_p is None else all_p + p
    return all_p / len(tta_modes)


if __name__ == '__main__':
    # quick smoke: train one CNN
    tr = pd.read_csv('train_machines.csv')
    y = tr['label'].values
    yi = np.array([LABELS.index(v) for v in y])
    meta = build_meta(tr)
    X_raw = np.load('train_vibration.npy', mmap_mode='r')[:].astype(np.float32)
    X_raw = (X_raw - X_raw.mean(1, keepdims=True)) / (X_raw.std(1, keepdims=True) + 1e-6)
    model = train_cnn(X_raw, yi, meta, epochs=20, batch=128, lr=1.5e-3, seed=0)
    torch.save(model.state_dict(), 'cnn_resnet_v1.pt')
    print("saved cnn_resnet_v1.pt")
