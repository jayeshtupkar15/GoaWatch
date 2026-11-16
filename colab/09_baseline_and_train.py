# =====================================================================
# 09 · NDBI baseline + Siamese U-Net change model (trained on dataset_v2)
# Runtime -> Change runtime type -> T4 GPU.  Fresh session is fine.
#
# Model: FC-Siam-diff style U-Net (Daudt et al. 2018, built for Sentinel-2 change
# detection). Both years go through the SAME encoder; the decoder sees the
# difference of their features. Trained from scratch — public pretrained change
# models (LEVIR-CD etc.) are 0.5 m RGB, too different from 10 m Sentinel-2.
#
# Scoring: pixel-level precision / recall / F1 / IoU, ignoring label 255.
# Threshold picked on VAL (Ashwem–Arambol), reported on TEST (Baga/Arpora).
# Checkpoint saved to Drive every epoch; re-running CELL 4 resumes.
# =====================================================================

# ---------------- CELL 1: setup + load data ----------------
from google.colab import drive
drive.mount('/content/drive')

import os, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

BASE = '/content/drive/MyDrive/goawatch'
DATA = f'{BASE}/dataset_v2'
CKPT = f'{BASE}/models/siamdiff_v2.pt'          # v1 run had a best-state bug; v2 = fixed run
os.makedirs(f'{BASE}/models', exist_ok=True)

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', dev, torch.cuda.get_device_name(0) if dev == 'cuda' else '(no GPU! switch runtime to T4)')
torch.manual_seed(0); np.random.seed(0)

def load(split):
    d = np.load(f'{DATA}/{split}.npz')
    return d['before'].astype(np.float32), d['after'].astype(np.float32), d['label']

sets = {s: load(s) for s in ('train', 'val', 'test')}
for s, (a, b, y) in sets.items():
    print(f'{s:5s} tiles={len(y):4d}  change px={(y == 1).sum():5d}  ignored px={(y == 255).sum():6d}')

# Per-band normalisation from the training set (both years, valid pixels only)
tr = np.concatenate([sets['train'][0], sets['train'][1]])
MEAN = np.array([tr[:, i][tr[:, i] > 0].mean() for i in range(5)], np.float32)
STD = np.array([tr[:, i][tr[:, i] > 0].std() for i in range(5)], np.float32)
del tr
print('band mean:', MEAN.round(0), '\nband std :', STD.round(0))


# ---------------- CELL 2: metrics + NDBI-difference baseline ----------------
def scores(prob, y, thr):
    v = y != 255
    p, t = prob[v] >= thr, y[v] == 1
    tp, fp, fn = (p & t).sum(), (p & ~t).sum(), (~p & t).sum()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return dict(thr=float(thr), precision=float(prec), recall=float(rec), f1=float(f1), iou=float(iou))

def best_on(prob, y, thrs):
    return max((scores(prob, y, t) for t in thrs), key=lambda s: s['f1'])

def ndbi(x):                      # bands: B2 B3 B4 B8 B11 -> NDBI = (B11-B8)/(B11+B8)
    return (x[:, 4] - x[:, 3]) / (x[:, 4] + x[:, 3] + 1e-6)

def d_ndbi(split):
    a, b, _ = sets[split]
    return ndbi(b) - ndbi(a)

base_val = best_on(d_ndbi('val'), sets['val'][2], np.linspace(-0.05, 0.40, 46))
base_test = scores(d_ndbi('test'), sets['test'][2], base_val['thr'])
print('NDBI baseline  val :', {k: round(v, 3) for k, v in base_val.items()})
print('NDBI baseline  test:', {k: round(v, 3) for k, v in base_test.items()})


# ---------------- CELL 3: the Siamese U-Net ----------------
def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

class SiamDiffUNet(nn.Module):
    def __init__(self, cin=5, ch=(16, 32, 64, 128)):
        super().__init__()
        self.enc, c = nn.ModuleList(), cin
        for k in ch:
            self.enc.append(block(c, k)); c = k
        self.bott = block(ch[-1], ch[-1] * 2)
        self.ups, self.decs, c = nn.ModuleList(), nn.ModuleList(), ch[-1] * 4
        for k in reversed(ch):
            self.ups.append(nn.ConvTranspose2d(c, k, 2, stride=2))
            self.decs.append(block(2 * k, k)); c = k
        self.head = nn.Conv2d(ch[0], 1, 1)
        self.drop = nn.Dropout2d(0.2)

    def encode(self, x):
        skips = []
        for e in self.enc:
            x = e(x); skips.append(x); x = F.max_pool2d(x, 2)
        return self.bott(x), skips

    def forward(self, a, b):
        za, sa = self.encode(a)
        zb, sb = self.encode(b)
        x = self.drop(torch.cat([zb, torch.abs(za - zb)], 1))   # "after" context + change
        for up, dec, s1, s2 in zip(self.ups, self.decs, reversed(sa), reversed(sb)):
            x = dec(torch.cat([up(x), torch.abs(s1 - s2)], 1))
        return self.head(x).squeeze(1)                          # logits (N, H, W)

model = SiamDiffUNet().to(dev)
print('parameters:', sum(p.numel() for p in model.parameters()) // 1000, 'k')


# ---------------- CELL 4: train (resumes from checkpoint if it exists) ----------------
# v1 run: val F1 peaked at epoch ~19 then fell (overfitting) -> shorter run,
# stronger weight decay, early stopping.
EPOCHS, BATCH, LR, POS_W, WD, PATIENCE = 40, 32, 1e-3, 20.0, 5e-4, 12
mean_t = torch.tensor(MEAN, device=dev).view(1, 5, 1, 1)
std_t = torch.tensor(STD, device=dev).view(1, 5, 1, 1)
norm = lambda x: (x - mean_t) / std_t

gpu = {s: [torch.from_numpy(v).to(dev) for v in (a, b)] + [torch.from_numpy(y.astype(np.int64)).to(dev)]
       for s, (a, b, y) in sets.items()}

def loss_fn(logits, y):
    v = y != 255
    t = (y == 1).float()
    bce = F.binary_cross_entropy_with_logits(logits[v], t[v], pos_weight=torch.tensor(POS_W, device=dev))
    p = torch.sigmoid(logits)[v]
    dice = 1 - (2 * (p * t[v]).sum() + 1) / (p.sum() + t[v].sum() + 1)
    return bce + dice

def augment(a, b, y):
    k = np.random.randint(4)                                   # same rotation/flip for all three
    a, b, y = (torch.rot90(t, k, dims=(-2, -1)) for t in (a, b, y))
    if np.random.rand() < 0.5:
        a, b, y = (t.flip(-1) for t in (a, b, y))
    gain = lambda x: x * (1 + 0.05 * torch.randn(x.shape[0], 1, 1, 1, device=dev))  # brightness
    return gain(a), gain(b), y

@torch.no_grad()
def predict(split, net=None):
    net = model if net is None else net
    net.eval()
    a, b, _ = gpu[split]
    out = [torch.sigmoid(net(norm(a[i:i+128]), norm(b[i:i+128]))) for i in range(0, len(a), 128)]
    return torch.cat(out).cpu().numpy()

THRS = np.linspace(0.05, 0.95, 19)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
start, best, history = 0, {'f1': -1}, []
if os.path.exists(CKPT):
    ck = torch.load(CKPT, map_location=dev, weights_only=False)
    model.load_state_dict(ck['last_model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
    start, best, history = ck['epoch'] + 1, ck['best'], ck['history']
    print(f'resumed at epoch {start}, best val F1 so far {best["f1"]:.3f}')

a_tr, b_tr, y_tr = gpu['train']
n = len(y_tr)
for ep in range(start, EPOCHS):
    model.train(); t0 = time.time(); tot = 0.0
    for idx in torch.randperm(n, device=dev).split(BATCH):
        a, b, y = augment(a_tr[idx], b_tr[idx], y_tr[idx])
        loss = loss_fn(model(norm(a), norm(b)), y)
        opt.zero_grad(); loss.backward(); opt.step()
        tot += loss.item() * len(idx)
    sched.step()

    val = best_on(predict('val'), sets['val'][2], THRS)
    history.append({'epoch': ep, 'loss': tot / n, **val})
    if val['f1'] > best['f1']:
        # clone(): on CPU, .cpu() returns the SAME tensor, so without a copy the
        # "best" weights silently keep training (this bug hit the v1 run)
        best = {**val, 'epoch': ep,
                'state': {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}}
    torch.save({'epoch': ep, 'last_model': model.state_dict(), 'opt': opt.state_dict(),
                'sched': sched.state_dict(), 'best': best, 'history': history,
                'mean': MEAN, 'std': STD}, CKPT)
    if ep % 5 == 0 or ep == EPOCHS - 1:
        print(f'ep {ep:3d}  loss {tot/n:.3f}  val F1 {val["f1"]:.3f} (thr {val["thr"]:.2f}, '
              f'P {val["precision"]:.2f} R {val["recall"]:.2f})  best {best["f1"]:.3f}@{best["epoch"]}  '
              f'{time.time()-t0:.1f}s')
    if ep - best['epoch'] >= PATIENCE:
        print(f'early stop at epoch {ep}: no val improvement for {PATIENCE} epochs')
        break


# ---------------- CELL 5: test results — baseline vs model ----------------
import pandas as pd
best_model = SiamDiffUNet().to(dev)
best_model.load_state_dict(best['state'])
model_val = scores(predict('val', best_model), sets['val'][2], best['thr'])
model_test = scores(predict('test', best_model), sets['test'][2], best['thr'])

table = pd.DataFrame([
    {'method': 'NDBI difference', 'split': 'val', **base_val},
    {'method': 'NDBI difference', 'split': 'test', **base_test},
    {'method': 'Siamese U-Net', 'split': 'val', **model_val},
    {'method': 'Siamese U-Net', 'split': 'test', **model_test},
]).round(3)
print(table.to_string(index=False))
print(f'\nbest epoch {best["epoch"]}, threshold {best["thr"]:.2f} (chosen on val)')

torch.save({'state': best['state'], 'mean': MEAN, 'std': STD, 'thr': best['thr'],
            'arch': 'SiamDiffUNet(cin=5, ch=(16,32,64,128))', 'bands': ['B2', 'B3', 'B4', 'B8', 'B11'],
            'dataset': 'dataset_v2 (LOW=10, HIGH=30)', 'epoch': best['epoch']},
           f'{BASE}/models/siamdiff_v2_best.pt')
table.to_csv(f'{BASE}/models/results_v2.csv', index=False)
print('saved models/siamdiff_v2_best.pt and models/results_v2.csv')


# ---------------- CELL 6: look at test predictions ----------------
import matplotlib.pyplot as plt
def rgb(x):
    return np.clip(x[[2, 1, 0]].transpose(1, 2, 0) / 2500, 0, 1)

a, b, y = sets['test']
prob = predict('test', best_model)
pick = np.argsort([(l == 1).sum() for l in y])[-6:][::-1]
fig, axes = plt.subplots(6, 4, figsize=(10, 15))
for row, i in zip(axes, pick):
    row[0].imshow(rgb(a[i])); row[0].set_title('2019')
    row[1].imshow(rgb(b[i])); row[1].set_title('2023')
    row[2].imshow(np.where(y[i] == 255, 0.5, y[i].astype(float)), cmap='gray', vmin=0, vmax=1)
    row[2].set_title('label')
    row[3].imshow(prob[i] >= best['thr'], cmap='gray'); row[3].set_title('model')
    for ax in row:
        ax.set_axis_off()
plt.tight_layout(); plt.show()

# EXPECTED:
#   Cell 1: device cuda (Tesla T4); tile counts as in script 08
#   Cell 2: NDBI baseline — low F1 (probably < 0.15)
#   Cell 4: ~2–5 s per epoch; val F1 climbing then flattening
#   Cell 5: results table. Honest numbers matter more than high ones.
#   Cell 6: 6 rows of 2019 / 2023 / label / model
# Paste the text output + a SCREENSHOT of Cell 6 back to Claude.
