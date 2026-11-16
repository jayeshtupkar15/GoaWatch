# =====================================================================
# 10 · Calibrate the model, pick a strict threshold, score by object (spot)
# Needs: models/siamdiff_v2_best.pt and dataset_v2 (from scripts 08–09).
# GPU optional (inference only). Fresh session is fine.
#
# Why calibrate: training used pos_weight=20 (change mistakes cost 20x), which
# inflates raw scores. Platt scaling fits p = sigmoid(a*logit + b) on VAL so a
# score of 0.8 means "right about 80% of the time". It is monotonic, so it never
# changes which pixels rank higher — only what the number means.
#
# Why object scores: at 10 m, being one pixel off counts as a full miss at pixel
# level. For flagging, what matters is: did we flag a spot where something was built?
# =====================================================================

# ---------------- CELL 1: load data + model, get raw scores ----------------
from google.colab import drive
drive.mount('/content/drive')

import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from scipy import ndimage

BASE = '/content/drive/MyDrive/goawatch'
DATA = f'{BASE}/dataset_v2'
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

class SiamDiffUNet(nn.Module):                       # same as script 09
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
        za, sa = self.encode(a); zb, sb = self.encode(b)
        x = self.drop(torch.cat([zb, torch.abs(za - zb)], 1))
        for up, dec, s1, s2 in zip(self.ups, self.decs, reversed(sa), reversed(sb)):
            x = dec(torch.cat([up(x), torch.abs(s1 - s2)], 1))
        return self.head(x).squeeze(1)

ck = torch.load(f'{BASE}/models/siamdiff_v2_best.pt', map_location=dev, weights_only=False)
model = SiamDiffUNet().to(dev); model.load_state_dict(ck['state']); model.eval()
mean_t = torch.tensor(ck['mean'], device=dev).view(1, 5, 1, 1)
std_t = torch.tensor(ck['std'], device=dev).view(1, 5, 1, 1)
print('loaded model from epoch', ck['epoch'], '| raw F1 threshold', ck['thr'])

@torch.no_grad()
def logits_for(split):
    d = np.load(f'{DATA}/{split}.npz')
    a = torch.from_numpy(d['before'].astype(np.float32)).to(dev)
    b = torch.from_numpy(d['after'].astype(np.float32)).to(dev)
    out = [model((a[i:i+128] - mean_t) / std_t, (b[i:i+128] - mean_t) / std_t)
           for i in range(0, len(a), 128)]
    return torch.cat(out).cpu().numpy(), d['label']

Z, Y = {}, {}
for s in ('val', 'test'):
    Z[s], Y[s] = logits_for(s)
    print(f'{s:4s} tiles={len(Y[s])}  change px={(Y[s] == 1).sum()}')


# ---------------- CELL 2: Platt calibration on VAL ----------------
def valid(s):
    v = Y[s] != 255
    return Z[s][v], (Y[s][v] == 1).astype(np.float32)

zv, tv = valid('val')
ab = torch.tensor([1.0, 0.0], requires_grad=True)
zt, tt = torch.from_numpy(zv), torch.from_numpy(tv)
opt = torch.optim.LBFGS([ab], lr=0.5, max_iter=500)
def closure():
    opt.zero_grad()
    loss = F.binary_cross_entropy_with_logits(ab[0] * zt + ab[1], tt)
    loss.backward(); return loss
opt.step(closure)
A, B = ab.detach().numpy().tolist()
print(f'Platt: p = sigmoid({A:.3f} * logit + {B:.3f})')

calib = lambda z: 1 / (1 + np.exp(-(A * z + B)))
raw = lambda z: 1 / (1 + np.exp(-z))

def reliability(p, t, edges=(0, .05, .1, .2, .3, .5, .7, 1.0001)):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum():
            rows.append({'bin': f'{lo:.2f}-{min(hi, 1):.2f}', 'pixels': int(m.sum()),
                         'mean score': p[m].mean(), 'actually changed': t[m].mean()})
    df = pd.DataFrame(rows)
    ece = (df.pixels * (df['mean score'] - df['actually changed']).abs()).sum() / df.pixels.sum()
    return df.round(3), ece

for s in ('val', 'test'):
    z, t = valid(s)
    for name, f in [('raw', raw), ('calibrated', calib)]:
        df, ece = reliability(f(z), t)
        print(f'\n{s} — {name} scores (ECE {ece:.4f})')
        print(df.to_string(index=False))


# ---------------- CELL 3: precision/recall by threshold, choose a strict one ----------------
def pix_scores(p, t, thr):
    pr = p >= thr
    tp, fp, fn = (pr & (t == 1)).sum(), (pr & (t == 0)).sum(), (~pr & (t == 1)).sum()
    P = tp / (tp + fp) if tp + fp else np.nan
    R = tp / (tp + fn) if tp + fn else 0.0
    return P, R, 2 * P * R / (P + R) if P and R and P + R else 0.0, int(tp + fp)

TARGET_P = 0.40                                    # want >= 40% of flagged pixels to be real
pv, tv_ = calib(valid('val')[0]), valid('val')[1]
pt, tt_ = calib(valid('test')[0]), valid('test')[1]
rows = []
for thr in np.round(np.linspace(0.02, 0.80, 40), 3):
    Pv, Rv, Fv, nv = pix_scores(pv, tv_, thr)
    Pt, Rt, Ft, nt = pix_scores(pt, tt_, thr)
    if nv == 0 and nt == 0:
        break
    rows.append(dict(thr=thr, val_P=Pv, val_R=Rv, val_F1=Fv, test_P=Pt, test_R=Rt, test_F1=Ft, val_flagged=nv))
pr = pd.DataFrame(rows)
print(pr.round(3).to_string(index=False))

THR_F1 = float(calib(np.log(ck['thr'] / (1 - ck['thr']))))      # script 09's best-F1 cut, calibrated
ok = pr[(pr.val_P >= TARGET_P) & (pr.val_R >= 0.05)]
THR_STRICT = float(ok.thr.min()) if len(ok) else float(pr.loc[pr[pr.val_R >= 0.05].val_P.idxmax(), 'thr'])
print(f'\nbest-F1 threshold (calibrated): {THR_F1:.3f}')
print(f'strict threshold (val precision >= {TARGET_P} if reachable): {THR_STRICT:.3f}')


# ---------------- CELL 4: object-level (spot) scores ----------------
MIN_PX = 2                                          # ignore 1-pixel specks (< 200 m²)
EIGHT = np.ones((3, 3), int)

def object_scores(prob, y, thr):
    tp_pred = fp_pred = hit_true = n_true = 0
    for p, lab in zip(prob, y):
        pred = p >= thr
        comp, n = ndimage.label(pred, EIGHT)
        keep = np.zeros_like(pred)
        for k in range(1, n + 1):
            m = comp == k
            if m.sum() < MIN_PX or (lab[m] == 255).all():
                continue
            keep |= m
            if (lab[m] == 1).any(): tp_pred += 1
            else: fp_pred += 1
        tcomp, tn = ndimage.label(lab == 1, EIGHT)
        n_true += tn
        hit_true += sum(keep[tcomp == k].any() for k in range(1, tn + 1))
    P = tp_pred / (tp_pred + fp_pred) if tp_pred + fp_pred else float('nan')
    R = hit_true / n_true if n_true else float('nan')
    return dict(flagged_spots=tp_pred + fp_pred, correct_spots=tp_pred, precision=P,
                true_spots=n_true, found_spots=hit_true, recall=R)

obj = []
for s in ('val', 'test'):
    P = calib(Z[s])
    for name, thr in [('best-F1', THR_F1), ('strict', THR_STRICT)]:
        obj.append({'split': s, 'threshold': f'{name} ({thr:.3f})', **object_scores(P, Y[s], thr)})
obj = pd.DataFrame(obj)
print(obj.round(3).to_string(index=False))


# ---------------- CELL 5: plots + save calibrated model ----------------
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for s, (p, t) in {'val': (pv, tv_), 'test': (pt, tt_)}.items():
    P_, R_, _ = precision_recall_curve(t, p)
    ax[0].plot(R_, P_, label=s)
ax[0].set_xlabel('recall'); ax[0].set_ylabel('precision'); ax[0].set_title('Pixel precision–recall')
ax[0].axhline(TARGET_P, ls=':', c='grey'); ax[0].legend(); ax[0].set_xlim(0, 1); ax[0].set_ylim(0, 1)
for s, (p, t) in {'val': (pv, tv_), 'test': (pt, tt_)}.items():
    df, _ = reliability(p, t)
    ax[1].plot(df['mean score'], df['actually changed'], 'o-', label=s)
ax[1].plot([0, 1], [0, 1], ls=':', c='grey')
ax[1].set_xlabel('calibrated score'); ax[1].set_ylabel('fraction actually changed')
ax[1].set_title('Reliability (closer to diagonal = better)'); ax[1].legend()
plt.tight_layout(); plt.show()

torch.save({**ck, 'platt': (A, B), 'thr_f1': THR_F1, 'thr_strict': THR_STRICT,
            'note': 'apply p = sigmoid(A*logit + B), then compare to thr_*'},
           f'{BASE}/models/siamdiff_v2_calibrated.pt')
pr.to_csv(f'{BASE}/models/pr_table_v2.csv', index=False)
obj.to_csv(f'{BASE}/models/object_scores_v2.csv', index=False)
print('saved models/siamdiff_v2_calibrated.pt, pr_table_v2.csv, object_scores_v2.csv')

# EXPECTED:
#   Cell 2: raw scores far above "actually changed"; calibrated much closer (lower ECE)
#   Cell 3: table where precision rises and recall falls as the threshold goes up
#   Cell 4: object precision/recall — likely higher than pixel scores
#   Cell 5: two plots
# Paste the text output + a screenshot of the Cell 5 plots back to Claude.
