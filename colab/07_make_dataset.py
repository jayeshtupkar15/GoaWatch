# =====================================================================
# 07 · Build the change-detection dataset (before/after tiles + labels)
# Needs only Drive (run CELL 1 of script 01 to mount it). No Earth Engine needed.
#
# Inputs (from scripts 04 and 05):  s2_2019.tif, s2_2023.tif, ob_2019..ob_2023.tif
# Output: My Drive/goawatch/dataset/{train,val,test}.npz + tiles.csv
#
# Label per 10 m pixel (2019 -> 2023):
#   1   = became built-up: building % low in BOTH 2019 and 2020, high in BOTH 2022 and 2023
#   0   = no change
#   255 = ambiguous -> ignored in training and scoring
# Multi-year agreement removes Open Buildings' one-year blips (e.g. the 2022 dip).
#
# Tiles: 64 x 64 px (640 m). The plan's 256 px tiles would give only ~6 tiles for a
# 51 km² area at 10 m, so we use smaller tiles with 50% overlap for training.
# Split by location (north = test, south = val, middle = train) so scores aren't inflated
# by neighbouring tiles leaking between sets.
# =====================================================================

# ---------------- CELL 1: load rasters and build the change label ----------------
import os, numpy as np, pandas as pd, rasterio
from pyproj import Transformer

BASE = '/content/drive/MyDrive/goawatch'
OUT = f'{BASE}/dataset'
os.makedirs(OUT, exist_ok=True)

def read(path):
    with rasterio.open(path) as src:
        return src.read(), src.transform

before, tf = read(f'{BASE}/s2_2019.tif')          # (5, H, W) uint16: B2 B3 B4 B8 B11
after, tf2 = read(f'{BASE}/s2_2023.tif')
assert tf == tf2 and before.shape == after.shape
ob = {y: read(f'{BASE}/ob_{y}.tif')[0][0].astype(np.int16) for y in range(2019, 2024)}

LOW, HIGH = 10, 30                                 # building % of a 10 m pixel
early = np.maximum(ob[2019], ob[2020])             # must be low in both years
late = np.minimum(ob[2022], ob[2023])              # must be high in both years

change = (early <= LOW) & (late >= HIGH)
ambiguous = ~change & ((late - early >= 15) | ((early <= LOW) & (late > LOW)))
nodata = (before == 0).all(0) | (after == 0).all(0)

label = np.zeros(early.shape, np.uint8)
label[change] = 1
label[ambiguous | nodata] = 255

b3, b11 = after[1].astype(np.float32), after[4].astype(np.float32)
water = (b3 - b11) / (b3 + b11 + 1e-6) > 0

H, W = label.shape
print(f'image: {W} x {H} px')
print(f'change pixels   : {(label == 1).sum():6d} ({(label == 1).mean()*100:.2f}%)'
      f' = {(label == 1).sum() * 100 / 1e6:.3f} km²')
print(f'ignored pixels  : {(label == 255).sum():6d} ({(label == 255).mean()*100:.2f}%)')
print(f'water pixels    : {water.mean()*100:.1f}%   nodata pixels: {nodata.sum()}')


# ---------------- CELL 2: cut tiles, split by location, save ----------------
T, STRIDE = 64, 32
GAP = 100                                          # metres of no-man's-land between splits
MAX_WATER = 0.7                                    # skip tiles that are mostly sea

to_utm = Transformer.from_crs(4326, 32643, always_xy=True)
y_test = to_utm.transform(73.77, 15.555)[1]        # north of here: Baga/Arpora -> test
y_val = to_utm.transform(73.77, 15.515)[1]         # south of here: south Candolim -> val

data = {s: {'before': [], 'after': [], 'label': []} for s in ('train', 'val', 'test')}
rows = []
for r in range(0, H - T + 1, STRIDE):
    top, bottom = tf.f - r * 10, tf.f - (r + T) * 10
    if bottom >= y_test:
        split = 'test'
    elif top <= y_val:
        split = 'val'
    elif top <= y_test - GAP and bottom >= y_val + GAP:
        split = 'train'
    else:
        continue                                   # straddles a boundary -> drop
    for c in range(0, W - T + 1, STRIDE):
        if split != 'train' and (r % T or c % T):  # val/test: no overlap, so each
            continue                               # pixel is scored once
        if water[r:r+T, c:c+T].mean() > MAX_WATER:
            continue
        lab = label[r:r+T, c:c+T]
        data[split]['before'].append(before[:, r:r+T, c:c+T])
        data[split]['after'].append(after[:, r:r+T, c:c+T])
        data[split]['label'].append(lab)
        rows.append({'split': split, 'row': r, 'col': c,
                     'x_min': tf.c + c * 10, 'y_max': top,
                     'change_px': int((lab == 1).sum()), 'ignore_px': int((lab == 255).sum())})

tiles = pd.DataFrame(rows)
tiles.to_csv(f'{OUT}/tiles.csv', index=False)
for s, d in data.items():
    np.savez_compressed(f'{OUT}/{s}.npz',
                        before=np.stack(d['before']), after=np.stack(d['after']),
                        label=np.stack(d['label']))

summary = tiles.groupby('split').agg(
    tiles=('row', 'size'),
    tiles_with_change=('change_px', lambda v: int((v > 0).sum())),
    change_px=('change_px', 'sum'))
summary['change_%'] = (summary.change_px / (summary.tiles * T * T) * 100).round(2)
print(summary.loc[['train', 'val', 'test']].to_string())
print('\nsaved:', sorted(os.listdir(OUT)))


# ---------------- CELL 3: look at the tiles with the most change ----------------
import matplotlib.pyplot as plt

def rgb(x):
    return np.clip(x[[2, 1, 0]].transpose(1, 2, 0) / 2500, 0, 1)

d = np.load(f'{OUT}/train.npz')
top6 = np.argsort([(l == 1).sum() for l in d['label']])[-6:][::-1]
fig, axes = plt.subplots(6, 3, figsize=(7.5, 15))
for row, i in zip(axes, top6):
    lab = d['label'][i]
    row[0].imshow(rgb(d['before'][i])); row[0].set_title('2019')
    row[1].imshow(rgb(d['after'][i]));  row[1].set_title('2023')
    show = np.where(lab == 255, 0.5, lab.astype(float))
    row[2].imshow(show, cmap='gray', vmin=0, vmax=1)
    row[2].set_title(f'label ({(lab == 1).sum()} px new)')
    for a in row:
        a.set_axis_off()
plt.suptitle('white = became built-up, grey = ignored', y=1.0)
plt.tight_layout(); plt.show()

# EXPECTED:
#   Cell 1: change pixels ~0.2–0.8%, some ignored, ~25–30% water
#   Cell 2: a table like  train ~300+ tiles, val ~15–25, test ~30–40; files saved
#   Cell 3: 6 rows of 2019 / 2023 / label; white areas should be new roofs in 2023
# Paste the text output + a screenshot of Cell 3 back to Claude.
