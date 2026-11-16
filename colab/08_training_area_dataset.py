# =====================================================================
# 08 · Wider training area (North Goa coast) -> dataset_v2
# Self-contained: run in a fresh Colab session, cells in order.
#
# Why: the pilot belt alone gave only ~965 change pixels and 10 val tiles.
# The model now TRAINS on the North Goa coast (Sinquerim -> Arambol) and is
# TESTED on the same Baga/Arpora strip as before. The app still shows only the pilot.
#
#   lat 15.480–15.555  train   (Sinquerim, Nerul, Candolim, Calangute)
#   lat 15.555–15.578  TEST    (Baga / Arpora — same test strip as script 07)
#   lat 15.578–15.645  train   (Anjuna, Vagator, Chapora, Morjim)
#   lat 15.645–15.700  VAL     (Ashwem, Mandrem, Arambol)
#   100 m gaps between splits; val/test tiles don't overlap.
# =====================================================================

# ---------------- CELL 1: setup, area and pixel grid ----------------
from google.colab import drive
drive.mount('/content/drive')

import os, json, time, ee, numpy as np
from pyproj import Transformer

BASE = '/content/drive/MyDrive/goawatch'
ee.Authenticate()
ee.Initialize(project='goawatch')

W_, S_, E_, N_ = 73.690, 15.480, 73.800, 15.700
train_aoi = ee.Geometry.Rectangle([W_, S_, E_, N_])
json.dump({'type': 'FeatureCollection', 'features': [{
    'type': 'Feature', 'properties': {'name': 'North Goa coast training area'},
    'geometry': train_aoi.getInfo()}]}, open(f'{BASE}/train_aoi.geojson', 'w'))

# Fixed 10 m UTM grid so every export lines up pixel for pixel
to_utm = Transformer.from_crs(4326, 32643, always_xy=True)
xs, ys = zip(*[to_utm.transform(x, y) for x, y in [(W_, S_), (W_, N_), (E_, S_), (E_, N_)]])
GRID = [10.0, 0.0, float(np.floor(min(xs) / 10) * 10), 0.0, -10.0, float(np.ceil(max(ys) / 10) * 10)]

print('training area (km²):', round(train_aoi.area(maxError=1).getInfo() / 1e6, 1))
print('grid:', GRID)


# ---------------- CELL 2: export S2 (2019, 2023) + Open Buildings (2019–2023) ----------------
BANDS = ['B2', 'B3', 'B4', 'B8', 'B11']
s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
cs_plus = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED')

def composite(year):
    col = (s2.filterBounds(train_aoi)
             .filterDate(f'{year}-01-01', f'{year}-04-30')
             .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 40))
             .linkCollection(cs_plus, ['cs_cdf'])
             .map(lambda img: img.updateMask(img.select('cs_cdf').gte(0.60))))
    return col.select(BANDS).median().clip(train_aoi)

ob = ee.ImageCollection('GOOGLE/Research/open-buildings-temporal/v1').filterBounds(train_aoi)
OB_PROJ = ob.first().select('building_presence').projection()
OB_TIMES = {}
for t in ob.aggregate_array('inference_time_epoch_s').distinct().getInfo():
    OB_TIMES[time.gmtime(t).tm_year] = t

def built_pct(year):
    return (ob.filter(ee.Filter.eq('inference_time_epoch_s', OB_TIMES[year]))
              .select('building_presence').mosaic()
              .setDefaultProjection(OB_PROJ).clip(train_aoi).unmask(0)
              .reduceResolution(ee.Reducer.mean(), maxPixels=1024)
              .reproject(crs='EPSG:32643', crsTransform=GRID)
              .multiply(100).toUint8().rename('built_pct'))

jobs = [(f'train_s2_{y}', composite(y).toUint16()) for y in (2019, 2023)]
jobs += [(f'train_ob_{y}', built_pct(y)) for y in range(2019, 2024)]

tasks = []
for name, img in jobs:
    t = ee.batch.Export.image.toDrive(
        image=img, description=name, folder='goawatch', fileNamePrefix=name,
        region=train_aoi, crs='EPSG:32643', crsTransform=GRID, maxPixels=1e10)
    t.start(); tasks.append(t)
    print('started', name)

while True:
    states = {t.config['description']: t.status()['state'] for t in tasks}
    done = sum(s == 'COMPLETED' for s in states.values())
    print(time.strftime('%H:%M:%S'), f'{done}/{len(tasks)} completed', states)
    if all(s in ('COMPLETED', 'FAILED', 'CANCELLED') for s in states.values()):
        break
    time.sleep(60)
for t in tasks:
    if t.status()['state'] == 'FAILED':
        print(t.config['description'], 'FAILED:', t.status().get('error_message'))


# ---------------- CELL 3: check the files line up ----------------
import rasterio
names = [n for n, _ in jobs]
time.sleep(30)                                   # Drive can lag a little behind EE
with rasterio.open(f'{BASE}/{names[0]}.tif') as ref:
    ref_shape, ref_tf = (ref.height, ref.width), ref.transform
for n in names:
    with rasterio.open(f'{BASE}/{n}.tif') as src:
        print(f'{n:15s} {src.width} x {src.height}  bands={src.count}  '
              f'same grid: {(src.height, src.width) == ref_shape and src.transform.almost_equals(ref_tf)}')


# ---------------- CELL 4: labels + threshold sensitivity ----------------
def read(path):
    with rasterio.open(path) as src:
        return src.read(), src.transform

before, tf = read(f'{BASE}/train_s2_2019.tif')
after, _ = read(f'{BASE}/train_s2_2023.tif')
obp = {y: read(f'{BASE}/train_ob_{y}.tif')[0][0].astype(np.int16) for y in range(2019, 2024)}

early = np.maximum(obp[2019], obp[2020])         # low in BOTH 2019 and 2020
late = np.minimum(obp[2022], obp[2023])          # high in BOTH 2022 and 2023

print('threshold sensitivity (change pixels):')
for lo, hi in [(10, 30), (10, 25), (10, 20), (5, 20)]:
    n = int(((early <= lo) & (late >= hi)).sum())
    print(f'  low <= {lo:2d}%, high >= {hi:2d}%  ->  {n:6d} px  ({n * 100 / 1e6:.3f} km²)')

LOW, HIGH = 10, 30                               # keep strict until labels are checked visually
change = (early <= LOW) & (late >= HIGH)
ambiguous = ~change & ((late - early >= 15) | ((early <= LOW) & (late > LOW)))
nodata = (before == 0).all(0) | (after == 0).all(0)

label = np.zeros(early.shape, np.uint8)
label[change] = 1
label[ambiguous | nodata] = 255

b3, b11 = after[1].astype(np.float32), after[4].astype(np.float32)
water = (b3 - b11) / (b3 + b11 + 1e-6) > 0
H, W = label.shape
print(f'\nimage {W} x {H} | change {(label == 1).sum()} px ({(label == 1).mean()*100:.2f}%) | '
      f'ignored {(label == 255).mean()*100:.1f}% | water {water.mean()*100:.1f}%')


# ---------------- CELL 5: tiles, split by location, save dataset_v2 ----------------
import pandas as pd
OUT = f'{BASE}/dataset_v2'
os.makedirs(OUT, exist_ok=True)

T, STRIDE, GAP, MAX_WATER = 64, 32, 100, 0.7
lat_to_y = lambda lat: to_utm.transform(73.75, lat)[1]
y_test0, y_test1, y_val = lat_to_y(15.555), lat_to_y(15.578), lat_to_y(15.645)

def split_of(top, bottom):
    if bottom >= y_val:
        return 'val'
    if bottom >= y_test0 and top <= y_test1:
        return 'test'
    if top <= y_test0 - GAP:
        return 'train'
    if bottom >= y_test1 + GAP and top <= y_val - GAP:
        return 'train'
    return None                                  # straddles a boundary

data = {s: {'before': [], 'after': [], 'label': []} for s in ('train', 'val', 'test')}
rows = []
for r in range(0, H - T + 1, STRIDE):
    top, bottom = tf.f - r * 10, tf.f - (r + T) * 10
    split = split_of(top, bottom)
    if split is None:
        continue
    for c in range(0, W - T + 1, STRIDE):
        if split != 'train' and (r % T or c % T):
            continue
        if water[r:r+T, c:c+T].mean() > MAX_WATER or nodata[r:r+T, c:c+T].mean() > 0.2:
            continue
        lab = label[r:r+T, c:c+T]
        data[split]['before'].append(before[:, r:r+T, c:c+T])
        data[split]['after'].append(after[:, r:r+T, c:c+T])
        data[split]['label'].append(lab)
        rows.append({'split': split, 'row': r, 'col': c, 'x_min': tf.c + c * 10, 'y_max': top,
                     'change_px': int((lab == 1).sum()), 'ignore_px': int((lab == 255).sum())})

tiles = pd.DataFrame(rows)
tiles.to_csv(f'{OUT}/tiles.csv', index=False)
for s, d in data.items():
    np.savez_compressed(f'{OUT}/{s}.npz', before=np.stack(d['before']),
                        after=np.stack(d['after']), label=np.stack(d['label']))
with open(f'{OUT}/meta.json', 'w') as f:
    json.dump({'LOW': LOW, 'HIGH': HIGH, 'T': T, 'STRIDE': STRIDE, 'grid': GRID,
               'bands': BANDS, 'pair': [2019, 2023]}, f, indent=1)

summary = tiles.groupby('split').agg(
    tiles=('row', 'size'),
    tiles_with_change=('change_px', lambda v: int((v > 0).sum())),
    change_px=('change_px', 'sum'))
summary['change_%'] = (summary.change_px / (summary.tiles * T * T) * 100).round(2)
print(summary.loc[['train', 'val', 'test']].to_string())
print('\nsaved:', sorted(os.listdir(OUT)))


# ---------------- CELL 6: look at the tiles with the most change ----------------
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
    row[2].imshow(np.where(lab == 255, 0.5, lab.astype(float)), cmap='gray', vmin=0, vmax=1)
    row[2].set_title(f'label ({(lab == 1).sum()} px new)')
    for a in row:
        a.set_axis_off()
plt.suptitle('white = became built-up, grey = ignored', y=1.0)
plt.tight_layout(); plt.show()

# EXPECTED:
#   Cell 1: ~290 km² area
#   Cell 2: 7 tasks COMPLETED (~5–15 min)
#   Cell 3: all files same size, "same grid: True"
#   Cell 4: sensitivity table; several thousand change px
#   Cell 5: train ~700+ tiles, val ~50+, test ~34
#   Cell 6: 6 rows of 2019 / 2023 / label
# Paste the text output + a SCREENSHOT of Cell 6 back to Claude.
