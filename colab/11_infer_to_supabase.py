# =====================================================================
# 11 · Run the model on the pilot belt (2023 -> 2026) and store detections
# Needs: s2_2023.tif + s2_2026.tif (script 04), models/siamdiff_v2_calibrated.pt (script 10).
# Writes: Supabase table `changes` (one row per spot) + before/after PNG chips in the
#         `chips` bucket + model weights in the `models` bucket.
#
# Golden rule: these are "potential changes for review", never "illegal buildings".
# Re-running is safe: rows/chips from this run (prefix RUN) are replaced.
# =====================================================================

# ---------------- CELL 1: setup + load model and images ----------------
from google.colab import drive, userdata
drive.mount('/content/drive')
!pip -q install supabase geopandas geoalchemy2 psycopg2-binary rasterio

import io, re, numpy as np, pandas as pd, geopandas as gpd, rasterio, torch, torch.nn as nn, torch.nn.functional as F
from rasterio import features
from scipy import ndimage
from shapely.geometry import shape
from shapely.ops import unary_union

BASE = '/content/drive/MyDrive/goawatch'
RUN = 'v2_2023_2026'                                 # chip folder + re-run key
DATE_BEFORE, DATE_AFTER = '2023-03-01', '2026-03-01' # middle of the Jan–Apr composites
MIN_PX = 2                                           # drop specks < 200 m²
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

class SiamDiffUNet(nn.Module):                       # same as scripts 09/10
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

ck = torch.load(f'{BASE}/models/siamdiff_v2_calibrated.pt', map_location=dev, weights_only=False)
model = SiamDiffUNet().to(dev); model.load_state_dict(ck['state']); model.eval()
mean_t = torch.tensor(ck['mean'], device=dev).view(1, 5, 1, 1)
std_t = torch.tensor(ck['std'], device=dev).view(1, 5, 1, 1)
PA, PB = ck['platt']
THR = ck['thr_strict']
print(f'model epoch {ck["epoch"]} | calibrated strict threshold {THR:.3f}')

def read(path):
    with rasterio.open(path) as src:
        return src.read().astype(np.float32), src.transform

before, tf = read(f'{BASE}/s2_2023.tif')
after, tf2 = read(f'{BASE}/s2_2026.tif')
assert tf == tf2 and before.shape == after.shape
H, W = before.shape[1:]
print(f'pilot images {W} x {H} px')


# ---------------- CELL 2: predict, threshold, turn spots into polygons ----------------
ph, pw = (-H) % 16, (-W) % 16                         # U-Net needs sizes divisible by 16
def prep(x):
    x = np.pad(x, ((0, 0), (0, ph), (0, pw)), mode='reflect')
    return (torch.from_numpy(x)[None].to(dev) - mean_t) / std_t

with torch.no_grad():
    z = model(prep(before), prep(after))[0, :H, :W].cpu().numpy()
prob = 1 / (1 + np.exp(-(PA * z + PB)))               # calibrated probability per pixel

mndwi = lambda x: (x[1] - x[4]) / (x[1] + x[4] + 1e-6)
water = (mndwi(before) > 0) | (mndwi(after) > 0)
nodata = (before == 0).all(0) | (after == 0).all(0)
prob[water | nodata] = 0

comp, n = ndimage.label(prob >= THR, np.ones((3, 3), int))
parts = {}
for geom, v in features.shapes(comp.astype(np.int32), mask=comp > 0, connectivity=8, transform=tf):
    parts.setdefault(int(v), []).append(shape(geom))

rows = []
for v, gs in parts.items():
    m = comp == v
    if m.sum() < MIN_PX:
        continue
    g = unary_union(gs)
    if g.geom_type != 'Polygon':
        g = g.convex_hull
    rows.append({'pixels': int(m.sum()), 'area_m2': float(m.sum() * 100),
                 'confidence': float(prob[m].max()), 'mean_prob': float(prob[m].mean()),
                 'geometry': g})
det = (gpd.GeoDataFrame(rows, crs=32643).sort_values('confidence', ascending=False)
       .reset_index(drop=True))
print(f'potential changes: {len(det)} spots | total {det.area_m2.sum()/1e4:.1f} ha | '
      f'median {det.area_m2.median():.0f} m² | largest {det.area_m2.max():.0f} m²')
print(det[['pixels', 'area_m2', 'confidence', 'mean_prob']].describe().round(3).to_string())

import matplotlib.pyplot as plt
rgb = lambda x: np.clip(x[[2, 1, 0]].transpose(1, 2, 0) / 2500, 0, 1)
fig, ax = plt.subplots(1, 2, figsize=(12, 9))
ext = [tf.c, tf.c + W * 10, tf.f - H * 10, tf.f]
for a_, img, title in [(ax[0], before, '2023'), (ax[1], after, '2026 + potential changes (red)')]:
    a_.imshow(rgb(img), extent=ext); a_.set_title(title); a_.set_axis_off()
det.boundary.plot(ax=ax[1], color='red', lw=1.2)
plt.tight_layout(); plt.show()


# ---------------- CELL 3: connect to Supabase (database + storage) ----------------
from getpass import getpass
import sqlalchemy as sa
from supabase import create_client

try:
    DB_URL = userdata.get('SUPABASE_DB_URL')
except Exception:
    DB_URL = getpass('Paste Supabase Session pooler connection string: ')
m = re.match(r'^postgres(?:ql)?(?:\+\w+)?://([^:]+):(.*)@([^@/:]+):(\d+)/(\w+)', DB_URL.strip())
user, password, host, port, dbname = m.groups()
engine = sa.create_engine(sa.engine.URL.create('postgresql+psycopg2', username=user, password=password,
                                               host=host, port=int(port), database=dbname),
                          pool_pre_ping=True)

# Storage needs the project URL (public, not secret) + the service_role / secret key (SECRET).
SUPABASE_URL = 'https://uaryznhjcctjndablqmt.supabase.co'
try:
    KEY = userdata.get('SUPABASE_SERVICE_KEY')
except Exception:
    KEY = getpass('Paste Supabase service_role (secret) key: ')
sb = create_client(SUPABASE_URL, KEY.strip())

have = {bk.name for bk in sb.storage.list_buckets()}
for name in ('chips', 'models'):
    if name not in have:
        sb.storage.create_bucket(name, options={'public': False})
print('database OK | buckets:', sorted(bk.name for bk in sb.storage.list_buckets()))


# ---------------- CELL 4: chips -> Storage, polygons -> `changes` table ----------------
from PIL import Image, ImageDraw
from geoalchemy2 import Geometry

C = 16                                                # chip = 32 x 32 px = 320 m, shown at 256 px
def chip(img, g):
    col, row = int((g.centroid.x - tf.c) / 10), int((tf.f - g.centroid.y) / 10)
    r0, c0 = row - C, col - C
    pad = np.pad(img[[2, 1, 0]], ((0, 0), (C, C), (C, C)), mode='edge')
    crop = pad[:, r0 + C:r0 + 3 * C, c0 + C:c0 + 3 * C]
    im = Image.fromarray((np.clip(crop.transpose(1, 2, 0) / 2500, 0, 1) * 255).astype(np.uint8))
    im = im.resize((256, 256), Image.NEAREST)
    s = 256 / (2 * C)
    pts = [(((x - tf.c) / 10 - c0) * s, ((tf.f - y) / 10 - r0) * s) for x, y in g.exterior.coords]
    ImageDraw.Draw(im).line(pts, fill=(255, 0, 0), width=2)
    buf = io.BytesIO(); im.save(buf, 'PNG')
    return buf.getvalue()

old = [f['name'] for f in (sb.storage.from_('chips').list(RUN, {'limit': 1000}) or [])]
if old:
    sb.storage.from_('chips').remove([f'{RUN}/{n}' for n in old])

chips_mem = {}
for i, r in det.iterrows():
    for kind, img in (('before', before), ('after', after)):
        path = f'{RUN}/{i:04d}_{kind}.png'
        data = chip(img, r.geometry)
        sb.storage.from_('chips').upload(path, data, {'content-type': 'image/png', 'upsert': 'true'})
        det.loc[i, f'chip_{kind}'] = path
        chips_mem[path] = data
print('uploaded', 2 * len(det), 'chips to chips/' + RUN)

out = det.to_crs(4326).rename_geometry('geom').assign(
    date_before=pd.to_datetime(DATE_BEFORE).date(), date_after=pd.to_datetime(DATE_AFTER).date(),
    status='new')[['date_before', 'date_after', 'area_m2', 'confidence',
                   'chip_before', 'chip_after', 'status', 'geom']]
with engine.begin() as con:
    con.execute(sa.text('delete from changes where chip_before like :p'), {'p': f'{RUN}/%'})
out.to_postgis('changes', engine, if_exists='append', index=False,
               dtype={'geom': Geometry('POLYGON', srid=4326)})

with engine.connect() as con:
    total = con.execute(sa.text('select count(*) from changes where chip_before like :p'),
                        {'p': f'{RUN}/%'}).scalar()
    zones = pd.read_sql(sa.text(
        "select z.zone_type, count(distinct c.id) as spots, "
        "round(sum(c.area_m2)::numeric) as area_m2 "
        "from changes c join zones z on ST_Intersects(c.geom, z.geom) "
        "where c.chip_before like :p group by z.zone_type order by spots desc"),
        con, params={'p': f'{RUN}/%'})
print(f'\nrows in changes for this run: {total}')
print('potential changes by zone (a spot can be in several zones):')
print(zones.to_string(index=False))


# ---------------- CELL 5: look at the top 6 + upload model weights ----------------
fig, axes = plt.subplots(6, 2, figsize=(6, 18))
for row, (i, r) in zip(axes, det.head(6).iterrows()):
    for a_, kind in zip(row, ('before', 'after')):
        a_.imshow(Image.open(io.BytesIO(chips_mem[r[f'chip_{kind}']])))
        a_.set_title(f'#{i} {kind} · conf {r.confidence:.2f} · {r.area_m2:.0f} m²', fontsize=8)
        a_.set_axis_off()
plt.tight_layout(); plt.show()

with open(f'{BASE}/models/siamdiff_v2_calibrated.pt', 'rb') as f:
    sb.storage.from_('models').upload('siamdiff_v2_calibrated.pt', f.read(),
                                      {'content-type': 'application/octet-stream', 'upsert': 'true'})
print('uploaded models/siamdiff_v2_calibrated.pt')

# EXPECTED:
#   Cell 2: some tens of spots, mostly 200–1,000 m²; map with red outlines on land
#   Cell 3: "database OK | buckets: ['chips', 'models']"
#   Cell 4: rows written + a zone table (how many spots fall in NDZ_200m, CRZ_500m, paddy...)
#   Cell 5: 6 before/after chip pairs
# Paste the text output + screenshots of the Cell 2 map and Cell 5 chips back to Claude.
