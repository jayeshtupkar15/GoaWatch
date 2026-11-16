# =====================================================================
# 05 · Weak labels from Google Open Buildings Temporal (2016–2023)
# Run 01 and 02 first in the same session (needs ee, BASE, aoi, composite).
#
# Open Buildings Temporal gives, per year, how likely each spot is a building.
# "Low in 2019, high in 2023" = a building appeared -> a weak change label.
# It only goes up to 2023, so labels cover the 2019 -> 2023 pair.
# =====================================================================

# ---------------- CELL 1: what's in the dataset over our area? ----------------
ob = ee.ImageCollection('GOOGLE/Research/open-buildings-temporal/v1').filterBounds(aoi)

print('images over AOI:', ob.size().getInfo())
print('bands:', ob.first().bandNames().getInfo())

times = sorted(set(ob.aggregate_array('inference_time_epoch_s').getInfo()))
import datetime
def utc(t):
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc)
for t in times:
    print('inference time:', t, '->', utc(t).date())

# mosaic() drops the native projection; keep it so reduceResolution works later
OB_PROJ = ob.first().select('building_presence').projection()
print('native pixel size (m):', round(OB_PROJ.nominalScale().getInfo(), 2))


# ---------------- CELL 2: yearly building maps + "new buildings" map ----------------
OB_YEARS = {utc(t).year: t for t in times}
print('years available:', sorted(OB_YEARS))

def buildings(year):
    """Mosaic of building_presence (0-1) for one year, clipped to the AOI."""
    return (ob.filter(ee.Filter.eq('inference_time_epoch_s', OB_YEARS[year]))
              .select('building_presence').mosaic()
              .setDefaultProjection(OB_PROJ)
              .clip(aoi))

PRESENT = 0.5      # above this = building
ABSENT = 0.3       # below this = no building

b19, b23 = buildings(2019), buildings(2023)
new_bld = b23.gt(PRESENT).And(b19.lt(ABSENT)).selfMask()

# Area of new buildings (km²), measured at Open Buildings' native resolution
area = new_bld.multiply(ee.Image.pixelArea()).reduceRegion(
    ee.Reducer.sum(), aoi, scale=4, maxPixels=1e10).getInfo()
print('new building area 2019 -> 2023 (km²):', round(list(area.values())[0] / 1e6, 3))

from IPython.display import HTML, display
rgb = composite(2023).visualize(bands=['B4', 'B3', 'B2'], min=0, max=2500)
pres_vis = {'min': 0, 'max': 1, 'palette': ['black', 'yellow']}
overlay = rgb.blend(new_bld.visualize(palette=['red']))
imgs = [('Buildings 2019', b19.getThumbURL({**pres_vis, 'region': aoi, 'dimensions': 400})),
        ('Buildings 2023', b23.getThumbURL({**pres_vis, 'region': aoi, 'dimensions': 400})),
        ('New 2019→2023 (red)', overlay.getThumbURL({'region': aoi, 'dimensions': 400}))]
display(HTML('<table><tr>' + ''.join(f'<th>{t}</th>' for t, _ in imgs) + '</tr><tr>'
             + ''.join(f'<td><img src="{u}"></td>' for _, u in imgs) + '</tr></table>'))


# ---------------- CELL 3: export 10 m built-up fraction per year to Drive ----------------
# Average building_presence into each 10 m pixel, snapped to the exact pixel
# grid of s2_2019.tif so labels and images line up pixel for pixel.
import rasterio
with rasterio.open(f'{BASE}/s2_2019.tif') as ref:
    tf = ref.transform
    GRID = [tf.a, tf.b, tf.c, tf.d, tf.e, tf.f]      # 10, 0, x0, 0, -10, y0
print('S2 grid transform:', GRID)

ob_tasks = []
for y in range(2019, 2024):
    frac = (buildings(y).unmask(0)
            .reduceResolution(ee.Reducer.mean(), maxPixels=1024)
            .reproject(crs='EPSG:32643', crsTransform=GRID)
            .multiply(100).toUint8()            # 0-100 = % of pixel that is building
            .rename('built_pct'))
    t = ee.batch.Export.image.toDrive(
        image=frac, description=f'ob_{y}', folder='goawatch', fileNamePrefix=f'ob_{y}',
        region=aoi, crs='EPSG:32643', crsTransform=GRID, maxPixels=1e9)
    t.start()
    ob_tasks.append(t)
    print('started', f'ob_{y}')

import time
while True:
    states = {t.config['description']: t.status()['state'] for t in ob_tasks}
    print(states)
    if all(s in ('COMPLETED', 'FAILED', 'CANCELLED') for s in states.values()):
        break
    time.sleep(30)
for t in ob_tasks:
    if t.status()['state'] == 'FAILED':
        print(t.config['description'], 'FAILED:', t.status().get('error_message'))


# ---------------- CELL 4: check labels line up with the Sentinel-2 images ----------------
import glob, rasterio
with rasterio.open(f'{BASE}/s2_2019.tif') as ref:
    ref_shape, ref_tf = (ref.height, ref.width), ref.transform
for path in sorted(glob.glob(f'{BASE}/ob_*.tif')):
    with rasterio.open(path) as src:
        arr = src.read(1)
        same = (src.height, src.width) == ref_shape and src.transform.almost_equals(ref_tf)
        print(path.split('/')[-1], src.width, 'x', src.height,
              '| same grid as S2:', same,
              f'| pixels >50% built: {(arr > 50).mean()*100:.1f}%')

# EXPECTED:
#   Cell 1: some images, bands incl. building_presence, yearly dates 2016-2023
#   Cell 2: new building area (maybe 0.1-1 km²) + 3 images
#   Cell 4: 5 files, 595 x 867, "same grid as S2: True", built % rising each year
# Paste the text output + a screenshot of the images back to Claude.
