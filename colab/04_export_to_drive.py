# =====================================================================
# 04 · Export yearly composites to Google Drive as GeoTIFFs
# Run 01 and 02 first in the same session.
# Files land in My Drive/goawatch/s2_<year>.tif (UTM 43N, 10 m pixels).
# =====================================================================

# ---------------- CELL 1: start the export tasks ----------------
tasks = []
for y in YEARS:
    img = composite(y).toUint16()          # keep reflectance x 10000 as integers
    task = ee.batch.Export.image.toDrive(
        image=img,
        description=f's2_{y}',
        folder='goawatch',
        fileNamePrefix=f's2_{y}',
        region=aoi,
        scale=10,
        crs='EPSG:32643',
        maxPixels=1e9,
    )
    task.start()
    tasks.append(task)
    print('started', f's2_{y}')


# ---------------- CELL 2: watch progress (re-run until all COMPLETED) ----------------
import time
while True:
    states = {t.config['description']: t.status()['state'] for t in tasks}
    print(states)
    if all(s in ('COMPLETED', 'FAILED', 'CANCELLED') for s in states.values()):
        break
    time.sleep(30)

for t in tasks:
    st = t.status()
    if st['state'] == 'FAILED':
        print(t.config['description'], 'FAILED:', st.get('error_message'))


# ---------------- CELL 3: verify the files ----------------
!pip -q install rasterio
import glob, rasterio
for path in sorted(glob.glob(f'{BASE}/s2_*.tif')):
    with rasterio.open(path) as src:
        print(path.split('/')[-1], src.count, 'bands', src.width, 'x', src.height,
              src.crs, f'{os.path.getsize(path)/1e6:.1f} MB')

# EXPECTED: 8 files (2019-2026), 5 bands each, ~600 x 860 px, EPSG:32643.
# Note: Drive can take a minute to show new files after COMPLETED.
# Paste the output back to Claude.
