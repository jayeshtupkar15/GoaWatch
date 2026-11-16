# =====================================================================
# 03 · Preview: 2019 vs 2026 true colour, NDVI and NDBI side by side
# Run 01 and 02 first in the same session.
#   NDVI = (NIR - Red) / (NIR + Red)      -> vegetation (high = green)
#   NDBI = (SWIR - NIR) / (SWIR + NIR)    -> built-up (high = concrete/roofs)
# =====================================================================

# ---------------- CELL 1: index function + stats per year ----------------
def add_indices(img):
    ndvi = img.normalizedDifference(['B8', 'B4']).rename('NDVI')
    ndbi = img.normalizedDifference(['B11', 'B8']).rename('NDBI')
    return img.addBands([ndvi, ndbi])

print('year   mean NDVI   mean NDBI')
for y in YEARS:
    stats = add_indices(composite(y)).select(['NDVI', 'NDBI']).reduceRegion(
        ee.Reducer.mean(), aoi, scale=10, maxPixels=1e9).getInfo()
    print(f"{y}   {stats['NDVI']:.3f}       {stats['NDBI']:.3f}")


# ---------------- CELL 2: side-by-side thumbnails ----------------
from IPython.display import HTML, display

def thumb(img, vis):
    return img.getThumbURL({**vis, 'region': aoi, 'dimensions': 400, 'format': 'png'})

RGB  = {'bands': ['B4', 'B3', 'B2'], 'min': 0, 'max': 2500}
NDVI = {'bands': ['NDVI'], 'min': -0.2, 'max': 0.8, 'palette': ['white', 'yellow', 'green']}
NDBI = {'bands': ['NDBI'], 'min': -0.4, 'max': 0.2, 'palette': ['blue', 'white', 'red']}

a, b = add_indices(composite(2019)), add_indices(composite(2026))
rows = ''
for label, vis in [('True colour', RGB), ('NDVI (green = vegetation)', NDVI), ('NDBI (red = built-up)', NDBI)]:
    rows += (f'<tr><td><b>{label}</b></td>'
             f'<td><img src="{thumb(a, vis)}"></td><td><img src="{thumb(b, vis)}"></td></tr>')
display(HTML(f'<table><tr><th></th><th>2019</th><th>2026</th></tr>{rows}</table>'))


# ---------------- CELL 3: where did NDBI rise most? ----------------
# Simple change map: NDBI(2026) - NDBI(2019). Red = became more built-up.
# Sea/river masked out (MNDWI > 0 in either year = water), since water NDBI is just noise.
def water(img):
    return img.normalizedDifference(['B3', 'B11']).gt(0)

land = water(a).Or(water(b)).Not()
diff = b.select('NDBI').subtract(a.select('NDBI')).rename('dNDBI').updateMask(land)
display(HTML(f'<b>NDBI change 2019 → 2026</b><br><img src="'
             + thumb(diff, {'min': -0.2, 'max': 0.2, 'palette': ['green', 'white', 'red']})
             + '">'))

# EXPECTED: a stats table, 6 images, 1 change map.
# Paste the stats table back to Claude and describe (or screenshot) the images.
