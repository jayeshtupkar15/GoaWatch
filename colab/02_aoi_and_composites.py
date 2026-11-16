# =====================================================================
# 02 · Pilot area (AOI) + yearly cloud-free composites
# Run 01_setup_earth_engine.py first in the same Colab session
# (needs: ee initialised, BASE defined).
# =====================================================================

# ---------------- CELL 1: define and save the pilot area ----------------
# Rough box over the Calangute–Candolim–Arpora belt, from the sea to ~3 km inland.
# You can redraw it at geojson.io later and overwrite aoi.geojson.
import json, ee

AOI_GEOJSON = {
  "type": "FeatureCollection",
  "features": [{
    "type": "Feature",
    "properties": {"name": "Calangute-Candolim-Arpora pilot belt"},
    "geometry": {
      "type": "Polygon",
      "coordinates": [[
        [73.740, 15.500],
        [73.795, 15.500],
        [73.795, 15.578],
        [73.740, 15.578],
        [73.740, 15.500]
      ]]
    }
  }]
}

with open(f'{BASE}/aoi.geojson', 'w') as f:
    json.dump(AOI_GEOJSON, f)

aoi = ee.Geometry(AOI_GEOJSON['features'][0]['geometry'])
print('AOI area (km²):', round(aoi.area(maxError=1).getInfo() / 1e6, 1))


# ---------------- CELL 2: composite function ----------------
# Dry season (Jan–Apr) median per year, clouds removed with Google Cloud Score+.
YEARS = list(range(2019, 2027))
BANDS = ['B2', 'B3', 'B4', 'B8', 'B11']        # blue, green, red, NIR, SWIR1
CLEAR_THRESHOLD = 0.60                          # higher = stricter cloud removal

s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
cs_plus = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED')

def year_collection(year):
    return (s2.filterBounds(aoi)
              .filterDate(f'{year}-01-01', f'{year}-04-30')
              .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 40))
              .linkCollection(cs_plus, ['cs_cdf']))

def composite(year):
    col = year_collection(year).map(
        lambda img: img.updateMask(img.select('cs_cdf').gte(CLEAR_THRESHOLD)))
    return (col.select(BANDS).median()
               .clip(aoi)
               .set('year', year))

for y in YEARS:
    print(y, 'scenes used:', year_collection(y).size().getInfo())


# ---------------- CELL 3: check for gaps (pixels with no clear data) ----------------
# Fraction of the AOI with at least one clear observation, per year.
for y in YEARS:
    valid = composite(y).select('B4').mask().gt(0)
    frac = valid.reduceRegion(ee.Reducer.mean(), aoi, scale=10, maxPixels=1e9).get('B4')
    print(y, 'clear coverage:', round(ee.Number(frac).getInfo() * 100, 1), '%')

# EXPECTED: AOI ~50 km², roughly 15-40 scenes per year, coverage close to 100%.
# Paste the output back to Claude.
