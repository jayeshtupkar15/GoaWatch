# =====================================================================
# 06 · Protected-zone layers -> Supabase PostGIS
# Run 01 and 02 first in the same session (needs ee, BASE, aoi, composite).
# Needs Colab Secret SUPABASE_DB_URL (Session pooler string) with notebook access ON.
#
# HTL proxy: OpenStreetMap coastline (OSM maps coastline at the high-water mark),
# cross-checked against the Sentinel-2 waterline. Hand-traced CZMP HTL can replace
# it later. Every zone here is stored with is_approx = true.
# =====================================================================

# ---------------- CELL 1: install + connect to Supabase ----------------
!pip -q install geopandas geoalchemy2 psycopg2-binary osmnx
from google.colab import userdata
from getpass import getpass
import sqlalchemy as sa

# Uses the Colab Secret SUPABASE_DB_URL if you set one; otherwise asks you to paste
# the Session pooler string into a hidden box. Never type it into the code.
try:
    DB_URL = userdata.get('SUPABASE_DB_URL')
except Exception:
    DB_URL = getpass('Paste Supabase Session pooler connection string: ')

# Parse the string ourselves so passwords containing @ : / # $ ! etc. still work,
# accept any Supabase prefix (postgres://, postgresql://, postgresql+psycopg://),
# and force the psycopg2 driver we installed.
import re
m = re.match(r'^postgres(?:ql)?(?:\+\w+)?://([^:]+):(.*)@([^@/:]+):(\d+)/(\w+)', DB_URL.strip())
if not m:
    raise ValueError('Could not read the connection string. Expected '
                     'postgresql://USER:PASSWORD@HOST:PORT/DBNAME')
user, password, host, port, dbname = m.groups()
url = sa.engine.URL.create('postgresql+psycopg2', username=user, password=password,
                           host=host, port=int(port), database=dbname)
print('Connecting to', host, 'as', user)          # never prints the password

engine = sa.create_engine(url, pool_pre_ping=True)
with engine.connect() as con:
    ext = dict(con.execute(sa.text(
        "select extname, extversion from pg_extension where extname in ('postgis', 'vector')")).all())
    tables = [r[0] for r in con.execute(sa.text(
        "select table_name from information_schema.tables "
        "where table_schema = 'public' and table_type = 'BASE TABLE' order by 1"))]
print('PostGIS :', ext.get('postgis', 'NOT ENABLED'))
print('pgvector:', ext.get('vector', 'NOT ENABLED'))
print('tables  :', tables)

missing = {'zones', 'changes', 'rule_chunks', 'cases', 'drafts', 'eval_runs'} - set(tables)
if len(ext) < 2 or missing:
    print('\n>>> Run supabase/schema.sql in the Supabase SQL Editor, then re-run this cell.',
          '\n    missing tables:', sorted(missing) or 'none')
else:
    print('\nSupabase is ready.')


# ---------------- CELL 2: OpenStreetMap layers for the AOI ----------------
import json, numpy as np, pandas as pd, geopandas as gpd, osmnx as ox
from shapely.geometry import shape

UTM = 32643
aoi_shape = shape(json.load(open(f'{BASE}/aoi.geojson'))['features'][0]['geometry'])
aoi_utm = gpd.GeoSeries([aoi_shape], crs=4326).to_crs(UTM).iloc[0]

def osm(tags):
    try:
        g = ox.features_from_polygon(aoi_shape, tags)
        return gpd.GeoDataFrame(geometry=g.geometry.values, crs=4326).clip(aoi_shape)
    except Exception as e:                       # osmnx raises if nothing matches
        print('   (none found:', type(e).__name__, ')')
        return gpd.GeoDataFrame(geometry=gpd.GeoSeries([], crs=4326))

def polys(gdf):
    return gdf[gdf.geom_type.isin(['Polygon', 'MultiPolygon'])]

print('coastline...'); coast = osm({'natural': 'coastline'})
print('water...');     water = osm({'natural': 'water',
                                    'waterway': ['river', 'riverbank', 'stream', 'canal']})
print('paddy...');     paddy = osm({'landuse': ['farmland', 'paddy'], 'crop': 'rice'})
print('wetland...');   wetland = osm({'natural': 'wetland'})

for name, g in [('coastline', coast), ('water', water), ('paddy/farmland', paddy), ('wetland', wetland)]:
    print(f'{name:15s}', len(g), 'features', dict(g.geom_type.value_counts()))


# ---------------- CELL 3: satellite waterline + choose the HTL line ----------------
from shapely.ops import linemerge

def union(geoms):
    s = gpd.GeoSeries(list(geoms), crs=UTM)
    return s.union_all() if hasattr(s, 'union_all') else s.unary_union

# Water from the 2026 composite (MNDWI > 0), smoothed, vectorised in Earth Engine
mndwi = composite(2026).normalizedDifference(['B3', 'B11'])
vec = (mndwi.gt(0).focalMode(1).selfMask()
       .reduceToVectors(geometry=aoi, scale=10, crs='EPSG:32643', geometryType='polygon',
                        eightConnected=False, maxPixels=1e9)
       .map(lambda f: f.set('area', f.geometry().area(1))
                       .setGeometry(f.geometry().transform('EPSG:4326', 1)))
       .filter(ee.Filter.gt('area', 2000)))           # drop specks < 0.2 ha
s2w = gpd.GeoDataFrame.from_features(vec.getInfo()['features'], crs=4326).to_crs(UTM)

sea = s2w.geometry.iloc[s2w.area.argmax()]
sea_edge = sea.boundary.difference(aoi_utm.boundary.buffer(20))   # ignore AOI box edges
print(f'S2 water polygons: {len(s2w)} | sea area: {sea.area/1e6:.1f} km² '
      f'| sea edge length: {sea_edge.length/1e3:.1f} km')

def sample(line, step=50):
    parts = getattr(line, 'geoms', [line])
    return [p.interpolate(d) for p in parts for d in np.arange(0, p.length, step)]

htl, htl_source = sea_edge, 'Sentinel-2 2026 waterline'
if len(coast):
    coast_line = linemerge(union(coast.to_crs(UTM).geometry))
    d = np.array([sea_edge.distance(p) for p in sample(coast_line)])
    print(f'OSM coastline: {coast_line.length/1e3:.1f} km | distance to S2 waterline: '
          f'median {np.median(d):.0f} m, 90th pct {np.percentile(d, 90):.0f} m')
    if np.median(d) <= 100:
        htl, htl_source = coast_line, 'OSM coastline'
    else:
        print('OSM coastline is far from the satellite waterline -> using S2 waterline')
print('HTL proxy =', htl_source)


# ---------------- CELL 4: build the zones ----------------
import matplotlib.pyplot as plt
from shapely.geometry import MultiPolygon

water_lines = water[water.geom_type.isin(['LineString', 'MultiLineString'])].to_crs(UTM).buffer(10)
inland_water = union(list(s2w.geometry.drop(s2w.area.idxmax()))
                     + list(polys(water).to_crs(UTM).geometry) + list(water_lines))
all_water = union([sea, inland_water]).intersection(aoi_utm)
land = aoi_utm.difference(all_water)

def from_htl(m):
    return htl.buffer(m).intersection(land)

layers = [
    ('Within 50 m of HTL',                    'HTL_50m',          from_htl(50)),
    ('Within 200 m of HTL (No Development Zone)', 'NDZ_200m',     from_htl(200)),
    ('Within 500 m of HTL (CRZ)',             'CRZ_500m',         from_htl(500)),
    ('Water body',                            'water',            all_water),
    ('50 m buffer around inland water',       'water_buffer_50m', inland_water.buffer(50).intersection(land)),
    ('Farmland / paddy (OSM)',                'paddy',            union(polys(paddy).to_crs(UTM).geometry).intersection(aoi_utm)),
    ('Wetland (OSM)',                         'wetland',          union(polys(wetland).to_crs(UTM).geometry).intersection(aoi_utm)),
]

def to_multi(g):
    g = g.buffer(0)
    if g.is_empty:
        return MultiPolygon()
    if g.geom_type == 'Polygon':
        return MultiPolygon([g])
    if g.geom_type == 'MultiPolygon':
        return g
    return MultiPolygon([p for p in getattr(g, 'geoms', []) if p.geom_type == 'Polygon'])

zones = gpd.GeoDataFrame(
    [{'name': n, 'zone_type': t, 'is_approx': True,
      'source': f'goawatch-06 | HTL proxy: {htl_source}' if t in ('HTL_50m', 'NDZ_200m', 'CRZ_500m')
                else 'goawatch-06 | OpenStreetMap + Sentinel-2',
      'geometry': to_multi(g)} for n, t, g in layers],
    crs=UTM)
zones = zones[~zones.is_empty]
print(zones.assign(area_km2=(zones.area / 1e6).round(3))[['zone_type', 'area_km2', 'source']]
      .to_string(index=False))

fig, ax = plt.subplots(figsize=(6, 8))
gpd.GeoSeries([aoi_utm], crs=UTM).boundary.plot(ax=ax, color='black', lw=0.5)
colors = {'water': '#9ecae1', 'paddy': '#c7e9c0', 'wetland': '#74c476', 'water_buffer_50m': '#6baed6',
          'CRZ_500m': '#fdd0a2', 'NDZ_200m': '#fd8d3c', 'HTL_50m': '#d94801'}
for t in ['water', 'paddy', 'wetland', 'water_buffer_50m', 'CRZ_500m', 'NDZ_200m', 'HTL_50m']:
    sub = zones[zones.zone_type == t]
    if len(sub):
        sub.plot(ax=ax, color=colors[t], label=t, alpha=0.8)
gpd.GeoSeries([htl], crs=UTM).plot(ax=ax, color='red', lw=1)
handles = [plt.Rectangle((0, 0), 1, 1, color=colors[t]) for t in colors if t in set(zones.zone_type)]
ax.legend(handles, [t for t in colors if t in set(zones.zone_type)], loc='lower right', fontsize=8)
ax.set_title(f'GoaWatch zones (approximate)\nred line = HTL proxy ({htl_source})')
ax.set_axis_off(); plt.show()


# ---------------- CELL 5: write to Supabase + test the zone check ----------------
from geoalchemy2 import Geometry

out = zones.to_crs(4326).rename_geometry('geom')
out.to_file(f'{BASE}/zones.geojson', driver='GeoJSON')       # copy for QGIS

with engine.begin() as con:                                   # safe to re-run
    con.execute(sa.text("delete from zones where source like 'goawatch-06%'"))
out.to_postgis('zones', engine, if_exists='append', index=False,
               dtype={'geom': Geometry('MULTIPOLYGON', srid=4326)})

with engine.connect() as con:
    print(pd.read_sql(sa.text(
        "select zone_type, count(*) as n, "
        "round((sum(ST_Area(geom::geography)) / 1e6)::numeric, 3) as area_km2 "
        "from zones group by zone_type order by zone_type"), con).to_string(index=False))

    tests = {'Calangute beach shacks': (73.7560, 15.5445),
             'Inland Arpora':          (73.7880, 15.5650)}
    for label, (lon, lat) in tests.items():
        hits = con.execute(sa.text(
            "select zone_type from zones "
            "where ST_Intersects(geom, ST_SetSRID(ST_MakePoint(:lon, :lat), 4326))"),
            {'lon': lon, 'lat': lat}).scalars().all()
        print(f'{label:24s} -> {hits}')

# EXPECTED:
#   Cell 1: PostGIS + pgvector versions, tables incl. zones, changes, rule_chunks ...
#   Cell 3: OSM coastline within ~50 m of the S2 waterline
#   Cell 4: zone areas + a map with orange bands along the coast
#   Cell 5: row counts per zone_type; beach point hits HTL_50m/NDZ_200m/CRZ_500m
# Paste the text output + a screenshot of the map back to Claude.
