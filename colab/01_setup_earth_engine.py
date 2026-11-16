# =====================================================================
# 01 · Setup: mount Drive + authenticate Earth Engine
# Paste each CELL into its own Colab cell, run in order.
#
# Before you start:
#   1. Register for Earth Engine: https://code.earthengine.google.com/register
#      -> choose "Unpaid usage" -> "Academia & Research" / noncommercial
#      -> create a new Cloud project, e.g. goawatch-<something>
#   2. Put that project ID in EE_PROJECT below.
# =====================================================================

# ---------------- CELL 1: mount Google Drive ----------------
from google.colab import drive
drive.mount('/content/drive')

import os
BASE = '/content/drive/MyDrive/goawatch'
os.makedirs(BASE, exist_ok=True)
print('Project folder:', BASE)


# ---------------- CELL 2: authenticate Earth Engine ----------------
import ee

EE_PROJECT = 'goawatch'

ee.Authenticate()                   # opens a sign-in prompt the first time
ee.Initialize(project=EE_PROJECT)
print('Earth Engine OK, project =', EE_PROJECT)


# ---------------- CELL 3: sanity check ----------------
# Count Sentinel-2 scenes over Calangute beach for Jan-Apr 2026
calangute = ee.Geometry.Point(73.7553, 15.5439)
s2 = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
      .filterBounds(calangute)
      .filterDate('2026-01-01', '2026-04-30'))
print('Sentinel-2 scenes over Calangute, Jan-Apr 2026:', s2.size().getInfo())

# EXPECTED: "Earth Engine OK" and a scene count around 20-50.
# Paste the output of all 3 cells back to Claude.
