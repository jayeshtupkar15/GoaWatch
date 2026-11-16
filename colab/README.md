# Colab scripts

Each file is one notebook. Within a file, each `# ---- CELL N ----` block goes into its own Colab cell. Run them in order, in one Colab session.

| File | What it does | Phase |
|---|---|---|
| `01_setup_earth_engine.py` | Mount Drive, authenticate Earth Engine, sanity check | 0 |
| `02_aoi_and_composites.py` | Pilot area + cloud-free dry-season composites 2019–2026 | 1, week 1 |
| `03_preview_ndvi_ndbi.py` | 2019 vs 2026 images, NDVI/NDBI, simple change map | 1, week 1 |
| `04_export_to_drive.py` | Export yearly GeoTIFFs to Drive | 1, week 1 |
| `05_open_buildings_labels.py` | Weak change labels from Open Buildings Temporal (2019→2023) | 1, week 2 |
| `06_zones_to_supabase.py` | HTL proxy + NDZ/CRZ buffers, water, paddy → Supabase `zones` | 1, week 2 |
| `07_make_dataset.py` | 64 px before/after tiles + multi-year change labels, split by location (pilot only — too small, superseded by 08) | 2, week 3 |
| `08_training_area_dataset.py` | Wider North Goa training area (Sinquerim → Arambol) → `dataset_v2` | 2, week 3 |
| `09_baseline_and_train.py` | NDBI-difference baseline + Siamese U-Net training, results table (T4 GPU) | 2, week 4 |
| `10_calibrate_and_evaluate.py` | Platt calibration, strict threshold, object-level scores | 2, week 5 |
| `11_infer_to_supabase.py` | Pilot 2023→2026 inference → polygons in `changes`, chips + weights in Storage | 2, week 5 |

Scripts here have been checked against real Colab output before the next one is added.
