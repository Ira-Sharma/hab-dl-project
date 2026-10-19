#!/usr/bin/env python3
"""
HAB Dataset Inspection & Quick-Look Script
===========================================
Scans downloaded NetCDF files for key Harmful Algal Bloom indicators:
- CPHL / CHLT: Chlorophyll-a / Total Chlorophyll
- FLU2: Chlorophyll-a Fluorescence
- CDOM: Colored Dissolved Organic Matter
- DOXY / DOX1 / DOX2: Dissolved Oxygen
- NTAW / NTRA: Nitrate
- TEMP / PSAL: Sea Temperature & Salinity
- TURB: Turbidity

Usage:
    python explore_dataset.py
"""

import glob
import os
import xarray as xr

DATA_DIR = os.path.join(os.path.dirname(__file__), "hab_dataset_output")
nc_files = glob.glob(os.path.join(DATA_DIR, "*.nc"))

print("=" * 75)
print(f"  🌊 HAB DATASET INSPECTION TOOL")
print("=" * 75)
print(f"  Location : {os.path.abspath(DATA_DIR)}")
print(f"  Files    : {len(nc_files)} NetCDF (.nc) files")
print("-" * 75)

HAB_VARS = {"CPHL", "CHLT", "FLU2", "CDOM", "DOXY", "DOX1", "DOX2", "NTAW", "NTRA", "NTRI", "TEMP", "PSAL", "TURB"}

matching_files = []
sample_inspected = 0

print("Scanning files for HAB-relevant variables...")
for f in nc_files:
    sample_inspected += 1
    try:
        with xr.open_dataset(f) as ds:
            found_vars = HAB_VARS.intersection(set(ds.data_vars).union(set(ds.coords)))
            if found_vars:
                matching_files.append((os.path.basename(f), list(found_vars), ds.attrs.get("title", "")))
    except Exception:
        pass

    if sample_inspected >= 50:  # Sample the first 50 files
        break

print(f"\nSample of files containing HAB parameters (out of first 50 scanned):")
for name, vars_found, title in matching_files[:10]:
    print(f"  • {name:40s} | Variables: {', '.join(vars_found)}")

if matching_files:
    first_file = os.path.join(DATA_DIR, matching_files[0][0])
    print(f"\nDetailed view of sample file: {matching_files[0][0]}")
    print("-" * 75)
    with xr.open_dataset(first_file) as ds:
        print(ds)
print("=" * 75)
