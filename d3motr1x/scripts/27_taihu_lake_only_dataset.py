import argparse
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import tifffile
from matplotlib.path import Path as PolygonPath

PROJECT = Path(__file__).resolve().parents[1]


def inside(geometry, lon, lat):
    polygons = [geometry['coordinates']] if geometry['type'] == 'Polygon' else geometry['coordinates']
    points = np.column_stack([np.asarray(lon).ravel(), np.asarray(lat).ravel()])
    keep = np.zeros(len(points), bool)
    for rings in polygons:
        mask = PolygonPath(rings[0]).contains_points(points)
        for hole in rings[1:]:
            mask &= ~PolygonPath(hole).contains_points(points)
        keep |= mask
    return keep.reshape(np.shape(lon))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--archive', type=Path, default=PROJECT / 'Data/archives/DL.zip')
    p.add_argument('--sources', type=Path, default=PROJECT / 'Data/reference/taihu')
    p.add_argument('--output', type=Path, default=PROJECT / 'results/27_taihu_baseline')
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    protocol = {
        'experiment': 27, 'target': 'Monthly median satellite OLCI CHL_NN retrieval, log10(ug/L)',
        'task': 'Retrospective cross-sensor chlorophyll-reference estimation; not measured blooms or forecasting',
        'lake': 'Taihu', 'train_years': [2021, 2022, 2023], 'evaluation_year': 2024, 'reserved_year': 2025,
        'scope': 'Single-lake temporal development comparison; no claim of held-out-lake generalization',
        'grid_degrees': 0.01, 'grid_origin': [0, 0], 'water_gate': 'HydroLAKES polygon including island holes; all 25 cell checks inside; valid JRC-water-masked S2 pixels only',
        'image_gate': 'At least 100 valid S2 pixels and 25% cell coverage; no fill or extrapolation',
        'reference_gate': 'Remove exact duplicates; reject every conflicting scene-coordinate group; exclude high glint; positive finite CHL; at least 2 dates and 4 unique positions per cell-month',
        'aggregation': 'Median pixels within scene-cell, median scenes within date-cell, then median dates within month-cell; S2 monthly composite averaged inside cell',
        'evaluation': 'Equal-month log10 MSE primary; log10 MAE and ug/L MAE secondary; paired month differences; no random pixel split',
        'training': 'All scalers and teacher reliability fit on 2021-23 only; fixed hyperparameters; five matched seeds; no tuning to 2024',
        'limitations': ['Satellite reference is not independent field ground truth', 'Monthly composites are not exact overpass pairs', 'Only one lake and few evaluation months', 'Monthly climate has only 18 or fewer independent training months'],
        'not_run': ['GAN', 'Clear Lake reserved test', '2025 image pixels', 'Any use of 2025 reference rows in fitting or scoring', 'Any bloom accuracy claim'],
    }
    (out / '27_protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    geometry = json.loads((args.sources / 'taihu_outline.geojson').read_text(encoding='utf-8'))['features'][0]['geometry']
    grid = .01
    gate_cache = {}

    def cell_gate(cx, cy):
        key = (int(cx), int(cy))
        if key not in gate_cache:
            xx, yy = np.meshgrid((cx + np.linspace(.02, .98, 5)) * grid, (cy + np.linspace(.02, .98, 5)) * grid)
            gate_cache[key] = bool(inside(geometry, xx, yy).all())
        return gate_cache[key]

    z = zipfile.ZipFile(args.archive)
    d = pd.read_parquet(io.BytesIO(z.read('DL/hab_output/lake_taihu_s3_chl_pixels.parquet')))
    d = d.loc[d.date.astype(str).str[:4].isin(['2021', '2022', '2023', '2024'])].copy()
    counts = {'development_reference_rows': len(d)}
    d = d.drop_duplicates()
    counts['after_exact_deduplication'] = len(d)
    keys = ['scene', 'latitude', 'longitude']
    conflicts = d.groupby(keys, sort=False).chl_a_ug_per_L.transform('nunique').gt(1)
    counts['conflict_rows_removed'] = int(conflicts.sum())
    d = d.loc[~conflicts & ~d.high_glint & np.isfinite(d.chl_a_ug_per_L) & d.chl_a_ug_per_L.gt(0)].copy()
    d = d.loc[inside(geometry, d.longitude.to_numpy(), d.latitude.to_numpy())].copy()
    d['cx'] = np.floor(d.longitude / grid).astype(int)
    d['cy'] = np.floor(d.latitude / grid).astype(int)
    d = d.loc[[cell_gate(x, y) for x, y in zip(d.cx, d.cy)]].copy()
    d['month'] = d.date.astype(str).str[:7]
    counts['quality_and_water_rows'] = len(d)
    g = ['month', 'cx', 'cy']
    positions = d.drop_duplicates(g + ['latitude', 'longitude']).groupby(g).size().rename('reference_positions')
    scene = d.groupby(g + ['date', 'scene']).chl_a_ug_per_L.median()
    daily = scene.groupby(g + ['date']).median()
    targets = daily.groupby(g).agg(['median', 'count', 'std']).rename(columns={'median': 'chl_reference', 'count': 'reference_dates', 'std': 'reference_daily_sd'}).join(positions).reset_index()
    targets = targets.loc[targets.reference_dates.ge(2) & targets.reference_positions.ge(4)].copy()
    counts['reference_cell_months'] = len(targets)
    rows, image_qa = [], []
    spatial_cache = {}
    bands = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B11', 'NDCI']
    names = sorted(n for n in z.namelist() if re.fullmatch(r'DL/hab_output/gee/lake_taihu_S2_202[1-4]_\d\d.tif', n))
    for name in names:
        month = re.search(r'(202[1-4])_(\d\d)\.tif$', name)
        month = month[1] + '-' + month[2]
        with tifffile.TiffFile(z.open(name)) as f:
            page = f.pages[0]
            descriptions = [item.text for item in ET.fromstring(page.tags['GDAL_METADATA'].value)]
            assert descriptions == bands, descriptions
            a = page.asarray()
            sx, sy, _ = page.tags['ModelPixelScaleTag'].value
            _, _, _, west, north, _ = page.tags['ModelTiepointTag'].value
        h, w, _ = a.shape
        spatial_key = (h, w, sx, sy, west, north)
        if spatial_key not in spatial_cache:
            lon, lat = np.meshgrid(west + (np.arange(w) + .5) * sx, north - (np.arange(h) + .5) * sy)
            spatial_cache[spatial_key] = (lon, lat, inside(geometry, lon, lat), np.floor(lon / grid).astype(int), np.floor(lat / grid).astype(int))
        lon, lat, water, cx, cy = spatial_cache[spatial_key]
        valid = np.isfinite(a).all(axis=2) & (a != -32768).all(axis=2)
        valid &= water
        selected = targets.loc[targets.month.eq(month)]
        frame = pd.DataFrame({'cx': cx[valid], 'cy': cy[valid]})
        for j, band in enumerate(bands):
            frame[band] = a[:, :, j][valid].astype(float) / 10000
        agg = frame.groupby(['cx', 'cy']).agg({**{b: 'mean' for b in bands}, 'cx': 'size'}).rename(columns={'cx': 'image_pixels'}).reset_index()
        agg['image_coverage'] = agg.image_pixels * sx * sy / grid ** 2
        agg = agg.loc[agg.image_pixels.ge(100) & agg.image_coverage.ge(.25)]
        agg['month'] = month
        joined = selected.merge(agg, on=g, how='inner', validate='one_to_one')
        rows.append(joined)
        image_qa.append({'month': month, 'source': name, 'zip_crc32': z.getinfo(name).CRC, 'pixel_sha256': hashlib.sha256(a.tobytes()).hexdigest(), 'valid_pixels': int(valid.sum()), 'reference_cells': len(selected), 'matched_cells': len(joined)})
        print(month, 'matched cells', len(joined), flush=True)
        if month == '2024-08':
            np.savez_compressed(out / '27_water_rgb_context.npz', rgb=np.clip(a[::5, ::5, [2, 1, 0]].astype(float) / 3000, 0, 1), water=water[::5, ::5], extent=[west, west + w * sx, north - h * sy, north])
    table = pd.concat(rows, ignore_index=True)
    weather = pd.DataFrame(json.loads((args.sources / 'taihu_era5_daily.json').read_text(encoding='utf-8'))['daily'])
    weather['month'] = weather.time.str[:7]
    climate = weather.groupby('month').agg({'temperature_2m_mean': 'mean', 'precipitation_sum': 'sum', 'wind_speed_10m_mean': 'mean', 'shortwave_radiation_sum': 'mean', 'surface_pressure_mean': 'mean'}).add_prefix('climate_').reset_index()
    table = table.merge(climate, on='month', validate='many_to_one')
    table['log_chl'] = np.log10(table.chl_reference)
    table['split'] = np.where(table.month.str[:4].eq('2024'), 'evaluation', 'train')
    table['longitude'] = (table.cx + .5) * grid
    table['latitude'] = (table.cy + .5) * grid
    assert table[bands + list(climate.columns[1:]) + ['log_chl']].notna().all().all()
    assert set(table.month.str[:4]) <= {'2021', '2022', '2023', '2024'}
    assert all(cell_gate(x, y) for x, y in zip(table.cx, table.cy))
    table.to_csv(out / '27_lake_only_samples.csv', index=False)
    pd.DataFrame(image_qa).to_csv(out / '27_image_quality.csv', index=False)
    table.groupby(['split', 'month']).size().rename('cells').to_csv(out / '27_split_counts.csv')
    counts['split_cells'] = table.groupby('split').size().to_dict()
    counts['split_months'] = table.groupby('split').month.nunique().to_dict()
    counts['samples_sha256'] = hashlib.sha256((out / '27_lake_only_samples.csv').read_bytes()).hexdigest()
    counts['band_descriptions_checked'] = bands
    counts['2025_image_pixels_read'] = False
    counts['2025_target_rows_used_for_fitting_or_scoring'] = False
    counts['archive_reference_parquet_loaded_before_year_filter'] = True
    (out / '27_dataset_audit.json').write_text(json.dumps(counts, indent=2), encoding='utf-8')
    print(json.dumps(counts, indent=2))


if __name__ == '__main__':
    main()
