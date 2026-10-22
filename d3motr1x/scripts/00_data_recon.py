#!/usr/bin/env python3
"""BloomWatch / d3motr1x â€” Script 00: read-only dataset reconnaissance.

Maps the TWO existing dataset roots, their subfolders, imagery, CSV/NetCDF
contents, possible image pairs, and climate coverage. Does not alter datasets.

From repository root (e.g. D:\\Algal Bloom):
    python .\\d3motr1x\\00_data_recon.py

Outputs:
    d3motr1x/reports/00_dataset_map.md
    d3motr1x/reports/00_file_inventory.csv
"""

import csv
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "d3motr1x" / "results"
DATA_ROOT_NAMES = [
    "International Comprehensive Ocean-Atmosphere Data Set (ICOADS) - Climate Detection",
    "Algae bloom dataset",
]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}
CSV_SAMPLE_LIMIT = 40000
MAX_COLUMN_PREVIEW = 26


def tidy(s, maximum=75):
    text = str(s).replace("|", "/").replace("\r", " ").replace("\n", " ").strip()
    return text[:maximum] + ("..." if len(text) > maximum else "")


def human_bytes(n):
    num = float(n)
    for u in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(num) < 1024:
            return f"{num:.1f} {u}"
        num /= 1024
    return f"{num:.1f} PiB"


def code(s):
    return "`" + str(s).replace("`", "'") + "`"


def root_files(root):
    all_files = []
    if not root.is_dir():
        return all_files
    for dirname, subdirs, fnames in os.walk(root):
        subdirs[:] = sorted(d for d in subdirs if d not in {".git", ".venv", "__pycache__", ".ipynb_checkpoints"})
        for fname in sorted(fnames):
            f = Path(dirname) / fname
            if f.is_file():
                all_files.append(f)
    return all_files


def folder_table(root, files):
    agg = defaultdict(lambda: [0, 0])
    for f in files:
        rel = f.relative_to(root)
        # group immediate children, then subfolder depth 2
        parts = rel.parts[:-1]
        for depth in range(1, min(len(parts), 3) + 1):
            key = "/".join(parts[:depth])
            agg[key][0] += 1
            try:
                agg[key][1] += f.stat().st_size
            except OSError:
                pass
    if not agg:
        return ["No subfolders with files detected."]
    result = ["| Subfolder | Files (recursive) | Size |", "|---|---:|---:|"]
    for key, (n, size) in sorted(agg.items(), key=lambda e: (e[0].count("/"), e[0].lower())):
        result.append(f"| {code(key)} | {n:,} | {human_bytes(size)} |")
    return result


def csv_profile(path):
    """Bounded sampling for values; complete row-count when practical."""
    header = []
    counts = Counter()
    empties = Counter()
    common = defaultdict(Counter)
    numbers = defaultdict(list)
    rows = 0
    errors = []
    try:
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            header = reader.fieldnames or []
            for row in reader:
                rows += 1
                if rows > CSV_SAMPLE_LIMIT:
                    continue
                for h in header:
                    val = (row.get(h) or "").strip()
                    counts[h] += 1
                    if not val or val.lower() in {"null", "none", "nan", "na", "n/a"}:
                        empties[h] += 1
                    else:
                        common[h][val] += 1
                        if len(numbers[h]) < 1200:
                            try:
                                v = float(val)
                                if abs(v) < 1e30:
                                    numbers[h].append(v)
                            except ValueError:
                                pass
    except Exception as e:
        errors.append(f"Could not read: {type(e).__name__}: {e}")
    return {"path": path, "rows": rows, "columns": header, "sampled": min(rows, CSV_SAMPLE_LIMIT),
            "count": counts, "empty": empties, "common": common, "numbers": numbers, "errors": errors}


def selected_fields(profile):
    headers = profile["columns"]
    matching = []
    patterns = ["file", "image", "location", "lake", "date", "year", "month", "lat", "lon", "variable", "mean", "std", "species", "toxin", "event", "cloud", "temp", "salin", "wind", "chlor", "quality", "label", "target", "severity", "area"]
    for h in headers:
        if any(pattern in h.lower() for pattern in patterns):
            matching.append(h)
    return matching[:MAX_COLUMN_PREVIEW] or headers[:min(MAX_COLUMN_PREVIEW, len(headers))]


def profile_lines(profile):
    p = profile
    lines = [f"#### {code(p['path'].relative_to(REPO))}",
             f"Rows: **{p['rows']:,}**; columns: **{len(p['columns'])}**; value statistics from first {p['sampled']:,} rows."]
    if p["errors"]:
        lines.extend(f"- {tidy(err)}" for err in p["errors"])
        return lines + [""]
    lines.append("**All columns:** " + ", ".join(code(x) for x in p["columns"]) + ".")
    lines += ["", "| Field | Filled | Distinct (sample) | Example values (frequency) |", "|---|---:|---:|---|"]
    for h in selected_fields(p):
        nonempty = p["count"][h] - p["empty"][h]
        examples = "; ".join(f"{tidy(v, 25)} ({n:,})" for v, n in p["common"][h].most_common(3)) or "â€”"
        lines.append(f"| {code(h)} | {nonempty:,}/{p['sampled']:,} | {len(p['common'][h]):,} | {examples} |")
    return lines + [""]


def image_shape_lines(root, files):
    dirs = defaultdict(list)
    for f in files:
        if f.suffix.lower() in IMAGE_EXTS:
            dirs[str(f.parent.relative_to(root))].append(f)
    if not dirs:
        return ["No images present.", ""]
    try:
        from PIL import Image
        pillow = True
    except ImportError:
        pillow = False
    lines = ["| Image subfolder | Count | Extensions | Dimensions (up to 8 sampled files) |", "|---|---:|---|---|"]
    for d, fs in sorted(dirs.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        ext = Counter(f.suffix.lower() for f in fs)
        dims = Counter()
        if pillow:
            for f in fs[:8]:
                try:
                    with Image.open(f) as im:
                        dims[f"{im.width}Ã—{im.height}"] += 1
                except Exception:
                    dims["unreadable"] += 1
        desc = ", ".join(f"{k}: {v}" for k,v in dims.most_common()) if pillow else "Install Pillow to inspect"
        lines.append(f"| {code(d)} | {len(fs):,} | {', '.join(f'{k}: {v}' for k,v in ext.most_common())} | {desc} |")
    return lines + [""]


def paired_assets(root, files):
    raw_candidates = [p for p in files if p.parent.name.lower() == 'combined_raw_images' and p.suffix.lower() in {'.jpg','.jpeg','.png'}]
    heat_candidates = [p for p in files if p.parent.name.lower() == 'massive_hab_satellite_dataset' and p.suffix.lower() == '.png' and p.stem.lower().endswith('_heatmap')]
    if not raw_candidates or not heat_candidates:
        return [f"Combined raw files: {len(raw_candidates):,}; heatmap files: {len(heat_candidates):,}. Direct comparison not possible if either folder is absent.", ""]
    raw = {p.stem.lower(): p for p in raw_candidates}
    heat = {p.stem.lower()[:-len('_heatmap')]: p for p in heat_candidates}
    shared = raw.keys() & heat.keys()
    lines = [f"- Raw files in {code('combined_raw_images')}: **{len(raw_candidates):,}**",
             f"- Heatmaps in {code('massive_hab_satellite_dataset')}: **{len(heat_candidates):,}**",
             f"- Filename-matched pairs: **{len(shared):,}**",
             f"- Unmatched raw stems: **{len(raw.keys()-heat.keys()):,}**",
             f"- Unmatched heatmap stems: **{len(heat.keys()-raw.keys()):,}**",
             "- This is structural pairing, not proof of identical pixel alignment or independent labels.", ""]
    return lines


def climate_profile(csv_profiles, root):
    climate_files = []
    for p in csv_profiles:
        if p['path'].is_relative_to(root) and {'year','month','latitude','longitude','variable','mean'}.issubset(set(p['columns'])):
            climate_files.append(p['path'])
    if not climate_files:
        return ["No long-form monthly climate CSV identified from the column schema.", ""]
    lines = []
    for path in climate_files:
        years, variables, coords, months, by_group, qualities = set(), Counter(), set(), set(), Counter(), Counter()
        n = 0
        with path.open('r', encoding='utf-8-sig', errors='replace', newline='') as fh:
            for row in csv.DictReader(fh):
                n += 1
                year, month = row.get('year',''), row.get('month','')
                lat, lon = row.get('latitude',''), row.get('longitude','')
                var = row.get('variable','')
                years.add(year)
                coords.add((lat,lon))
                months.add((year,month))
                variables[var] += 1
                by_group[(lat,lon,year,month)] += 1
                qualities[row.get('qc_filter','')] += 1
        lines.extend([f"#### {code(path.relative_to(REPO))}",
                      f"- Records: **{n:,}**, coordinate sites: **{len(coords):,}**, years: **{', '.join(sorted(years))}**",
                      f"- Variables: {', '.join(f'{v} ({q:,})' for v,q in sorted(variables.items()))}",
                      f"- Distinct site Ã— year Ã— month groups: **{len(by_group):,}**; rows per group: {dict(Counter(by_group.values()).most_common())}",
                      f"- QC flags: {dict(qualities)}",
                      "- Coordinates: " + "; ".join(f"({a}, {b})" for a,b in sorted(coords)),
                      "- Resolution represented by this table: **monthly summaries**, not hourly samples or image-pixel measurements.", ""])
    return lines


def inspect_netcdf(root, files):
    nc = [p for p in files if p.suffix.lower() in {'.nc','.nc4','.cdf'}]
    if not nc:
        return ["No NetCDF files found under this root.", ""]
    lines = [f"Found **{len(nc):,}** NetCDF files."]
    try:
        import xarray as xr
    except ImportError:
        return lines + ["Install `xarray` + a NetCDF backend to inspect variable dimensions.", ""]
    visited = set()
    for fp in nc:
        if fp.parent in visited or len(visited) >= 4:
            continue
        visited.add(fp.parent)
        try:
            with xr.open_dataset(fp) as ds:
                lines += [f"- Example {code(fp.relative_to(REPO))}: dims={tidy(dict(ds.sizes), 140)}; data variables={', '.join(ds.data_vars.keys()) or 'none'}"]
        except Exception as err:
            lines += [f"- Example {code(fp.relative_to(REPO))}: {tidy(err, 100)}"]
    return lines + [""]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = ["# d3motr1x / 00 â€” Data reconnaissance", "",
              "**Purpose:** understand the available data before choosing experiments. This script reads files only; it does not clean, delete, relabel, retrain or download anything.", "",
              f"Repository: {code(REPO)}", ""]
    inventory = []
    profiles = []
    for name in DATA_ROOT_NAMES:
        root = REPO / name
        report += [f"## Dataset root: {name}", ""]
        if not root.exists():
            report += ["**NOT FOUND.** Check repository location and folder spelling.", ""]
            continue
        files = root_files(root)
        sizes = Counter()
        exts = Counter()
        for f in files:
            try:
                size = f.stat().st_size
            except OSError:
                size = 0
            sizes['bytes'] += size
            exts[f.suffix.lower() or '[none]'] += 1
            inventory.append((str(f.relative_to(REPO)), name, f.suffix.lower() or '[none]', size))
        report += [f"**{len(files):,} files**, {human_bytes(sizes['bytes'])} total.", "",
                   "### Folder structure and contents", ""]
        report.extend(folder_table(root, files))
        report += ["", "### File types", "", "| Extension | Count |", "|---|---:|"]
        report.extend(f"| {code(x)} | {n:,} |" for x,n in exts.most_common())
        report += ["", "### Image assets", ""]
        report.extend(image_shape_lines(root, files))
        report += ["### CSV tables and fields", ""]
        for fp in (f for f in files if f.suffix.lower() == '.csv'):
            p = csv_profile(fp)
            profiles.append(p)
            report.extend(profile_lines(p))
        report += ["### NetCDF contents", ""]
        report.extend(inspect_netcdf(root, files))
        if name == 'Algae bloom dataset':
            report += ["### Direct RGBâ€“heatmap correspondence", ""]
            report.extend(paired_assets(root, files))
        if name.startswith('International Comprehensive'):
            report += ["### Climate coverage and grain", ""]
            report.extend(climate_profile(profiles, root))
    report += ["## Data-to-model planning notes", "",
               "- **Visual inputs:** image files and their source metadata; image dimensions, provenance and image pairing recorded above.",
               "- **Environmental inputs:** climate CSV variables, their locations, timestamps and summary-statistic levels.",
               "- **Potential targets:** catalog columns and HAEDAT fields are inventoried; whether they qualify as independently observed targets will be decided separately.",
               "- **Alignment requirement:** inspect which image timestamps and lake locations can be matched to climate data without extrapolation.",
               "- **Next step:** use this map to decide which actual arrays are available for image-only, multimodal and reconstruction experiments.", ""]

    manifest = OUT / '00_file_inventory.csv'
    with manifest.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['relative_path','dataset_root','extension','size_bytes'])
        writer.writerows(inventory)
    out_md = OUT / '00_dataset_map.md'
    out_md.write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(f'Data roots found: {sum((REPO / n).exists() for n in DATA_ROOT_NAMES)}/2')
    print(f'Files indexed: {len(inventory):,}')
    print(f'CSV tables inspected: {len(profiles)}')
    print(f'Report: {out_md}')
    print(f'File inventory: {manifest}')


if __name__ == '__main__':
    main()

