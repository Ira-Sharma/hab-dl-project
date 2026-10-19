#!/usr/bin/env python3
"""
Harmful Algal Bloom (HAB) In-Situ Dataset Downloader
====================================================
Downloads in-situ oceanographic observations (chlorophyll, phytoplankton,
dissolved oxygen, nutrients, temperature, salinity) from Copernicus Marine Service
via direct public S3 storage (no credentials required).

All files are downloaded into a single folder as requested.

Usage:
    python download_hab_data.py                         # Download latest available day (~350MB, ~3500 NetCDF files)
    python download_hab_data.py --days 2                # Download last 2 days
    python download_hab_data.py --start 20260818 --end 20260819
    python download_hab_data.py --limit 50              # Download first 50 files (test run)
    python download_hab_data.py --output /path/to/dir   # Specify target folder
    python download_hab_data.py --workers 20            # 20 parallel download threads
"""

import argparse
import json
import os
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

# ── Constants ──────────────────────────────────────────────────────────
S3_BASE = "https://s3.waw3-1.cloudferro.com"
S3_BUCKET = "mdl-native-01"
S3_PREFIX = (
    "native/INSITU_GLO_PHYBGCWAV_DISCRETE_MYNRT_013_030/"
    "cmems_obs-ins_glo_phybgcwav_mynrt_na_irr_202311/latest"
)
S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

XML_NS = {
    "csw": "http://www.opengis.net/cat/csw/2.0.2",
    "gmd": "http://www.isotc211.org/2005/gmd",
    "gco": "http://www.isotc211.org/2005/gco",
    "gmx": "http://www.isotc211.org/2005/gmx",
    "gml": "http://www.opengis.net/gml/3.2",
}


def log(msg: str = ""):
    print(msg, flush=True)


def parse_xml_metadata(xml_path: str) -> dict:
    """Extract metadata from ISO 19139 XML file if available."""
    if not os.path.exists(xml_path):
        return {
            "title": "Global Ocean - In-Situ Near-Real-Time Observations",
            "product_id": "INSITU_GLO_PHYBGCWAV_DISCRETE_MYNRT_013_030",
            "doi": "https://doi.org/10.48670/moi-00036",
            "format": "NetCDF-4",
        }

    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        md = root.find(".//gmd:MD_Metadata", XML_NS)
        if md is None:
            md = root

        title_el = md.find(".//gmd:identificationInfo//gmd:title/gco:CharacterString", XML_NS)
        title = title_el.text.strip() if title_el is not None else "Global Ocean In-Situ NRT Observations"

        alt_el = md.find(".//gmd:identificationInfo//gmd:alternateTitle/gco:CharacterString", XML_NS)
        pid = alt_el.text.strip() if alt_el is not None else "INSITU_GLO_PHYBGCWAV_DISCRETE_MYNRT_013_030"

        abs_el = md.find(".//gmd:identificationInfo//gmd:abstract/gco:CharacterString", XML_NS)
        abstract = abs_el.text.strip() if abs_el is not None else ""
        doi = next((p.strip() for p in abstract.split() if "doi.org" in p), "https://doi.org/10.48670/moi-00036")

        return {
            "title": title,
            "product_id": pid,
            "doi": doi,
            "format": "NetCDF-4",
            "source_xml": os.path.abspath(xml_path),
        }
    except Exception as e:
        log(f"  [Notice] XML parsing note: {e}")
        return {
            "title": "Global Ocean - In-Situ Near-Real-Time Observations",
            "product_id": "INSITU_GLO_PHYBGCWAV_DISCRETE_MYNRT_013_030",
            "doi": "https://doi.org/10.48670/moi-00036",
            "format": "NetCDF-4",
        }


def s3_list_objects(prefix: str, delimiter: str = "", max_keys: int = 1000, continuation_token: str = None) -> ET.Element:
    """Call S3 ListObjectsV2 API."""
    url = f"{S3_BASE}/{S3_BUCKET}?list-type=2&prefix={prefix}&max-keys={max_keys}"
    if delimiter:
        url += f"&delimiter={delimiter}"
    if continuation_token:
        url += f"&continuation-token={urllib.parse.quote(continuation_token)}"
    req = urllib.request.Request(url, headers=HTTP_HEADERS)
    with urllib.request.urlopen(req, timeout=25) as resp:
        return ET.parse(resp).getroot()


def list_available_dates() -> list[str]:
    """List all available daily date folders on S3."""
    dates = []
    continuation_token = None
    while True:
        root = s3_list_objects(f"{S3_PREFIX}/", delimiter="/", max_keys=1000, continuation_token=continuation_token)
        for cp in root.findall(f"{S3_NS}CommonPrefixes"):
            prefix = cp.find(f"{S3_NS}Prefix").text
            date_str = prefix.rstrip("/").split("/")[-1]
            if date_str.isdigit() and len(date_str) == 8:
                dates.append(date_str)
        is_truncated = root.find(f"{S3_NS}IsTruncated")
        if is_truncated is not None and is_truncated.text == "true":
            token_el = root.find(f"{S3_NS}NextContinuationToken")
            continuation_token = token_el.text if token_el is not None else None
            if not continuation_token:
                break
        else:
            break
    return sorted(dates)


def list_files_for_date(date_str: str) -> list[dict]:
    """List all NetCDF files for a given date folder."""
    files = []
    prefix = f"{S3_PREFIX}/{date_str}/"
    continuation_token = None
    while True:
        root = s3_list_objects(prefix, max_keys=1000, continuation_token=continuation_token)
        for contents in root.findall(f"{S3_NS}Contents"):
            key = contents.find(f"{S3_NS}Key").text
            size = int(contents.find(f"{S3_NS}Size").text)
            filename = key.split("/")[-1]
            if filename.endswith(".nc"):
                files.append({
                    "key": key,
                    "filename": filename,
                    "size": size,
                    "url": f"{S3_BASE}/{S3_BUCKET}/{key}",
                    "date": date_str,
                })
        is_truncated = root.find(f"{S3_NS}IsTruncated")
        if is_truncated is not None and is_truncated.text == "true":
            token_el = root.find(f"{S3_NS}NextContinuationToken")
            continuation_token = token_el.text if token_el is not None else None
            if not continuation_token:
                break
        else:
            break
    return files


def download_file(file_info: dict, output_dir: Path) -> tuple[str, bool, str]:
    """Download a single NetCDF file."""
    dest = output_dir / file_info["filename"]
    if dest.exists() and dest.stat().st_size == file_info["size"]:
        return file_info["filename"], True, "skipped"

    temp_dest = output_dir / f".{file_info['filename']}.tmp"
    try:
        req = urllib.request.Request(file_info["url"], headers=HTTP_HEADERS)
        with urllib.request.urlopen(req, timeout=30) as resp, open(temp_dest, "wb") as out:
            while chunk := resp.read(65536):
                out.write(chunk)
        temp_dest.replace(dest)
        return file_info["filename"], True, "downloaded"
    except Exception as e:
        if temp_dest.exists():
            try:
                temp_dest.unlink()
            except Exception:
                pass
        return file_info["filename"], False, str(e)


def format_size(size_bytes: int) -> str:
    """Format bytes into human-readable representation."""
    if size_bytes >= 1_000_000_000:
        return f"{size_bytes / 1_000_000_000:.2f} GB"
    elif size_bytes >= 1_000_000:
        return f"{size_bytes / 1_000_000:.1f} MB"
    elif size_bytes >= 1_000:
        return f"{size_bytes / 1_000:.1f} KB"
    return f"{size_bytes} B"


def main():
    parser = argparse.ArgumentParser(
        description="Download HAB in-situ NetCDF dataset from Copernicus Marine S3",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--xml", default=os.path.expanduser(
        "~/Downloads/INSITU_GLO_PHYBGCWAV_DISCRETE_MYNRT_013_030.xml"
    ), help="Path to CMEMS XML metadata file")
    parser.add_argument("--output", default="./hab_dataset_output",
                        help="Target single folder for all data (default: ./hab_dataset_output)")
    parser.add_argument("--days", type=int, default=1,
                        help="Number of recent days to download (default: 1)")
    parser.add_argument("--start", help="Start date in YYYYMMDD format")
    parser.add_argument("--end", help="End date in YYYYMMDD format")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit total number of files to download (useful for quick testing)")
    parser.add_argument("--workers", type=int, default=16,
                        help="Number of parallel download threads (default: 16)")
    parser.add_argument("--list-dates", action="store_true",
                        help="List available date folders without downloading")

    args = parser.parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    log("=" * 70)
    log("  🌊 HARMFUL ALGAL BLOOM (HAB) IN-SITU DATASET DOWNLOADER")
    log("=" * 70)

    # 1. Parse metadata
    info = parse_xml_metadata(args.xml)
    log(f"  Product Title : {info['title']}")
    log(f"  Product ID    : {info['product_id']}")
    log(f"  DOI           : {info['doi']}")
    log(f"  Format        : {info['format']}")
    log("=" * 70)

    # 2. List dates
    log("\n[1/4] Checking available dates on CloudFerro S3 storage...")
    available_dates = list_available_dates()
    log(f"  Found {len(available_dates)} date folder(s): {available_dates[0]} → {available_dates[-1]}")

    if args.list_dates:
        log("\nAvailable dates:")
        for d in available_dates:
            log(f"  - {d}")
        return

    # 3. Determine dates to fetch
    if args.start and args.end:
        target_dates = [d for d in available_dates if args.start <= d <= args.end]
    elif args.start:
        target_dates = [d for d in available_dates if d >= args.start]
    else:
        target_dates = available_dates[-args.days:]

    if not target_dates:
        log("  ❌ No dates matched criteria.")
        return

    log(f"\n[2/4] Selected date(s): {', '.join(target_dates)}")

    # 4. Enumerate files
    log("\n[3/4] Enumerating NetCDF data files...")
    all_files = []
    for d in target_dates:
        files = list_files_for_date(d)
        log(f"  • Date {d}: {len(files)} files ({format_size(sum(f['size'] for f in files))})")
        all_files.extend(files)

    if args.limit and args.limit > 0:
        all_files = all_files[:args.limit]
        log(f"  (Limiting to first {args.limit} files as requested)")

    total_bytes = sum(f["size"] for f in all_files)
    log(f"\n  Total files to download: {len(all_files)} ({format_size(total_bytes)})")
    log(f"  Destination folder:     {output_dir.resolve()}")
    log(f"  Parallel workers:       {args.workers}")

    # 5. Download files
    log(f"\n[4/4] Starting parallel downloads into a single folder...")
    downloaded = 0
    skipped = 0
    failed = 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(download_file, f, output_dir): f for f in all_files}
        for future in as_completed(futures):
            filename, success, status = future.result()
            if success:
                if status == "skipped":
                    skipped += 1
                else:
                    downloaded += 1
            else:
                failed += 1
                log(f"  ⚠️ Failed: {filename} ({status})")

            total_done = downloaded + skipped + failed
            if total_done % 100 == 0 or total_done == len(all_files):
                pct = (total_done / len(all_files)) * 100
                log(f"  Progress: {total_done}/{len(all_files)} ({pct:.1f}%) — {downloaded} downloaded, {skipped} cached, {failed} errors")

    # 6. Save metadata manifest
    metadata_out = {
        "dataset_info": info,
        "download_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_files": len(all_files),
        "total_size_bytes": total_bytes,
        "total_size_human": format_size(total_bytes),
        "dates_included": target_dates,
        "key_hab_variables": {
            "CPHL": "Chlorophyll-a concentration (mg/m³) — primary HAB indicator",
            "CHLT": "Total chlorophyll concentration (mg/m³)",
            "FLU2": "Chlorophyll-a fluorescence",
            "CDOM": "Colored dissolved organic matter",
            "DOXY": "Dissolved oxygen (mmol/m³)",
            "NTAW": "Nitrate (µmol/kg)",
            "TEMP": "Sea temperature (°C)",
            "PSAL": "Practical salinity (PSU)",
            "TURB": "Turbidity (NTU)",
        },
    }
    meta_file = output_dir / "dataset_metadata.json"
    with open(meta_file, "w") as f:
        json.dump(metadata_out, f, indent=2)

    # 7. Summary
    final_files = list(output_dir.glob("*.nc"))
    final_size = sum(f.stat().st_size for f in final_files)
    log("\n" + "=" * 70)
    log("  ✅ EXTRACTION COMPLETE")
    log("=" * 70)
    log(f"  Folder:       {output_dir.resolve()}")
    log(f"  NetCDF Files: {len(final_files)} files")
    log(f"  Total Size:   {format_size(final_size)}")
    log(f"  Metadata:     {meta_file.name}")
    log("=" * 70)


if __name__ == "__main__":
    main()
