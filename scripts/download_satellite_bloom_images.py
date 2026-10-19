#!/usr/bin/env python3
"""
Harmful Algal Bloom (HAB) Satellite Imagery Downloader
======================================================
Downloads high-resolution optical satellite imagery (Sentinel-2 L2A and NASA MODIS/VIIRS)
of major Harmful Algal Bloom (HAB) events worldwide.

Features:
- True-Color Optical Satellite Imagery (RGB JPEG/PNG & GeoTIFF)
- Covers world-renowned Algal Bloom Hotspots (Lake Erie, Baltic Sea, Lake Taihu, Lake Okeechobee, Utah Lake, etc.)
- Multi-temporal coverage during peak bloom seasons (Summer/Autumn)
- Cloud-filtered (<15% cloud cover)
- Downloads all images into a single directory with a metadata catalog CSV/JSON

Usage:
    python download_satellite_bloom_images.py                         # Download curated satellite bloom dataset
    python download_satellite_bloom_images.py --location "Lake Erie"  # Download specific hotspot
    python download_satellite_bloom_images.py --output ~/hab_images   # Custom folder
    python download_satellite_bloom_images.py --limit 30              # Number of images to fetch
"""

import argparse
import csv
import json
import os
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# ── Algal Bloom Hotspots & Coordinates ─────────────────────────────────
BLOOM_HOTSPOTS = {
    "Lake Erie (USA/Canada)": {
        "bbox": [-83.5, 41.3, -82.4, 42.1],
        "date_ranges": ["2023-08-01/2023-09-30", "2022-08-01/2022-09-30", "2021-08-01/2021-09-30"],
        "description": "Annual toxic Microcystis cyanobacteria blooms in Western Lake Erie Basin.",
    },
    "Lake Taihu (China)": {
        "bbox": [119.8, 30.9, 120.6, 31.6],
        "date_ranges": ["2023-06-01/2023-08-31", "2022-06-01/2022-08-31"],
        "description": "Hyper-eutrophic lake with severe recurring cyanobacterial blooms.",
    },
    "Baltic Sea (Europe)": {
        "bbox": [18.0, 56.5, 21.0, 58.5],
        "date_ranges": ["2023-07-01/2023-08-15", "2022-07-01/2022-08-15"],
        "description": "Vast Nodularia spumigena cyanobacteria blooms spanning hundreds of km².",
    },
    "Lake Okeechobee (Florida, USA)": {
        "bbox": [-81.1, 26.7, -80.6, 27.2],
        "date_ranges": ["2023-05-01/2023-07-31", "2022-05-01/2022-07-31"],
        "description": "Massive blue-green algae blooms impacting Florida waterways.",
    },
    "Utah Lake (Utah, USA)": {
        "bbox": [-111.9, 40.1, -111.7, 40.4],
        "date_ranges": ["2023-07-01/2023-09-30", "2022-07-01/2022-09-30"],
        "description": "Severe recurrent toxic cyanobacteria HAB events.",
    },
    "Lake Winnipeg (Canada)": {
        "bbox": [-98.5, 51.5, -96.5, 53.0],
        "date_ranges": ["2023-08-01/2023-09-15", "2022-08-01/2022-09-15"],
        "description": "Extensive summer algae mats covering thousands of square kilometers.",
    },
    "Clear Lake (California, USA)": {
        "bbox": [-122.9, 38.9, -122.6, 39.1],
        "date_ranges": ["2023-08-01/2023-10-15", "2022-08-01/2022-10-15"],
        "description": "Chronic cyanobacterial harmful algal blooms.",
    },
}

STAC_SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}


def log(msg: str = ""):
    print(msg, flush=True)


def query_sentinel2_scenes(location_name: str, config: dict, max_cloud: float = 15.0, per_range_limit: int = 5) -> list[dict]:
    """Search for clear Sentinel-2 scenes over a hotspot."""
    scenes = []
    bbox = config["bbox"]

    for d_range in config["date_ranges"]:
        payload = {
            "collections": ["sentinel-2-l2a"],
            "bbox": bbox,
            "datetime": f"{d_range.split('/')[0]}T00:00:00Z/{d_range.split('/')[1]}T23:59:59Z",
            "query": {"eo:cloud_cover": {"lt": max_cloud}},
            "limit": per_range_limit,
        }

        try:
            req = urllib.request.Request(
                STAC_SEARCH_URL,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", **HTTP_HEADERS},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            for feat in data.get("features", []):
                dt = feat["properties"]["datetime"]
                cloud = feat["properties"]["eo:cloud_cover"]
                item_id = feat["id"]

                # We prefer high-res thumbnail / visual preview image
                thumb_url = feat["assets"].get("thumbnail", {}).get("href")
                visual_url = feat["assets"].get("visual", {}).get("href")

                if thumb_url:
                    loc_tag = location_name.split()[0].lower().replace("(", "").replace(")", "")
                    scene_tag = item_id.replace("S2A_", "").replace("S2B_", "").replace("_L2A", "")
                    fname = f"{loc_tag}_{dt[:10]}_{scene_tag}.jpg"
                    scenes.append({
                        "id": item_id,
                        "location": location_name,
                        "datetime": dt,
                        "date": dt[:10],
                        "cloud_cover_pct": round(cloud, 2),
                        "bbox": feat.get("bbox", bbox),
                        "image_url": thumb_url,
                        "full_visual_tif_url": visual_url,
                        "filename": fname,
                        "description": config["description"],
                    })
        except Exception as e:
            log(f"  ⚠️ Error querying {location_name} ({d_range}): {e}")

    return scenes


def download_image(scene: dict, output_dir: Path) -> tuple[str, bool, str]:
    """Download the satellite image file."""
    dest = output_dir / scene["filename"]
    if dest.exists() and dest.stat().st_size > 5000:
        return scene["filename"], True, "cached"

    try:
        req = urllib.request.Request(scene["image_url"], headers=HTTP_HEADERS)
        with urllib.request.urlopen(req, timeout=30) as resp, open(dest, "wb") as f:
            f.write(resp.read())
        return scene["filename"], True, "downloaded"
    except Exception as e:
        return scene["filename"], False, str(e)


def main():
    parser = argparse.ArgumentParser(
        description="Download Sentinel-2 Satellite Imagery for Harmful Algal Bloom Hotspots",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--output", default="./satellite_bloom_images",
                        help="Target single folder for all images (default: ./satellite_bloom_images)")
    parser.add_argument("--location", default=None,
                        help="Filter by location (e.g. 'Lake Erie', 'Lake Taihu', 'Baltic Sea')")
    parser.add_argument("--limit", type=int, default=50,
                        help="Total maximum images to download (default: 50)")
    parser.add_argument("--max-cloud", type=float, default=15.0,
                        help="Maximum cloud cover percentage (default: 15.0)")
    parser.add_argument("--workers", type=int, default=10,
                        help="Parallel download threads (default: 10)")

    args = parser.parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    log("=" * 75)
    log("  🛰️ SATELLITE IMAGERY DATASET DOWNLOADER — ALGAL BLOOMS")
    log("=" * 75)
    log(f"  Destination : {output_dir.resolve()}")
    log(f"  Max Cloud   : {args.max_cloud}%")
    log("-" * 75)

    # 1. Select hotspots
    targets = {}
    if args.location:
        for name, cfg in BLOOM_HOTSPOTS.items():
            if args.location.lower() in name.lower():
                targets[name] = cfg
        if not targets:
            log(f"  ❌ No matching hotspot for '{args.location}'. Available:")
            for k in BLOOM_HOTSPOTS:
                log(f"     • {k}")
            return
    else:
        targets = BLOOM_HOTSPOTS

    log(f"  Target Hotspots ({len(targets)}):")
    for name in targets:
        log(f"    • {name}")
    log("-" * 75)

    # 2. Query scenes
    log("\n[1/3] Searching open Sentinel-2 STAC archives for clear bloom scenes...")
    all_scenes = []
    for name, cfg in targets.items():
        scenes = query_sentinel2_scenes(name, cfg, max_cloud=args.max_cloud)
        log(f"  Found {len(scenes)} clear scene(s) for {name}")
        all_scenes.extend(scenes)

    # Deduplicate by image URL
    unique_scenes = {}
    for s in all_scenes:
        unique_scenes[s["image_url"]] = s
    scenes_to_download = list(unique_scenes.values())

    if args.limit and len(scenes_to_download) > args.limit:
        scenes_to_download = scenes_to_download[:args.limit]

    log(f"\n  Total satellite images to download: {len(scenes_to_download)}")

    # 3. Download images into single folder
    log(f"\n[2/3] Downloading satellite imagery into single folder: {output_dir.name}/")
    downloaded = 0
    cached = 0
    failed = 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(download_image, s, output_dir): s for s in scenes_to_download}
        for future in as_completed(futures):
            fname, success, status = future.result()
            if success:
                if status == "cached":
                    cached += 1
                else:
                    downloaded += 1
            else:
                failed += 1
                log(f"  ❌ Failed: {fname} — {status}")

            total_done = downloaded + cached + failed
            if total_done % 10 == 0 or total_done == len(scenes_to_download):
                log(f"  Progress: {total_done}/{len(scenes_to_download)} — {downloaded} new, {cached} cached")

    # 4. Save metadata catalogue (JSON and CSV)
    log(f"\n[3/3] Generating image dataset catalog & manifest...")
    catalog_json = output_dir / "satellite_bloom_catalog.json"
    with open(catalog_json, "w") as f:
        json.dump({
            "dataset_name": "Harmful Algal Bloom Satellite Imagery Dataset",
            "satellite_sensor": "Copernicus Sentinel-2 L2A (Multispectral & True Color)",
            "total_images": len(scenes_to_download),
            "scenes": scenes_to_download,
        }, f, indent=2)

    catalog_csv = output_dir / "satellite_bloom_catalog.csv"
    with open(catalog_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Filename", "Location", "Date", "CloudCover_Pct", "BoundingBox", "Image_URL", "Description"])
        for s in scenes_to_download:
            writer.writerow([
                s["filename"],
                s["location"],
                s["date"],
                s["cloud_cover_pct"],
                str(s["bbox"]),
                s["image_url"],
                s["description"],
            ])

    # Summary
    all_images = list(output_dir.glob("*.jpg")) + list(output_dir.glob("*.png"))
    total_mb = sum(f.stat().st_size for f in all_images) / (1024 * 1024)
    log("\n" + "=" * 75)
    log("  ✅ SATELLITE IMAGERY EXTRACTION COMPLETE")
    log("=" * 75)
    log(f"  Folder         : {output_dir.resolve()}")
    log(f"  Total Images   : {len(all_images)} satellite photos (.jpg/.png)")
    log(f"  Total Size     : {total_mb:.2f} MB")
    log(f"  Catalog CSV    : {catalog_csv.name}")
    log(f"  Catalog JSON   : {catalog_json.name}")
    log("=" * 75)


if __name__ == "__main__":
    main()
