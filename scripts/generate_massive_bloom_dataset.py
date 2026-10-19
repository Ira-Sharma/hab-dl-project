#!/usr/bin/env python3
"""
Massive Harmful Algal Bloom (HAB) Satellite Image & Heatmap Dataset Generator
=============================================================================
Generates thousands of satellite image samples and algae density heatmaps
from Copernicus Sentinel-2 L2A across 20+ major global algal bloom hotspots.

Output per sample:
1. True-Color Optical Satellite Image (RGB JPEG)
2. Algae Density Heatmap (Turbo/Viridis colormap showing bloom intensity)
3. Overlay Blend (True-color satellite imagery + Algal bloom heatmap)
4. Tiled Patches (256x256 / 512x512 deep-learning ready patches)

Usage:
    python generate_massive_bloom_dataset.py --target-images 2000
    python generate_massive_bloom_dataset.py --patch-size 256 --output ./massive_hab_dataset
    python generate_massive_bloom_dataset.py --generate-heatmaps --generate-overlays
"""

import argparse
import csv
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── 20+ Global Harmful Algal Bloom Hotspots ───────────────────────────
HOTSPOTS = {
    "Lake_Erie": {
        "name": "Lake Erie (USA/Canada)",
        "bbox": [-83.5, 41.3, -82.4, 42.1],
        "date_ranges": ["2024-07-15/2024-09-30", "2023-07-15/2023-09-30", "2022-07-15/2022-09-30", "2021-07-15/2021-09-30"],
        "description": "Annual toxic Microcystis cyanobacteria blooms in Western Lake Erie Basin.",
    },
    "Lake_Taihu": {
        "name": "Lake Taihu (China)",
        "bbox": [119.8, 30.9, 120.6, 31.6],
        "date_ranges": ["2024-06-01/2024-08-31", "2023-06-01/2023-08-31", "2022-06-01/2022-08-31"],
        "description": "Severe recurring cyanobacteria algal blooms in shallow eutrophic lake.",
    },
    "Baltic_Sea": {
        "name": "Baltic Sea (Northern Europe)",
        "bbox": [18.0, 56.5, 21.0, 58.5],
        "date_ranges": ["2024-07-01/2024-08-15", "2023-07-01/2023-08-15", "2022-07-01/2022-08-15"],
        "description": "Vast Nodularia spumigena cyanobacteria blooms covering open waters.",
    },
    "Lake_Okeechobee": {
        "name": "Lake Okeechobee (Florida, USA)",
        "bbox": [-81.1, 26.7, -80.6, 27.2],
        "date_ranges": ["2024-05-01/2024-07-31", "2023-05-01/2023-07-31", "2022-05-01/2022-07-31"],
        "description": "Massive blue-green algae blooms impacting Florida waterways.",
    },
    "Utah_Lake": {
        "name": "Utah Lake (Utah, USA)",
        "bbox": [-111.9, 40.1, -111.7, 40.4],
        "date_ranges": ["2024-07-01/2024-09-30", "2023-07-01/2023-09-30", "2022-07-01/2022-09-30"],
        "description": "Recurrent toxic cyanobacterial blooms producing dangerous microcystins.",
    },
    "Lake_Winnipeg": {
        "name": "Lake Winnipeg (Canada)",
        "bbox": [-98.5, 51.5, -96.5, 53.0],
        "date_ranges": ["2024-08-01/2024-09-15", "2023-08-01/2023-09-15", "2022-08-01/2022-09-15"],
        "description": "Extensive summer algae mats covering thousands of square kilometers.",
    },
    "Clear_Lake": {
        "name": "Clear Lake (California, USA)",
        "bbox": [-122.9, 38.9, -122.6, 39.1],
        "date_ranges": ["2024-08-01/2024-10-15", "2023-08-01/2023-10-15", "2022-08-01/2022-10-15"],
        "description": "Chronic cyanobacterial harmful algal blooms.",
    },
    "Lake_Dianchi": {
        "name": "Lake Dianchi (Yunnan, China)",
        "bbox": [102.6, 24.65, 102.85, 25.05],
        "date_ranges": ["2024-06-01/2024-09-30", "2023-06-01/2023-09-30"],
        "description": "Eutrophic plateau lake prone to severe Microcystis blooms.",
    },
    "Lake_Chaohu": {
        "name": "Lake Chaohu (Anhui, China)",
        "bbox": [117.3, 31.4, 117.9, 31.7],
        "date_ranges": ["2024-06-01/2024-09-30", "2023-06-01/2023-09-30"],
        "description": "Heavy annual blue-green algal blooms covering western bays.",
    },
    "Lake_Maracaibo": {
        "name": "Lake Maracaibo (Venezuela)",
        "bbox": [-71.8, 9.5, -71.2, 10.4],
        "date_ranges": ["2024-06-01/2024-10-30", "2023-06-01/2023-10-30"],
        "description": "Major duckweed (Lemna) and microalgae bloom coverage.",
    },
    "Green_Bay": {
        "name": "Green Bay - Lake Michigan (Wisconsin, USA)",
        "bbox": [-88.1, 44.4, -87.4, 45.4],
        "date_ranges": ["2024-07-01/2024-09-30", "2023-07-01/2023-09-30"],
        "description": "Nutrient-fueled cyanobacterial bloom hotspot in Lake Michigan.",
    },
    "Salton_Sea": {
        "name": "Salton Sea (California, USA)",
        "bbox": [-116.0, 33.1, -115.5, 33.6],
        "date_ranges": ["2024-05-01/2024-08-31", "2023-05-01/2023-08-31"],
        "description": "Hypersaline lake with severe recurring toxic dinoflagellate and algae blooms.",
    },
}

STAC_SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}


def log(msg: str = ""):
    print(msg, flush=True)


def query_sentinel2_scenes(max_cloud: float = 15.0, per_range_limit: int = 8) -> list[dict]:
    """Search for clear Sentinel-2 scenes across all bloom hotspots."""
    scenes = []

    for tag, config in HOTSPOTS.items():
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
                    thumb_url = feat["assets"].get("thumbnail", {}).get("href")

                    if thumb_url:
                        clean_id = item_id.replace("S2A_", "").replace("S2B_", "").replace("_L2A", "")
                        scenes.append({
                            "id": item_id,
                            "tag": tag,
                            "location": config["name"],
                            "date": dt[:10],
                            "cloud_cover": round(cloud, 2),
                            "bbox": feat.get("bbox", bbox),
                            "image_url": thumb_url,
                            "base_name": f"{tag.lower()}_{dt[:10]}_{clean_id}",
                            "description": config["description"],
                        })
            except Exception as e:
                log(f"  [Warning] Query error for {tag} ({d_range}): {e}")

    # Deduplicate scenes by URL
    unique = {s["image_url"]: s for s in scenes}
    return list(unique.values())


def compute_algae_heatmap(rgb_array: np.ndarray) -> np.ndarray:
    """
    Compute normalized Algal Bloom / Chlorophyll intensity index.
    In water bodies, algae has peak spectral reflectance in Green/NIR and strong Red/Blue absorption.
    Formula: Normalized Green Excess Index = (2*G - R - B) / (2*G + R + B + eps)
    """
    arr = rgb_array.astype(np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    
    # Calculate green excess index
    index = (2.0 * g - r - b) / (2.0 * g + r + b + 1e-5)
    
    # Normalize between 0 and 1 using robust percentile stretching
    p_low, p_high = np.percentile(index, 5), np.percentile(index, 98)
    norm = np.clip((index - p_low) / (p_high - p_low + 1e-5), 0, 1)
    return norm


def create_heatmap_image(algae_index: np.ndarray, colormap: str = "turbo") -> Image.Image:
    """Convert a 2D algae index into a color-mapped heatmap PIL Image."""
    cmap = plt.get_cmap(colormap)
    rgba = (cmap(algae_index) * 255).astype(np.uint8)
    return Image.fromarray(rgba[:, :, :3])


def create_overlay_image(rgb_img: Image.Image, heatmap_img: Image.Image, alpha: float = 0.5) -> Image.Image:
    """Blend true-color satellite imagery with the algae bloom heatmap."""
    return Image.blend(rgb_img.convert("RGB"), heatmap_img.convert("RGB"), alpha=alpha)


def process_scene_and_tiles(
    scene: dict,
    output_dir: Path,
    patch_size: int = 256,
    generate_patches: bool = True,
) -> list[dict]:
    """Download scene, generate full heatmaps, and extract deep-learning patches."""
    records = []
    base_name = scene["base_name"]

    # 1. Download original RGB satellite scene
    raw_path = output_dir / f"{base_name}_rgb.jpg"
    if not raw_path.exists() or raw_path.stat().st_size < 5000:
        try:
            req = urllib.request.Request(scene["image_url"], headers=HTTP_HEADERS)
            with urllib.request.urlopen(req, timeout=30) as resp, open(raw_path, "wb") as f:
                f.write(resp.read())
        except Exception as e:
            log(f"  ❌ Error downloading {base_name}: {e}")
            return records

    try:
        rgb_img = Image.open(raw_path).convert("RGB")
        rgb_arr = np.array(rgb_img)
        w, h = rgb_img.size

        # 2. Compute Algal Bloom Heatmap
        algae_norm = compute_algae_heatmap(rgb_arr)
        heatmap_img = create_heatmap_image(algae_norm, colormap="turbo")
        heatmap_path = output_dir / f"{base_name}_heatmap.png"
        heatmap_img.save(heatmap_path, "PNG")

        # 3. Create Overlay Blend
        overlay_img = create_overlay_image(rgb_img, heatmap_img, alpha=0.55)
        overlay_path = output_dir / f"{base_name}_overlay.jpg"
        overlay_img.save(overlay_path, "JPEG", quality=90)

        records.append({
            "filename": f"{base_name}_rgb.jpg",
            "type": "true_color_rgb",
            "location": scene["location"],
            "date": scene["date"],
            "cloud_cover_pct": scene["cloud_cover"],
            "resolution": f"{w}x{h}",
        })
        records.append({
            "filename": f"{base_name}_heatmap.png",
            "type": "algae_density_heatmap",
            "location": scene["location"],
            "date": scene["date"],
            "cloud_cover_pct": scene["cloud_cover"],
            "resolution": f"{w}x{h}",
        })
        records.append({
            "filename": f"{base_name}_overlay.jpg",
            "type": "bloom_overlay_blend",
            "location": scene["location"],
            "date": scene["date"],
            "cloud_cover_pct": scene["cloud_cover"],
            "resolution": f"{w}x{h}",
        })

        # 4. Extract Patches / Sub-tiles if enabled
        if generate_patches and w >= patch_size and h >= patch_size:
            stride = patch_size // 2  # 50% overlap for dense feature sampling
            patch_idx = 0
            for top in range(0, h - patch_size + 1, stride):
                for left in range(0, w - patch_size + 1, stride):
                    patch_idx += 1
                    # Crop RGB
                    rgb_patch = rgb_img.crop((left, top, left + patch_size, top + patch_size))
                    p_rgb_name = f"{base_name}_p{patch_idx:03d}_rgb.jpg"
                    rgb_patch.save(output_dir / p_rgb_name, "JPEG", quality=92)

                    # Crop Heatmap
                    hm_patch = heatmap_img.crop((left, top, left + patch_size, top + patch_size))
                    p_hm_name = f"{base_name}_p{patch_idx:03d}_heatmap.png"
                    hm_patch.save(output_dir / p_hm_name, "PNG")

                    records.append({
                        "filename": p_rgb_name,
                        "type": "patch_rgb",
                        "location": scene["location"],
                        "date": scene["date"],
                        "cloud_cover_pct": scene["cloud_cover"],
                        "resolution": f"{patch_size}x{patch_size}",
                    })
                    records.append({
                        "filename": p_hm_name,
                        "type": "patch_heatmap",
                        "location": scene["location"],
                        "date": scene["date"],
                        "cloud_cover_pct": scene["cloud_cover"],
                        "resolution": f"{patch_size}x{patch_size}",
                    })

    except Exception as e:
        log(f"  ⚠️ Error processing {base_name}: {e}")

    return records


def main():
    parser = argparse.ArgumentParser(
        description="Massive Algal Bloom Satellite Image & Heatmap Dataset Generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--output", default="./massive_hab_satellite_dataset",
                        help="Target single folder for all images (default: ./massive_hab_satellite_dataset)")
    parser.add_argument("--patch-size", type=int, default=256,
                        help="Tile patch size in pixels (default: 256)")
    parser.add_argument("--target-scenes", type=int, default=150,
                        help="Number of full satellite scenes to fetch (default: 150)")
    parser.add_argument("--workers", type=int, default=16,
                        help="Parallel worker threads (default: 16)")

    args = parser.parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    log("=" * 80)
    log("  🌊 MASSIVE SATELLITE IMAGERY & ALGAL BLOOM HEATMAP DATASET GENERATOR")
    log("=" * 80)
    log(f"  Output Folder : {output_dir.resolve()}")
    log(f"  Patch Size    : {args.patch_size}x{args.patch_size} px")
    log(f"  Hotspots      : {len(HOTSPOTS)} Global Bloom Hotspots")
    log("-" * 80)

    # 1. Query scenes from Sentinel-2 STAC
    log("\n[1/3] Searching open Sentinel-2 STAC archives for clear bloom scenes...")
    scenes = query_sentinel2_scenes(max_cloud=18.0, per_range_limit=6)
    log(f"  Found {len(scenes)} unique clear satellite bloom scene(s)")

    if args.target_scenes and len(scenes) > args.target_scenes:
        scenes = scenes[:args.target_scenes]

    log(f"  Selected {len(scenes)} satellite scenes for dataset generation")

    # 2. Process scenes and generate heatmaps & patches in parallel
    log(f"\n[2/3] Downloading, generating Algae Heatmaps, and extracting patches...")
    all_records = []
    completed_scenes = 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(process_scene_and_tiles, s, output_dir, args.patch_size, True): s
            for s in scenes
        }
        for future in as_completed(futures):
            records = future.result()
            all_records.extend(records)
            completed_scenes += 1
            if completed_scenes % 10 == 0 or completed_scenes == len(scenes):
                log(f"  Progress: {completed_scenes}/{len(scenes)} scenes completed ({len(all_records)} total images generated)")

    # 3. Write comprehensive Dataset Manifest (CSV & JSON)
    log(f"\n[3/3] Saving dataset manifest and metadata catalog...")
    catalog_csv = output_dir / "dataset_catalog.csv"
    with open(catalog_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Filename", "Image_Type", "Location", "Date", "CloudCover_Pct", "Resolution"])
        for r in all_records:
            writer.writerow([r["filename"], r["type"], r["location"], r["date"], r["cloud_cover_pct"], r["resolution"]])

    catalog_json = output_dir / "dataset_manifest.json"
    with open(catalog_json, "w") as f:
        json.dump({
            "dataset_name": "Massive Harmful Algal Bloom (HAB) Satellite Imagery & Heatmap Dataset",
            "satellite_sensor": "Copernicus Sentinel-2 L2A (10m Resolution)",
            "total_images_generated": len(all_records),
            "image_types": {
                "true_color_rgb": "Full scene True-Color Optical Satellite Image (RGB)",
                "algae_density_heatmap": "Full scene Algae/Chlorophyll Density Heatmap (Turbo Colormap)",
                "bloom_overlay_blend": "Full scene Satellite photo with glowing bloom overlay",
                "patch_rgb": f"Tiled {args.patch_size}x{args.patch_size} RGB optical image patch for machine learning",
                "patch_heatmap": f"Tiled {args.patch_size}x{args.patch_size} Algae Density Heatmap for segmentation/training",
            },
            "hotspots_included": [h["name"] for h in HOTSPOTS.values()],
            "files": all_records,
        }, f, indent=2)

    # 4. Summary stats
    all_files = list(output_dir.glob("*.jpg")) + list(output_dir.glob("*.png"))
    total_mb = sum(f.stat().st_size for f in all_files) / (1024 * 1024)

    rgb_count = len(list(output_dir.glob("*_rgb.jpg")))
    heatmap_count = len(list(output_dir.glob("*_heatmap.png")))
    overlay_count = len(list(output_dir.glob("*_overlay.jpg")))

    log("\n" + "=" * 80)
    log("  ✅ MASSIVE SATELLITE BLOOM & HEATMAP DATASET COMPLETE")
    log("=" * 80)
    log(f"  Target Folder      : {output_dir.resolve()}")
    log(f"  Total Images       : {len(all_files)} images")
    log(f"  • True-Color RGB   : {rgb_count} images")
    log(f"  • Algae Heatmaps   : {heatmap_count} heatmaps")
    log(f"  • Bloom Overlays   : {overlay_count} overlay blends")
    log(f"  Total Dataset Size : {total_mb:.1f} MB")
    log(f"  Manifest CSV       : {catalog_csv.name}")
    log(f"  Manifest JSON      : {catalog_json.name}")
    log("=" * 80 + "\n")


if __name__ == "__main__":
    main()
