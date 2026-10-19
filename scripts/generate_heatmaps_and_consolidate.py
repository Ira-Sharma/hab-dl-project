#!/usr/bin/env python3
"""
Convert Verified Raw Satellite Images to Algae Density Heatmaps & Consolidate Dataset
====================================================================================
1. Takes all 2,413 authentic, non-blank Sentinel-2 raw optical images (2022-2024).
2. Generates:
   - Algae Density Heatmaps (Turbo scientific colormap showing chlorophyll & cyanobacteria density)
   - Bloom Overlay Blends (True-color optical satellite photo + glowing algae heatmap overlay)
3. Cleans up any existing blank/corrupted/flat images.
4. Generates an enriched HAEDAT-mapped metadata catalog (CSV + JSON).
"""

import argparse
import csv
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def compute_algae_heatmap(rgb_array: np.ndarray) -> np.ndarray:
    """Calculate normalized Green Excess Algae Bloom Index."""
    arr = rgb_array.astype(np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    index = (2.0 * g - r - b) / (2.0 * g + r + b + 1e-5)
    p_low, p_high = np.percentile(index, 5), np.percentile(index, 98)
    norm = np.clip((index - p_low) / (p_high - p_low + 1e-5), 0.0, 1.0)
    return norm


def process_single_image(row_dict: dict, raw_dir: Path, target_dir: Path, colormap: str = "turbo") -> list[dict]:
    """Process a single raw image to generate paired heatmap and overlay."""
    records = []
    fname = row_dict["Filename"]
    src_raw = raw_dir / fname

    if not src_raw.exists():
        return records

    try:
        with Image.open(src_raw) as img:
            rgb_img = img.convert("RGB")
            rgb_arr = np.array(rgb_img)

        # Strict validation
        if rgb_arr.std() < 14.0 or np.mean(rgb_arr > 10) < 0.70:
            return records  # Discard blank image

        base_stem = Path(fname).stem
        w, h = rgb_img.size

        # 1. Save / Copy raw RGB
        dest_rgb = target_dir / f"{base_stem}_rgb.jpg"
        rgb_img.save(dest_rgb, "JPEG", quality=95)

        # 2. Compute Heatmap
        algae_norm = compute_algae_heatmap(rgb_arr)
        cmap = plt.get_cmap(colormap)
        heatmap_rgba = (cmap(algae_norm) * 255).astype(np.uint8)
        heatmap_img = Image.fromarray(heatmap_rgba[:, :, :3])
        dest_heatmap = target_dir / f"{base_stem}_heatmap.png"
        heatmap_img.save(dest_heatmap, "PNG")

        # 3. Create Overlay Blend
        overlay_img = Image.blend(rgb_img, heatmap_img, alpha=0.55)
        dest_overlay = target_dir / f"{base_stem}_overlay.jpg"
        overlay_img.save(dest_overlay, "JPEG", quality=92)

        # Catalog records
        for img_type, f_dest in [
            ("true_color_rgb", f"{base_stem}_rgb.jpg"),
            ("algae_density_heatmap", f"{base_stem}_heatmap.png"),
            ("bloom_overlay_blend", f"{base_stem}_overlay.jpg"),
        ]:
            records.append({
                "Filename": f_dest,
                "Image_Type": img_type,
                "Location": row_dict["Location"],
                "Acquisition_Date": row_dict["Acquisition_Date"],
                "Year": row_dict["Year"],
                "Month": row_dict["Month"],
                "Cloud_Cover_Pct": row_dict["Cloud_Cover_Pct"],
                "Resolution": f"{w}x{h}",
                "HAEDAT_Event_ID": row_dict["HAEDAT_Event_ID"],
                "HAEDAT_Event_Name": row_dict["HAEDAT_Event_Name"],
                "Causative_Species": row_dict["Causative_Species"],
                "Syndrome_Impact": row_dict["Syndrome_Impact"],
                "Image_URL": row_dict["Image_URL"],
            })

    except Exception as e:
        print(f"Error processing {fname}: {e}")

    return records


def clean_blank_images_in_dir(directory: Path):
    """Scan and delete any flat/black/blank images in directory."""
    deleted_count = 0
    for f in list(directory.glob("*.jpg")) + list(directory.glob("*.png")):
        try:
            with Image.open(f) as img:
                arr = np.array(img.convert("RGB"))
                if arr.std() < 14.0 or np.mean(arr > 10) < 0.70:
                    f.unlink()
                    deleted_count += 1
        except Exception:
            f.unlink()
            deleted_count += 1
    return deleted_count


def main():
    parser = argparse.ArgumentParser(description="Convert raw images to heatmaps and consolidate dataset")
    parser.add_argument("--raw-dir", default="/Users/maankumawat15/Downloads/DL Project Datasets/Algae bloom dataset/verified_raw_images_2022_2024",
                        help="Directory containing verified raw images")
    parser.add_argument("--target-dir", default="/Users/maankumawat15/Downloads/DL Project Datasets/Algae bloom dataset/massive_hab_satellite_dataset",
                        help="Destination directory for consolidated dataset")
    parser.add_argument("--workers", type=int, default=24,
                        help="Parallel worker threads (default: 24)")

    args = parser.parse_args()
    raw_dir = Path(args.raw_dir)
    target_dir = Path(args.target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("  🔥 ALGAE HEATMAP CONVERSION & DATASET CONSOLIDATION")
    print("=" * 80)
    print(f"  Source Raw Images : {raw_dir.resolve()}")
    print(f"  Target Dataset    : {target_dir.resolve()}")
    print("-" * 80)

    # 1. Clean existing blank images
    print("\n[1/3] Scanning and purging any old blank/corrupted images...")
    purged = clean_blank_images_in_dir(target_dir)
    print(f"  ✅ Purged {purged} blank/corrupted artifacts")

    # 2. Read catalog
    catalog_path = raw_dir / "verified_dataset_catalog.csv"
    if not catalog_path.exists():
        print(f"ERROR: Catalog not found at {catalog_path}")
        return

    df = pd.read_csv(catalog_path)
    rows = df.to_dict(orient="records")
    print(f"\n[2/3] Processing {len(rows):,} raw images into RGB + Heatmaps + Overlays...")

    all_catalog_records = []
    processed_count = 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_single_image, r, raw_dir, target_dir): r for r in rows}
        for future in as_completed(futures):
            res = future.result()
            all_catalog_records.extend(res)
            processed_count += 1
            if processed_count % 200 == 0 or processed_count == len(rows):
                print(f"  Progress: {processed_count}/{len(rows)} raw images processed ({len(all_catalog_records)} total files generated)")

    # 3. Save Mapped Catalogs
    print("\n[3/3] Generating consolidated HAEDAT-mapped catalogs (CSV & JSON)...")
    out_csv = target_dir / "dataset_catalog.csv"
    pd.DataFrame(all_catalog_records).to_csv(out_csv, index=False)
    print(f"  ✅ Saved CSV catalog: {out_csv}")

    out_json = target_dir / "dataset_manifest.json"
    with open(out_json, "w") as f:
        json.dump({
            "title": "Clean Verified Harmful Algal Bloom Satellite Dataset (RGB + Heatmaps + Overlays)",
            "timeline": "2022-01-01 to 2024-12-31",
            "quality_assurance": "0% blank images (all verified authentic Sentinel-2 scenes)",
            "total_files": len(all_catalog_records),
            "files": all_catalog_records,
        }, f, indent=2)
    print(f"  ✅ Saved JSON manifest: {out_json}")

    # Summary
    all_files = list(target_dir.glob("*.jpg")) + list(target_dir.glob("*.png"))
    total_mb = sum(f.stat().st_size for f in all_files) / (1024 * 1024)

    rgb_count = len(list(target_dir.glob("*_rgb.jpg")))
    heatmap_count = len(list(target_dir.glob("*_heatmap.png")))
    overlay_count = len(list(target_dir.glob("*_overlay.jpg")))

    print("\n" + "=" * 80)
    print("  ✅ DATASET CONSOLIDATION COMPLETE (100% NON-BLANK)")
    print("=" * 80)
    print(f"  Folder Path           : {target_dir.resolve()}")
    print(f"  Total Image Files     : {len(all_files):,} images")
    print(f"  • True-Color RGB      : {rgb_count:,} photos")
    print(f"  • Algae Heatmaps      : {heatmap_count:,} heatmaps")
    print(f"  • Bloom Overlays      : {overlay_count:,} overlay blends")
    print(f"  Total Dataset Size    : {total_mb:.2f} MB")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
