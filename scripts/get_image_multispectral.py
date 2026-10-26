"""
Retrieve, water-mask, and visualize multispectral bands for ANY lake.
Usage:
    python3 scripts/get_image_multispectral.py --lake "Utah Lake"
    python3 scripts/get_image_multispectral.py --lake "Lake Taihu"
    python3 scripts/get_image_multispectral.py --lake "Lake Okeechobee"
"""
import argparse
import os
import requests
import rasterio
from rasterio.windows import Window
import numpy as np
import cv2
import matplotlib.pyplot as plt

LAKE_BBOXES = {
    'Lake Erie': [-83.5, 41.3, -82.0, 42.5],
    'Clear Lake': [-122.9, 38.9, -122.6, 39.1],
    'Utah Lake': [-111.95, 40.05, -111.75, 40.35],
    'Lake Okeechobee': [-81.0, 26.7, -80.6, 27.2],
    'Green Bay': [-88.1, 44.5, -87.7, 45.0],
    'Baltic Sea': [18.0, 55.0, 20.0, 57.0],
    'Lake Taihu': [119.8, 31.0, 120.5, 31.5]
}

def fetch_multispectral(lake_name, date_range="2023-07-01T00:00:00Z/2023-09-30T23:59:59Z", out_folder="multispectral_samples"):
    bbox = LAKE_BBOXES.get(lake_name, LAKE_BBOXES['Lake Erie'])
    print(f"🛰️ Querying Microsoft Planetary Computer for {lake_name} (bbox: {bbox})...")
    
    # 1. SAS Token
    token = requests.get("https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a").json()['token']
    
    # 2. STAC Search
    query = {
        'collections': ['sentinel-2-l2a'],
        'bbox': bbox,
        'datetime': date_range,
        'query': {'eo:cloud_cover': {'lt': 15}},
        'limit': 5
    }
    r = requests.post("https://planetarycomputer.microsoft.com/api/stac/v1/search", json=query).json()
    if not r.get('features'):
        print("No matching scenes found for this date/cloud filter.")
        return
    
    feat = r['features'][0]
    scene_id = feat['id']
    acq_date = feat['properties']['datetime'][:10]
    print(f"✅ Found Scene: {scene_id} (Date: {acq_date}, Cloud: {feat['properties']['eo:cloud_cover']:.1f}%)")
    
    # 3. Download windowed 256x256 patch
    bands = ['B02', 'B03', 'B04', 'B05', 'B08', 'B11']
    data = {}
    patch_size = 256
    
    for b in bands:
        is_20m = b in ['B05', 'B11']
        w_size = patch_size // 2 if is_20m else patch_size
        href = feat['assets'][b]['href'] + '?' + token
        with rasterio.open(href) as src:
            cx, cy = (src.width - w_size) // 2, (src.height - w_size) // 2
            arr = src.read(1, window=Window(cx, cy, w_size, w_size))
            if is_20m:
                arr = cv2.resize(arr, (patch_size, patch_size), interpolation=cv2.INTER_NEAREST)
            data[b] = arr
            
    b2, b3, b4, b5, b8, b11 = [data[k].astype(np.float32) for k in bands]
    
    # Water Masking (NDWI > -0.15 preserves both clear water and algal scums while masking land)
    ndwi = (b3 - b8) / (b3 + b8 + 1e-6)
    water_mask = ndwi > -0.15
    
    # Calculate Biological Indices masked on water
    ndci = (b5 - b4) / (b5 + b4 + 1e-6)
    ndvi = (b8 - b4) / (b8 + b4 + 1e-6)
    ndci_water = np.where(water_mask, ndci, np.nan)
    ndvi_water = np.where(water_mask, ndvi, np.nan)
    
    # Display images
    def norm(x):
        p2, p98 = np.percentile(x, (2, 98))
        return ((np.clip(x, p2, p98) - p2) / (p98 - p2 + 1e-6) * 255).astype(np.uint8)
        
    rgb = np.stack([norm(b4), norm(b3), norm(b2)], axis=-1)
    cir = np.stack([norm(b8), norm(b4), norm(b3)], axis=-1)
    
    # Dim land in CIR so water bloom contrasts brightly
    cir_focused = cir.copy()
    cir_focused[~water_mask] = (cir_focused[~water_mask] * 0.25).astype(np.uint8)
    
    # Plot
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(f"{lake_name} Multispectral Analysis ({acq_date}) - Water-Masked", fontsize=14, fontweight='bold')
    
    axes[0].imshow(rgb); axes[0].set_title("1. True Color Optical (RGB)"); axes[0].axis('off')
    axes[1].imshow(cir_focused); axes[1].set_title("2. Color Infrared (CIR)\n[Land Dimmed, In-Water Bloom Visible]"); axes[1].axis('off')
    
    # Percentile scaling strictly on water
    p_lo, p_hi = np.nanpercentile(ndci_water, 2), np.nanpercentile(ndci_water, 98)
    im2 = axes[2].imshow(ndci_water, cmap='turbo', vmin=p_lo, vmax=p_hi)
    axes[2].set_title(f"3. Water-Only NDCI (Chlorophyll-a)\nScale: [{p_lo:.2f} to {p_hi:.2f}]"); axes[2].axis('off')
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    
    p_lo_v, p_hi_v = np.nanpercentile(ndvi_water, 2), np.nanpercentile(ndvi_water, 98)
    im3 = axes[3].imshow(ndvi_water, cmap='viridis', vmin=p_lo_v, vmax=p_hi_v)
    axes[3].set_title(f"4. Water-Only NDVI (Bloom Intensity)\nScale: [{p_lo_v:.2f} to {p_hi_v:.2f}]"); axes[3].axis('off')
    plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)
    
    safe_name = lake_name.lower().replace(' ', '_')
    out_file = os.path.join(out_folder, f"{safe_name}_water_masked.png")
    plt.tight_layout()
    plt.savefig(out_file, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"🎉 Generated water-masked multispectral panel: {out_file}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lake', type=str, default='Lake Taihu', help='Lake name')
    args = parser.parse_args()
    fetch_multispectral(args.lake)
