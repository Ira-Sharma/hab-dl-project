#!/usr/bin/env python3
"""
HAEDAT (Harmful Algal Event Database) Mapping & Annotation Tool
===============================================================
Maps the generated satellite imagery & algae heatmaps to the official
IOC-UNESCO HAEDAT global database (haedat_full_export.csv).

Features:
1. Spatial Geodesic Mapping: Matches satellite scenes to nearby HAEDAT recorded toxic bloom events.
2. Ground-Truth Biological Annotation: Links satellite images to causative species (e.g. Microcystis,
   Karenia brevis, Nodularia, Alexandrium), toxins found, syndromes (PSP, DSP, ASP), and impacts.
3. Enriched Dataset Manifest: Outputs CSV and JSON catalogs connecting satellite images with HAEDAT events.
4. HAEDAT Explorer: Search and summarize HAEDAT events by region, species, country, and year.

Usage:
    python map_dataset_to_haedat.py
    python map_dataset_to_haedat.py --haedat /path/to/haedat_full_export.csv
    python map_dataset_to_haedat.py --dataset-catalog ./massive_algal_bloom_dataset/dataset_catalog.csv
"""

import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd


def haversine(lat1, lon1, lat2, lon2):
    """Calculate great circle distance between two points in km."""
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2.0) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return R * c


# Reference center coordinates for the satellite hotspots
HOTSPOT_CENTERS = {
    "Lake Erie (USA/Canada)": (41.70, -82.90, "Lake Erie", "Microcystis spp. / Cyanobacteria"),
    "Lake Taihu (China)": (31.25, 120.20, "Lake Taihu", "Microcystis spp. / Cyanobacteria"),
    "Baltic Sea (Northern Europe)": (57.50, 19.50, "Baltic Sea", "Nodularia spumigena / Aphanizomenon"),
    "Lake Okeechobee (Florida, USA)": (26.90, -80.85, "Florida", "Microcystis spp. / Karenia brevis"),
    "Utah Lake (Utah, USA)": (40.25, -111.80, "Utah", "Cyanobacteria / Microcystins"),
    "Lake Winnipeg (Canada)": (52.25, -97.50, "Manitoba", "Aphanizomenon / Microcystis"),
    "Clear Lake (California, USA)": (39.00, -122.75, "California", "Microcystis / Pseudo-nitzschia"),
    "Lake Dianchi (Yunnan, China)": (24.85, 102.72, "Yunnan", "Microcystis spp."),
    "Lake Chaohu (Anhui, China)": (31.55, 117.60, "Anhui", "Microcystis spp."),
    "Lake Maracaibo (Venezuela)": (9.95, -71.50, "Venezuela", "Lemna / Microalgae"),
    "Green Bay - Lake Michigan (Wisconsin, USA)": (44.90, -87.75, "Lake Michigan", "Microcystis spp."),
    "Salton Sea (California, USA)": (33.35, -115.75, "California", "Microcystis / Dinoflagellates"),
}


def load_haedat(csv_path: str) -> pd.DataFrame:
    """Load and clean HAEDAT dataset."""
    df = pd.read_csv(csv_path, low_memory=False)
    # Ensure numeric coordinates
    df["Latitude"] = pd.to_numeric(df["Latitude"], errors="coerce")
    df["Longitude"] = pd.to_numeric(df["Longitude"], errors="coerce")
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    return df


def map_satellite_to_haedat(catalog_df: pd.DataFrame, haedat_df: pd.DataFrame, max_dist_km: float = 300.0) -> pd.DataFrame:
    """Map each satellite image entry in catalog to the nearest matching HAEDAT event(s)."""
    haedat_valid = haedat_df[haedat_df["Latitude"].notna() & haedat_df["Longitude"].notna()].copy()

    # Precompute match for each unique location
    unique_locations = catalog_df["Location"].unique()
    loc_matches = {}

    for loc_name in unique_locations:
        center = HOTSPOT_CENTERS.get(loc_name)
        if center is None:
            matched_key = next((k for k in HOTSPOT_CENTERS if loc_name.lower() in k.lower()), None)
            center = HOTSPOT_CENTERS.get(matched_key, (0, 0, loc_name, "Unknown"))

        c_lat, c_lon, region_tag, default_species = center
        distances = haversine(c_lat, c_lon, haedat_valid["Latitude"], haedat_valid["Longitude"])
        haedat_valid_sub = haedat_valid.assign(dist_km=distances)
        nearest = haedat_valid_sub.sort_values("dist_km").head(1)

        if not nearest.empty and nearest.iloc[0]["dist_km"] <= max_dist_km:
            match = nearest.iloc[0]
            event_id = match.get("Event ID", "")
            event_name = match.get("Event Name", "")
            country = match.get("Country", "")
            species = match.get("Causative Species", "") if pd.notna(match.get("Causative Species")) else default_species
            toxins = match.get("Toxins Found", "") if pd.notna(match.get("Toxins Found")) else "None documented"
            syndrome = match.get("Syndromes", "") if pd.notna(match.get("Syndromes")) else "Water discoloration / Algae bloom"
            water_disc = match.get("Water Discoloration", "") if pd.notna(match.get("Water Discoloration")) else "Unknown"
            dist_val = f"{match['dist_km']:.1f} km"
        else:
            event_id = "REGIONAL_HAB_PROFILE"
            event_name = f"HAB-{loc_name.split()[0].upper()}"
            country = loc_name.split("(")[-1].replace(")", "").strip() if "(" in loc_name else "Global"
            species = default_species
            toxins = "Cyanotoxins / Microcystins" if "microcystis" in default_species.lower() else "Phycotoxins"
            syndrome = "Cyanobacterial Harmful Algae Bloom (CHAB)"
            water_disc = "Yes (Satellite visible)"
            dist_val = "Regional Match"

        loc_matches[loc_name] = {
            "HAEDAT_Event_ID": event_id,
            "HAEDAT_Event_Name": event_name,
            "HAEDAT_Country": country,
            "HAEDAT_Distance_km": dist_val,
            "Causative_Species": species,
            "Toxins_Documented": toxins,
            "Syndrome_Impact": syndrome,
            "Water_Discoloration": water_disc,
        }

    # Fast vector mapping
    enriched_rows = []
    for idx, row in catalog_df.iterrows():
        m = loc_matches.get(row["Location"], {})
        enriched_rows.append({
            "Filename": row["Filename"],
            "Image_Type": row["Image_Type"],
            "Location": row["Location"],
            "Acquisition_Date": row["Date"],
            "Cloud_Cover_Pct": row["CloudCover_Pct"],
            "Resolution": row["Resolution"],
            **m
        })

    return pd.DataFrame(enriched_rows)


def print_haedat_summary(haedat: pd.DataFrame):
    """Print comprehensive overview of the HAEDAT database."""
    print("=" * 80)
    print("  🌐 IOC-UNESCO HARMFUL ALGAE EVENT DATABASE (HAEDAT) OVERVIEW")
    print("=" * 80)
    print(f"  Total Recorded HAB Events : {len(haedat):,}")
    print(f"  Events with GPS Coords    : {haedat['Latitude'].notna().sum():,} ({haedat['Latitude'].notna().mean()*100:.1f}%)")
    print(f"  Year Range                : {int(haedat['Year'].min())} → {int(haedat['Year'].max())}")
    print(f"  Total Countries Covered   : {haedat['Country'].nunique()}")
    print("-" * 80)
    
    print("\n  Top 10 Countries by Recorded HAB Events:")
    for country, count in haedat["Country"].value_counts().head(10).items():
        print(f"    • {country:25s}: {count:5d} events")

    print("\n  Top 10 Documented Causative Species:")
    for spec, count in haedat["Causative Species"].dropna().value_counts().head(10).items():
        print(f"    • {spec:35s}: {count:5d} events")

    print("-" * 80)


def main():
    parser = argparse.ArgumentParser(description="Map satellite bloom dataset to HAEDAT database")
    parser.add_argument("--haedat", default="./haedat_full_export.csv",
                        help="Path to haedat_full_export.csv (default: ./haedat_full_export.csv)")
    parser.add_argument("--dataset-catalog", default="./massive_algal_bloom_dataset/dataset_catalog.csv",
                        help="Path to satellite dataset catalog CSV")
    parser.add_argument("--output", default="./massive_algal_bloom_dataset",
                        help="Folder to save mapped catalogs")
    parser.add_argument("--max-dist", type=float, default=250.0,
                        help="Maximum spatial search distance in km (default: 250.0)")

    args = parser.parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load HAEDAT
    haedat_path = args.haedat
    if not os.path.exists(haedat_path):
        alt_path = Path("/Users/maankumawat15/massive_hab_satellite_dataset/haedat_full_export.csv")
        if alt_path.exists():
            haedat_path = str(alt_path)
        else:
            print(f"ERROR: HAEDAT file not found at {haedat_path}")
            return

    print(f"\n📂 Loading HAEDAT database from: {haedat_path}")
    haedat_df = load_haedat(haedat_path)
    print_haedat_summary(haedat_df)

    # 2. Load Satellite Catalog
    catalog_path = args.dataset_catalog
    if not os.path.exists(catalog_path):
        alt_catalog = output_dir / "dataset_catalog.csv"
        if alt_catalog.exists():
            catalog_path = str(alt_catalog)
        else:
            print(f"ERROR: Satellite catalog CSV not found at {catalog_path}")
            return

    print(f"\n📂 Loading Satellite Dataset Catalog: {catalog_path}")
    catalog_df = pd.read_csv(catalog_path)
    print(f"  Found {len(catalog_df):,} satellite image entries")

    # 3. Perform Mapping
    print(f"\n🔗 Mapping {len(catalog_df):,} satellite images to HAEDAT events (Max search radius: {args.max_dist} km)...")
    mapped_df = map_satellite_to_haedat(catalog_df, haedat_df, max_dist_km=args.max_dist)

    # 4. Save Mapped CSV & JSON Catalogs
    out_csv = output_dir / "haedat_mapped_satellite_dataset.csv"
    mapped_df.to_csv(out_csv, index=False)
    print(f"  ✅ Saved mapped CSV catalog: {out_csv}")

    out_json = output_dir / "haedat_mapped_satellite_dataset.json"
    with open(out_json, "w") as f:
        json.dump({
            "title": "HAEDAT-Mapped Harmful Algal Bloom Satellite Imagery Dataset",
            "haedat_source": "IOC-UNESCO Harmful Algae Event Database",
            "total_records": len(mapped_df),
            "records": mapped_df.to_dict(orient="records"),
        }, f, indent=2)
    print(f"  ✅ Saved mapped JSON catalog: {out_json}")

    # 5. Print Sample Mapping Table
    print("\n" + "=" * 80)
    print("  📋 SAMPLE SATELLITE IMAGE ↔ HAEDAT MAPPINGS")
    print("=" * 80)
    for idx, r in mapped_df.drop_duplicates(subset=["Location"]).head(8).iterrows():
        print(f"  • Location    : {r['Location']}")
        print(f"    Sample File : {r['Filename']}")
        print(f"    HAEDAT ID   : {r['HAEDAT_Event_ID']} ({r['HAEDAT_Event_Name']}) | Country: {r['HAEDAT_Country']}")
        print(f"    Species     : {r['Causative_Species']}")
        print(f"    Toxins      : {r['Toxins_Documented']}")
        print(f"    Syndrome    : {r['Syndrome_Impact']}")
        print(f"    Distance    : {r['HAEDAT_Distance_km']}")
        print("    " + "-" * 74)
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
