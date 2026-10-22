#!/usr/bin/env python3
"""
Run from any working directory:
    python "D:\\Algal Bloom\\d3motr1x\\scripts\\01_cross_modal_alignment.py"
"""

from __future__ import annotations

import csv
import hashlib
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORKSPACE = REPO / "d3motr1x"
RESULTS = WORKSPACE / "results"

BASE = REPO / "Algae bloom dataset"
RGB_DIR = BASE / "combined_raw_images"
HEATMAP_DIR = BASE / "massive_hab_satellite_dataset"
HEATMAP_CATALOG = HEATMAP_DIR / "dataset_catalog.csv"
RAW_CATALOG = BASE / "raw_images_682" / "raw_images_682_catalog.csv"
VERIFIED_CATALOG = BASE / "verified_raw_images_2022_2024" / "verified_dataset_catalog.csv"
MAPPED_CATALOG = BASE / "haedat_mapped_satellite_dataset.csv"
CLIMATE_CSV = (
    REPO
    / "International Comprehensive Ocean-Atmosphere Data Set (ICOADS) - Climate Detection"
    / "supplemental_inland_climate_2022_2024.csv"
)

# Site coordinates come from the uploaded scrape_era5_climate.py LOCATIONS.
# This is an explicit name→site mapping, NOT a geospatial nearest-neighbor guess.
CLIMATE_SITES = {
    "taihu": (31.0, 120.0),
    "okeechobee": (27.0, -81.0),
    "clear": (39.0, -123.0),
    "utah": (40.2, -111.8),
    "winnipeg": (52.5, -97.5),
    "chaohu": (31.5, 117.5),
    "dianchi": (24.8, 102.7),
    "salton": (33.3, -115.8),
}
SITE_DISPLAY = {
    "erie": "Lake Erie",
    "taihu": "Lake Taihu",
    "baltic": "Baltic Sea",
    "okeechobee": "Lake Okeechobee",
    "clear": "Clear Lake",
    "utah": "Utah Lake",
    "winnipeg": "Lake Winnipeg",
    "chaohu": "Lake Chaohu",
    "dianchi": "Lake Dianchi",
    "salton": "Salton Sea",
    "green": "Green Bay",
    "maracaibo": "Lake Maracaibo",
}
VARIABLES = ("air_temp", "wind_speed", "sea_level_pressure", "total_cloudiness")
STATS = ("mean", "std_dev", "median", "sextile_1", "sextile_2", "sextile_4", "sextile_5")
CLIMATE_FIELDS = [f"climate_{var}_{stat}" for var in VARIABLES for stat in STATS]
OBS_FIELDS = [f"climate_{var}_n_obs" for var in VARIABLES]
ISO_DATE = re.compile(r"(?<!\d)(20\d{2}-\d{2}-\d{2})(?!\d)")


def load_csv(path: Path, required: bool = False) -> list[dict[str, str]]:
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"Missing required file: {path}")
        return []
    with path.open("r", encoding="utf-8-sig", newline="", errors="replace") as fh:
        return list(csv.DictReader(fh))


def normal(s: str | None) -> str:
    return str(s or "").strip().casefold()


def site_from_location(name: str | None) -> str:
    s = re.sub(r"[^a-z]+", " ", normal(name))
    # Test specific names before broader words; unknown values stay UNKNOWN.
    patterns = (
        ("lake erie", "erie"), ("lake taihu", "taihu"),
        ("baltic", "baltic"), ("lake okeechobee", "okeechobee"),
        ("clear lake", "clear"), ("utah lake", "utah"),
        ("lake winnipeg", "winnipeg"), ("lake chaohu", "chaohu"),
        ("lake dianchi", "dianchi"), ("salton sea", "salton"),
        ("green bay", "green"), ("lake maracaibo", "maracaibo"),
    )
    for phrase, code in patterns:
        if phrase in s:
            return code
    return ""


def filename_site(name: str) -> str:
    s = normal(Path(name).name)
    prefixes = (
        ("lake_erie_", "erie"), ("erie_", "erie"),
        ("lake_taihu_", "taihu"), ("taihu_", "taihu"),
        ("baltic_sea_", "baltic"), ("baltic_", "baltic"),
        ("lake_okeechobee_", "okeechobee"), ("okeechobee_", "okeechobee"),
        ("clear_lake_", "clear"), ("clear_", "clear"),
        ("utah_lake_", "utah"), ("utah_", "utah"),
        ("lake_winnipeg_", "winnipeg"), ("winnipeg_", "winnipeg"),
        ("lake_chaohu_", "chaohu"), ("chaohu_", "chaohu"),
        ("lake_dianchi_", "dianchi"), ("dianchi_", "dianchi"),
        ("salton_sea_", "salton"), ("salton_", "salton"),
        ("green_bay_", "green"), ("green_", "green"),
        ("lake_maracaibo_", "maracaibo"), ("maracaibo_", "maracaibo"),
    )
    for prefix, site in prefixes:
        if s.startswith(prefix):
            return site
    # Crucial: 'lake_YYYY...' is ambiguous, and MUST NOT default to Erie.
    return ""


def date_from_text(text: str | None) -> str:
    match = ISO_DATE.search(str(text or ""))
    if not match:
        return ""
    try:
        return date.fromisoformat(match.group(1)).isoformat()
    except ValueError:
        return ""


def relative(path: Path) -> str:
    return path.relative_to(REPO).as_posix()


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def climate_data():
    rows = load_csv(CLIMATE_CSV, required=True)
    # Key: (lat, lon, year, month) → four physical variables.
    grouped = defaultdict(dict)
    duplicate_keys = 0
    invalid_rows = 0
    for r in rows:
        try:
            key = (
                round(float(r["latitude"]), 3),
                round(float(r["longitude"]), 3),
                int(r["year"]), int(r["month"]),
            )
            var = normal(r["variable"])
        except (KeyError, ValueError, TypeError):
            invalid_rows += 1
            continue
        if var not in VARIABLES or not (1 <= key[3] <= 12):
            invalid_rows += 1
            continue
        if var in grouped[key]:
            duplicate_keys += 1
        grouped[key][var] = r
    return rows, grouped, duplicate_keys, invalid_rows


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)

    for needed in (RGB_DIR, HEATMAP_DIR, HEATMAP_CATALOG, CLIMATE_CSV):
        if not needed.exists():
            raise FileNotFoundError(f"Missing input: {needed}")

    hm_rows = load_csv(HEATMAP_CATALOG, required=True)
    verified = {r.get("Filename", "").strip(): r for r in load_csv(VERIFIED_CATALOG)}
    original = {r.get("Filename", "").strip(): r for r in load_csv(RAW_CATALOG)}
    mapped_raw = {
        r.get("Filename", "").strip(): r
        for r in load_csv(MAPPED_CATALOG)
        if normal(r.get("Image_Type")) == "true_color_rgb"
    }
    climate_rows, climate, dup_climate, invalid_climate = climate_data()

    issues = []
    manifest = []
    seen_raw, seen_heatmap = set(), set()

    def issue(sample_id: str, kind: str, detail: str) -> None:
        issues.append({"sample_id": sample_id, "issue_type": kind, "details": detail})

    for h in hm_rows:
        raw_name = Path(h.get("Source_Raw_Image", "")).name
        heatmap_name = Path(h.get("Filename", "")).name
        if not raw_name or not heatmap_name or raw_name == "." or heatmap_name == ".":
            issue("", "missing_filename_in_catalog", str(h))
            continue
        sample_id = hashlib.sha1(raw_name.encode("utf-8")).hexdigest()[:12]
        raw_path, heatmap_path = RGB_DIR / raw_name, HEATMAP_DIR / heatmap_name
        if raw_name in seen_raw:
            issue(sample_id, "duplicate_raw_catalog_entry", raw_name)
        if heatmap_name in seen_heatmap:
            issue(sample_id, "duplicate_heatmap_catalog_entry", heatmap_name)
        seen_raw.add(raw_name)
        seen_heatmap.add(heatmap_name)

        v = verified.get(raw_name, {})
        o = original.get(raw_name, {})
        m = mapped_raw.get(raw_name, {})

        # The verified STAC catalog is preferable to filename-derived enrichment.
        # The original 682 catalog may contain true names for imagery not verified there.
        # Filename prefixes are independently checked; generic 'lake_' remains unresolved.
        candidate_sources = [
            ("verified_stac_catalog", site_from_location(v.get("Location"))),
            ("original_image_catalog", site_from_location(o.get("Location"))),
            ("filename_prefix", filename_site(raw_name)),
            ("generated_heatmap_catalog", site_from_location(h.get("Location"))),
            ("generated_haedat_catalog", site_from_location(m.get("Location"))),
        ]
        usable = [(src, val) for src, val in candidate_sources if val]
        site_src, site = usable[0] if usable else ("unresolved", "")
        for src, val in usable[1:]:
            if val != site:
                issue(sample_id, "location_conflict", f"selected={site} ({site_src}); {src}={val}")
        if not site:
            issue(sample_id, "unknown_site", raw_name)
        if site_src.startswith("generated_"):
            issue(sample_id, "site_from_derived_catalog_only", f"{raw_name}: {site}")

        date_candidates = [
            ("verified_stac_catalog", date_from_text(v.get("Acquisition_Date"))),
            ("original_image_catalog", date_from_text(o.get("Date"))),
            ("filename", date_from_text(raw_name)),
            ("generated_heatmap_catalog", date_from_text(h.get("Acquisition_Date"))),
            ("generated_haedat_catalog", date_from_text(m.get("Acquisition_Date"))),
        ]
        ds = [(src, d) for src, d in date_candidates if d]
        date_src, acquired = ds[0] if ds else ("unresolved", "")
        if not acquired:
            issue(sample_id, "unknown_date", raw_name)
        for src, d in ds[1:]:
            if d != acquired:
                issue(sample_id, "date_conflict", f"selected={acquired} ({date_src}); {src}={d}")
        if date_src.startswith("generated_"):
            issue(sample_id, "date_from_derived_catalog_only", acquired)

        rgb_ok, hm_ok = raw_path.is_file(), heatmap_path.is_file()
        if not rgb_ok:
            issue(sample_id, "missing_rgb", relative(raw_path))
        if not hm_ok:
            issue(sample_id, "missing_heatmap", relative(heatmap_path))
        expected_stem = Path(raw_name).stem + "_heatmap"
        if Path(heatmap_name).stem != expected_stem:
            issue(sample_id, "image_pair_name_mismatch", f"{raw_name} vs {heatmap_name}")

        yyyy = int(acquired[:4]) if acquired else 0
        mm = int(acquired[5:7]) if acquired else 0
        coords = CLIMATE_SITES.get(site)
        ck = (*coords, yyyy, mm) if coords and yyyy else None
        climate_vars = climate.get(ck, {}) if ck else {}
        climate_features = {}
        for var in VARIABLES:
            src_row = climate_vars.get(var, {})
            for stat in STATS:
                climate_features[f"climate_{var}_{stat}"] = (src_row.get(stat, "") or "").strip()
            climate_features[f"climate_{var}_n_obs"] = (src_row.get("n_obs", "") or "").strip()
        n_present = sum(bool(climate_features[f]) for f in CLIMATE_FIELDS)
        join_status = (
            "no_site_match" if not site else
            "no_climate_site" if not coords else
            "no_valid_date" if not acquired else
            "no_climate_month" if not climate_vars else
            "complete_28" if n_present == 28 else "partial_climate"
        )
        if join_status not in ("complete_28",):
            issue(sample_id, join_status, f"site={site or 'UNKNOWN'} month={acquired[:7] if acquired else '?'} features={n_present}/28")

        if v and v.get("Cloud_Cover_Pct") not in (None, ""):
            cloud = v["Cloud_Cover_Pct"]
            cloud_source = "verified_stac_catalog_scene_property"
        elif o and o.get("CloudCover_Pct") not in (None, ""):
            cloud = o["CloudCover_Pct"]
            cloud_source = "original_image_catalog"
        else:
            # Deliberately reject the mapped catalog's hardcoded 0.0 values.
            cloud, cloud_source = "", "not_verified"

        # These annotations are lake-/region-level matches in the supplied scripts;
        # they must NOT be advertised as independent scene-level biological labels.
        event_id = (m.get("HAEDAT_Event_ID") or h.get("HAEDAT_Event_ID") or "").strip()
        species = (m.get("Causative_Species") or h.get("Causative_Species") or "").strip()
        manifest.append({
            "sample_id": sample_id,
            "rgb_file": raw_name,
            "rgb_path": relative(raw_path),
            "heatmap_file": heatmap_name,
            "heatmap_path": relative(heatmap_path),
            "rgb_exists": str(rgb_ok).lower(),
            "heatmap_exists": str(hm_ok).lower(),
            "site": site,
            "site_label": SITE_DISPLAY.get(site, "UNKNOWN"),
            "site_provenance": site_src,
            "acquisition_date": acquired,
            "date_provenance": date_src,
            "year": yyyy or "",
            "month": mm or "",
            "cloud_cover_pct": cloud,
            "cloud_cover_provenance": cloud_source,
            "climate_lat": coords[0] if coords else "",
            "climate_lon": coords[1] if coords else "",
            "climate_join_status": join_status,
            "climate_features_present": n_present,
            "climate_grain": "lake_month" if climate_vars else "",
            "haedat_assigned_event_id": event_id,
            "haedat_assigned_species": species,
            "haedat_label_provenance": "regional_event_match_not_image_truth" if event_id else "unavailable",
            "heatmap_provenance": "rgb_derived_pseudo_target_not_biological_ground_truth",
            "usable_for_pair_reconstruction": str(rgb_ok and hm_ok).lower(),
            "usable_for_multimodal_representation": str(rgb_ok and hm_ok and join_status == "complete_28" and bool(site)).lower(),
            "usable_for_supervised_hab_prediction": "false",
            **climate_features,
        })

    # Account for physical image files missing from the catalog too.
    unlisted_raw = sorted(p.name for p in RGB_DIR.glob("*.jpg") if p.name not in seen_raw)
    unlisted_hm = sorted(p.name for p in HEATMAP_DIR.glob("*.png") if p.name not in seen_heatmap)
    for name in unlisted_raw[:1000]:
        issue("", "rgb_not_in_heatmap_catalog", name)
    for name in unlisted_hm[:1000]:
        issue("", "heatmap_not_in_heatmap_catalog", name)

    manifest.sort(key=lambda r: (r["site"], r["acquisition_date"], r["rgb_file"]))
    fieldnames = list(manifest[0]) if manifest else ["sample_id", "rgb_path", "heatmap_path"] + CLIMATE_FIELDS
    manifest_path = RESULTS / "01_multimodal_manifest.csv"
    issue_path = RESULTS / "01_alignment_issues.csv"
    report_path = RESULTS / "01_alignment_summary.md"
    write_csv(manifest_path, manifest, fieldnames)
    write_csv(issue_path, issues, ["sample_id", "issue_type", "details"])

    joined = [r for r in manifest if r["usable_for_multimodal_representation"] == "true"]
    pairs = [r for r in manifest if r["usable_for_pair_reconstruction"] == "true"]
    site_counts = Counter(r["site_label"] for r in manifest)
    site_join = Counter(r["site_label"] for r in joined)
    statuses = Counter(r["climate_join_status"] for r in manifest)
    source_sites = Counter(r["site_provenance"] for r in manifest)
    problems = Counter(r["issue_type"] for r in issues)
    years = Counter(r["year"] for r in manifest)
    distinct_groups = {(r["site"], r["year"], r["month"]) for r in joined}
    joined_years = Counter(r["year"] for r in joined)
    max_reuse = Counter((r["site"], r["year"], r["month"]) for r in joined)

    def md_table(counter: Counter, header: str, cols=("Name", "Count")) -> list[str]:
        lines = [f"### {header}", "", f"| {cols[0]} | {cols[1]} |", "|---|---:|"]
        lines += [f"| {str(k) or 'Unknown'} | {v:,} |" for k, v in counter.most_common()]
        return lines + [""]

    lines = [
        "# d3motr1x / 01 — Cross-modal alignment",
        "",
        "## Objective",
        "", 
        "Create **one row per consolidated satellite RGB image**, join its derived heatmap and the",
        "**same lake × year × month** climate vector, and explicitly mark weak label provenance.",
        "All existing source files remain untouched.",
        "",
        "## Quantities",
        "",
        f"- RGB entries in heatmap catalog: **{len(hm_rows):,}**",
        f"- Rows in master manifest: **{len(manifest):,}**",
        f"- Physical RGB + heatmap pairs: **{len(pairs):,}**",
        f"- Fully aligned image + heatmap + 28-feature climate rows: **{len(joined):,}**",
        f"- Distinct aligned lake × year × month groups: **{len(distinct_groups):,}**",
        f"- Largest number of image rows sharing one monthly climate vector: **{max(max_reuse.values(), default=0):,}**",
        f"- Climate source records: **{len(climate_rows):,}**",
        f"- Climate source duplicated site/month/variable rows: **{dup_climate:,}**",
        f"- Climate invalid rows: **{invalid_climate:,}**",
        f"- Physical RGB files absent from heatmap catalog: **{len(unlisted_raw):,}**",
        f"- Physical heatmaps absent from heatmap catalog: **{len(unlisted_hm):,}**",
        f"- Issue flags (can be multiple per image): **{len(issues):,}**",
        "",
        "## Join definitions",
        "",
        "- Visual pairing: `Source_Raw_Image` / `Filename` in the consolidated heatmap catalog.",
        "- Site: verified satellite catalog, then original image catalog, filename prefix, derived catalogs.",
        "- Date: verified satellite catalog, original image catalog, filename date, derived catalogs.",
        "- Climate: **one monthly table per explicit lake coordinate**, with four variables × seven summary statistics.",
        "- Scene-specific weather is **not** claimed. All scenes in the same lake/month share covariates.",
        "- The main HAEDAT CSV assigns **regional historical event** metadata, not independently verified image labels.",
        "- RGB-based heatmaps are deterministic **pseudo-targets**, not independently measured chlorophyll/toxins.",
        "- When site/date sources conflict, the discrepancy is preserved in `01_alignment_issues.csv`.",
        "",
        *md_table(statuses, "Climate join status", ("Status", "Images")),
        *md_table(site_counts, "Images by site", ("Site", "Images")),
        *md_table(site_join, "Fully aligned images by site", ("Site", "Aligned images")),
        *md_table(years, "All image years", ("Year", "Images")),
        *md_table(joined_years, "Fully aligned image years", ("Year", "Aligned images")),
        *md_table(source_sites, "Site provenance", ("Source", "Images")),
        *md_table(problems, "Integrity flags", ("Flag", "Occurrences")),
        "## Experimental eligibility",
        "",
        "- **Available now:** image reconstruction, representation stability, cross-modal information analysis.",
        "- **Not yet validated:** independent HAB presence, severity, species or toxin labels.",
        "- **Do not** split individual patches or images randomly when testing geographic generalization.",
        "- **Do not** use climate-disagreement as evidence of physical causality without proper time resolution.",
        "",
        "## Outputs",
        "",
        "- `01_multimodal_manifest.csv` — all image samples and 28 climate features.",
        "- `01_alignment_issues.csv` — conflicting metadata / unmatched files / join problems.",
        "- `01_alignment_summary.md` — this report.",
        "",
        "## Next-session decision",
        "",
        "Review flagged location/date conflicts and lock a **lake-separated split** before fitting",
        "any decomposition, teacher, or student model. Supervised HAB evaluation still requires genuine labels.",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"RGB entries: {len(manifest):,}")
    print(f"Physical RGB/heatmap pairs: {len(pairs):,}")
    print(f"Complete 28-feature multimodal rows: {len(joined):,}")
    print(f"Distinct aligned lake-month groups: {len(distinct_groups):,}")
    print(f"Integrity flags: {len(issues):,}")
    print(f"Report: {report_path}")
    print(f"Manifest: {manifest_path}")
    print(f"Issues: {issue_path}")


if __name__ == "__main__":
    main()
