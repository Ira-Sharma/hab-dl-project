#!/usr/bin/env python3
"""CLEAR LAKE MULTIMODAL DATA DOWNLOADER — 2021–2025.

DATA ONLY: no bloom masks, H1 analysis, plots, training or forecasting.

IMAGE INPUTS
  Sentinel-2 harmonized L2A surface reflectance: B2, B3, B4, B5, B6, B7,
  B8 and B11, plus SCL. One quality-screened actual acquisition per month;
  combine tiles only within the same overpass. Fixed 20 m UTM 10N grid.
  New exports may append NDCI using --include-ndci. NDCI is derived from
  B5 and B4, not an independent observation or a bloom label. It is masked
  where red/red-edge reflectance is nonpositive or the denominator is too small.
  Without that flag, export nine bands; NDCI can be calculated later.

TABULAR INPUTS
  ERA5 air temperature, dew point, wind, surface pressure and precipitation:
  preceding 24 h and 7 d windows at a coarse grid cell near the study centre.
  WQP available chlorophyll/phycocyanin/toxin records, original units and
  detection notes; station coordinates and +/-2-calendar-day candidates.
  Existing field CSVs are preserved. No missing field concentrations are filled.
  Optional existing S3 chlorophyll Parquet: inspect coverage and date matches;
  no new S3 chlorophyll download and no OLCI radiance download.

RUN
  python -m pip install earthengine-api pandas numpy requests pyproj pyarrow
  python ClearLake_pipeline.py --stage all --project YOUR_PROJECT_ID
  python ClearLake_pipeline.py --stage status --project YOUR_PROJECT_ID
  python ClearLake_pipeline.py --stage enrich --project YOUR_PROJECT_ID
  # Fresh image exports with an appended NDCI band:
  python ClearLake_pipeline.py --stage all --include-ndci --project YOUR_PROJECT_ID

Inputs/outputs default to this file's directory. Existing logs prevent repeated
monthly exports. Use --input-dir for a separate project folder. Image tasks run
asynchronously to Google Drive; submitting is not completion or a local download.
Your existing nine-band Clear Lake log must be reused WITHOUT --include-ndci.

CLEAR LAKE ONLY: another lake needs a separate checked boundary, projection,
field-data source and quality-screening review; do not merely rename the site.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from pyproj import Transformer
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ERA5_BANDS = ["temperature_2m", "dewpoint_temperature_2m", "u_component_of_wind_10m",
              "v_component_of_wind_10m", "surface_pressure", "total_precipitation"]
STATION_URL = "https://www.waterqualitydata.us/data/Station/search"
DATE_COLUMN = "ActivityStartDate"
STATION_COLUMN = "MonitoringLocationIdentifier"


def write_json(path, obj):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def save_csv(df, path):
    df.to_csv(path, index=False)


def same_copy(source, destination):
    if source.resolve() != destination.resolve():
        shutil.copy2(source, destination)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def make_session():
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=1,
                  status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=["GET"], respect_retry_after_header=True)
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers["User-Agent"] = "ClearLake-DL-course-data-check/1.0"
    return session


def load_images(log):
    rows = []
    for r in log["records"]:
        s = r["selected"]
        rows.append({
            "site": "Clear Lake", "month": r["month"], "image_date": s["date"],
            "acquisition_utc": s["acquisition_utc"],
            "filename_prefix": r["filename_prefix"], "task_id": r["task_id"],
            "drive_folder": r.get("drive_folder", log.get("drive_folder")),
            "datatake": s["datatake"],
            "scene_ids": ";".join(s.get("scene_ids", [])),
            "selection_rectangle_coverage": s.get("coverage"),
            "selection_clear_historical_water_fraction": s.get("clear_water"),
            "selection_nearest_field_date_gap_days": s.get("nearest_field_date_gap_days"),
        })
    images = pd.DataFrame(rows).sort_values("month").reset_index(drop=True)
    expected = {f"{y}-{m:02d}" for y in range(2021, 2026) for m in range(1, 13)}
    if len(images) != 60 or set(images.month) != expected:
        raise ValueError("Expected exactly one selected image in every month of 2021–2025.")
    if images.filename_prefix.duplicated().any():
        raise ValueError("An image filename is repeated in the export log.")
    actual = pd.to_datetime(images.acquisition_utc, utc=True)
    if (actual.dt.strftime("%Y-%m-%d") != images.image_date).any():
        raise ValueError("Image dates disagree with UTC acquisition timestamps.")
    return images


def weather(images, bounds, out, cache, project, offline):
    """Nearest ERA5 grid cell to AOI centre; hourly endpoints <= acquisition.

    ERA5 total_precipitation is one-hour accumulation ending at timestamp.
    24/168 hourly endpoints are included, with the last at acquisition hour floor.
    """
    config = {
        "dataset": "ECMWF/ERA5/HOURLY", "bands": ERA5_BANDS,
        "point_lon_lat": [(bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2],
        "windows_hours": [24, 168], "method_version": 1,
        "sampling": "nearest native grid cell to study rectangle centre",
        "time": "hourly endpoints through floor(acquisition UTC hour), inclusive",
    }
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    ee = None
    rows = []
    errors = []
    for i, r in enumerate(images.to_dict("records"), 1):
        print(f"Weather {i}/60: {r['image_date']}", flush=True)
        cache_path = cache / f"weather_{r['filename_prefix']}.json"
        saved = json.loads(cache_path.read_text()) if cache_path.exists() else None
        if saved and saved.get("config_hash") == config_hash and saved.get("acquisition_utc") == r["acquisition_utc"]:
            rows.append(saved["row"])
            print("  cached", flush=True)
            continue
        base = {"month": r["month"], "image_date": r["image_date"],
                "weather_source": config["dataset"], "weather_status": "missing",
                "weather_point_longitude": config["point_lon_lat"][0],
                "weather_point_latitude": config["point_lon_lat"][1]}
        try:
            if offline:
                raise RuntimeError("Offline mode: no cached weather.")
            if ee is None:
                import ee as ee_module
                ee = ee_module
                ee.Initialize(project=project)
                point = ee.Geometry.Point(config["point_lon_lat"])
                source = ee.ImageCollection(config["dataset"]).select(ERA5_BANDS)
                projection = source.first().select("temperature_2m").projection()
                def add_speed(img):
                    speed = img.select("u_component_of_wind_10m").pow(2).add(
                        img.select("v_component_of_wind_10m").pow(2)).sqrt().rename("wind_speed_m_s")
                    negative = img.select("total_precipitation").lt(0).rename("negative_precip_hour")
                    return img.addBands(speed).addBands(negative)
                source = source.map(add_speed)
            acquired = datetime.fromisoformat(r["acquisition_utc"].replace("Z", "+00:00"))
            last_hour = acquired.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
            base["weather_last_hour_utc"] = last_hour.isoformat()
            complete = True
            for hours, tag in [(24, "24h"), (168, "7d")]:
                start = last_hour - timedelta(hours=hours - 1)
                end = last_hour + timedelta(hours=1)
                sub = source.filterDate(start.isoformat(), end.isoformat())
                means = sub.select(ERA5_BANDS[:5] + ["wind_speed_m_s"]).mean().rename(
                    ["temperature_K", "dewpoint_K", "wind_u_m_s", "wind_v_m_s", "pressure_Pa", "wind_speed_m_s"])
                totals = sub.select(["total_precipitation", "negative_precip_hour"]).sum().rename(
                    ["precipitation_m", "negative_precip_hours"])
                count = sub.select("temperature_2m").count().rename("available_hours")
                count_tp = sub.select("total_precipitation").count().rename("available_precip_hours")
                count_all = sub.select(ERA5_BANDS).count().reduce(ee.Reducer.min()).rename("minimum_band_hours")
                extrema = sub.select("temperature_2m").min().rename("temperature_min_K").addBands(
                    sub.select("temperature_2m").max().rename("temperature_max_K"))
                image = means.addBands(totals).addBands(count).addBands(count_tp).addBands(count_all).addBands(extrema)
                # Sequential windows and images avoid the earlier concurrent-aggregation error.
                result = None
                for attempt in range(3):
                    try:
                        result = image.reduceRegion(
                            reducer=ee.Reducer.first(), geometry=point,
                            crs=projection, scale=projection.nominalScale(), maxPixels=10000,
                        ).getInfo()
                        break
                    except Exception:
                        if attempt == 2:
                            raise
                        time.sleep(2 * (attempt + 1))
                n = result.get("minimum_band_hours", 0) or 0
                base[f"weather_{tag}_available_hours"] = result.get("available_hours", 0)
                base[f"weather_{tag}_minimum_band_hours"] = n
                base[f"weather_{tag}_available_precip_hours"] = result.get("available_precip_hours", 0)
                base[f"weather_{tag}_negative_precip_hours"] = result.get("negative_precip_hours")
                base[f"weather_{tag}_complete"] = n == hours
                complete &= n == hours
                # Do not present incomplete sums/means as a full-window summary.
                for key in ["temperature_K", "dewpoint_K", "temperature_min_K", "temperature_max_K",
                            "wind_u_m_s", "wind_v_m_s", "wind_speed_m_s", "pressure_Pa", "precipitation_m"]:
                    value = result.get(key) if n == hours else None
                    output_key = key
                    if key.endswith("_K"):
                        output_key = key[:-2] + "_C"
                        value = value - 273.15 if value is not None else None
                    elif key == "precipitation_m":
                        output_key = "precipitation_mm"
                        value = value * 1000 if value is not None else None
                    base[f"weather_{tag}_{output_key}"] = value
            base["weather_status"] = "complete" if complete else "incomplete_hours"
            # Keep tiny/negative precipitation values and their flags; no silent clipping.
            if complete:
                write_json(cache_path, {"config_hash": config_hash,
                           "acquisition_utc": r["acquisition_utc"], "row": base})
        except Exception as ex:
            base["weather_status"] = "error"
            base["weather_error"] = str(ex)
            errors.append({"stage": "weather", "date": r["image_date"], "error": str(ex)})
            print(f"  Weather unavailable: {ex}", flush=True)
        rows.append(base)
        save_csv(pd.DataFrame(rows), out / "image_weather.csv")
    return pd.DataFrame(rows), errors, config


def station_coordinates(field, out, cache, session, offline):
    ids = sorted(field[STATION_COLUMN].dropna().astype(str).unique())
    parts, errors = [], []
    for start in range(0, len(ids), 10):
        batch = ids[start:start + 10]
        token = hashlib.sha256(json.dumps(batch).encode()).hexdigest()[:16]
        path = cache / f"wqp_stations_{token}.csv"
        print(f"Station coordinates: {start + 1}–{start + len(batch)} / {len(ids)}", flush=True)
        try:
            if path.exists():
                df = pd.read_csv(path, dtype=str)
            elif offline:
                raise RuntimeError("Offline mode: no cached station response.")
            else:
                response = session.get(STATION_URL,
                    params=[("siteid", station) for station in batch] + [("mimeType", "csv"), ("zip", "no")],
                    timeout=(15, 90))
                response.raise_for_status()
                df = pd.read_csv(io.StringIO(response.text), dtype=str)
                required = {STATION_COLUMN, "LatitudeMeasure", "LongitudeMeasure"}
                if not required.issubset(df.columns):
                    raise ValueError("Station endpoint did not return expected coordinate columns.")
                save_csv(df, path)
            parts.append(df)
        except Exception as ex:
            errors.append({"stage": "stations", "stations": ";".join(batch), "error": str(ex)})
            print(f"  Station lookup failed: {ex}", flush=True)
    raw = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[STATION_COLUMN])
    save_csv(raw, out / "station_metadata_raw.csv")
    # Never choose arbitrarily between conflicting coordinates or datums.
    result = []
    for station in ids:
        group = raw.loc[raw[STATION_COLUMN] == station].copy()
        row = {STATION_COLUMN: station, "station_coordinate_status": "not_returned",
               "station_latitude_wgs84": np.nan, "station_longitude_wgs84": np.nan}
        if not group.empty:
            cols = ["LatitudeMeasure", "LongitudeMeasure", "HorizontalCoordinateReferenceSystemDatumName"]
            for col in cols:
                if col not in group:
                    group[col] = ""
            choices = group[cols].fillna("").drop_duplicates()
            if len(choices) != 1:
                row["station_coordinate_status"] = "conflicting_station_metadata"
            else:
                metadata = choices.iloc[0]
                row.update({"station_original_latitude": metadata[cols[0]],
                            "station_original_longitude": metadata[cols[1]],
                            "station_original_datum": metadata[cols[2]]})
                try:
                    lat, lon = float(metadata[cols[0]]), float(metadata[cols[1]])
                    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                        raise ValueError("Coordinates outside valid range")
                    datum = metadata[cols[2]].upper().replace(" ", "").replace("_", "")
                    crs = {"NAD83": 4269, "NAD27": 4267, "WGS84": 4326, "WGS1984": 4326}.get(datum)
                    if crs is None:
                        row["station_coordinate_status"] = "unknown_datum"
                    else:
                        transform = Transformer.from_crs(crs, 4326, always_xy=True, allow_ballpark=False)
                        x, y = transform.transform(lon, lat, errcheck=True)
                        row.update({"station_longitude_wgs84": x, "station_latitude_wgs84": y,
                                    "station_coordinate_status": "available",
                                    "station_transform_accuracy_m": transform.accuracy})
                except Exception as ex:
                    row["station_coordinate_status"] = "coordinate_error"
                    row["station_coordinate_error"] = str(ex)
        result.append(row)
    stations = pd.DataFrame(result, columns=([STATION_COLUMN, "station_coordinate_status", "station_latitude_wgs84", "station_longitude_wgs84"] if not result else None))
    save_csv(stations, out / "station_coordinates.csv")
    return stations, errors


def field_tables(field, stations, images, bounds, out):
    df = field.copy()
    df.insert(0, "source_row_id", np.arange(len(df)))
    df["sample_date_parsed"] = pd.to_datetime(df[DATE_COLUMN], errors="coerce").dt.strftime("%Y-%m-%d")
    numeric = pd.to_numeric(df.get("ResultMeasureValue", pd.Series(index=df.index, dtype=float)), errors="coerce")
    units = df.get("ResultMeasure/MeasureUnitCode", pd.Series("", index=df.index)).fillna("").astype(str)
    normalized = units.str.strip().str.lower().str.replace("µ", "u", regex=False).str.replace("μ", "u", regex=False)
    factors = {"ug/l": 1, "mg/l": 1000, "ng/ml": 1, "mg/m3": 1, "mg/m^3": 1, "ng/l": .001}
    # RFU, copies/mL, #/mL, ng/g, unspecified ppb remain in original units.
    concentration = numeric * normalized.map(factors)
    notes = df.get("ResultDetectionConditionText", pd.Series("", index=df.index)).fillna("").astype(str).str.strip()
    df["numeric_result_original_unit"] = numeric
    df["mass_concentration_ug_L_if_convertible"] = concentration
    df["has_detection_note"] = notes.ne("")
    df["numeric_nonnegative_mass_result_without_detection_note"] = (
        np.isfinite(concentration) & concentration.ge(0) & notes.eq(""))
    df = df.merge(stations, on=STATION_COLUMN, how="left", validate="many_to_one")
    w, s, e, n = bounds
    df["station_inside_export_rectangle"] = (
        df.station_longitude_wgs84.between(w, e) & df.station_latitude_wgs84.between(s, n))
    # Rectangle inclusion is NOT proof a station lies on lake water.
    save_csv(df, out / "field_samples_with_coordinates.csv")
    pairs = []
    dates = pd.to_datetime(df.sample_date_parsed, errors="coerce")
    for image in images.to_dict("records"):
        gap = (dates - pd.Timestamp(image["image_date"])).dt.days
        subset = df.loc[gap.abs() <= 2].copy()
        if subset.empty:
            continue
        subset.insert(0, "image_month", image["month"])
        subset.insert(1, "image_date", image["image_date"])
        subset.insert(2, "image_acquisition_utc", image["acquisition_utc"])
        subset["sample_minus_image_calendar_days"] = gap.loc[subset.index]
        subset["match_status"] = "date_candidate_only_not_validated_pixel_match"
        pairs.append(subset)
    columns = ["image_month", "image_date", "image_acquisition_utc"] + df.columns.tolist() + [
        "sample_minus_image_calendar_days", "match_status"]
    matched = pd.concat(pairs, ignore_index=True) if pairs else pd.DataFrame(columns=columns)
    save_csv(matched, out / "field_image_date_candidates.csv")
    coverage = images[["month", "image_date"]].copy()
    coverage["field_records_within_2_calendar_days"] = coverage.month.map(
        matched.groupby("image_month").size()).fillna(0).astype(int)
    suitable = matched.loc[
        matched["station_inside_export_rectangle"].eq(True)
        & matched["numeric_nonnegative_mass_result_without_detection_note"].eq(True)]
    coverage["mass_result_candidates_inside_rectangle"] = coverage.month.map(
        suitable.groupby("image_month").size()).fillna(0).astype(int)
    chlorophyll = suitable.loc[suitable.get("CharacteristicName", pd.Series("", index=suitable.index)).str.contains(
        "chlorophyll", case=False, na=False)]
    coverage["chlorophyll_candidates_inside_rectangle"] = coverage.month.map(
        chlorophyll.groupby("image_month").size()).fillna(0).astype(int)
    summary = df.groupby(["CharacteristicName", "ResultMeasure/MeasureUnitCode"], dropna=False).agg(
        records=("source_row_id", "size"), numeric_records=("numeric_result_original_unit", "count"),
        detection_notes=("has_detection_note", "sum"), dates=("sample_date_parsed", "nunique")).reset_index()
    save_csv(summary, out / "field_parameters_and_units.csv")
    return df, matched, coverage


def s3_existing(path, images, bounds, out):
    coverage = images[["month", "image_date"]].copy()
    coverage["s3_input_provided"] = path is not None
    coverage["s3_scene_date_candidates"] = 0
    if path is None:
        return coverage, {"status": "not_provided_optional", "quality": "not_assessed"}
    df = pd.read_parquet(path)
    required = {"date", "scene", "latitude", "longitude", "chl_a_ug_per_L"}
    if not required.issubset(df.columns):
        raise ValueError(f"S3 table missing columns: {sorted(required - set(df.columns))}")
    for col in ["latitude", "longitude", "chl_a_ug_per_L"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    date = pd.to_datetime(df.date, errors="coerce", utc=True)
    df["date"] = date.dt.strftime("%Y-%m-%d")
    w, s, e, n = bounds
    subset = df.loc[df.longitude.between(w, e) & df.latitude.between(s, n)].copy()
    exact_duplicate_rows = int(subset.duplicated().sum())
    subset = subset.drop_duplicates()  # Remove only identical rows, not conflicting values.
    usable = subset.loc[np.isfinite(subset.chl_a_ug_per_L) & subset.chl_a_ug_per_L.gt(0)].copy()
    usable["repeated_scene_coordinates"] = usable.duplicated(["scene", "latitude", "longitude"], keep=False)
    summaries = []
    for (scene, day), group in usable.groupby(["scene", "date"]):
        conflict = bool(group.repeated_scene_coordinates.any())
        rows = {"scene": scene, "s3_date": day, "pixel_rows": len(group),
                "conflicting_coordinate_rows": int(group.repeated_scene_coordinates.sum()),
                "satellite_quality_flags_available": False,
                "s3_reference_status": "unvalidated_satellite_estimate"}
        # No summary on conflicting-coordinate scenes: avoid giving duplicates more weight.
        if not conflict:
            values = group.chl_a_ug_per_L
            peak = group.loc[values.idxmax()]
            rows.update({"median_chl_a_ug_L": float(values.median()),
                         "p95_chl_a_ug_L": float(values.quantile(.95)),
                         "maximum_chl_a_ug_L": float(values.max()),
                         "hotspot_latitude": float(peak.latitude), "hotspot_longitude": float(peak.longitude),
                         "percent_pixels_above_24_ug_L": float(100 * values.gt(24).mean())})
        summaries.append(rows)
    summary = pd.DataFrame(summaries)
    save_csv(summary, out / "s3_chlorophyll_scene_summary_UNVALIDATED.csv")
    matches = []
    if not summary.empty:
        days = pd.to_datetime(summary.s3_date)
        for image in images.to_dict("records"):
            gap = (days - pd.Timestamp(image["image_date"])).dt.days
            chosen = summary.loc[gap.abs() <= 2].copy()
            if not chosen.empty:
                chosen.insert(0, "image_month", image["month"])
                chosen.insert(1, "image_date", image["image_date"])
                chosen["s3_minus_s2_calendar_days"] = gap.loc[chosen.index]
                matches.append(chosen)
    candidates = pd.concat(matches, ignore_index=True) if matches else pd.DataFrame(columns=["image_month", "image_date", "s3_date"])
    save_csv(candidates, out / "s3_image_date_candidates_UNVALIDATED.csv")
    coverage["s3_scene_date_candidates"] = coverage.month.map(candidates.groupby("image_month").size()).fillna(0).astype(int)
    return coverage, {"status": "existing_table_inspected_not_new_download", "original_rows": len(df),
        "within_export_rectangle_rows": len(subset), "identical_duplicate_rows_removed": exact_duplicate_rows,
        "finite_positive_rows": len(usable), "scene_date_groups": len(summary),
        "first_date": usable.date.min() if len(usable) else None,
        "last_date": usable.date.max() if len(usable) else None,
        "quality": "WQSF flags absent; estimates not validated. Above-24 statistic is legacy descriptive only, not a bloom label."}


def enrich_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--project", default="hab-project-0005")
    parser.add_argument("--s3-parquet", type=Path, help="Optional existing Clear Lake S3 chlorophyll table")
    parser.add_argument("--offline", action="store_true", help="Use only cached network responses; report missing data")
    args = parser.parse_args(argv)
    base = args.input_dir.resolve()
    out = args.output_dir.resolve() if args.output_dir else base / "ClearLake_Additional_Tables"
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "_cache"
    cache.mkdir(exist_ok=True)
    log_path = base / "clear_lake_2021_2025_exports.json"
    field_path = base / "clear_lake_wqp_samples.csv"
    for required in [log_path, field_path]:
        if not required.exists():
            raise FileNotFoundError(f"Missing {required}. Put this script beside both input files.")
    log = json.loads(log_path.read_text())
    bounds = list(map(float, log["bounds"]))
    images = load_images(log)
    field = pd.read_csv(field_path, dtype={STATION_COLUMN: str})
    required = {STATION_COLUMN, DATE_COLUMN, "CharacteristicName", "ResultMeasureValue", "ResultMeasure/MeasureUnitCode"}
    if not required.issubset(field.columns):
        raise ValueError(f"Field table missing columns: {sorted(required - set(field.columns))}")
    for column in ["source_row_id", "sample_date_parsed"]:
        if column in field:
            raise ValueError("Use the original WQP CSV, not an already enriched table.")
    same_copy(field_path, out / "clear_lake_wqp_samples_ORIGINAL.csv")
    same_copy(log_path, out / log_path.name)
    save_csv(images, out / "image_dates_and_quality.csv")
    session = make_session()
    stations, station_errors = station_coordinates(field, out, cache, session, args.offline)
    enriched, candidates, field_coverage = field_tables(field, stations, images, bounds, out)
    print(f"Field records preserved: {len(enriched)}; date candidates: {len(candidates)}", flush=True)
    weather_df, weather_errors, config = weather(images, bounds, out, cache, args.project, args.offline)
    s3_path = args.s3_parquet
    if s3_path is None and (base / "clear_lake_s3_chl_pixels.parquet").exists():
        s3_path = base / "clear_lake_s3_chl_pixels.parquet"
    s3_errors = []
    try:
        s3_coverage, s3_info = s3_existing(s3_path, images, bounds, out)
    except Exception as ex:
        print(f"Optional S3 inspection failed: {ex}", flush=True)
        s3_errors.append({"stage": "optional_s3", "error": str(ex)})
        s3_coverage, s3_info = s3_existing(None, images, bounds, out)
        s3_info["status"] = "error"
        s3_info["error"] = str(ex)
    combined = images.merge(weather_df, on=["month", "image_date"], validate="one_to_one")
    combined = combined.merge(field_coverage, on=["month", "image_date"], validate="one_to_one")
    combined = combined.merge(s3_coverage, on=["month", "image_date"], validate="one_to_one")
    save_csv(combined, out / "image_context_60_dates.csv")
    errors = station_errors + weather_errors + s3_errors
    write_json(out / "errors.json", errors)
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(), "site": "Clear Lake", "bounds": bounds,
        "images_in_log": len(images), "image_files_revalidated": False,
        "original_field_records": len(field), "field_records_preserved": len(enriched),
        "station_ids": len(stations), "station_coordinate_status": stations.station_coordinate_status.value_counts().to_dict(),
        "field_date_candidate_records": len(candidates),
        "images_with_chlorophyll_date_candidates_inside_rectangle": int((combined.chlorophyll_candidates_inside_rectangle > 0).sum()),
        "weather_status": weather_df.weather_status.value_counts().to_dict(),
        "weather_definition": config, "optional_s3": s3_info, "errors": len(errors),
        "inputs_sha256": {log_path.name: sha256(log_path), field_path.name: sha256(field_path)},
        "limitations": ["NDCI is a derived spectral index, not independently verified bloom presence or toxicity.",
            "All field parameters and original units retained; detection notes are never replaced with zero.",
            "Date candidates use +/-2 calendar days, not measured hour differences; field time and timezone remain original.",
            "Station rectangle inclusion is not a validated lake-water pixel match. Depth/method/sampling status still need review.",
            "ERA5 is coarse regional atmospheric reanalysis, not 20 m weather or water temperature.",
            "Weather windows end at the preceding full UTC hour; precipitation is liquid+frozen water equivalent.",
            "No unavailable field values are filled; no monthly field concentrations are invented.",
            "No new S3 chlorophyll retrieval or OLCI radiance export is performed.",
            "The legacy above-24 ug/L statistic is descriptive and is not validated as a bloom threshold."],
    }
    write_json(out / "completion_report.json", report)
    (out / "README.txt").write_text(
        "CLEAR LAKE ADDITIONAL TABLES\n\n"
        "image_context_60_dates.csv: one row per selected Sentinel-2 image, with antecedent weather and availability counts.\n"
        "image_dates_and_quality.csv: selected image dates, identifiers and original screening scores.\n"
        "image_weather.csv: ERA5 nearest native grid cell to rectangle centre, 24 h and 7 d windows before acquisition hour.\n"
        "field_samples_with_coordinates.csv: all original field records with separate parsed values and station coordinates.\n"
        "field_image_date_candidates.csv: one-to-many date candidates, NOT validated image/sample pairs.\n"
        "field_parameters_and_units.csv: parameters, original units and record counts.\n"
        "station_metadata_raw.csv / station_coordinates.csv: raw lookup and coordinate interpretation.\n"
        "s3_*UNVALIDATED.csv: optional existing satellite chlorophyll summaries; quality flags unavailable.\n"
        "completion_report.json / errors.json: what succeeded, what is missing and limitations.\n"
        "_cache/: resumable network results; exclude this folder from your final Kaggle upload.\n\n"
        "Weather temperature is air temperature, pressure is Pa, wind is m/s, precipitation is mm water equivalent.\n"
        "Mean wind speed is the mean of hourly magnitudes, not magnitude of mean wind components.\n"
        "Original WQP corrected and uncorrected chlorophyll, RFU, cell counts and toxin measurements are not interchangeable.\n"
        "Station transformations use the declared datum; unknown/conflicting metadata are flagged.\n"
        "No existing image files are modified. No masks, hypothesis tests or model training are performed. No GitHub changes are made.\n",
        encoding="utf-8")
    print("\nFINISHED", flush=True)
    print(f"Output: {out}")
    print(f"Image rows: {len(combined)}")
    print("Weather status:", report["weather_status"])
    print("Station coordinates:", report["station_coordinate_status"])
    print("Images with chlorophyll date candidates inside rectangle:",
          report["images_with_chlorophyll_date_candidates_inside_rectangle"])
    print("Optional S3:", s3_info["status"])
    print("Errors:", len(errors))
    print("Rerun this same command to retry missing weather/station requests; completed requests are cached.")
    print("Do not call the package complete until you check completion_report.json and errors.json.")


# ---------------------------------------------------------------------------
# Data retrieval entry points: field records, image selection/export and status.
# ---------------------------------------------------------------------------
CLEAR_BOUNDS = [-122.94, 38.94, -122.72, 39.15]
S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B11"]
S2_GRID = [20, 0, 0, 0, -20, 0]
WQP_PARAMETERS = [
    "Chlorophyll a", "Chlorophyll a, corrected for pheophytin", "Microcystins",
    "Microcystin", "Phycocyanin", "Cylindrospermopsin", "Anatoxin-a", "Saxitoxins",
]


def ensure_field_input(base, offline=False):
    path = base / "clear_lake_wqp_samples.csv"
    if path.exists():
        print(f"Using existing field CSV unchanged: {path}", flush=True)
        return path
    if offline:
        raise FileNotFoundError(f"Offline: supply {path}")
    print("Retrieving available 2021–2025 WQP field records within Clear Lake study rectangle...", flush=True)
    params = [
        ("bBox", ",".join(map(str, CLEAR_BOUNDS))),
        ("startDateLo", "01-01-2021"), ("startDateHi", "12-31-2025"),
        ("characteristicName", ";".join(WQP_PARAMETERS)),
        ("mimeType", "csv"), ("zip", "no"),
    ]
    response = make_session().get(
        "https://www.waterqualitydata.us/data/Result/search",
        params=params, timeout=(15, 180),
    )
    response.raise_for_status()
    required = [STATION_COLUMN, DATE_COLUMN, "CharacteristicName", "ResultMeasureValue",
                "ResultMeasure/MeasureUnitCode"]
    if response.status_code == 204 or not response.content.strip():
        field = pd.DataFrame(columns=["site"] + required)
    else:
        field = pd.read_csv(io.StringIO(response.text), dtype={STATION_COLUMN: str})
        if not set(required).issubset(field.columns):
            raise ValueError("WQP did not return the expected result columns. Supply the original group CSV instead.")
        if "site" not in field:
            field.insert(0, "site", "Clear Lake")
    save_csv(field, path)
    write_json(base / "clear_lake_field_retrieval.json", {
        "retrieved_utc": datetime.now(timezone.utc).isoformat(), "endpoint": response.url,
        "records": len(field), "requested_bounds": CLEAR_BOUNDS,
        "note": "New rectangle query can differ from the older point-centred downloader. All returned columns preserved. Rectangle inclusion does not establish sampling on lake water.",
    })
    print(f"Saved {len(field)} available field records. Counts may differ from the older group query.", flush=True)
    return path


def select_and_export_images(base, project, include_ndci=False):
    import ee
    ee.Initialize(project=project)
    path = base / "clear_lake_2021_2025_exports.json"
    if path.exists():
        state = json.loads(path.read_text())
        if list(state["bounds"]) != CLEAR_BOUNDS:
            raise ValueError("Existing log uses different bounds; do not mix image grids.")
        if include_ndci and state.get("records") and "NDCI" not in state.get("bands", []):
            raise ValueError("Existing log describes nine-band exports without NDCI. Reuse them without --include-ndci; derive NDCI from their B4/B5 instead of mixing band layouts.")
        if "NDCI" in state.get("bands", []):
            include_ndci = True
    else:
        state = {"bounds": CLEAR_BOUNDS, "drive_folder": "ClearLake_S2_2021_2025_Monthly",
                 "bands": S2_BANDS + ["SCL"] + (["NDCI"] if include_ndci else []), "crs": "EPSG:32610", "crs_transform": S2_GRID,
                 "reflectance_scale_applied": .0001, "nodata": -9999,
                 "selection": "One actual clear acquisition per month; no monthly median composite",
                 "records": []}
    field = pd.read_csv(base / "clear_lake_wqp_samples.csv")
    parameter = field["CharacteristicName"].fillna("").str.lower()
    unit = field["ResultMeasure/MeasureUnitCode"].fillna("").astype(str).str.strip().str.lower().str.replace("µ", "u", regex=False).str.replace("μ", "u", regex=False)
    notes = field.get("ResultDetectionConditionText", pd.Series("", index=field.index)).fillna("").astype(str).str.strip()
    number = pd.to_numeric(field["ResultMeasureValue"], errors="coerce")
    usable = parameter.str.contains("chlorophyll") & unit.isin(["ug/l", "mg/m3", "mg/m^3"]) & notes.eq("") & np.isfinite(number) & number.ge(0)
    field_dates = sorted(set(pd.to_datetime(field.loc[usable, DATE_COLUMN], errors="coerce").dropna().dt.date))
    region = ee.Geometry.Rectangle(CLEAR_BOUNDS, geodesic=False)
    reference = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0, sameFootprint=False).gte(50).clip(region)
    collection = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region).filterDate("2021-01-01", "2026-01-01")

    def prepare(img):
        selected = img.select(S2_BANDS + ["SCL"])
        common = selected.mask().reduce(ee.Reducer.min()).And(img.select("SCL").gt(0))
        return img.select(S2_BANDS).multiply(.0001).toFloat().addBands(
            img.select("SCL").toFloat()).updateMask(common).copyProperties(img, ["system:index"])

    def mosaic(tiles):
        return tiles.map(prepare).sort("system:index").mosaic().clip(region)

    def mean(img):
        return img.rename("value").reduceRegion(ee.Reducer.mean(), region, scale=60,
                crs="EPSG:32610", maxPixels=10_000_000, tileScale=4).get("value")

    done = {r["month"] for r in state["records"]}
    qc_dir = base / "ClearLake_Selection_Logs"
    qc_dir.mkdir(exist_ok=True)
    queued, missing = 0, []
    for year in range(2021, 2026):
        for month in range(1, 13):
            key = f"{year}-{month:02d}"
            if key in done:
                continue
            print(f"\nSelecting {key}", flush=True)
            start = key + "-01"
            end = f"{year + 1}-01-01" if month == 12 else f"{year}-{month + 1:02d}-01"
            monthly = collection.filterDate(start, end)
            try:
                datatakes = monthly.aggregate_array("DATATAKE_IDENTIFIER").distinct().getInfo()
                candidates, all_qc = [], []
                for i, dt in enumerate(datatakes, 1):
                    print(f"  acquisition {i}/{len(datatakes)}", flush=True)
                    tiles = monthly.filter(ee.Filter.eq("DATATAKE_IDENTIFIER", dt))
                    image = mosaic(tiles)
                    valid = image.mask().reduce(ee.Reducer.min()).unmask(0, sameFootprint=False).gt(0)
                    scl = image.select("SCL").unmask(0, sameFootprint=False)
                    clear = valid
                    for code in [0, 1, 3, 7, 8, 9, 10, 11]:
                        clear = clear.And(scl.neq(code))
                    p = ee.Dictionary({"datatake": dt, "time_ms": tiles.aggregate_min("system:time_start"),
                        "coverage": mean(valid), "clear_water": mean(clear.updateMask(reference)),
                        "scene_ids": tiles.aggregate_array("system:index")}).getInfo()
                    acquired = datetime.fromtimestamp(p["time_ms"] / 1000, tz=timezone.utc)
                    p.update({"date": acquired.date().isoformat(), "acquisition_utc": acquired.isoformat(),
                        "nearest_field_date_gap_days": min(abs((acquired.date() - d).days) for d in field_dates) if field_dates else None})
                    p["passes_screening"] = p.get("coverage") is not None and p.get("clear_water") is not None and p["coverage"] >= .95 and p["clear_water"] >= .85
                    all_qc.append(p)
                    if p["passes_screening"]:
                        candidates.append(p)
                write_json(qc_dir / f"{key}.json", all_qc)
                if not candidates:
                    print("  No acquisition passed; month remains missing.", flush=True)
                    missing.append(key)
                    continue
                def rank(p):
                    gap = p["nearest_field_date_gap_days"]
                    near = gap is not None and gap <= 2
                    return (0 if near else 1, gap if near else 999, -p["clear_water"], -p["coverage"], p["time_ms"])
                selected = min(candidates, key=rank)
                token = hashlib.sha256(selected["datatake"].encode()).hexdigest()[:8]
                prefix = f"ClearLake_S2_{selected['date'].replace('-', '')}_{token}"
                export_image = mosaic(monthly.filter(ee.Filter.eq("DATATAKE_IDENTIFIER", selected["datatake"])))
                if include_ndci:
                    red = export_image.select("B4")
                    edge = export_image.select("B5")
                    denominator = red.add(edge)
                    ndci = edge.subtract(red).divide(denominator).rename("NDCI").updateMask(
                        red.gt(0).And(edge.gt(0)).And(denominator.gt(1e-6)))
                    export_image = export_image.addBands(ndci.toFloat())
                task = ee.batch.Export.image.toDrive(
                    image=export_image.unmask(-9999, sameFootprint=False),
                    description=prefix, folder=state["drive_folder"], fileNamePrefix=prefix,
                    region=region, crs="EPSG:32610", crsTransform=S2_GRID, maxPixels=100_000_000,
                    fileFormat="GeoTIFF", formatOptions={"cloudOptimized": True, "noData": -9999})
                task.start()
                state["records"].append({"month": key, "selected": selected, "eligible_candidates": candidates,
                    "decision": "export_submitted", "task_id": task.id, "drive_folder": state["drive_folder"], "filename_prefix": prefix,
                    "export_band_order": S2_BANDS + ["SCL"] + (["NDCI"] if include_ndci else [])})
                write_json(path, state)
                queued += 1
                print(f"  Queued {selected['date']}: {task.id}", flush=True)
            except Exception as ex:
                print(f"  ERROR {key}: {ex}", flush=True)
                missing.append(key)
    print(f"\nNew exports queued: {queued}; recorded months: {len(state['records'])}; missing this run: {missing}")
    if len(state["records"]) != 60:
        raise RuntimeError("Some months are missing. Rerun --stage images to retry; no absent images are invented.")
    return state


def export_status(base, project):
    import ee
    ee.Initialize(project=project)
    log = json.loads((base / "clear_lake_2021_2025_exports.json").read_text())
    rows = []
    for r in sorted(log["records"], key=lambda v: v["month"]):
        status = ee.data.getTaskStatus(r["task_id"])[0]
        rows.append({"month": r["month"], "date": r["selected"]["date"], "task_id": r["task_id"],
                     "state": status.get("state", "UNKNOWN"), "error": status.get("error_message", "")})
        print(f"{r['month']} | {r['selected']['date']} | {rows[-1]['state']}", flush=True)
    status = pd.DataFrame(rows)
    save_csv(status, base / "clear_lake_export_status.csv")
    print("\nSUMMARY:", status.state.value_counts().to_dict())
    print("This command does not cancel tasks or resubmit failed/cancelled tasks.")



def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["all", "images", "enrich", "status"], default="all")
    parser.add_argument("--input-dir", type=Path, default=Path(__file__).resolve().parent,
                        help="Folder holding existing logs/field CSV; outputs also go here")
    parser.add_argument("--project", default="hab-project-0005", help="Your authorised Earth Engine Cloud project ID")
    parser.add_argument("--s3-parquet", type=Path, help="Optional existing Clear Lake satellite chlorophyll table")
    parser.add_argument("--include-ndci", action="store_true", help="Append derived NDCI as band 10 to NEW image exports only")
    parser.add_argument("--offline", action="store_true", help="For enrich only: use cached requests and flag missing data")
    args = parser.parse_args()
    base = args.input_dir.resolve()
    base.mkdir(parents=True, exist_ok=True)
    if args.stage == "status":
        export_status(base, args.project)
        return
    if args.offline and args.stage != "enrich":
        parser.error("--offline is supported only with --stage enrich")
    ensure_field_input(base, args.offline)
    if args.stage in {"all", "images"}:
        select_and_export_images(base, args.project, args.include_ndci)
    if args.stage in {"all", "enrich"}:
        argv = ["--input-dir", str(base), "--project", args.project]
        if args.s3_parquet:
            argv += ["--s3-parquet", str(args.s3_parquet)]
        if args.offline:
            argv += ["--offline"]
        enrich_main(argv)
    print("\nNEXT: --stage status checks submitted image exports. NDCI is an index, not a bloom mask.")
    print("This Clear Lake configuration is not an all-lakes downloader. Reconfigure and validate each other lake separately.")


if __name__ == "__main__":
    main()
