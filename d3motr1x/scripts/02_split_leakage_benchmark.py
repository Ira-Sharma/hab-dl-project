#!/usr/bin/env python3
"""d3motr1x / 02 - Group leakage benchmark and geographic split manifest.

Read only with respect to source data. Writes artifacts exclusively under
<repo>/d3motr1x/results/. Does not create or modify research logs.

Usage (from repository root):
    python d3motr1x/scripts/02_split_leakage_benchmark.py
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
TEST_FRACTION = 0.20
TEST_SITE = "clear"       # ~20% of complete multimodal samples
VALIDATION_SITE = "okeechobee"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def fingerprint(values: np.ndarray) -> str:
    # Exact equality of published CSV numeric climate values; intentional.
    return hashlib.sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()[:20]


def score_split(frame: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray, name: str) -> dict:
    train = frame.iloc[train_idx]
    test = frame.iloc[test_idx]
    train_group = set(train["group_id"])
    train_signature = set(train["climate_signature"])
    return {
        "split_method": name,
        "train_images": len(train),
        "test_images": len(test),
        "train_lakes": int(train["site"].nunique()),
        "test_lakes": int(test["site"].nunique()),
        "test_images_with_seen_lake_month_pct": round(100 * test["group_id"].isin(train_group).mean(), 2),
        "test_images_with_identical_28feature_climate_pct": round(100 * test["climate_signature"].isin(train_signature).mean(), 2),
    }


def main() -> None:
    root = repo_root()
    out = root / "d3motr1x" / "results"
    infile = out / "01_multimodal_manifest.csv"
    if not infile.is_file():
        raise FileNotFoundError(f"Missing {infile}; run Script 01 first")
    source = pd.read_csv(infile, low_memory=False)
    cols = [c for c in source if c.startswith("climate_") and c.endswith(
        ("_mean", "_std_dev", "_median", "_sextile_1", "_sextile_2", "_sextile_4", "_sextile_5")
    )]
    if len(cols) != 28:
        raise ValueError(f"Expected 28 climate summary features, found {len(cols)}: {cols}")
    df = source.loc[source["climate_join_status"].eq("complete_28")].copy()
    numeric = df[cols].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any(axis=None):
        raise ValueError("Missing/non-numeric climate feature in purported complete_28 row")
    if df["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample_id; resolve before splitting")
    df["site"] = df["site"].astype(str).str.lower().str.strip()
    df["year"] = pd.to_numeric(df["year"], errors="raise").astype(int)
    df["month"] = pd.to_numeric(df["month"], errors="raise").astype(int)
    df["group_id"] = df["site"] + "__" + df["year"].astype(str) + "_" + df["month"].astype(str).str.zfill(2)
    df["climate_signature"] = [fingerprint(r) for r in numeric.to_numpy(dtype=np.float64)]
    if (df.groupby("group_id")["climate_signature"].nunique() > 1).any():
        raise ValueError("Contradictory climate vectors within identical site/year/month; resolve before experiment")
    df = df.sort_values("sample_id", kind="stable").reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    n = len(df)
    idx = rng.permutation(n)
    n_test = round(n * TEST_FRACTION)
    random_test = idx[:n_test]
    random_train = idx[n_test:]

    group_names = rng.permutation(df["group_id"].unique())
    selected_groups: set[str] = set()
    selected_images = 0
    size_by_group = df.groupby("group_id").size().to_dict()
    for group in group_names:
        selected_groups.add(str(group))
        selected_images += int(size_by_group[group])
        if selected_images >= n_test:
            break
    group_test = np.flatnonzero(df["group_id"].isin(selected_groups).to_numpy())
    group_train = np.flatnonzero(~df["group_id"].isin(selected_groups).to_numpy())

    if TEST_SITE not in set(df["site"]) or VALIDATION_SITE not in set(df["site"]):
        raise ValueError("Expected geographic holdout sites missing; update TEST_SITE/VALIDATION_SITE")
    lake_test = np.flatnonzero(df["site"].eq(TEST_SITE).to_numpy())
    lake_train = np.flatnonzero(~df["site"].eq(TEST_SITE).to_numpy())
    metrics = [
        score_split(df, random_train, random_test, "random image 80/20"),
        score_split(df, group_train, group_test, "lake-month disjoint ~80/20"),
        score_split(df, lake_train, lake_test, f"unseen lake: {TEST_SITE}"),
    ]
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(out / "02_split_leakage_metrics.csv", index=False)

    split = np.where(df["site"].eq(TEST_SITE), "test", np.where(df["site"].eq(VALIDATION_SITE), "validation", "train"))
    manifest = df[["sample_id", "rgb_path", "heatmap_path", "site", "year", "month", "group_id"]].copy()
    manifest["split"] = split
    manifest.to_csv(out / "02_lake_split_manifest.csv", index=False)
    lolo = df.groupby("site", as_index=False).agg(test_images=("sample_id", "count"), test_lake_month_groups=("group_id", "nunique"))
    lolo["train_images"] = n - lolo["test_images"]
    lolo.to_csv(out / "02_lolo_summary.csv", index=False)
    sizes = df.groupby("group_id").size()

    random_seen = metrics[0]["test_images_with_identical_28feature_climate_pct"]
    text = [
        "# d3motr1x / 02 — Monthly climate reuse and split stress test", "",
        "**Status:** Completed metadata-based split diagnostic; no model training.", "",
        "## Dataset", "",
        f"- Complete image–climate observations: **{n:,}**",
        f"- Lakes with climate: **{df['site'].nunique()}**",
        f"- Unique lake × year × month groups: **{df['group_id'].nunique()}**",
        f"- Images per climate vector: median **{sizes.median():.0f}**, maximum **{sizes.max()}**",
        "- Each image within one lake-month shares the same 28-feature climate summary.", "",
        "## Diagnostic: test observations repeating train climate", "",
        "| Split | Train images | Test images | Same lake-month seen in training | Identical 28-feature vector in training |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in metrics:
        text.append(f"| {r['split_method']} | {r['train_images']} | {r['test_images']} | {r['test_images_with_seen_lake_month_pct']:.2f}% | {r['test_images_with_identical_28feature_climate_pct']:.2f}% |")
    text += [
        "", "## Provisional geographic split (for subsequent experiments)", "",
    ]
    for name in ("train", "validation", "test"):
        subset = df.loc[split == name]
        text.append(f"- **{name.title()}**: {len(subset):,} images, {subset['site'].nunique()} lakes — {', '.join(sorted(subset['site'].unique()))}")
    text += [
        "", "## Interpretation", "",
        f"- A naïve image-level random split gives **{random_seen:.2f}%** exact climate-vector reuse across train/test. This is **not** a model accuracy score.",
        "- Lake-month splitting removes repeated weather vectors; lake-separated validation/test evaluates transfer to unseen locations.",
        "- Train/validation/test never share a lake in the provisional geographic split; verify location conflicts before finalizing.",
        "- A small number of independent climate groups limits statistical confidence. Multiple images in one group are not independent climate observations.",
        "- No images were loaded and no HAB outcome labels were evaluated; this experiment makes no biological or predictive-performance claim.",
        "", "## Experimental next step", "",
        "Pretrain image encoder → freeze/compare representations → add climate teacher → compare standard distillation, discordance-gated distillation, and gated curriculum. Fit scalers/encoders only to training lakes. Validate supervision independently before claiming HAB gains.",
        "", "## Files", "",
        "- `02_split_leakage_metrics.csv`: quantitative diagnostic",
        "- `02_lake_split_manifest.csv`: locked 6/1/1 split",
        "- `02_lolo_summary.csv`: leave-one-lake-out fold sizes",
    ]
    report = out / "02_split_leakage_results.md"
    report.write_text("\n".join(text) + "\n", encoding="utf-8")
    print(f"Complete images: {n:,}; lakes: {df['site'].nunique()}; lake-month groups: {df['group_id'].nunique()}")
    for row in metrics:
        print(f"{row['split_method']}: {row['test_images_with_identical_28feature_climate_pct']:.2f}% identical climate vectors in train")
    print(f"Fixed split: {dict(zip(*np.unique(split, return_counts=True)))}")
    print(f"Report: {report}")
    print("No logs were written.")


if __name__ == "__main__":
    main()
