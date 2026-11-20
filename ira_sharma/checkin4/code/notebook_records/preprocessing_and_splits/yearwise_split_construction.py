# Reference source from notebook cell 37. Paths and active runtime globals may need restoration.
# Step 11A — Build and audit the year-wise split. No GPU work.
year_splits = scene_splits.rename(columns={"split": "within_lake_split"}).copy()
year_splits["year"] = pd.to_datetime(
    year_splits["date_utc"], errors="raise"
).dt.year

year_splits["split"] = year_splits["year"].map({
    2021: "train", 2022: "train", 2023: "train",
    2024: "validation", 2025: "test",
})
if year_splits["split"].isna().any():
    raise ValueError("Found acquisitions outside 2021–2025.")

year_audit = (
    year_splits.groupby(["lake", "split"])
    .agg(
        scenes=("filename", "size"),
        usable_pixels=("usable_pixels", "sum"),
        positive_scenes_010=("positive_pixels_010", lambda s: s.gt(0).sum()),
        positive_scenes_040=("positive_pixels_040", lambda s: s.gt(0).sum()),
        positive_pixels_010=("positive_pixels_010", "sum"),
        positive_pixels_040=("positive_pixels_040", "sum"),
    )
    .reset_index()
)

for tag in ("010", "040"):
    year_audit[f"pooled_reference_pct_{tag}"] = (
        100 * year_audit[f"positive_pixels_{tag}"] / year_audit["usable_pixels"]
    )

year_splits.to_csv(OUT / "11a_yearwise_splits.csv", index=False)
year_audit.to_csv(OUT / "11a_yearwise_audit.csv", index=False)
display(year_audit.round(4))