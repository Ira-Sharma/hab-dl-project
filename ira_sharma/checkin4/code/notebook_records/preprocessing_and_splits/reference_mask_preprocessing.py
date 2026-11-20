# Reference source from notebook cell 3. Paths and active runtime globals may need restoration.
import numpy as np
import rasterio
from IPython.display import display
from tqdm.auto import tqdm

OUT = Path("/compute/working/bloomwatch_ndci010_040")
MASK_DIR = OUT / "reference_masks"
MASK_DIR.mkdir(parents=True, exist_ok=True)

# Match by lake folder and filename, then check for a one-to-one join.
tiff_index = pd.DataFrame({
    "lake": [p.parent.name for p in tiffs],
    "filename": [p.name for p in tiffs],
    "tiff_path": [str(p) for p in tiffs],
})
catalog = scene_index.merge(
    tiff_index,
    on=["lake", "filename"],
    how="outer",
    validate="one_to_one",
    indicator=True,
)
unmatched = catalog.loc[catalog["_merge"].ne("both")]
if not unmatched.empty:
    display(unmatched[["lake", "filename", "_merge"]].head(10))
    raise ValueError(f"{len(unmatched)} scene or TIFF keys did not match.")
catalog = catalog.drop(columns="_merge")


def read_ndci(tiff_path):
    with rasterio.open(tiff_path) as src:
        if src.count != 9:
            raise ValueError(f"Expected 9 bands, found {src.count}: {tiff_path}")
        raw = src.read()

    # Original export order: B4 is band 3, B5 is band 4, SCL is band 9.
    red = raw[2].astype(np.float32)
    red_edge = raw[3].astype(np.float32)
    scl = raw[8]

    observed = (scl != 0) & (raw != 65535).all(axis=0)
    water = observed & (scl == 6) & (red > 0) & (red_edge > 0)

    # Preserve the original one-pixel water-edge check.
    p = np.pad(water, 1, constant_values=False)
    usable = (
        water & p[:-2, 1:-1] & p[2:, 1:-1]
        & p[1:-1, :-2] & p[1:-1, 2:]
    )
    ndci = np.full(water.shape, np.nan, dtype=np.float32)
    np.divide(red_edge - red, red_edge + red, out=ndci, where=usable)
    return ndci, usable


records = []
for row in tqdm(
    catalog.itertuples(index=False),
    total=len(catalog), desc="Building NDCI masks", unit="scene",
):
    ndci, usable = read_ndci(row.tiff_path)
    n_usable = int(usable.sum())
    candidates = {
        f"{round(cutoff * 100):03d}": usable & (ndci >= cutoff)
        for cutoff in NDCI_THRESHOLDS
    }
    if np.any(candidates["040"] & ~candidates["010"]):
        raise ValueError(f"NDCI masks are not nested: {row.filename}")

    mask_path = MASK_DIR / row.lake / f"{Path(row.filename).stem}.npz"
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        mask_path,
        usable=usable,
        candidate_010=candidates["010"],
        candidate_040=candidates["040"],
    )

    record = {
        "lake": row.lake,
        "filename": row.filename,
        "usable_pixels": n_usable,
        "mask_path": str(mask_path),
    }
    for tag, mask in candidates.items():
        n = int(mask.sum())
        record[f"positive_pixels_{tag}"] = n
        record[f"coverage_pct_{tag}"] = 100 * n / n_usable if n_usable else np.nan
    records.append(record)

scene_stats = catalog.merge(
    pd.DataFrame(records), on=["lake", "filename"], validate="one_to_one"
)
scene_stats["coverage_pct_010_to_040"] = (
    scene_stats["coverage_pct_010"] - scene_stats["coverage_pct_040"]
)
scene_stats.to_csv(OUT / "scene_ndci_coverage.csv", index=False)

summary = scene_stats.groupby("lake").agg(
    total_scenes=("filename", "size"),
    no_usable_water=("usable_pixels", lambda x: x.eq(0).sum()),
    positive_scenes_010=("positive_pixels_010", lambda x: x.gt(0).sum()),
    positive_scenes_040=("positive_pixels_040", lambda x: x.gt(0).sum()),
    median_coverage_pct_010=("coverage_pct_010", "median"),
    median_coverage_pct_040=("coverage_pct_040", "median"),
    median_coverage_pct_010_to_040=("coverage_pct_010_to_040", "median"),
)
display(summary.round(3))