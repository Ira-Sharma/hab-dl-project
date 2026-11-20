# Reference source from notebook cell 8. Paths and active runtime globals may need restoration.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

SPLITS = ["train", "validation", "test"]
FRACTIONS = np.array([0.70, 0.15, 0.15])
N_TRIALS = 6000

plan = scene_stats.loc[scene_stats["usable_pixels"].gt(0)].copy()
plan["month_block"] = (
    pd.to_datetime(plan["date_utc"], errors="raise").dt.strftime("%Y-%m")
)

split_frames = []

for lake_num, (lake, g) in enumerate(plan.groupby("lake", sort=True)):
    g = g.sort_values(["date_utc", "filename"]).copy()

    # The 0.10 bins are lake-relative: "high" coverage can differ by lake.
    q1, q2 = g["coverage_pct_010"].quantile([1 / 3, 2 / 3])
    g["coverage_bin_010"] = np.select(
        [g["coverage_pct_010"].le(q1), g["coverage_pct_010"].le(q2)],
        ["low", "middle"], default="high",
    )
    g["coverage_bin_040"] = np.select(
        [g["positive_pixels_040"].eq(0), g["coverage_pct_040"].lt(1.0)],
        ["zero", "sparse"], default="at_least_1pct",
    )

    # Each row describes one month; columns count scenes and coverage bins.
    features = pd.concat([
        pd.Series(1, index=g.index, name="scene_count"),
        pd.get_dummies(g["coverage_bin_010"], prefix="c010", dtype=int),
        pd.get_dummies(g["coverage_bin_040"], prefix="c040", dtype=int),
        g["positive_pixels_040"].gt(0).astype(int).rename("positive_scenes_040"),
        (g["usable_pixels"] - g["positive_pixels_010"]).gt(0)
            .astype(int).rename("negative_scenes_010"),
    ], axis=1)
    blocks = features.groupby(g["month_block"], sort=True).sum()
    counts = blocks.to_numpy(dtype=float)

    n_blocks = len(blocks)
    if n_blocks < 3:
        raise ValueError(f"{lake}: fewer than three month blocks.")

    n_val = max(1, round(0.15 * n_blocks))
    n_test = max(1, round(0.15 * n_blocks))
    n_train = n_blocks - n_val - n_test

    totals = counts.sum(axis=0)
    targets = FRACTIONS[:, None] * totals
    # Score split size and both coverage distributions. The last two
    # columns are used as eligibility checks, not as extra balance terms.
    normalizer = np.maximum(totals[:-2], 8)
    rng = np.random.default_rng(SEED + lake_num)
    best_score, best_groups = np.inf, None

    for _ in range(N_TRIALS):
        order = rng.permutation(n_blocks)
        groups = np.split(order, [n_train, n_train + n_val])
        actual = np.stack([counts[idx].sum(axis=0) for idx in groups])

        # With nested masks, these checks ensure both classes are present
        # somewhere in every split for both reference definitions.
        if (actual[:, -2:] == 0).any():
            continue

        error = (actual[:, :-2] - targets[:, :-2]) / normalizer
        score = 3 * np.square(error[:, 0]).sum()
        score += np.square(error[:, 1:]).sum()

        if score < best_score:
            best_score, best_groups = score, groups

    if best_groups is None:
        raise ValueError(f"{lake}: no valid split found; inspect the month blocks.")

    assignments = {
        blocks.index[i]: split
        for split, indices in zip(SPLITS, best_groups)
        for i in indices
    }
    g["split"] = g["month_block"].map(assignments)
    split_frames.append(g)

scene_splits = pd.concat(split_frames, ignore_index=True)

assert len(scene_splits) == len(plan)
assert not scene_splits.duplicated(["lake", "filename"]).any()
assert scene_splits["split"].notna().all()
assert scene_splits.groupby(["lake", "month_block"])["split"].nunique().max() == 1

audit = (
    scene_splits.groupby(["lake", "split"])
    .agg(
        scenes=("filename", "size"),
        months=("month_block", "nunique"),
        positive_scenes_040=("positive_pixels_040", lambda x: x.gt(0).sum()),
        median_coverage_010=("coverage_pct_010", "median"),
        median_coverage_040=("coverage_pct_040", "median"),
    )
    .reset_index()
)
audit["split"] = pd.Categorical(audit["split"], categories=SPLITS, ordered=True)
audit = audit.sort_values(["lake", "split"])

scene_splits.to_csv(OUT / "03_per_lake_scene_splits.csv", index=False)
audit.to_csv(OUT / "03_split_audit.csv", index=False)
display(audit.round(3))

# Figure: scene count and positive scenes at the stricter cutoff.
colors = ["#087F8C", "#E8A12C", "#7041A6"]
lakes = list(LAKES)
x = np.arange(len(lakes))
width = 0.24

fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True,
                         layout="constrained")

for ax, column, title in [
    (axes[0], "scenes", "All scenes"),
    (axes[1], "positive_scenes_040", "Scenes with any NDCI ≥ 0.40 pixels"),
]:
    for j, (split, color) in enumerate(zip(SPLITS, colors)):
        values = (
            audit.loc[audit["split"].eq(split)]
            .set_index("lake")[column].reindex(lakes).to_numpy()
        )
        bars = ax.bar(x + (j - 1) * width, values, width,
                      color=color, label=split.capitalize())
        ax.bar_label(bars, padding=2, fontsize=8)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_ylabel("Scene count")
    ax.margins(y=0.18)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.20)
    ax.spines[["top", "right"]].set_visible(False)

axes[0].legend(frameon=False, ncol=3)
axes[1].set_xticks(x, [LAKES[lake] for lake in lakes], rotation=12, ha="right")
fig.suptitle("One shared scene split for both NDCI thresholds",
             fontsize=16, fontweight="bold")
save_show(fig, "03_per_lake_split_balance")