# Clear Lake: data preparation and preliminary H1 results

Ira Sharma · 6 November 2026

## Data available

The [shared dataset guide](../clear_lake/README.md) links the approximately 2.7 GB Drive archive and explains its files. The completed collection has 60 selected Sentinel-2 acquisitions (12 per year, 2021–2025), a common 20 m grid, complete weather summaries for all 60 dates, and available field observations with coordinates for 88 stations. The enrichment run reported zero errors. Chlorophyll date candidates inside the study rectangle exist for 43 images; these are not yet validated pixel/sample pairs. Optional Sentinel-3 chlorophyll is not included in the core package.

These counts and the results below are transcribed from the completed notebook and terminal outputs. The Drive archive has not been independently inspected by the repository-writing assistant. No model-training result is claimed for this Clear Lake collection.

## H1 question

**Do NDCI-derived candidate masks have more spatial organisation than a random rearrangement of the same labels?**

This is a test of structure in proxy labels, not independent verification of biological bloom boundaries or harmfulness.

## Preparation and test

1. Calculate NDCI from B5 and B4 for valid, conservative SCL-water analysis pixels.
2. Exclude a two-pixel boundary margin and a three-pixel buffer around flagged pixels. These are analysis-domain exclusions; the positive labels are not smoothed.
3. Create separate candidate masks at NDCI thresholds 0.10, 0.20 and 0.30.
4. Measure disagreement only for horizontal/vertical neighbour pairs whose two endpoints are valid. Count each pair once; ignore land/missing-area boundaries.
5. Compare against the exact expected disagreement for a uniform shuffle preserving class counts and valid locations: `2*n0*n1 / (N*(N-1))`.
6. Report masks with 1–99% positive pixels separately from nearly uniform masks. This reporting rule does not alter or delete target labels.
7. For illustration, use the 0.20 mask closest to 50% positive and run 999 actual shuffles with random seed 42. The example was not selected by its coherence result.

## Across-date results

| NDCI threshold | Total masks | Mixed masks | Nearly uniform masks | Median observed disagreement | Median shuffled expectation | Median per-mask reduction | Mixed masks below shuffled expectation |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 60 | 36 | 24 | 0.0298 | 0.1088 | 69.3219% | 36/36 |
| 0.20 | 60 | 36 | 24 | 0.0336 | 0.2248 | 65.3869% | 36/36 |
| 0.30 | 60 | 36 | 24 | 0.0443 | 0.2251 | 72.8514% | 36/36 |

Reduction is calculated within each mask as `1 - observed / expected`, then summarised by the median. It is not calculated by dividing the two displayed medians. The 36 mixed dates can differ between thresholds; masks from the same dates are not independent replicates.

## Illustrative example: 22 August 2022

- Threshold: 0.20.
- Observed disagreement: **0.06213** — around 6.2% of neighbouring pairs differ.
- Mean of 999 shuffled controls: **0.49787** — around 49.8% differ.
- Exact shuffled expectation: **0.49789**.
- One-sided empirical permutation p-value: **0.001**, the minimum possible with 999 shuffles. This p-value applies to the example only.

In plain language: randomly moving the same labels destroys their original arrangement and produces much more disagreement between neighbours.

## Interpretation and limits

H1 is supported for these proxy masks: their labels are spatially organised beyond what class proportions alone predict. The underlying imagery, retrieval process and spectral index are already spatially correlated. Therefore this does not independently establish biological bloom morphology, demonstrate Ising dynamics, prove connectivity, calibrate a correlation length or show that a spatial loss improves detection.

Threshold choice substantially changes the positive area. Neither the thresholds nor the proxy masks are verified bloom/no-bloom or toxicity labels. Weather is regional reanalysis, and field observations still require station-on-water, time, method and sampling-depth checks. Models evaluated against these masks measure agreement with the proxy rule; using B4 and B5 directly allows the rule itself to be learned.

## Next model experiments

- Freeze acquisition-level splits; proposed years are 2021–2023 training, 2024 validation and 2025 test. No patches from an acquisition may cross splits.
- Retain nearly uniform scenes in model evaluation; they are relevant conditions.
- Fit statistical input normalisation on training data only.
- Compare a shared baseline with plain binary spatial regularisation and edge-aware regularisation using paired seeds; include appropriate simple spatial baselines.
- Report pixel and boundary metrics, with threshold sensitivity and independent reference checks where feasible.
- Keep multimodal fusion and structure-constrained adversarial robustness as controlled subsequent experiments. No improvement is assumed from H1 alone.
