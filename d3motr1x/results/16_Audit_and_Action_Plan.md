# Data readiness audit and action plan

6 November 2026 — d3motr1x and Clear Lake tracks

## Decision

Pause new model comparisons until target validity, scene provenance, and the evaluation protocol have been resolved. Existing results remain exploratory comparisons against the stored climate table; they do not establish algae-detection performance. Reproducibility is verified more strongly than scientific data validity. No audit can guarantee that no further issue will emerge; the gates below make outstanding uncertainty explicit.

## Evidence inspected

- Executed `scripts/16_data_readiness_audit.py` against existing manifests, original training RGB files and cached training embeddings.
- Reviewed the alignment/split generators and original climate scraper.
- Combined findings with Ira's data-understanding report, Clear Lake data guide, preliminary H1 report, and data-only downloader description.
- Read all-split metadata but opened source image bytes only for the official training split. No validation/test performance, training, network requests or large downloads were performed.
- Evidence: `16_data_readiness_audit.json` and `16_training_image_audit.csv` in results/. These are audit artifacts, not corrected datasets.

## What passed

| Check | Observed result | What this establishes |
|---|---|---|
| Manifest IDs | No duplicate IDs in 2,811 master rows or 1,709 split rows | ID uniqueness |
| Geographic/group split metadata | No site or lake-month crosses official splits | Consistency of assigned metadata, conditional on correct site identities |
| Training images | All 1,191 decoded successfully | Readable files, not biological validity |
| Exact training duplicates | No repeated file SHA-256 hashes | No byte-identical training images; overlaps/reencoded duplicates remain possible |
| Climate values | 28 targets; no nonfinite training values; consistent within each group | Numerically usable stored summaries |
| Cached training features | 1,191 × 512 ResNet18; 1,191 × 249 RGB statistics; no nonfinite values | Feature-cache numerical integrity |
| Prior computational verification | 120 checkpoint evaluations reproduced; baseline refits matched | Reproducible computation, not validated labels |

## Blocking and unresolved findings

| Priority | Finding and evidence | Required action before relying on it |
|---|---|---|
| P0 | Original heatmaps are deterministic RGB transforms; NDCI masks are also derived spectral proxies. Neither supplies independent pixel-level HAB truth. | Define one precise target and its reference evidence. Evaluate against independent observations where possible; describe proxy-only outcomes as proxy agreement. Do not infer harmfulness from chlorophyll alone. |
| P0 | Location conflicts affect 748 original images, including 483/1,191 training images across 38/71 training lake-month groups. Alignment selects a preferred source but preserves disagreement; this is not a completed independent adjudication. | Resolve scene IDs, acquisition timestamps, footprints and site intersections. Record selected source, evidence and resolution per scene; quarantine unresolved records. A conflict with a generated catalog does not itself invalidate the preferred source. |
| P0 | Original weather scraper has no explicit source-model parameter and renames surface pressure as sea-level pressure. | Describe legacy data as stored Open-Meteo historical monthly summaries with unverified model provenance. Verify coordinates and units; reacquire documented weather if needed into a versioned new dataset. Do not silently relabel or overwrite the old table. Rebuild downstream caches if targets change. |
| P0 | Clear Lake is the original reserved geographic test lake; Ira's new work develops a within-lake dataset there. | Register a separate within-lake protocol, or select a new genuinely untouched geographic holdout before further model decisions. Using Clear Lake for development removes the basis for calling it an untouched geographic test for that combined method. Keep original test scoring closed. |
| P0 | No new Clear Lake TIFFs were found under ira_sharma/; its expected data directory is absent. Reported 60 images, 88 stations and 43 date candidates were not independently verified here. | Obtain one copy of the documented package, record hash/version and inventory, then validate actual TIFFs/tables. No claim that files are absent from every drive or cloud location. |
| P1 | Padding heuristic: 217 training RGBs have <50% nonwhite/nonblack area; 363 have <80%. | Review spatial footprints and valid-water/cloud masks, including a small stratified contact sheet. These counts are screening flags, not confirmed cloud/land defects. Avoid selecting quality rules for better model scores. |
| P1 | No independent acquisition-level overlap/reencoded-duplicate audit has been completed. | Group tiles/patches by original acquisition and footprint. Keep entire acquisitions in a single split; compare similarity only inside permitted development data. Metadata-only overlap checks should precede any decision to inspect held-out imagery. |
| P1 | Only 71 independent monthly training targets across six lakes; four descriptors families contribute seven correlated summaries each. | Report groups/lakes as sample sizes; do not count repeated images or correlated targets as independent evidence. Keep model capacity small and report both lake-balanced and month-pooled errors. |
| P1 | Monthly weather can include days after image acquisition. | Permit this only for explicitly retrospective monthly-recoverability analysis. Any prediction/forecasting task must use inputs available by the defined prediction time. |
| P1 | Climate-target recoverability is not the final algae task. | Demonstrate benefit on the selected algae-related task before integrating the components as project improvements. |
| P1 | Ira's nearby field records are candidate matches, not validated satellite/field pairs. | Check water location, coordinate datum, UTC timing, temporal offset, depth, laboratory method, units, detection limits and duplicate samples. Count valid pairs, dates and stations separately. Keep chlorophyll, phycocyanin and toxin endpoints separate. |
| P1 | H1 shows coherence of derived masks, not accuracy of bloom boundaries. Clear Lake scenes are spatially correlated. | Retain H1 as descriptive evidence. Compare spatial methods against simple baselines using independent reference checks; don't infer biological accuracy from smoothness. |
| P2 | Public-facing reports still include stronger historical claims (e.g. ERA5 wording and 100% climate alignment). | After data decisions, reconcile the root README and current summaries with evidence. Preserve historical reports and add dated corrections rather than rewriting the experimental record. |

## Ordered plan and acceptance gates

### Gate 1 — Freeze the research question and split policy

Write a one-page protocol selecting one deliverable: matched field-point chlorophyll prediction, or spectral-proxy segmentation with appropriately restricted claims. Independent point samples cannot validate whole-lake pixel boundaries. Define inputs, target, inference time, primary metric, comparison baseline and what constitutes improvement. Record whether the result is within-lake temporal transfer or unseen-lake transfer.

**Pass condition:** the team can state exactly what is predicted and what independent evidence can score it. Clear Lake's role is unambiguous. Proposed 2021–2023/2024/2025 year splits remain provisional until this is agreed; prior full-period H1 exploration must be disclosed.

### Gate 2 — Validate one dataset before expanding

Prefer checking Ira's newer spectral package first because it contains actual bands and field-match candidates, while treating its reported completeness as unverified until inspected. Audit all image headers/grid/band order/no-data/scaling, unique acquisition IDs and quality flags. Screen every field candidate, not just successful matches. Use independent water geometry and documented station-coordinate checks. Inspect a small fixed sample visually, then automate repeatable checks. Assess legacy conflicts only to the extent the legacy RGB track will still support the chosen question.

**Pass condition:** a versioned inclusion/exclusion manifest, source provenance, explicit valid-image and usable-field-pair counts, and unresolved records quarantined. If matches are too few or unrepresentative for the task, record that and narrow the question; do not compensate by claiming image patches are independent labels.

### Gate 3 — Freeze development and evaluation artifacts

Create acquisition/station/site-aware splits for the chosen generalization claim; protect test outcomes. Fit statistics only on training records. Record weather units/source/model and pre-acquisition timing where required. Save checksums and a data dictionary. Define validation-based selection before running comparisons. Treat already-used lakes as development domains.

**Pass condition:** no group overlap, no unavailable-at-inference inputs, documented target provenance, and an untouched final evaluation partition under the new protocol. Without a defensible test, report a development study rather than independent final validation.

### Gate 4 — Run the smallest useful experiment

1. Simple spectral/index or regularized regression baseline appropriate to the task.
2. Main model alone on the identical target and split.
3. Curriculum versus random ordering with the same progressive schedule, sample-exposure budget and seeds.
4. Task-focused shared/private decomposition, then climate distillation, each as a separate addition.
5. Ira's spatial contribution only if the task and reference support spatial evaluation.

**Pass condition:** reproducible improvement over the strongest simple baseline using predefined metrics and group-level aggregation. Report negative results. Expand seeds only after a smoke test passes and the comparison is informative. GAN is optional and remains deferred until data and baseline evidence justify its cost.

## Existing evidence to retain

The 9.06% pooled climate-recoverability result remains a reproducible score against the original stored targets, with unresolved provenance/scene-quality qualifications. The 4.65% equal-lake curriculum improvement is relative to a weaker neural reference, varies by seed, and does not beat ridge. Neither should currently be presented as biological detection improvement. Decomposition, GAN and curriculum experiments provide implementation groundwork and negative/conditional evidence, not a validated combined HAB system.

## Efficient working policy

- Keep this report and the two structured audit artifacts as the handoff state; read changes rather than repeatedly rescanning the entire repository.
- Reuse the completed image audit; rerun only when relevant source files or inclusion rules change. Current script checksums cover key inputs, not every image; image-level hashes are recorded separately.
- No model retraining, literature sweep or large download until the corresponding gate requires it.
- Acquire the Clear Lake package once; cache derived metadata and use small visual samples. Do not re-download already verified assets.
- Begin with one baseline and a small smoke run; expand only when data/metric validity and the implementation are confirmed.
- Maintain one dated log entry per material decision. Distinguish observed, reported and unknown evidence in every report.

## Immediate next dependency

The next useful input is access to the extracted Clear Lake package documented in `ira_sharma/clear_lake/README.md`, followed by the Gate 1 target/split decision. That package has not been downloaded in this audit. No further model run is justified by this audit alone.
