# Experiment and decision log

**Snapshot:** 20 November 2026. This is an ordered scientific record; exact run timestamps remain in saved tables where available. No unrecorded training dates or new GPU outcomes are implied.

| Step | Task and reason | Decision / recorded outcome | Code or evidence |
|---|---|---|---|
| 1 | Audit the final five-lake Sentinel-2 scene collection | 1,114 scenes; 2021–2025; common 60 m grid | `manifests/`, `code/01_reference_and_split_audit.py` |
| 2 | Construct an explicit usable-water mask | SCL 6, valid bands, positive B4/B5, one-pixel four-neighbour erosion | `code/src/reference_masks.py` |
| 3 | Define a dense proxy target | NDCI ≥ 0.10; retain earlier 0.40 dense outputs as archival evidence | `METHODS.md`, archived dense results |
| 4 | Control direct target-band leakage | Exclude B4/B5; retain B2/B3/B6/B7/B8/B11 | `code/src/settings.py` |
| 5 | Freeze whole-scene evaluation protocols | Per-lake, yearwise and LOLO; 15 saved manifests | `manifests/` |
| 6 | Fit preprocessing on source training imagery | Training-only normalization and H3 spectral scale | `code/src/data.py` |
| 7 | Establish the dense reference | Baseline, H2 and H3, 16 epochs, lambda1 for spatial arms | `code/02_dense_supervision.py` |
| 8 | Test whether conclusions depend on supervised loss | Compare BCE and BCE+Dice for each arm and split; select on validation | `code/03_loss_ablation.py`, selected loss table |
| 9 | Freeze the split-specific base losses | BCE+Dice for per-lake/yearwise; BCE for LOLO | `results/recomputed/chosen_loss_families.csv` |
| 10 | Sweep spatial strengths | Lambda0/0.1/0.3/1/3, shared baseline; select one common weight across lakes per split/arm | `code/04_weight_ablation.py` |
| 11 | Check training-budget and seed sensitivity | Longer trajectories and matched seeds; effects remain mixed after correction | `code/05_training_length.py`, recorded `epochs_*.csv` |
| 12 | Motivate a scarce-label setting | Spatial terms can use unlabelled water; NDCI is a proxy and independent field labels would be scarce | `METHODS.md` |
| 13 | Screen training conditions using validation | Retain the complete screen, including unselected conditions; freeze the sparse confirmation plan | `configs/source_records/confirmation_validation_selection.json`, `results/confirmation/regimes_screen.csv` |
| 14 | Confirm sparse per-lake and yearwise comparisons | 0.1% retained training labels, five lakes, three arms, eight matched seeds; dense matched controls retained | `code/06_sparse_per_lake.py`, `code/07_sparse_yearwise.py`, `confirmation_runs_480.csv` |
| 15 | Repeat the selected sparse experiments | Preserve 240 matching per-lake/yearwise runs separately; repeat-execution sensitivity is material | `results/repeat_execution/main_runs_255.csv` |
| 16 | Explore sparse cross-lake generalization | Balanced 15-run LOLO seed1 pilot; exclude two unmatched seed2 records from means | `code/08_sparse_lolo.py` |
| 17 | Recompute selections, aggregates and paired effects | Keep execution series separate; retain negative outcomes and all matched seeds | `code/09_analyse_results.py` |
| 18 | Generate formal result plots and matched error maps | Show gains and drops in percentage points; all five lakes; matched qualitative scenes | `code/10_make_figures.py`, `code/11_make_error_maps.py` |
| 19 | Interpret the physical analogy | Ising/Potts agreement energy, discrete TV and contrast-dependent coupling; no bloom-dynamics claim | `REFERENCES.md` |
| 20 | Prepare the check-in publication | Separate task files, portable paths, frozen configs, checksums and consolidated result/figure archive | `README.md`, `artifacts/` |

## Validation and scope of this publication

The split audit, selection reconstruction, aggregation and figure regeneration were run on CPU during packaging. Source extraction and Python syntax were checked. The modular training entry points are a publication refactor of executed scientific operations and were not freshly GPU-executed during packaging. Completed historical runs remain the source of the reported empirical values.

## Findings to carry forward

The spatial terms do not show a uniform dense-supervision advantage. Sparse-label H2 improvements are promising in specific lakes, particularly Dianchi, while the aggregate per-lake effect changes under repeat execution. Yearwise H2 gains have a positive mean in both executions, but corrected inference must follow the stated test family. The one-seed sparse LOLO pilot is insufficient to establish a generalization advantage. Independent field validation remains future work.
