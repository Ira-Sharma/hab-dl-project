# Check-in 3 · Code and output upload guide

The [report](README.md) describes six stages. The current code has two notebook extracts plus the original complete notebook. Use the names below so that the report stages stay easy to locate.

| Current file | Upload as | What it covers |
|---|---|---|
| `preprocessing.ipynb` | `code/01_03_data_audit_preprocessing_sampling.ipynb` | Steps 1–2: image audit, RGB and SCL, NDCI masks and scene splits; first part of Step 3: patch construction. |
| `segmentation.ipynb` | `code/03_05_baseline_spatial_losses_seed42.ipynb` | Remainder of Step 3 and Steps 4–5: baseline selection, H1 shuffle check, H2/H3 training, original seed-42 evaluation and diagnostics. Depends on definitions/state from the preprocessing extract. |
| `all-five-lakes-physics.ipynb` | `code/01_05_bloomwatch_end_to_end_seed42.ipynb` | Original end-to-end notebook in execution order, including its saved outputs. It does not contain the later seed-7 and seed-21 reruns. |
| Executed Kaggle notebook version for seeds 7 and 21, if available | `code/05_matched_seed_reruns_7_21.ipynb` | Source for the later matched-seed runs. Verify which seeds and cells the export contains before naming it. If only a pinned Kaggle version is available, link it instead. |
| `resume_bloomwatch.py` and `resume_state.json` | `code/resume/resume_bloomwatch.py` and `code/resume/resume_state.json` | Optional restart helpers. Keep these filenames unchanged. The restore workflow uses them with the corresponding mounted data, saved masks and checkpoints. |

**Recommended upload order:** Upload the end-to-end notebook first, then the two numbered extracts if you want separately browsable stages. In Kaggle, attach the [five-lake dataset](https://www.kaggle.com/datasets/irasharma/bloom-fivelakesimages-atm-clean-data) and check its mount paths. Use the end-to-end notebook for a fresh run; if using the extracts, run them in order in the same session. Enable a GPU before training.

The `preprocessing.py` and `segmentation.py` exports are optional. If included, use the same stems as their notebook counterparts. They are exports of notebook cells, not independent command-line entry points. The data-bundle builder (`build_data_bundle.ipynb`, `build_five_lake_bundle.py`) is optional archival tooling, not required to train using the packaged data. Step 6 is report discussion and has no code.

## Saved outputs

Upload these under `outputs/`, keeping the original names:

- `image_audit.csv`, `05_candidate_masks_by_date.csv`, `06_scene_splits.csv` — audit, coverage and split assignments.
- `10_architecture_comparison.csv` — validation baseline comparison.
- `24_seed07_2025_by_region.csv`, `27_seed21_scores_by_region.csv` — later seed-level scores.
- `28_three_seed_summary.csv`, `32_2025_iou_by_split_and_region.csv` — matched comparisons and plot inputs.

Keep the raw TIFFs and checkpoint archives outside Git. Link the **exact executed Kaggle notebook version** and the hosted `bloomwatch_resume_step32.zip` when available. The Step 32 archive contains saved masks/checkpoints and results, but is not a substitute for the executed rerun code.
