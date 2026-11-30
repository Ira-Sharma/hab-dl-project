# Task-specific code

The modules under `src/` separate masks, data/crops, model, losses, full-scene evaluation, training/checkpointing, statistics and queue orchestration. All reported evaluation uses the supplied frozen manifests. The numerical definitions were extracted from the executed implementation; `SOURCE_PROVENANCE.json` records source-function hashes and publication changes.

## Environment

Install `pip install -r code/requirements.txt`. GPU execution requires compatible PyTorch/torchvision builds and the pretrained ResNet-18 weights already cached or otherwise accessible. The recorded main execution used PyTorch 2.11.0 with CUDA13.0 on Tesla T4 GPUs. Raw data are external: provide a root containing `scene_index.csv` and `images/<lake>/<filename>.tif`.

Run commands from `ira_sharma/checkins/checkin4/`:

```bash
python code/01_reference_and_split_audit.py
python code/01_reference_and_split_audit.py --data-root /path/to/data --verify-rasters
python code/02_dense_supervision.py
python code/03_loss_ablation.py
python code/04_weight_ablation.py
python code/05_training_length.py
python code/06_sparse_per_lake.py
python code/07_sparse_yearwise.py
python code/08_sparse_lolo.py
```

Training entry points default to displaying their plan. Add `--data-root /path/to/data --output-root /path/to/runs --execute` to train. Reuse the same output root to reuse exact completed matches. Each job records a configuration/code/manifest fingerprint; mismatched resumes stop. Atomic `last.pt` includes optimizer, model, best state and RNG state. The code checks disk space before checkpoint writes. A changed source fingerprint requires a fresh output directory or an explicitly investigated migration. Large checkpoints are not version-controlled.

The all-job training-length configuration expresses the planned design; historical completion is documented by the recorded tables. Running a plan does not make its new outputs part of the historical results automatically.

## CPU result reconstruction

```bash
python code/09_analyse_results.py
python code/10_make_figures.py
python -m unittest discover -s code/tests -v
```

These commands reconstruct selections and descriptive graphs from the packaged numerical records without loading a model or requiring a GPU. They never shrink the original statistical comparison families or pool execution series.

## Error maps

```bash
python code/11_make_error_maps.py --data-root /path/to/data --probability-root /path/to/case_probabilities --output-root figures/error_maps
```

Saved probabilities use `<split>/<lake>/seed_1/<method>/case_probs.npz` (a missing seed directory is also accepted). Each file contains identically named scene keys. The script recreates NDCI references from the original rasters and uses exactly the same scene and mask across the three arms. The archive contains saved qualitative outputs and, where supplied, probability arrays. Only matched scenes are rendered. Qualitative examples are not aggregate scores.

## Historical notebook cells

`notebook_records/` preserves earlier preprocessing and loss/weight-ablation cell logic as a source record with formalized descriptive text. Those cells require restored notebook globals and are not standalone entry points. The task scripts above are the portable interface. The preprocessing records are included because they document the actual earlier procedure, rather than suggesting it was introduced later.

## Verification boundary

Source-function extraction, syntax, frozen split integrity, validation selection, aggregation, statistics on synthetic pairs and chart regeneration were checked during publication. GPU training of the modular refactor was not run during publication. No new empirical results are claimed by these checks.
