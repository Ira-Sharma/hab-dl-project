# Consolidated result and figure archive

The checksummed archive is split into 4 MiB pieces so each Git object remains small. Download all `results_and_figures.zip.partNNN` files and `archive_manifest.json`, preserving their names. From the check-in directory run:

```bash
python code/12_unpack_results.py
```

The command verifies every part and the reconstructed ZIP, then extracts into `artifacts/extracted/`. The archive includes all retained numerical tables, dense run histories/configurations, regenerated reporting charts, full matched sparse error-map figures, learning curves and supplied probability arrays. Raw image rasters and model/optimizer checkpoints are excluded. The 15-fold dense map montage and the sparse five-lake panels are also directly visible under `figures/presentation/`.

Data series remain separate. The original complete paired confirmation results, repeat execution, and one-seed LOLO pilot must not be pooled by selecting their best values. Statistical tables retain their recorded multiplicity and completion scope.
