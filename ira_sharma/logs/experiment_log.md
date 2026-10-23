# Ira Sharma — experiment log

## 2026-10-23 — Repository data audit

**Question:** What checked-in data can support the shared HAB project and my physics-guided spatial-structure contribution?

**Completed**
- Reviewed the repository structure and Maan's reconnaissance/alignment scripts, reports, issue file, and log.
- Traced RGB-to-heatmap generation, HAEDAT mapping, and climate feature generation to source code.
- Recorded label provenance, metadata conflict, climate coverage, and target-leakage limitations in `reports/data_understanding_01.md`.

**Current conclusion**
- The repository's RGB heatmaps are derived from the same RGB input, and HAEDAT is regional/historical metadata; neither is independent pixel-level HAB ground truth.
- Climate provenance/model selection and a pressure-variable name need correction before treating the table as ERA5.
- The SIT-FUSE MODIS pilot is separate and currently offers a more suitable spatial-mask test bed.

**Next**
1. Reconcile scene identity/location/date conflicts.
2. Locate independent labels or define a defensible weak-label task.
3. Freeze grouped site/date splits before training.
4. Then run a focused baseline and spatial-prior ablation.

No raw files were changed and no model was trained in this audit.
