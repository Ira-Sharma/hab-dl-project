# BloomWatch: Harmful Algal Blooms Deep Learning Project (`had-dl-project`)
Team members: Maan Kumawat

Harmful algal blooms (HABs) are difficult to monitor across diverse lakes and coastal waters because satellite observations are incomplete, labels are sparse or uncertain, and models often fail to transfer across unseen locations.

**Core Research Question:**
*Can multimodal deep-learning models produce reliable, uncertainty-aware maps of bloom-like surface patterns across diverse waterbodies from incomplete satellite, spectral, and environmental observations, while generalizing to unseen locations?*

We investigate this through:
1. **Diffusion and Uncertainty Estimation** for representing plausible bloom distribution maps.
2. **Curriculum Learning & Progressive Evidence** for integrating observations of differing confidence.
3. **Physics-Guided Spatial Structure & Robustness** via edge-aware Potts/Ising spatial regularization, multimodal physical consistency losses, and physically constrained adversarial perturbations.

---

## Repository Structure & Assets

- `PROJECT_MASTER_DOCUMENTATION.txt`: Exhaustive technical master documentation covering the entire project scope, biology, dataset audits, 9 reviewed literature papers, experimental formulations (Ising/Potts, adversarial bounds), and architecture specs.
- `DL Project Papers.xlsx`: Catalog of 9 foundational research papers reviewed with citations, findings, and identified research gaps.
- `Harmful Algal Blooms Info Doc.docx`: Project concept, human-facing motivation, pilot report findings, and research directions.
- `Algae bloom dataset/`:
  - `combined_raw_images/`: 2,811 unique, non-blank Sentinel-2 Level-2A optical satellite images (2022–2024).
  - `massive_hab_satellite_dataset/`: 2,811 paired Normalized Green Excess Index / Turbo colormapped heatmaps.
  - `haedat_mapped_satellite_dataset.csv` & `.json`: Geodesic cross-match between all 5,622 satellite assets and IOC-UNESCO HAEDAT historical bloom records within 250 km.
  - `haedat_raw.csv`: Ground-truth global harmful algal event records from IOC-UNESCO.
  - `dataset_catalog.csv` & `dataset_manifest.json`: Metadata inventory.
- `International Comprehensive Ocean-Atmosphere Data Set (ICOADS) - Climate Detection/`:
  - `supplemental_inland_climate_2022_2024.csv`: 1,152 monthly aggregated records across 8 inland freshwater lakes (36 months × 4 climate variables) derived from ERA5 reanalysis matching the exact statistical structure of ICOADS.
  - *(Note: Raw multi-gigabyte marine ICOADS netCDF/CSV archives are excluded from Git tracking).*
- `biological_insitu_measurements.csv`: 19,980 verified in-situ empirical biological and cyanotoxin laboratory measurements (2020–2024) queried directly from the USGS / EPA Water Quality Portal (WQP) across Lake Erie, Clear Lake, Green Bay, Utah Lake, and Lake Okeechobee. Contains microcystin (µg/L), phycocyanin (cells/mL & µg/L), chlorophyll-a (µg/L), saxitoxin, cylindrospermopsin, and nitrogen/phosphorus nutrient ratios from state and tribal environmental agencies.
- `scripts/`:
  - `extract_multispectral_bands.py`: Cloud-optimized extraction of Sentinel-2 L2A 10-band spectral tensors (`B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12, SCL`) and calculation of NDCI, NDVI, and FAI indices directly via Microsoft Planetary Computer STAC.
  - `audit_dataset_legitimacy.py`: Automated 4-pillar empirical legitimacy audit verifying zero fake, synthetic, or corrupted data across satellite imagery, climate reanalysis, in-situ water assays, and HAEDAT taxonomy.

---

## Dataset Quick Stats

| Hotspot Location | Satellite Image Pairs (Raw + Heatmap) | Climate Data Modality |
| :--- | :---: | :--- |
| **Lake Erie (USA/Canada)** | 1,107 pairs | Marine In-Situ Buoys (ICOADS) |
| **Clear Lake (California, USA)** | 344 pairs | Supplemental ERA5 (144 rows, 36 mo) |
| **Baltic Sea (Northern Europe)** | 341 pairs | Marine In-Situ Buoys (ICOADS) |
| **Salton Sea (California, USA)** | 300 pairs | Supplemental ERA5 (144 rows, 36 mo) |
| **Green Bay (Wisconsin, USA)** | 283 pairs | Marine In-Situ Buoys (ICOADS) |
| **Utah Lake (Utah, USA)** | 217 pairs | Supplemental ERA5 (144 rows, 36 mo) |
| **Lake Taihu (Jiangsu, China)** | 91 pairs | Supplemental ERA5 (144 rows, 36 mo) |
| **Lake Chaohu (Anhui, China)** | 52 pairs | Supplemental ERA5 (144 rows, 36 mo) |
| **Lake Dianchi (Yunnan, China)** | 48 pairs | Supplemental ERA5 (144 rows, 36 mo) |
| **Lake Okeechobee (Florida, USA)** | 28 pairs | Supplemental ERA5 (144 rows, 36 mo) |
| **TOTAL** | **2,811 Pairs (5,622 Images)** | **100% Climate Synchronized.** |
