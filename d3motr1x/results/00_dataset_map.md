# d3motr1x / 00 â€” Data reconnaissance

**Purpose:** understand the available data before choosing experiments. This script reads files only; it does not clean, delete, relabel, retrain or download anything.

Repository: `D:\Algal Bloom`

## Dataset root: International Comprehensive Ocean-Atmosphere Data Set (ICOADS) - Climate Detection

**1 files**, 87.6 KiB total.

### Folder structure and contents

No subfolders with files detected.

### File types

| Extension | Count |
|---|---:|
| `.csv` | 1 |

### Image assets

No images present.

### CSV tables and fields

#### `International Comprehensive Ocean-Atmosphere Data Set (ICOADS) - Climate Detection\supplemental_inland_climate_2022_2024.csv`
Rows: **1,152**; columns: **14**; value statistics from first 1,152 rows.
**All columns:** `year`, `month`, `latitude`, `longitude`, `variable`, `qc_filter`, `mean`, `std_dev`, `n_obs`, `median`, `sextile_1`, `sextile_2`, `sextile_4`, `sextile_5`.

| Field | Filled | Distinct (sample) | Example values (frequency) |
|---|---:|---:|---|
| `year` | 1,152/1,152 | 3 | 2022 (384); 2023 (384); 2024 (384) |
| `month` | 1,152/1,152 | 12 | 1 (96); 2 (96); 3 (96) |
| `latitude` | 1,152/1,152 | 8 | 31.0 (144); 27.0 (144); 39.0 (144) |
| `longitude` | 1,152/1,152 | 8 | 120.0 (144); -81.0 (144); -123.0 (144) |
| `variable` | 1,152/1,152 | 4 | air_temp (288); wind_speed (288); sea_level_pressure (288) |
| `mean` | 1,152/1,152 | 1,070 | 12.17 (3); 12.0 (3); 11.68 (3) |
| `std_dev` | 1,152/1,152 | 749 | 3.36 (7); 3.93 (7); 4.89 (7) |

### NetCDF contents

No NetCDF files found under this root.

### Climate coverage and grain

#### `International Comprehensive Ocean-Atmosphere Data Set (ICOADS) - Climate Detection\supplemental_inland_climate_2022_2024.csv`
- Records: **1,152**, coordinate sites: **8**, years: **2022, 2023, 2024**
- Variables: air_temp (288), sea_level_pressure (288), total_cloudiness (288), wind_speed (288)
- Distinct site Ã— year Ã— month groups: **288**; rows per group: {4: 288}
- QC flags: {'1': 1152}
- Coordinates: (24.8, 102.7); (27.0, -81.0); (31.0, 120.0); (31.5, 117.5); (33.3, -115.8); (39.0, -123.0); (40.2, -111.8); (52.5, -97.5)
- Resolution represented by this table: **monthly summaries**, not hourly samples or image-pixel measurements.

## Dataset root: Algae bloom dataset

**8,731 files**, 875.1 MiB total.

### Folder structure and contents

| Subfolder | Files (recursive) | Size |
|---|---:|---:|
| `combined_raw_images` | 2,813 | 201.0 MiB |
| `massive_hab_satellite_dataset` | 2,813 | 452.1 MiB |
| `raw_images_682` | 684 | 5.4 MiB |
| `verified_raw_images_2022_2024` | 2,415 | 200.1 MiB |

### File types

| Extension | Count |
|---|---:|
| `.jpg` | 5,906 |
| `.png` | 2,811 |
| `.csv` | 7 |
| `.json` | 6 |
| `.zip` | 1 |

### Image assets

| Image subfolder | Count | Extensions | Dimensions (up to 8 sampled files) |
|---|---:|---|---|
| `combined_raw_images` | 2,811 | .jpg: 2811 | 343Ã—343: 8 |
| `massive_hab_satellite_dataset` | 2,811 | .png: 2811 | 343Ã—343: 8 |
| `verified_raw_images_2022_2024` | 2,413 | .jpg: 2413 | 343Ã—343: 8 |
| `raw_images_682` | 682 | .jpg: 682 | 128Ã—128: 8 |

### CSV tables and fields

#### `Algae bloom dataset\dataset_catalog.csv`
Rows: **675**; columns: **6**; value statistics from first 675 rows.
**All columns:** `Filename`, `Image_Type`, `Location`, `Date`, `CloudCover_Pct`, `Resolution`.

| Field | Filled | Distinct (sample) | Example values (frequency) |
|---|---:|---:|---|
| `Filename` | 675/675 | 675 | lake_erie_2022-09-14_17TL... (1); lake_erie_2022-09-14_17TL... (1); lake_erie_2022-09-14_17TL... (1) |
| `Image_Type` | 675/675 | 5 | true_color_rgb (135); algae_density_heatmap (135); bloom_overlay_blend (135) |
| `Location` | 675/675 | 10 | Lake Erie (USA/Canada) (120); Utah Lake (Utah, USA) (90); Lake Winnipeg (Canada) (90) |
| `Date` | 675/675 | 72 | 2024-08-12 (35); 2021-09-29 (30); 2023-09-24 (20) |
| `CloudCover_Pct` | 675/675 | 101 | 0.0 (110); 0.01 (25); 4.46 (15) |

#### `Algae bloom dataset\haedat_mapped_satellite_dataset.csv`
Rows: **5,622**; columns: **14**; value statistics from first 5,622 rows.
**All columns:** `Filename`, `Image_Type`, `Location`, `Acquisition_Date`, `Cloud_Cover_Pct`, `Resolution`, `HAEDAT_Event_ID`, `HAEDAT_Event_Name`, `HAEDAT_Country`, `HAEDAT_Distance_km`, `Causative_Species`, `Toxins_Documented`, `Syndrome_Impact`, `Water_Discoloration`.

| Field | Filled | Distinct (sample) | Example values (frequency) |
|---|---:|---:|---|
| `Filename` | 5,622/5,622 | 5,622 | baltic_2022-08-19_34VCK_2... (1); baltic_2022-08-23_34UDF_2... (1); baltic_2022-08-23_34UDG_2... (1) |
| `Image_Type` | 5,622/5,622 | 2 | true_color_rgb (2,811); algae_density_heatmap (2,811) |
| `Location` | 5,622/5,622 | 10 | Lake Erie (USA/Canada) (2,214); Clear Lake (California, U... (688); Baltic Sea (Northern Euro... (682) |
| `Acquisition_Date` | 5,622/5,622 | 440 | 2024-08-12 (112); 2024-08-25 (78); 2024-09-06 (68) |
| `Cloud_Cover_Pct` | 5,622/5,622 | 1 | 0.0 (5,622) |
| `HAEDAT_Event_ID` | 5,622/5,622 | 10 | 7759 (2,214); 7771 (688); 792 (682) |
| `HAEDAT_Event_Name` | 5,622/5,622 | 10 | US-05-030 (2,214); US-11-040 (688); SE-94-005 (682) |
| `Causative_Species` | 5,622/5,622 | 3 | Microcystis spp. (4,506); Peridiniella catenata (682); Cyanobacteria / Microcyst... (434) |
| `Toxins_Documented` | 5,622/5,622 | 2 | None documented (5,188); Phycotoxins (434) |

#### `Algae bloom dataset\haedat_raw.csv`
Rows: **14,111**; columns: **85**; value statistics from first 14,111 rows.
**All columns:** `Event ID`, `Event Name`, `Year`, `Country`, `Region`, `Status`, `Submitter`, `Created At`, `Updated At`, `Event Date`, `Start Date`, `End Date`, `Date Comments`, `Quarantine Start`, `Quarantine End`, `Additional Date Info`, `Latitude`, `Longitude`, `Location Description`, `Original Grid Code`, `Monitoring Grids`, `Additional Location Info`, `Monitoring Programme?`, `Programme Name`, `Occurred Before?`, `Occurred Before Details`, `Water Discoloration`, `High Phytoplankton`, `Seafood Toxin`, `Mass Mortality`, `Foam/Mucilage`, `Freshwater`, `Other Effect`, `Other Effect Details`, `Humans Affected`, `Natural Fish Affected`, `Aquaculture Fish Affected`, `Shellfish Affected`, `Birds Affected`, `Marine Mammals Affected`, `Plankton Affected`, `Benthic Life Affected`, `Seaweed Affected`, `Other Terrestrial Affected`, `Impact Comments`, `Terrestrial Comments`, `Toxin Detected?`, `Toxicity Range`, `Unexplained Toxicity`, `Toxicity Comments`, `Transvectors`, `Causative Species`, `Causative Species Details`, `Associated Species`, `Associated Species Details`, `Syndromes`, `Toxins Found`, `Assay Species Tested`, `Assay Toxins`, `Assay Concentrations`, `Assay Methods`, `Chlorophyll Analysis`, `Additional Algae Info`, `Weather Conditions`, `Wind Direction`, `Wind Velocity`, `Water Temp`, `Salinity`, `Oxygen Content`, `Oxygen Saturation`, `Turbidity`, `Secchi Disc`, `Current Velocity`, `Advected?`, `In Situ?`, `Advected Info`, `Stratification Info`, `Nutrients`, `Additional Env Info`, `Additional Harmful Effect Info`, `Additional Bloom Info`, `Management Decision`, `Economic Losses`, `References`, `Contacts`.

| Field | Filled | Distinct (sample) | Example values (frequency) |
|---|---:|---:|---|
| `Event ID` | 14,111/14,111 | 14,111 | 14809 (1); 14816 (1); 14827 (1) |
| `Event Name` | 14,111/14,111 | 14,111 | NO-26-002 (1); NO-26-009 (1); NO-26-016 (1) |
| `Year` | 14,111/14,111 | 82 | 2000 (699); 2009 (658); 2020 (608) |
| `Updated At` | 3,198/14,111 | 484 | 2019-12-03 (179); 2019-12-15 (88); 2013-09-25 (79) |
| `Event Date` | 7,767/14,111 | 4,655 | 2020-11-27 (38); 2020-12-14 (26); 2021-02-26 (23) |
| `Start Date` | 3,862/14,111 | 2,549 | 1995-01-01 (14); 2023-06-19 (13); 2024-03-18 (11) |
| `End Date` | 3,409/14,111 | 2,381 | 2005-12-31 (14); 2022-10-03 (11); 2002-12-18 (9) |
| `Date Comments` | 1,969/14,111 | 1,627 | http://www.intecmar.gal/ (50); Dates are approximate (20); Initial and final dates a... (10) |
| `Additional Date Info` | 1,974/14,111 | 1,632 | http://www.intecmar.gal/ (50); Dates are approximate (20); Initial and final dates a... (10) |
| `Latitude` | 14,054/14,111 | 1,879 | -16.994 (1,574); -9.276 (801); -17.178 (733) |
| `Longitude` | 14,054/14,111 | 1,904 | -142.251 (1,574); -139.746 (801); -150.244 (733) |
| `Location Description` | 13,418/14,111 | 4,609 | TAHITI Island (260); MANGAREVA Island (240); FAKARAVA Island (226) |
| `Additional Location Info` | 2,599/14,111 | 1,878 | http://www.intecmar.gal/ (45); ICES Fishing Area: VII b (45); Coastal lagoon (41) |
| `Seafood Toxin` | 14,111/14,111 | 2 | Yes (10,355); No (3,756) |
| `Toxin Detected?` | 14,111/14,111 | 2 | No (7,700); Yes (6,411) |
| `Causative Species` | 7,868/14,111 | 914 | Pyrodinium bahamense (806); Dinophysis acuminata (621); Dinophysis spp. (548) |
| `Causative Species Details` | 7,868/14,111 | 4,213 | Pyrodinium bahamense (753); Dinophysis spp. (434); Microcystis spp. (383) |
| `Associated Species` | 952/14,111 | 404 | Cylindrospermopsis racibo... (117); Dinophysis acuminata (43); Dinophysis acuta (36) |
| `Associated Species Details` | 952/14,111 | 708 | Cylindrospermopsis racibo... (117); Aphanizomenon flos-aquae (21); Alexandrium spp. (14) |
| `Toxins Found` | 0/14,111 | 0 | â€” |
| `Assay Species Tested` | 3,459/14,111 | 890 | Mytilus edulis (681); Mytilus galloprovincialis (211); Donax trunculus (144) |
| `Assay Toxins` | 2,253/14,111 | 101 | STX eq (555); Saxitoxin (533); Okadaic acid (297) |
| `Chlorophyll Analysis` | 1/14,111 | 1 | 8.42 (1) |
| `Wind Direction` | 112/14,111 | 15 | NE (26); SW (21); N (11) |
| `Wind Velocity` | 124/14,111 | 101 | 3 (4); calm (3); 27 (3) |
| `Water Temp` | 665/14,111 | 405 | 18 (18); 17 (16); 16 (15) |

#### `Algae bloom dataset\combined_raw_images\raw_dataset_catalog.csv`
Rows: **2,811**; columns: **3**; value statistics from first 2,811 rows.
**All columns:** `Filename`, `Resolution`, `Source_Folder`.

| Field | Filled | Distinct (sample) | Example values (frequency) |
|---|---:|---:|---|
| `Filename` | 2,811/2,811 | 2,811 | lake_erie_2021-09-29_16TG... (1); lake_okeechobee_2024-07-0... (1); lake_erie_2021-09-29_16TG... (1) |

#### `Algae bloom dataset\massive_hab_satellite_dataset\dataset_catalog.csv`
Rows: **2,811**; columns: **12**; value statistics from first 2,811 rows.
**All columns:** `Filename`, `Source_Raw_Image`, `Image_Type`, `Location`, `Acquisition_Date`, `Year`, `Month`, `Resolution`, `HAEDAT_Event_ID`, `HAEDAT_Event_Name`, `Causative_Species`, `Syndrome_Impact`.

| Field | Filled | Distinct (sample) | Example values (frequency) |
|---|---:|---:|---|
| `Filename` | 2,811/2,811 | 2,811 | baltic_sea_2024-08-13_34V... (1); lake_erie_2021-09-29_16TG... (1); clear_lake_2024-10-08_10S... (1) |
| `Source_Raw_Image` | 2,811/2,811 | 2,811 | baltic_sea_2024-08-13_34V... (1); lake_erie_2021-09-29_16TG... (1); clear_lake_2024-10-08_10S... (1) |
| `Image_Type` | 2,811/2,811 | 1 | algae_density_heatmap (2,811) |
| `Location` | 2,811/2,811 | 10 | Lake Erie (USA/Canada) (1,107); Clear Lake (California, U... (344); Baltic Sea (Northern Euro... (341) |
| `Acquisition_Date` | 2,811/2,811 | 440 | 2024-08-12 (56); 2024-08-25 (39); 2024-08-30 (34) |
| `Year` | 2,811/2,811 | 4 | 2024 (1,057); 2023 (925); 2022 (808) |
| `Month` | 2,811/2,811 | 8 | 9 (746); 8 (631); 10 (530) |
| `HAEDAT_Event_ID` | 2,811/2,811 | 9 | 7759 (1,107); REGIONAL_HAB (500); 7771 (344) |
| `HAEDAT_Event_Name` | 2,811/2,811 | 10 | US-05-030 (1,107); US-11-040 (344); SE-94-005 (341) |
| `Causative_Species` | 2,811/2,811 | 5 | Microcystis spp. (1,925); Nodularia spumigena / Per... (341); Microcystis / Dinoflagell... (300) |

#### `Algae bloom dataset\raw_images_682\raw_images_682_catalog.csv`
Rows: **682**; columns: **6**; value statistics from first 682 rows.
**All columns:** `Filename`, `Image_Type`, `Location`, `Date`, `CloudCover_Pct`, `Resolution`.

| Field | Filled | Distinct (sample) | Example values (frequency) |
|---|---:|---:|---|
| `Filename` | 682/682 | 682 | lake_erie_2022-09-14_17TL... (1); lake_erie_2022-09-14_17TL... (1); lake_erie_2022-09-14_17TL... (1) |
| `Image_Type` | 682/682 | 2 | patch_rgb (639); true_color_rgb (43) |
| `Location` | 682/682 | 7 | Lake Erie (USA/Canada) (185); Lake Taihu (China) (105); Lake Okeechobee (Florida,... (100) |
| `Date` | 682/682 | 30 | 2021-09-29 (51); 2024-08-12 (44); 2023-09-24 (34) |
| `CloudCover_Pct` | 682/682 | 37 | 0.0 (85); 0.01 (34); 4.46 (34) |

#### `Algae bloom dataset\verified_raw_images_2022_2024\verified_dataset_catalog.csv`
Rows: **2,413**; columns: **11**; value statistics from first 2,413 rows.
**All columns:** `Filename`, `Location`, `Acquisition_Date`, `Year`, `Month`, `Cloud_Cover_Pct`, `HAEDAT_Event_ID`, `HAEDAT_Event_Name`, `Causative_Species`, `Syndrome_Impact`, `Image_URL`.

| Field | Filled | Distinct (sample) | Example values (frequency) |
|---|---:|---:|---|
| `Filename` | 2,413/2,413 | 2,413 | lake_2023-05-06_47RRH_202... (1); lake_2023-05-21_47RRH_202... (1); lake_2023-05-19_47RRH_202... (1) |
| `Location` | 2,413/2,413 | 12 | Salton Sea (California, U... (300); Clear Lake (California, U... (292); Lake Erie (USA/Canada) (290) |
| `Acquisition_Date` | 2,413/2,413 | 438 | 2024-09-06 (34); 2023-09-01 (27); 2024-10-11 (24) |
| `Year` | 2,413/2,413 | 3 | 2024 (853); 2022 (795); 2023 (765) |
| `Month` | 2,413/2,413 | 8 | 09 (645); 10 (478); 08 (453) |
| `Cloud_Cover_Pct` | 2,413/2,413 | 1,096 | 0.0 (312); 0.01 (94); 0.02 (49) |
| `HAEDAT_Event_ID` | 2,413/2,413 | 9 | REGIONAL_HAB (763); 7756 (300); 7771 (292) |
| `HAEDAT_Event_Name` | 2,413/2,413 | 12 | US-05-015 (300); US-11-040 (292); US-05-030 (290) |
| `Causative_Species` | 2,413/2,413 | 7 | Microcystis spp. (1,219); Microcystis / Dinoflagell... (300); Nodularia spumigena / Per... (262) |
| `Image_URL` | 2,413/2,413 | 2,413 | https://sentinel-cogs.s3.... (1); https://sentinel-cogs.s3.... (1); https://sentinel-cogs.s3.... (1) |

### NetCDF contents

No NetCDF files found under this root.

### Direct RGBâ€“heatmap correspondence

- Raw files in `combined_raw_images`: **2,811**
- Heatmaps in `massive_hab_satellite_dataset`: **2,811**
- Filename-matched pairs: **2,811**
- Unmatched raw stems: **0**
- Unmatched heatmap stems: **0**
- This is structural pairing, not proof of identical pixel alignment or independent labels.

## Data-to-model planning notes

- **Visual inputs:** image files and their source metadata; image dimensions, provenance and image pairing recorded above.
- **Environmental inputs:** climate CSV variables, their locations, timestamps and summary-statistic levels.
- **Potential targets:** catalog columns and HAEDAT fields are inventoried; whether they qualify as independently observed targets will be decided separately.
- **Alignment requirement:** inspect which image timestamps and lake locations can be matched to climate data without extrapolation.
- **Next step:** use this map to decide which actual arrays are available for image-only, multimodal and reconstruction experiments.

