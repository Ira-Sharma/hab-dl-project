# Experiment 07 — Selective discordance proof-of-concept (rgb-stats)

## Question
Can a simple discordance score identify validation groups where an image-based climate bridge should be trusted, with fallback to climatology elsewhere?

## Setup
- Target: monthly **air temperature mean** only (single-variable proof of concept, not full climate reconstruction).
- Image model used for gating: **image_private_residual_air_temp_pred** from Script 06.
- Discordance score: **image_discordance**, computed as the mean 5-nearest-neighbour distance from each validation group to the training groups.
- Strategy: sort validation groups by discordance; use image-based prediction for the lowest-discordance groups and climatology for the rest.

## Ungated validation MSE
- Climatology baseline: **5.0749**
- Full image bridge: **47.1001**
- Shared CCA bridge: **43.2955**
- Private residual bridge: **9.2663**

## Best selective result (exploratory)
- Best number of selected validation groups: **3 / 18**
- Coverage: **16.7%**
- Gated validation MSE: **4.5064**
- Improvement over climatology: **0.5685**

## Selected low-discordance groups
- okeechobee__2023_05
- okeechobee__2023_09
- okeechobee__2024_07

## Interpretation
- This is a **proof-of-concept diagnostic**, not a locked final evaluation.
- It shows that image-based predictions can be useful on a subset of low-discordance groups if we know when to trust them.
- It does **not** prove that the current bridge beats climatology globally, or that discordance-aware distillation already works.
- The result motivates the next step: learn or calibrate the gate using only training data, then test it prospectively on unseen lakes.