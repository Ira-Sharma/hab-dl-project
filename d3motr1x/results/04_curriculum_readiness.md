# d3motr1x / 04 — Group-respecting curriculum prototype

- Fully aligned images: **1,709**
- Train: **1,191** images, **71** lake-month groups, **6** lakes
- Validation: **174** images, **1** held-out lakes
- Test: **344** images, **1** held-out lakes
- Stage A/B/C: first, second and final approximate thirds of **training lake-month groups within each lake**, sorted by reported median cloud cover.
- **No models trained**. This is a difficulty-proxy and coverage diagnostic, not evidence of curriculum improvement.
- No image/scene from validation or test enters the training schedule.
- Reported cloud percentage is scene metadata, not a measured pixelwise cloud mask or biological difficulty.

## Stage counts (training)

| Stage | Images | Independent lake-months | Median reported cloud (%) |
|---|---:|---:|---:|
| 1 | 473 | 26 | 0.46 |
| 2 | 394 | 23 | 3.20 |
| 3 | 324 | 22 | 8.96 |

## Necessary controlled training comparisons
1. Random-order baseline with identical examples, epochs and augmentation.
2. Easy-to-hard curriculum; hard-to-easy reverse-order control.
3. Shared/private/discordant modality schedule ONLY after a task with credible labels exists.
4. Compare unseen-lake performance and failure cases with independent reference targets.
