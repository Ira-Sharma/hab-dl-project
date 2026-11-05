# Experiment 11 — Privileged climate teacher, image-only student

- Encoder: resnet18
- Task: monthly mean air temperature; NO HAB labels.
- Teacher: image + wind/pressure/cloud descriptors (temperature-related predictors removed).
- Student: image only; no climate inputs at inference.
- Outer CV: held-out lake, training split only. 71 independent lake-months / six lakes.
- Teacher pseudo-targets: inner held-out-lake predictions on the training fold.
- Reliability gate: exponential weights from absolute inner-OOF teacher errors, learned using training targets only.
- Each model optimized with identical student architecture, initialization, epochs, and supervised objective.
- Scores are pooled across lake-months, not equal-weighted over lakes.

|Model|MSE (°C²)|RMSE (°C)|
|---|---:|---:|
|mean|50.9651|7.1390|
|image_only|88.8685|9.4270|
|distilled|153.0935|12.3731|
|gated|123.3069|11.1044|

- Gated versus image-only change: -38.75% (positive means lower MSE).
- Distillation success is NOT assumed. All three students use the same image representation.
- Teacher climate measurements may themselves be correlated; no causal claims follow.
- This tests temperature prediction, not bloom prediction, and does not validate a GAN or curriculum.
- Teacher only sees privileged climate at TRAINING; distillation on train samples uses inner out-of-lake teacher predictions.

- Figures: `D:\Algal Bloom\d3motr1x\results\plots`
