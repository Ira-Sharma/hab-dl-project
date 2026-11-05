# Experiment 12 — Latent augmentation and curriculum

- Task: air temperature, not HAB.
- Six leave-one-training-lake-out folds; official validation/test untouched.
- One sample per independent lake-month; fold-fitted image PCA latent Z.
- Conditional GAN is trained only on outer-fold training groups; synthetic temperatures are conditioning values, not independently verified labels.
- Model settings are fixed before scoring outer folds; no tuning using held-out predictions.
- Curriculum ranks training groups by in-sample ridge residual; interpret this as a heuristic, not validated difficulty.
- Very small N: GAN may memorize, collapse, or distort the latent-target relationship.
- This benchmark does not implement the future image+climate teacher/student distillation model.

| Model | Pooled MSE (°C²) | Equal-lake MSE (°C²) | Lakes improved vs ridge |
|---|---:|---:|---:|
| mean | 50.9651 | 71.8683 | 4/6 |
| ridge | 55.6083 | 74.9946 | 0/6 |
| residual | 131.6169 | 130.3197 | 2/6 |
| gaussian | 113.6872 | 114.7056 | 2/6 |
| gan | 145.8148 | 138.8859 | 1/6 |
| gan_curriculum | 102.3233 | 102.1884 | 2/6 |

## Methodological references
- Li et al., ICCV 2021: A Simple Feature Augmentation for Domain Generalization.
- Zhou et al., ICLR 2021: Domain Generalization with MixStyle.
- Bengio et al., ICML 2009: Curriculum Learning.
- Lopez-Paz et al., ICLR 2016: Unifying Distillation and Privileged Information (future extension).
