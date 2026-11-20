# Results and interpretation

## Dense loss-family selection

Selection uses validation macro-F1. Scores are equal-weight five-lake means.

| Split | Arm | Base loss | Validation F1 | Test F1 | Test IoU |
|---|---|---|---:|---:|---:|
| Per-lake | Baseline | BCE+Dice | 0.8088 | 0.8238 | 0.6306 |
| Per-lake | H2 | BCE+Dice | 0.8150 | 0.8221 | 0.6386 |
| Per-lake | H3 | BCE+Dice | 0.8100 | 0.8248 | 0.6369 |
| Yearwise | Baseline | BCE+Dice | 0.7583 | 0.8132 | 0.5912 |
| Yearwise | H2 | BCE+Dice | 0.7700 | 0.8104 | 0.5774 |
| Yearwise | H3 | BCE+Dice | 0.7689 | 0.8118 | 0.5812 |
| LOLO | Baseline | BCE | 0.8424 | 0.6983 | 0.4712 |
| LOLO | H2 | BCE | 0.8494 | 0.7064 | 0.4833 |
| LOLO | H3 | BCE | 0.8488 | 0.6791 | 0.4187 |

## Dense weight selection

| Split | Arm | Chosen lambda | Validation F1 | Test F1 | Test IoU |
|---|---|---:|---:|---:|---:|
| Per-lake | H2 | 0.3 | 0.8223 | 0.8113 | 0.6423 |
| Per-lake | H3 | 0.1 | 0.8154 | 0.8281 | 0.6314 |
| Yearwise | H2 | 0.3 | 0.7751 | 0.8155 | 0.5878 |
| Yearwise | H3 | 0.3 | 0.7721 | 0.8009 | 0.5676 |
| LOLO | H2 | 0.1 | 0.8512 | 0.7360 | 0.4880 |
| LOLO | H3 | 3 | 0.8501 | 0.7277 | 0.4913 |

## Sparse confirmation and pilot

| Protocol | Baseline F1 | H2 F1 | H3 F1 | H2 change (pp) | H3 change (pp) |
|---|---:|---:|---:|---:|---:|
| Per-lake, 8 seeds | 0.7820 | 0.8049 | 0.8006 | +2.30 | +1.87 |
| Yearwise, 8 seeds | 0.7531 | 0.7805 | 0.7728 | +2.74 | +1.97 |
| LOLO pilot, 1 seed | 0.6985 | 0.6790 | 0.7018 | -1.95 | +0.33 |

The table uses the complete confirmation series for per-lake/yearwise and the balanced repeat-execution LOLO seed1 pilot. It does not mix individual best-performing arms across executions. Full matched repeat results are retained separately in `results/repeat_execution/`.

## Repeat-execution sensitivity

For H2, the per-lake mean gain is approximately +2.30 pp in confirmation and −0.10 pp in repeat execution; the yearwise gain is approximately +2.74 pp and +1.67 pp, respectively. Dianchi H2 gains remain positive in both executions: approximately +5.48/+3.76 pp per-lake and +8.72/+10.26 pp yearwise. These are descriptive results, not new lake-specific confirmatory tests.

Same-seed GPU executions may differ numerically; occasional collapsed runs materially affect averages. Such runs remain included in the primary summaries. The same eight seed values used twice represent sixteen executions, not sixteen unique initialization seeds.

## Statistical interpretation

The original sparse per-lake H2 pair-level test was positive under its recorded correction, but aggregate repeat-execution and seed-block sensitivities limit a robust global claim. Yearwise positive means alone do not establish significance under the recorded correction. Dense training-budget tests do not establish a uniform corrected advantage. Sparse LOLO is exploratory. The complete recorded test tables and preregistration/selection records are preserved so that these distinctions can be checked.

## Practical conclusion

Spatial regularization is a plausible aid under scarce supervision, with the clearest repeated H2 pattern in Dianchi. There is no demonstrated universal H2/H3 improvement, no field-measurement evaluation and no completed zero-label unsupervised experiment.
