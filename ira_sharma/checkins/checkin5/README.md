# Check-in 5 — controls, loss and λ ablations, many seeds

What was presented at Check-in 5 (archived as it was then). The code, the result tables and a runnable notebook that
covers this check-in and the final results are in [`../../full_progress/`](../../full_progress/).

| File | What it is |
|---|---|
| `BloomWatch_Checkin5_slides.pptx` | The Check-in 5 slides. |
| `CHECKIN5_RESULTS.md` | The detailed written report of Check-in 5, with every table and p-value. |
| `BloomWatch_Checkin5.ipynb` | The Check-in 5 notebook with saved outputs (it was run from the full results bundle, which is not stored here; `full_progress/` has the compact, runnable version). |

**Questions answered at Check-in 5**

| Question | Answer |
|---|---|
| Do the input bands leak the label? | No: the six inputs explain 61–84 % of NDCI; the label bands B4 + B5 explain 91–99 %. |
| Does the model learn from the labels? | Yes: 0.77–0.78 macro-F1 with labels, at most 0.49 without. |
| 32×32 or 64×64 training crops? | 32×32 in every setting tested. |
| Which base loss? | BCE+Dice for per-lake and yearwise; BCE for leave-one-lake-out. |
| Do H2/H3 help with all labels? | No significant change in any split. |
| Do H2/H3 help with 0.1 % labels? | Yearwise: H2 +1.7 [+0.3, +3.1] pp, H3 +1.5 [+0.1, +2.8] pp macro-F1. |
