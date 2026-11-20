# References for spatial losses

1. Ising, E. (1925). Beitrag zur Theorie des Ferromagnetismus. *Zeitschrift für Physik*, **31**, 253–258. https://doi.org/10.1007/BF02980577
2. Potts, R. B. (1952). Some generalized order-disorder transformations. *Proceedings of the Cambridge Philosophical Society*, **48**(1), 106–109. https://doi.org/10.1017/S0305004100027419
3. Geman, S., & Geman, D. (1984). Stochastic relaxation, Gibbs distributions, and the Bayesian restoration of images. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, **PAMI-6**(6), 721–741. https://doi.org/10.1109/TPAMI.1984.4767596
4. Rudin, L. I., Osher, S., & Fatemi, E. (1992). Nonlinear total variation based noise removal algorithms. *Physica D: Nonlinear Phenomena*, **60**(1–4), 259–268. https://doi.org/10.1016/0167-2789(92)90242-F
5. Boykov, Y. Y., & Jolly, M.-P. (2001). Interactive graph cuts for optimal boundary & region segmentation of objects in N-D images. *Proceedings of ICCV*, **1**, 105–112. https://doi.org/10.1109/ICCV.2001.937505

## Relation to this study

Ising/Potts models motivate local agreement energies. Geman and Geman connect Gibbs energies and Markov random fields to image reconstruction. H2 is implemented as normalized discrete anisotropic total variation of predicted probabilities. H3 uses a contrast-dependent coupling, following the Gaussian edge-weighting principle in Boykov and Jolly. These are adaptations of established spatial regularizers, rather than new physical laws. The neural implementation is a continuous relaxation; it does not run a discrete graph-cut solver.

## Reference-mask citation

Mishra, S., & Mishra, D. R. (2012). Normalized difference chlorophyll index: A novel model for remote estimation of chlorophyll-a concentration in turbid productive waters. *Remote Sensing of Environment*, **117**, 394–406. https://doi.org/10.1016/j.rse.2011.10.016

## Suggested slide sentence

“Our spatial losses draw inspiration from Ising/Potts interaction energies. H2 penalizes neighbouring prediction differences, while H3 weakens this interaction across spectral boundaries.”
