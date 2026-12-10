# Matched Gaussian-blur comparison

Reported methods use the same six held-out BSD500 crops, normalized 25x25 Gaussian PSF (sigma=1.6), circular boundaries, noise sigma=0.04, and identical noise draws. USRNet and DSDNet+ use their released non-blind deblurring paths; their pretrained weights are unchanged and use different priors/training data. The optional A-conditioned patch inverse is trained on Ax+n with this same operator and is evaluated on the exact saved observations. This is a small project-specific comparison, not a paper benchmark or an equal-data SOTA ranking.

The DiffPIR attempt used the exact operator mapping but produced visibly noise-like output; its metrics are retained as a diagnostic and excluded from the summary until that inference path is independently verified.

See `summary.csv`, `summary.json`, and per-method metric files. Operator mapping errors are recorded for pretrained methods.
