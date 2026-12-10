# Outputs

`paper_gaussian25_sigma1p6/` contains the paper-style AWGN patch denoiser + PnP-FBS experiment: checkpoint, training history, full-image clean/dirty/backprojection/reconstruction PNGs, fixed-point iteration changes, PSNR/SSIM, and matched comparison inputs/results.

`matched_A_supervised_gaussian25/` contains the separate A-conditioned patch inverse experiment. It trains on 64x64 pairs generated with the exact normalized 25x25 Gaussian PSF (sigma=1.6, circular boundary) and AWGN sigma=0.04 used in the USRNet/DSDNet+ comparison. The 50-epoch run is complete. On the matched six crops it reaches 23.2746 dB PSNR / 0.5571 SSIM. On six full-resolution images with stride-16 Tukey overlap-add it reaches 21.7414 dB / 0.5548; this separate full-image result has visible patch-grid artifacts and no matched SOTA full-image baseline. `checkpoint.pth`, `training_history.json`, both metrics JSON/CSV files, reconstruction arrays, and `full_image_outputs/` contain the full record. Do not mix these metrics with the paper-style PnP-FBS scores: the A-conditioned model is a fixed-operator adaptation.

The earlier sparse-kernel runs are archived under `legacy_sparse_experiments/`. Their scores use different operators and must not be ranked against the Gaussian-blur results.


The `paper_gaussian25_sigma1p6/deliverables/` folder contains the formal report (PDF and editable LaTeX), the professor presentation, and the full-image clean/dirty/restored comparison figure. `paper_gaussian25_sigma1p6/comparison/` contains matched USRNet, DSDNet+, local PnP-FBS, and backprojection results. DiffPIR diagnostics are retained separately and excluded from the valid comparison because their reconstruction was visibly noise-like.
