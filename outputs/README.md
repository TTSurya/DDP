# Results folders

- `paper_gaussian25_sigma1p6/` — paper-style AWGN patch denoiser used inside
  PnP-FBS, plus the six-crop comparison outputs. Its image-denoiser
  reconstruction scores 20.43 dB / 0.4851 SSIM on one full test image.
- `matched_A_supervised_gaussian25/` — separate patch model trained and tested
  with the same fixed Gaussian blur. It scores 23.27 dB / 0.5571 SSIM on six
  matched crops and 21.74 dB / 0.5548 SSIM averaged over six full images.
- `legacy_sparse_experiments/` — earlier results with a different blur. These
  are archived and should not be compared with the Gaussian-blur scores.

The main project README summarizes the setup and comparison. Per-image scores,
checkpoints, training history, and image outputs are kept beside each result.
