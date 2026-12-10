# A-matched contractive patch inverse experiment

This is the fixed-operator adaptation, kept separate from the paper-faithful
AWGN patch denoiser + PnP-FBS run.

## Setup

- Operator: normalized 25×25 Gaussian PSF, σ=1.6, circular boundary.
- Noise: AWGN σ=0.04 on intensities in [0,1].
- Training pairs: clean 64×64 BSD500 train patches and measurements
  `y = A₆₄ x + n`; the network receives `(A₆₄ᵀ y, y)` and minimizes clean-patch
  reconstruction MSE.
- Model: 10 learned contractive layers. Each layer applies an A-based data
  gradient step, positive wavelet soft thresholds, and a spectrally normalized
  convolution with outer scaling set by the gradient-step Lipschitz bound.
- Training: 50 epochs total, 512 patches/epoch, batch size 4, Adam 1e-4. The
  first six epochs were saved and the run resumed from that model checkpoint;
  Adam state was reset on resume. See `training_history.json` for elapsed times.
- Crop comparison: the same six held-out 64×64 BSD500 crops, exact measurements,
  and noise draws as the USRNet/DSDNet+ comparison in the neighboring paper
  experiment folder.
- Full-image inference: overlapping 64×64 patches, stride 16, periodic wrap,
  Tukey-window overlap-add. This supplementary result has a local-patch boundary
  approximation and must be interpreted separately from the exact crop test.

## Results

The 50-epoch CPU run took 54.5 minutes of training. On the exact six-crop
observations used by the released-model comparison, this model scored **23.27
dB PSNR / 0.5571 SSIM**. USRNet scored 26.06 / 0.7059; DSDNet+ scored 21.26 /
0.5158; the paper-style project PnP-FBS model scored 22.14 / 0.4701; and
backprojection scored 19.39 / 0.3775. This is a six-crop pilot, not a broad
benchmark.

On six full-resolution BSD500 test images, stride-16 patch inference scored a
mean **21.74 dB / 0.5548 SSIM**, compared with 18.10 / 0.3150 for the degraded
input and 18.83 / 0.4598 for backprojection. The montage shows visible patch-grid
artifacts. These full-image metrics have no matched full-image SOTA baseline.

## Files

- `checkpoint.pth`, `training_history.json`: learned weights and epoch log.
- `metrics.json`, `reconstructions.npy`: same-observation six-crop comparison.
- `full_image_metrics.json`, `full_image_metrics.csv`, `full_image_outputs/`:
  full-image overlap-add evaluation.
- `README.md`: this experiment protocol and caveats.
