# Contractive image reconstruction

This project tests contractive patch networks for recovering a clean image from

\[
y = Ax + n,
\]

where `A` is a known blur and `n` is Gaussian noise. The main blur is a
normalized 25×25 Gaussian kernel (σ = 1.6 pixels, circular boundaries), with
noise σ = 0.04 on images scaled to `[0, 1]`.

## What is implemented

There are two separate methods:

1. **Paper-style PnP-FBS:** train a 64×64 patch denoiser using clean patches
   and noisy versions of those patches. At test time, use overlapping patches
   to denoise the image inside an iterative reconstruction that uses `A`.
2. **Fixed-blur patch reconstructor:** train on pairs `yₚ = A₆₄xₚ + nₚ`,
   using the same Gaussian blur as at test time. At full-image inference,
   reconstruct overlapping patches and blend them together.

These are different training procedures; their scores should not be conflated.

## Results

On six BSD500 test crops with the same blur, noise, and observations for every
method:

| Method | PSNR (dB) | SSIM |
|---|---:|---:|
| USRNet pretrained | 26.06 | 0.7059 |
| Fixed-blur patch reconstructor (ours) | 23.27 | 0.5571 |
| Project PnP-FBS | 22.14 | 0.4701 |
| DSDNet+ pretrained | 21.26 | 0.5158 |
| Backprojection | 19.39 | 0.3775 |

This is a six-crop comparison, not a full benchmark. The pretrained methods
use their released weights and training data.

For six full BSD500 images, the fixed-blur patch reconstructor averages
21.74 dB / 0.5548 SSIM; the degraded inputs average 18.10 dB / 0.3150. This
patch-based full-image result has visible grid artifacts and no matched
full-image pretrained baseline. Separately, paper-style PnP-FBS reaches
20.43 dB / 0.4851 SSIM on one full test image, from 17.29 dB / 0.3130 input.

## Run

```powershell
python -m pip install -r requirements.txt
python prepare_bsds500.py
python select_denoiser_initialization.py
python run_paper_image_denoiser.py
```

The matched fixed-blur training and evaluation scripts are
`train_gaussian_matched_inverse.py` and
`reconstruct_full_images_matched_patchwise.py`. Existing checkpoints and
metric files are in `outputs/`.

## Main files

- `professor-presentation-implementation-results.pptx` — concise slides on
  the implementation and results.
- `inverse-problem-report.pdf` — formal report; the editable source is
  `inverse-problem-report.tex`.
- `outputs/paper_gaussian25_sigma1p6/` — paper-style PnP-FBS outputs and the
  matched crop comparison.
- `outputs/matched_A_supervised_gaussian25/` — fixed-blur training record and
  full-image reconstructions.
