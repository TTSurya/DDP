# Contractive patch denoiser for known-operator restoration

This project studies the inverse problem

\[
y = Ax + n,
\]

where `x` is a clean image, `A` is a known blur operator, and `n` is additive Gaussian noise. The primary experiment follows the image-denoiser and plug-and-play strategy in the supplied `denoisers2.pdf`: train a patch denoiser on noisy clean patches, apply it to every overlapping patch in a full image, average the patch outputs, and use that image denoiser inside plug-and-play forward-backward splitting (PnP-FBS).

## Main experiment

This repository now has two distinct experiments. The first below is the
paper-faithful AWGN-denoiser + PnP-FBS implementation. The **A-matched patch
inverse experiment** later in this README is the requested fixed-operator
adaptation and is the one intended for direct same-A model comparison. Keep
their training protocols and metrics separate.

- **Operator:** normalized 25×25 Gaussian blur, standard deviation 1.6 pixels, periodic (circular) boundary. This is the deblurring operator specified in the supplied paper.
- **Noise:** independent AWGN with standard deviation `0.04` on intensities in `[0,1]`.
- **Patch model:** 30 learned FBS steps with fixed orthogonal wavelet transforms (Daubechies, Haar, Symlet in rotation) and positive learned soft-thresholds; 64×64 RGB patches.
- **Training:** supervised denoising loss on random 64×64 crops from the 200-image BSD500 training split. Each clean crop is paired with a fresh AWGN realization. The paper's five-epoch schedule is the default. The initial wavelet threshold is selected from three candidates using 12 validation images only.
- **Whole-image denoiser:** pad periodically to dimensions divisible by 64; process every patch start on an 8-pixel grid; place each denoised patch back with periodic wraparound; average the 64 estimates covering each pixel. Training samples random crops; exhaustive overlapping patches are used at image inference, as in the paper.
- **Restoration:** `x[k+1] = D_image(x[k] - gamma * A*(A x[k] - y))`, with `gamma=1`. For the normalized blur, `||A||₂=1`, so the data-gradient step is nonexpansive. The patch FBS chain is contractive, its periodic overlap-average remains contractive, and Banach's fixed-point theorem gives a unique PnP fixed point.

## Run it

```powershell
python -m pip install -r requirements.txt
python prepare_bsds500.py
python select_denoiser_initialization.py
python run_paper_image_denoiser.py
```

The main command trains for five epochs, reconstructs a held-out full-resolution BSD500 test image, and saves the checkpoint, training history, clean image, blurred/noisy image, adjoint backprojection, reconstruction, PSNR/SSIM, and PnP iteration changes under `outputs/paper_gaussian25_sigma1p6/`. The first sorted test image (100007) was used only in a discarded development check, so it is excluded from all final scores. Options include `--epochs`, `--samples-per-epoch`, `--batch-size`, `--test-images`, `--iterations`, and `--patch-batch-size`.

Create the common crop-level inputs for pretrained model comparisons with:

```powershell
python evaluate_matched_patch_comparison.py
```

All comparison inputs are written to `outputs/paper_gaussian25_sigma1p6/comparison/matched_inputs.npz`. They contain the same six held-out BSD500 crops, exact Gaussian kernel, and noise realizations for every method. The metrics report states the crop count, test settings, checkpoint, and operator-mapping check. This is a small matched comparison set, not a published benchmark or an equal-training-data experiment.

## Paper references and interpretation

The image-level overlap-and-average definition is in `denoisers2.pdf`, Section 4.4, p. 10; its patch denoiser training procedure is Section 4.5, p. 11. The paper's deblurring example specifies the normalized 25×25 Gaussian blur with standard deviation 1.6 and noise standard deviation 0.04. The fixed-point theorem guarantees convergence of repeated PnP updates under the stated contraction and nonexpansiveness assumptions; it does not guarantee that the fixed point equals a MAP estimate or the ground-truth image.

The earlier `run_bsd500_restoration.py` / `linear_inverse.py` workflow is retained as a separate legacy experiment. Its sparse blur and patch-restoration scores are not comparable to the Gaussian-blur experiment and are not included in the current comparison table.

## A-matched contractive patch inverse experiment

The completed 50-epoch run trains the patch network on the **same forward operator
used by the USRNet and DSDNet+ comparison**, rather than training an AWGN-only
denoiser and then changing the test input distribution. Each clean training
patch $x_p$ is blurred and corrupted as

\[
y_p=A_{64}x_p+n_p,
\]

where $A_{64}$ is the normalized 25×25 Gaussian PSF with standard deviation
1.6 and circular boundaries, and $n_p\sim\mathcal N(0,0.04^2I)$. A 10-layer
contractive patch inverse model receives $(A_{64}^\top y_p,y_p)$ and is trained
to recover $x_p$ with MSE. Each layer performs the A-based gradient step, a
wavelet soft-thresholding prox, then a spectrally normalized convolution. The
gradient step size is learned within $0<\eta<2/\sigma_{\max}^2$; its Lipschitz
bound is computed from both extreme singular values, and the outer scaling
keeps the whole layer contractive.

At inference, blurred full images are divided into all stride-16 overlapping
64×64 patches. The recovered patches are placed back with Tukey-window
overlap-add and periodic wraparound. This is an A-specific patch inverse model,
not the paper's AWGN-trained denoiser/PnP-FBS protocol. The paper reports the
latter; this experiment tests the requested same-A adaptation. The model uses
the same six held-out 64×64 test crops and saved noisy observations as the
existing USRNet/DSDNet+ comparison. Full-image reconstructions are also saved
as a separate evaluation. Because local patch boundaries cannot exactly encode
context from outside each patch, the whole-image result is reported separately
from the six-crop matched benchmark.

Training/evaluation scripts and artifacts:

- `train_gaussian_matched_inverse.py`: trains on $x_p\mapsto A_{64}x_p+n_p$; supports resume from the saved checkpoint.
- `reconstruct_full_images_matched_patchwise.py`: overlap-add reconstruction of full BSD500 test images with the same fixed A.
- `outputs/matched_A_supervised_gaussian25/`: checkpoint, epoch history, six-crop metrics, and full-image results.

The GPU is unavailable in the current environment, so this run is CPU-only. The
50-epoch run took about 55 minutes of training, followed by six-crop evaluation.


## Matched Gaussian comparison

On the same six 64×64 BSD500 test crops (Gaussian A, circular boundary, AWGN σ=0.04 and identical noise draws), the current mean metrics are:

| Method | PSNR (dB) | SSIM |
|---|---:|---:|
| USRNet official pretrained | 26.06 | 0.7059 |
| A-conditioned contractive patch inverse (trained on $Ax+n$) | 23.27 | 0.5571 |
| Project patch denoiser + PnP-FBS | 22.14 | 0.4701 |
| DSDNet+ official pretrained | 21.26 | 0.5158 |
| Adjoint/backprojection | 19.39 | 0.3775 |

The A-conditioned patch model exceeds DSDNet+ by 2.02 dB PSNR and 0.0413 SSIM on these six crops; it also improves on the earlier AWGN-denoiser PnP result (22.14 dB / 0.4701). USRNet remains higher by 2.79 dB / 0.1489 SSIM. This is an encouraging same-operator pilot, not broad SOTA evidence. Pretrained methods keep their released weights and use different training data. DiffPIR's attempt is retained as a diagnostic and excluded because its output looked noise-like. See `outputs/paper_gaussian25_sigma1p6/comparison/` and `outputs/matched_A_supervised_gaussian25/metrics.json` for exact per-image results.


## Full-image reconstruction result

The paper-style PnP-FBS result on BSD500 test image `100039` (481×321 RGB) reaches **20.43 dB PSNR / 0.4851 SSIM** after 10 iterations, compared with **17.29 dB / 0.3130** for the blurred/noisy input and **17.86 dB / 0.3829** for adjoint backprojection. Separately, the A-conditioned patch model is applied to all overlapping full-image patches (stride 16; Tukey overlap-add) on six held-out BSD500 images. It averages **21.74 dB / 0.5548 SSIM**, versus **18.10 / 0.3150** for the degraded inputs and **18.83 / 0.4598** for backprojection. This full-image experiment has no matched SOTA full-image baseline and shows visible patch-grid artifacts; interpret it as a useful reconstruction pilot, not a SOTA comparison.

The paper-style clean reference, dirty observation `y=Ax+n`, backprojection and reconstruction are saved under `outputs/paper_gaussian25_sigma1p6/images/`; `qualitative_triptych.png` presents them together. The A-conditioned full-image inputs and outputs are saved under `outputs/matched_A_supervised_gaussian25/full_image_outputs/`, with the montage `full_image_comparison.png`. At inference, all periodic stride-16 patches are processed and their estimates are Tukey-window averaged.

The updated formal report and 27-slide professor presentation are saved under `outputs/paper_gaussian25_sigma1p6/deliverables/`. The presentation includes the MAP motivation, proximal formulas, patch/image contraction proofs, Banach fixed-point proof, the distinction between AWGN-denoiser PnP and A-conditioned patch reconstruction, full-image overlap-add results, and the matched-comparison caveats.

## Real camera blur comparison

The Hanzi experiment is in [`experiments/real_world_pan_dsdnet/`](experiments/real_world_pan_dsdnet/). It now uses the **paper-style method**: AWGN patch denoiser, overlapping patch-to-image averaging, and PnP-FBS. The forward operator matches CPCR's Hanzi demo: its normalized, 180-degree-rotated 33×33 PSF, replicate padding, and channelwise correlation. The full-image gradient step uses this A; patch denoising and averaging is repeated inside the PnP loop.

The real Hanzi image has no sharp reference. BRISQUE/PIQE are no-reference indicators, not PSNR/SSIM. With a 50-epoch low-noise patch prior (σ=0.5/255), our output scores 73.32/62.61 versus 38.32/29.21 for the input and 18.88/32.46 for CPCR. A stronger σ=0.04 prior scores 79.07/84.35. These Hanzi runs are poor and should not be presented as competitive restoration results.

The Hanzi photograph has no clean reference, so it has no valid PSNR/SSIM comparison. Do not use the synthetic Gaussian-blur table above as a real-blur benchmark: it uses a different operator and test data. The no-reference Hanzi scores are poor and are reported only as diagnostics; no claim of competitive real-blur restoration is made.
