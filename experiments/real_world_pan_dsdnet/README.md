# Hanzi real-blur test with paper-style PnP-FBS

## Method

The patch denoiser is trained on clean 64×64 BSD500 patches corrupted with AWGN. For a test image, each PnP-FBS iteration first applies the full-image data correction

`z_k = x_k - gamma A^T(A x_k - y)`

using the known Hanzi forward operator A. Then the image denoiser extracts all periodic 64×64 patches on the selected stride grid, denoises each patch, and overlap-averages the estimates to produce `x_(k+1)`. Thus yes: patch extraction and averaging happen over the full image, **at every PnP iteration**, but the patch inputs are the current data-corrected estimate, not simply the original blurry image.

The experiment uses CPCR's released Hanzi blur image and kernel. Its A is the same normalized, 180°-rotated 33×33 PSF and the same replicate padding plus channelwise `F.conv2d` used in CPCR's demo. The adjoint includes the transpose of replicate padding; its inner-product check has relative error below `5e-8`. We use a safe norm upper bound to set `gamma=0.3323`. The image denoiser uses periodic patch extension, stride 16, and uniform overlap averaging (16 estimates per pixel).

## Results

Hanzi has no sharp ground-truth image, so PSNR/SSIM cannot be computed. The directly comparable method is CPCR's official reconstruction on the same input and kernel. BRISQUE/PIQE are lower-is-better no-reference scores; they do not establish fidelity to a missing reference.

| Output | BRISQUE | PIQE |
|---|---:|---:|
| Blurry input | 38.32 | 29.21 |
| Official CPCR | 18.88 | 32.46 |
| Ours, AWGN prior σ=0.5/255 | 73.32 | 62.61 |
| Ours, AWGN prior σ=0.04 | 79.07 | 84.35 |

Both PnP outputs are poor by these metrics, and the σ=0.5/255 run is the less poor of the two. The low-noise denoiser was trained for 50 epochs from BSD500 clean patches (512 sampled patches per epoch). The σ=0.04 run fine-tuned the existing five-epoch checkpoint to 50 total epochs, also with 512 additional sampled patches per epoch. The full-image restoration takes about 20 minutes for 10 iterations on this CPU.

A separate, controlled synthetic comparison in the project root uses six BSD500 64×64 crops, one normalized 25×25 Gaussian blur, circular boundaries, and identical noise draws for every method. There our method scores 22.14 dB / 0.470 SSIM, compared with DSDNet+ at 21.26 / 0.516 and USRNet at 26.06 / 0.706. That is a small matched pilot, not a published benchmark. It is the useful clean-reference comparison; the Hanzi test is a real-blur stress test and currently does not perform well.

## Reproduction files

- `train_hanzi_awgn_denoiser.py`: AWGN patch-denoiser training.
- `run_hanzi_pnp_fbs.py`: full-image PnP-FBS with CPCR-matched A and overlap-averaged patch denoising.
- `real_blur_operator.py`: CPCR-style replicate-padded operator and exact adjoint.
- `data/pan_real/`: CPCR inputs, kernels, and official outputs.
- `results/awgn_denoiser_sigma0p5_255/`: low-noise checkpoint and training history.
- `results/awgn_denoiser_sigma0p04/`: stronger-prior checkpoint and training history.
- `results/pnp_fbs_hanzi_matched_noise_cpcr_A/`: low-noise-prior reconstruction and metrics.
- `results/pnp_fbs_hanzi_sigma0p04_cpcr_A/`: stronger-prior reconstruction and metrics.
