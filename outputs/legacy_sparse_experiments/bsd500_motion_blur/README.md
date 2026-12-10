# Known camera motion blur experiment

This is a separate experiment; the existing sparse blur code and results are unchanged. `run_bsd500_motion_blur.py` synthesizes measurements with a normalized PSF formed by averaging subpixel translations along a 15-pixel, 25-degree straight camera/scene motion path during exposure. The operator is known and supplied to reconstruction, so this is non-blind restoration. The clean BSD500 images are synthetically blurred; they are not real camera captures.

Circular patch boundaries are retained to match the original implementation and keep the Fourier singular-value bounds exact. This remains a simplified, spatially uniform motion-blur model; real camera shake can vary across the image and have a curved path.

## Matched short-run comparison

Both operators were trained with seed 0, 4 epochs, 128 patches per epoch, depth 10, batch size 4, Gaussian noise sigma 5/255, and the same 50 validation / 100 test patch protocol. Training ran on CPU. Each row uses its own best validation checkpoint.

| Operator | Test backprojection PSNR / SSIM | Test model PSNR / SSIM |
|---|---:|---:|
| Camera translation PSF (15 px, 25°) | 23.45 dB / 0.5777 | **24.81 dB / 0.5941** |
| Existing seeded sparse blur (15×15, 90% sparse) | 22.05 dB / 0.4986 | 23.68 dB / 0.5186 |

The motion-blur model improved over its backprojection by 1.36 dB and 0.0164 SSIM. These short runs are an initial comparison, not a final benchmark; the blur operators have different difficulty, and only 4 epochs were practical on this CPU. The previous full sparse-blur result remains in the original project and uses a different, longer schedule, so it is not directly comparable to this table.

Full training history, test metrics, and the best checkpoint are in `results/`; the matched sparse-blur run is in `sparse_baseline_same_schedule/`.
