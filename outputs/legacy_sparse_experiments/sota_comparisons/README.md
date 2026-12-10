# Matched non-blind deblurring comparison

All methods use the project’s same 200 BSD500 test patches, 64x64 crop protocol, seed-0 blur operator, noise standard deviation 5/255, and test noise seed 20000. Pretrained methods were given the exact operator response. Their priors were trained on different data, so this is a matched evaluation on this project, not a reproduction of each paper’s benchmark.

See `summary.csv` / `summary.json` for aggregate scores. The `DSDNet_plus/` and `DiffPIR/` folders contain per-image PSNR/SSIM and method settings. DiffPIR uses 20 diffusion evaluations because this machine is CPU-only. The exact blur-operator mapping errors are recorded in each model’s metrics file.
