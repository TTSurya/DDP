"""Paper-style patch and image denoisers for periodic-boundary PnP-FBS."""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import proxlayer


class ContractivePatchDenoiser(nn.Module):
    """A 64x64 RGB denoiser: FBS gradient steps followed by wavelet prox maps.

    For each observation z, the FBS chain starts from the fixed zero image.
    Each stage is prox((1-rho)x + rho*z), with 0<rho<1. If L_l bounds the
    sensitivity of x_l to z, then L_0=0 and L_{l+1}<=(1-rho)L_l+rho.
    Hence L_L <= 1 - product_l(1-rho_l) < 1. This is the paper's
    contractive patch-denoiser construction.
    """
    def __init__(self, depth: int = 30, noise_std: float = 0.04,
                 rho: float = 0.5, threshold_init: float = -0.05,
                 waves=("db4", "haar", "sym4")):
        super().__init__()
        self.depth = depth
        self.noise_std = float(noise_std)
        self.raw_rho = nn.Parameter(torch.full((depth,), math.log(rho/(1-rho))))
        self.proxes = nn.ModuleList([
            # proxlayer applies softplus to these raw values. A small negative
            # start corresponds to a positive threshold close to the paper's
            # lower constraint and lets supervision learn the needed shrinkage.
            proxlayer([threshold_init] * 3, waves[i % len(waves)], levels=3)
            for i in range(depth)
        ])

    @property
    def contraction_bound(self) -> float:
        # Float32 rounds 1-product(1-rho) to exactly one for deep chains.
        # Evaluate the analytical bound in float64 to retain the strict gap.
        rhos = torch.sigmoid(self.raw_rho.detach().double())
        return float((1-torch.prod(1-rhos)).cpu())

    def forward(self, noisy: torch.Tensor) -> torch.Tensor:
        if noisy.shape[-2:] != (64, 64) or noisy.shape[1] != 3:
            raise ValueError("Patch denoiser expects N x 3 x 64 x 64 RGB patches")
        x = torch.zeros_like(noisy)
        for rho, prox in zip(torch.sigmoid(self.raw_rho), self.proxes):
            x = prox((1-rho) * x + rho * noisy)
        return x


class PaperImageDenoiser(nn.Module):
    """Apply the patch denoiser at every periodic stride-s location and average.

    Images are periodically padded to a multiple of 64. For stride 8 each
    pixel receives 64 denoised patch estimates, as in the supplied paper.
    """
    def __init__(self, patch_denoiser: ContractivePatchDenoiser,
                 stride: int = 8, patch_batch_size: int = 32):
        super().__init__()
        if stride <= 0 or 64 % stride:
            raise ValueError("stride must divide patch size 64")
        self.patch_denoiser = patch_denoiser
        self.stride = stride
        self.patch_batch_size = patch_batch_size

    @torch.no_grad()
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        b, c, h, w = image.shape
        p, s = 64, self.stride
        hp = math.ceil(h/p)*p
        wp = math.ceil(w/p)*p
        # Periodic extension implements the paper's circular image boundary.
        rows = torch.arange(hp, device=image.device) % h
        cols = torch.arange(wp, device=image.device) % w
        padded = image.index_select(-2, rows).index_select(-1, cols)
        # Extend by p-s so the last stride-aligned windows wrap periodically.
        padded_ext = padded.index_select(
            -2, torch.arange(hp + p - s, device=image.device) % hp
        ).index_select(
            -1, torch.arange(wp + p - s, device=image.device) % wp
        )
        ys = torch.arange(0, hp, s, device=image.device)
        xs = torch.arange(0, wp, s, device=image.device)
        coords = [(int(y), int(x)) for y in ys for x in xs]
        accum = torch.zeros_like(padded)
        accum_flat = accum.reshape(b*c, hp*wp)
        py = torch.arange(p, device=image.device)
        px = torch.arange(p, device=image.device)
        for start in range(0, len(coords), self.patch_batch_size):
            cc = coords[start:start+self.patch_batch_size]
            patches = torch.stack([padded_ext[..., y:y+p, x:x+p] for y, x in cc])
            patches = patches.reshape(-1, c, p, p)
            estimates = self.patch_denoiser(patches)
            estimates = estimates.view(len(cc), b, c, p, p)
            # The patch adjoints wrap any pixels past the periodic image edge.
            idx = torch.cat([
                (((y + py[:, None]) % hp) * wp + (x + px[None, :]) % wp).reshape(1, -1)
                for y, x in cc
            ], dim=1)
            src = estimates.permute(1, 2, 0, 3, 4).reshape(b*c, -1)
            accum_flat.scatter_add_(1, idx.expand(b*c, -1), src)
        # Every padded pixel is covered exactly (p/s)^2 times.
        return (accum / ((p//s)**2))[..., :h, :w]


class GaussianBlurOperator:
    """Normalized circular 25x25 Gaussian blur and exact FFT adjoint."""
    def __init__(self, size=(256, 256), kernel_size=25, sigma=1.6,
                 device="cpu"):
        ax = torch.arange(kernel_size, dtype=torch.float32) - kernel_size//2
        yy, xx = torch.meshgrid(ax, ax, indexing="ij")
        kernel = torch.exp(-(xx.square()+yy.square())/(2*sigma*sigma))
        kernel /= kernel.sum()
        self.kernel = kernel.to(device)
        self.response = torch.fft.fft2(torch.fft.ifftshift(self.kernel), s=size)
        self.sigma_max = float(self.response.abs().max().cpu())
        self.sigma_min = float(self.response.abs().min().cpu())

    def _apply(self, x, response):
        response = torch.fft.fft2(torch.fft.ifftshift(self.kernel), s=x.shape[-2:])
        return torch.fft.ifft2(torch.fft.fft2(x) * response, dim=(-2,-1)).real

    def forward(self, x):
        return self._apply(x, None)

    def adjoint(self, y):
        response = torch.fft.fft2(torch.fft.ifftshift(self.kernel), s=y.shape[-2:])
        return torch.fft.ifft2(torch.fft.fft2(y) * response.conj(), dim=(-2,-1)).real


@torch.no_grad()
def pnp_fbs(operator, denoiser, measurement, iterations=25, gamma=1.0):
    """PnP-FBS: x+ = D_image(x - gamma A*(Ax-y))."""
    x = operator.adjoint(measurement)
    residuals = []
    for _ in range(iterations):
        z = x - gamma * operator.adjoint(operator.forward(x)-measurement)
        next_x = denoiser(z)
        residuals.append(float(torch.linalg.vector_norm(next_x-x) /
                               (torch.linalg.vector_norm(x)+1e-12)))
        x = next_x
    return x, residuals
