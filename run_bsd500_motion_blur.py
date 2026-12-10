"""Train on a known, spatially uniform camera translation blur.

The blur models constant relative camera/scene motion during one exposure.
It is deliberately non-blind: the same known PSF defines A in data synthesis,
the gradient step, and reconstruction. Patch boundaries remain periodic, as in
the original experiment, to retain the exact Fourier singular-value bounds.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from linear_inverse import ContractiveInverseNet
from run_bsd500_restoration import RandomPatchDataset, evaluate


class CameraMotionBlurOperator:
    """Circular convolution by an exposure-integrated translation PSF."""

    def __init__(self, image_size=64, device="cpu", motion_length=15.0,
                 motion_angle=25.0, samples=601):
        if motion_length <= 0:
            raise ValueError("motion_length must be positive")
        if samples < 2:
            raise ValueError("samples must be at least 2")
        self.motion_length = float(motion_length)
        self.motion_angle = float(motion_angle)
        angle = math.radians(self.motion_angle)
        offsets = np.linspace(-self.motion_length / 2,
                              self.motion_length / 2, samples)
        dx, dy = offsets * math.cos(angle), offsets * math.sin(angle)

        # Integrate point samples along the exposure path using bilinear
        # splatting, yielding a normalized, subpixel-aware motion PSF.
        kernel = np.zeros((image_size, image_size), dtype=np.float32)
        cx = cy = image_size // 2
        ix, iy = np.floor(dx).astype(int), np.floor(dy).astype(int)
        fx, fy = dx - ix, dy - iy
        for ox, oy, wx, wy in (
            (ix, iy, 1 - fx, 1 - fy),
            (ix + 1, iy, fx, 1 - fy),
            (ix, iy + 1, 1 - fx, fy),
            (ix + 1, iy + 1, fx, fy),
        ):
            np.add.at(kernel, ((cy + oy) % image_size,
                               (cx + ox) % image_size), wx * wy / samples)
        kernel /= kernel.sum()
        self.kernel = torch.from_numpy(kernel).to(device)
        self.response = torch.fft.fft2(torch.fft.ifftshift(self.kernel))
        magnitudes = self.response.abs()
        self.sigma_max = float(magnitudes.max())
        self.sigma_min = float(magnitudes.min())

    def _apply(self, x, response):
        spectrum = torch.fft.fft2(x, dim=(-2, -1))
        return torch.fft.ifft2(spectrum * response, dim=(-2, -1)).real

    def forward(self, x):
        return self._apply(x, self.response)

    def adjoint(self, y):
        return self._apply(y, self.response.conj())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True,
                        help="BSD500 images root containing train/val/test")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--samples-per-epoch", type=int, default=1024)
    parser.add_argument("--validation-samples", type=int, default=100)
    parser.add_argument("--test-samples", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--depth", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--noise-std", type=float, default=5 / 255)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).parent / "results")
    parser.add_argument("--motion-length", type=float, default=15.0)
    parser.add_argument("--motion-angle", type=float, default=25.0)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    for split in ("train", "val", "test"):
        if not (args.data_root / split).is_dir():
            raise FileNotFoundError(f"Missing BSD500 split: {args.data_root / split}")

    operator = CameraMotionBlurOperator(
        device=device, motion_length=args.motion_length,
        motion_angle=args.motion_angle)
    model = ContractiveInverseNet(
        image_shape=(64, 64), sigma_max=operator.sigma_max,
        sigma_min=operator.sigma_min, depth=args.depth, levels=3, channels=3
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    train_data = RandomPatchDataset(args.data_root / "train",
                                    samples=args.samples_per_epoch,
                                    seed=args.seed, augment=True)
    train_loader = DataLoader(train_data, batch_size=args.batch_size,
                              shuffle=False, num_workers=0)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_val, best_epoch, history = -float("inf"), 0, []
    print(f"Device: {device}; A: known camera translation during exposure; "
          f"length={args.motion_length:g}px, angle={args.motion_angle:g}deg; "
          f"AWGN sigma={args.noise_std:.6g}")
    print(f"Singular values: sigma_max={operator.sigma_max:.8g}, "
          f"sigma_min={operator.sigma_min:.8g}; "
          f"gradient step 0 < gamma < {2 / operator.sigma_max**2:.8g}")

    for epoch in range(args.epochs):
        train_data.set_epoch(epoch)
        model.train()
        losses = []
        for clean in train_loader:
            clean = clean.to(device)
            measurement = operator.forward(clean)
            measurement = measurement + torch.randn_like(measurement) * args.noise_std
            initial = operator.adjoint(measurement)
            estimate = model(initial, measurement, operator)
            loss = F.mse_loss(estimate, clean)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        if epoch in {max(0, args.epochs // 3 - 1),
                     max(0, 2 * args.epochs // 3 - 1)}:
            for group in optimizer.param_groups:
                group["lr"] *= 0.5
        val = evaluate(model, operator, args.data_root / "val",
                       samples=args.validation_samples,
                       batch_size=args.batch_size, noise_std=args.noise_std,
                       seed=args.seed + 10000, device=device)
        row = {"epoch": epoch + 1, "train_mse": float(np.mean(losses)), **val}
        history.append(row)
        print(json.dumps(row))
        if val["restored_psnr"] > best_val:
            best_val, best_epoch = val["restored_psnr"], epoch + 1
            torch.save(model.state_dict(), args.output_dir / "best_model.pth")
        (args.output_dir / "training_history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8")

    model.load_state_dict(torch.load(args.output_dir / "best_model.pth",
                                    map_location=device, weights_only=True))
    test = evaluate(model, operator, args.data_root / "test",
                    samples=args.test_samples, batch_size=args.batch_size,
                    noise_std=args.noise_std, seed=args.seed + 20000,
                    device=device)
    learned_steps = [float(layer.step_size.detach().cpu()) for layer in model.layers]
    gradient_bounds = [float(layer.gradient_bound().detach().cpu())
                       for layer in model.layers]
    network_bound = math.prod(
        q / (q + layer.epsilon) for layer, q in zip(model.layers, gradient_bounds))
    report = {
        "operator": "known spatially uniform camera translation PSF, circular patches",
        "motion_length_pixels": args.motion_length,
        "motion_angle_degrees": args.motion_angle,
        "noise_std": args.noise_std,
        "epochs": args.epochs,
        "depth": args.depth,
        "batch_size": args.batch_size,
        "samples_per_epoch": args.samples_per_epoch,
        "best_validation_epoch": best_epoch,
        "best_validation_psnr": best_val,
        "train_images": len(list((args.data_root / "train").glob("*.jpg"))),
        "validation_images": len(list((args.data_root / "val").glob("*.jpg"))),
        "test_images": len(list((args.data_root / "test").glob("*.jpg"))),
        "validation_patch_count": args.validation_samples,
        "test_patch_count": args.test_samples,
        "sigma_max": operator.sigma_max,
        "sigma_min": operator.sigma_min,
        "step_size_upper_bound": 2 / operator.sigma_max**2,
        "learned_step_size_min": min(learned_steps),
        "learned_step_size_max": max(learned_steps),
        "max_gradient_step_lipschitz_bound": max(gradient_bounds),
        "network_lipschitz_upper_bound": network_bound,
        **test,
    }
    (args.output_dir / "test_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print("FINAL TEST", json.dumps(report))


if __name__ == "__main__":
    main()
