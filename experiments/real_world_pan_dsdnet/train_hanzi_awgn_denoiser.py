"""Train the paper-style AWGN patch denoiser for the Hanzi low-noise setting."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
EXP = Path(__file__).resolve().parent
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from image_denoiser import ContractivePatchDenoiser
from run_bsd500_restoration import RandomPatchDataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", type=Path, default=ROOT / "data/BSDS500/BSR/BSDS500/data/images/train")
    ap.add_argument("--output-dir", type=Path, default=EXP / "results/awgn_denoiser_sigma0p5_255")
    ap.add_argument("--initial-checkpoint", type=Path, default=None)
    ap.add_argument("--initial-history", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--samples-per-epoch", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--depth", type=int, default=30)
    ap.add_argument("--noise-std", type=float, default=0.5 / 255)
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument("--threshold-init", type=float, default=-0.2)
    ap.add_argument("--seed", type=int, default=147)
    a = ap.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = RandomPatchDataset(a.train_dir, samples=a.samples_per_epoch, seed=a.seed, augment=True)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=0)
    model = ContractivePatchDenoiser(
        depth=a.depth, noise_std=a.noise_std, threshold_init=a.threshold_init
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.learning_rate)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = a.output_dir / "patch_denoiser.pth"
    history: list[dict[str, float | int]] = []
    if a.initial_checkpoint is not None:
        model.load_state_dict(torch.load(a.initial_checkpoint, map_location=device, weights_only=True))
    if a.initial_history is not None and a.initial_history.exists():
        history = json.loads(a.initial_history.read_text(encoding="utf-8"))
    start_epoch = len(history)

    for epoch in range(start_epoch, a.epochs):
        ds.set_epoch(epoch)
        model.train()
        losses = []
        for clean in loader:
            clean = clean.to(device)
            noisy = clean + torch.randn_like(clean) * a.noise_std
            estimate = model(noisy)
            loss = F.mse_loss(estimate, clean)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        if epoch + 1 in {max(1, a.epochs // 3), max(1, 2 * a.epochs // 3)}:
            for group in optimizer.param_groups:
                group["lr"] *= 0.5
        row = {
            "epoch": epoch + 1,
            "samples": a.samples_per_epoch,
            "mse": float(np.mean(losses)),
            "psnr_db": float(-10 * np.log10(np.mean(losses))),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        torch.save(model.state_dict(), checkpoint)
        (a.output_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        config = {
            "method": "contractive patch denoiser trained on AWGN-corrupted clean patches",
            "train_dir": str(a.train_dir.resolve()),
            "noise_std": a.noise_std,
            "epochs": a.epochs,
            "samples_per_epoch": a.samples_per_epoch,
            "batch_size": a.batch_size,
            "depth": a.depth,
            "learning_rate_initial": a.learning_rate,
            "threshold_init": a.threshold_init,
            "seed": a.seed,
            "device": str(device),
            "contraction_bound": model.contraction_bound,
        }
        (a.output_dir / "training_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("FINAL", json.dumps(config, indent=2), flush=True)


if __name__ == "__main__":
    main()
