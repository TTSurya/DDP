"""Train an A-conditioned contractive patch reconstructor on y=A x+n."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.utils.data import DataLoader

from image_denoiser import GaussianBlurOperator
from linear_inverse import ContractiveInverseNet
from run_bsd500_restoration import RandomPatchDataset

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "data/BSDS500/BSR/BSDS500/data/images/train"
COMPARE = ROOT / "outputs/paper_gaussian25_sigma1p6/comparison"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--samples-per-epoch", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--depth", type=int, default=10)
    p.add_argument("--noise-std", type=float, default=0.04)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--output-dir", type=Path,
                   default=ROOT / "outputs/matched_A_supervised_gaussian25")
    p.add_argument("--timing-only", action="store_true",
                   help="run one short epoch to estimate full training time")
    p.add_argument("--resume", action="store_true",
                   help="continue from checkpoint and training history")
    a = p.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.output_dir.mkdir(parents=True, exist_ok=True)

    # The circular 25x25, sigma=1.6 Gaussian PSF is the exact test A used by
    # the USRNet/DSDNet+ comparison. These singular values are exact from FFT.
    op = GaussianBlurOperator(size=(64, 64), kernel_size=25, sigma=1.6,
                              device=device)
    model = ContractiveInverseNet(
        (64, 64), op.sigma_max, op.sigma_min, depth=a.depth, levels=3
    ).to(device)
    history_path = a.output_dir / "training_history.json"
    checkpoint_path = a.output_dir / "checkpoint.pth"
    history = []
    if a.resume:
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Cannot resume: {checkpoint_path} is missing")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device,
                                         weights_only=True))
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))
    ds = RandomPatchDataset(TRAIN, samples=a.samples_per_epoch, seed=a.seed,
                            augment=True)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False,
                        num_workers=0)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    start_all = time.perf_counter()
    first_epoch = len(history)
    last_epoch = first_epoch + 1 if a.timing_only else a.epochs
    for epoch in range(first_epoch, last_epoch):
        ds.set_epoch(epoch); model.train(); losses=[]
        start = time.perf_counter()
        for clean in loader:
            clean = clean.to(device)
            y = op.forward(clean) + torch.randn_like(clean) * a.noise_std
            x0 = op.adjoint(y)
            estimate = model(x0, y, op)
            loss = F.mse_loss(estimate, clean)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            losses.append(float(loss.detach()))
        elapsed = time.perf_counter() - start
        row = {"epoch": epoch + 1, "train_mse": float(np.mean(losses)),
               "train_psnr": float(-10*np.log10(np.mean(losses))),
               "seconds": elapsed, "samples": a.samples_per_epoch}
        history.append(row)
        print(json.dumps(row), flush=True)
        torch.save(model.state_dict(), checkpoint_path)
        history_path.write_text(
            json.dumps(history, indent=2), encoding="utf-8")
    if a.timing_only:
        print(json.dumps({"timing_only": True, "seconds_for_one_epoch": history[0]["seconds"],
                          "estimated_50_epoch_hours": history[0]["seconds"]*50/3600,
                          "device": str(device)}), flush=True)
        return

    # Evaluation uses the exact held-out clean crops, A, and noise draws from
    # the SOTA comparison NPZ, keeping all observed y values identical.
    pack = np.load(COMPARE / "matched_inputs.npz")
    clean = torch.from_numpy(pack["clean"]).to(device)
    y = torch.from_numpy(pack["measurement"]).to(device)
    model.eval(); psnrs=[]; ssims=[]; outs=[]
    with torch.inference_mode():
        estimates = model(op.adjoint(y), y, op).clamp(0, 1)
    for ref_t, est_t in zip(clean, estimates):
        ref = ref_t.cpu().permute(1,2,0).numpy()
        est = est_t.cpu().permute(1,2,0).numpy()
        psnrs.append(float(peak_signal_noise_ratio(ref, est, data_range=1)))
        ssims.append(float(structural_similarity(ref, est, data_range=1,
                                                  channel_axis=-1)))
        outs.append(est_t.cpu().numpy())
    metrics = {"method": "Contractive inverse layer trained end-to-end on y=A x+n",
        "operator": "normalized 25x25 Gaussian PSF, sigma=1.6, circular boundary",
        "noise_std": a.noise_std,
        "training": {"dataset":"BSD500 train split", "epochs":a.epochs,
            "samples_per_epoch":a.samples_per_epoch,"batch_size":a.batch_size,
            "depth":a.depth,"loss":"reconstruction MSE", "device":str(device)},
        "evaluation": {"dataset":"same six held-out BSD500 crops and exact same noise draws as SOTA comparison",
            "images":len(psnrs),"PSNR_dB":float(np.mean(psnrs)),"SSIM":float(np.mean(ssims)),
            "per_image_PSNR_dB":psnrs,"per_image_SSIM":ssims},
        "elapsed_training_seconds":time.perf_counter()-start_all}
    (a.output_dir/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    np.save(a.output_dir/"reconstructions.npy", np.stack(outs))
    (a.output_dir/"comparison.csv").write_text(
        "method,PSNR_dB,SSIM,images\n"
        f"Matched-A contractive inverse,{metrics['evaluation']['PSNR_dB']:.6f},{metrics['evaluation']['SSIM']:.6f},{len(psnrs)}\n",
        encoding="utf-8")
    print("FINAL", json.dumps(metrics,indent=2), flush=True)


if __name__ == "__main__":
    main()
