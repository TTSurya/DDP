"""Run the paper-style patch-denoiser PnP-FBS method on CPCR's Hanzi image."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
EXP = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EXP) not in sys.path:
    sys.path.insert(0, str(EXP))

from image_denoiser import ContractivePatchDenoiser, PaperImageDenoiser, pnp_fbs
from real_blur_operator import CPCRReplicateKernelOperator


def load_rgb(path: Path, device: torch.device) -> torch.Tensor:
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(a.copy()).permute(2, 0, 1).unsqueeze(0).to(device)


def save_rgb(t: torch.Tensor, path: Path) -> None:
    a = (t.detach().clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255)
    Image.fromarray(np.round(a).astype(np.uint8)).save(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "outputs/paper_gaussian25_sigma1p6/patch_denoiser.pth")
    ap.add_argument("--image", default="hanzi")
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--patch-batch-size", type=int, default=128)
    ap.add_argument("--iterations", type=int, default=30)
    ap.add_argument("--gamma", type=float, default=None,
                    help="default: reciprocal of the certified squared-norm upper bound")
    ap.add_argument("--noise-std", type=float, default=0.04, help="noise level used to train the loaded denoiser")
    ap.add_argument("--output-dir", type=Path, default=EXP / "results/pnp_fbs_hanzi")
    a = ap.parse_args()

    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = EXP / "data/pan_real"
    y = load_rgb(data / f"{a.image}_blur.jpg", device)
    with Image.open(data / f"{a.image}_kernel.jpg") as im:
        raw = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    psf = np.rot90(raw, 2).copy()
    op = CPCRReplicateKernelOperator(psf, y.shape[-2:], device)
    gamma = op.gamma if a.gamma is None else a.gamma

    state = torch.load(a.checkpoint, map_location=device, weights_only=True)
    denoiser = ContractivePatchDenoiser(depth=30, noise_std=a.noise_std).to(device)
    denoiser.load_state_dict(state)
    denoiser.eval()
    image_denoiser = PaperImageDenoiser(
        denoiser, stride=a.stride, patch_batch_size=a.patch_batch_size
    ).to(device)

    a.output_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        estimate, residuals = pnp_fbs(
            op, image_denoiser, y, iterations=a.iterations, gamma=gamma
        )
    output = a.output_dir / f"{a.image}_pnp_fbs.png"
    save_rgb(estimate, output)
    from brisque import BRISQUE
    import pypiqe

    metric = BRISQUE()
    def scores(path: Path) -> dict[str, float]:
        with Image.open(path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        gray = np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.uint8)
        return {"brisque": float(metric.score(rgb)), "piqe": float(pypiqe.piqe(gray)[0])}

    summary = {
        "method": "30-layer AWGN contractive patch denoiser + overlapping image denoiser + PnP-FBS",
        "forward_model": "y=A x+n; A matches the CPCR demo: normalized, 180-degree-rotated Hanzi 33x33 Pan PSF, replicate padding, then channelwise correlation",
        "input": str(data / f"{a.image}_blur.jpg"),
        "checkpoint": str(a.checkpoint),
        "denoiser_training_noise_std": a.noise_std,
        "training_checkpoint_history": str(a.checkpoint.parent / "training_history.json"),
        "device": str(device),
        "operator": {"kernel": f"{a.image}_kernel.jpg", "shape": list(raw.shape), "boundary": "replicate padding to match CPCR demo", "forward_implementation": "F.pad(mode='replicate') + F.conv2d", "sigma_max_upper_bound": op.sigma_max_upper, "sigma_max_squared_upper_bound": op.sigma_max_squared_upper, "gamma": gamma},
        "image_denoiser": {"patch_size": 64, "stride": a.stride, "patches_per_pixel": (64 // a.stride) ** 2, "aggregation": "uniform overlap average", "contraction_bound": denoiser.contraction_bound},
        "iterations": a.iterations,
        "relative_iterate_change": residuals,
        "scores_lower_is_better": {"blurry_input": scores(data / f"{a.image}_blur.jpg"), "official_CPCR": scores(data / f"{a.image}_result.jpg"), "ours": scores(output)},
        "output": str(output),
        "limitation": "Hanzi has no clean reference, so PSNR/SSIM cannot be computed. The denoiser is trained on BSD500 synthetic AWGN patches and tested on this real camera-blur image.",
    }
    (a.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (a.output_dir / "iteration_residuals.json").write_text(json.dumps(residuals, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
