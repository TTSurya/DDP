"""Create a small, exactly matched Gaussian-blur test for pretrained models."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from image_denoiser import ContractivePatchDenoiser, PaperImageDenoiser, GaussianBlurOperator, pnp_fbs

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/BSDS500/BSR/BSDS500/data/images'

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--checkpoint',type=Path,default=ROOT/'outputs/paper_gaussian25_sigma1p6/patch_denoiser.pth')
    ap.add_argument('--count',type=int,default=6); ap.add_argument('--noise-std',type=float,default=.04)
    ap.add_argument('--seed',type=int,default=2028); ap.add_argument('--iterations',type=int,default=10)
    ap.add_argument('--out',type=Path,default=ROOT/'outputs/paper_gaussian25_sigma1p6/comparison')
    a=ap.parse_args(); torch.set_num_threads(4); device='cpu'
    model=ContractivePatchDenoiser(depth=30,noise_std=a.noise_std).to(device)
    model.load_state_dict(torch.load(a.checkpoint,map_location=device,weights_only=True)); model.eval()
    den=PaperImageDenoiser(model,stride=8,patch_batch_size=64)
    files=sorted((DATA/'test').glob('*.jpg'))[1:a.count+1]
    clean=[]
    for path in files:
        with Image.open(path) as im:
            aimg=np.asarray(im.convert('RGB'),dtype=np.float32)/255
        h,w=aimg.shape[:2]; top=(h-64)//2; left=(w-64)//2
        clean.append(torch.from_numpy(aimg[top:top+64,left:left+64].copy()).permute(2,0,1))
    xs=torch.stack(clean); op=GaussianBlurOperator(size=(64,64),device=device)
    gen=torch.Generator(device='cpu').manual_seed(a.seed)
    noise=torch.randn(xs.shape,generator=gen)*a.noise_std
    ys=op.forward(xs)+noise
    preds=[]; rows=[]; backprojection=[]; back_rows=[]
    with torch.inference_mode():
        for i,(x,y) in enumerate(zip(xs,ys)):
            restored,res=pnp_fbs(op,den,y[None],iterations=a.iterations,gamma=1.0)
            preds.append(restored[0].clamp(0,1).numpy())
            ref=x.permute(1,2,0).numpy(); rec=restored[0].clamp(0,1).permute(1,2,0).numpy()
            bp=op.adjoint(y[None]).clamp(0,1)[0]; backprojection.append(bp.numpy())
            bpn=bp.permute(1,2,0).numpy()
            back_rows.append({'image':files[i].stem,'PSNR':float(peak_signal_noise_ratio(ref,bpn,data_range=1)),
                              'SSIM':float(structural_similarity(ref,bpn,data_range=1,channel_axis=-1))})
            rows.append({'image':files[i].stem,'PSNR':float(peak_signal_noise_ratio(ref,rec,data_range=1)),
                         'SSIM':float(structural_similarity(ref,rec,data_range=1,channel_axis=-1)),
                         'relative_iterate_change':res[-1]})
            print(f"project model {i+1}/{len(xs)}: {rows[-1]}",flush=True)
    a.out.mkdir(parents=True,exist_ok=True)
    # These exact clean patches and observations are consumed by every comparator.
    np.savez_compressed(a.out/'matched_inputs.npz',clean=xs.numpy(),measurement=ys.numpy(),noise=noise.numpy(),
                        image_ids=np.array([p.stem for p in files]),kernel=op.kernel.numpy())
    np.save(a.out/'project_restored.npy',np.stack(preds))
    np.save(a.out/'backprojection_restored.npy',np.stack(backprojection))
    with (a.out/'project_metrics.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    report={'operator':'normalized 25x25 Gaussian blur, sigma=1.6, circular; exact same A for all methods',
      'noise_std':a.noise_std,'noise_seed':a.seed,'images':len(rows),'crop_protocol':'center 64x64 crop from each of first held-out BSDS500 test images',
      'image_model':'all stride-8 periodic patches, overlap-averaged','PnP_FBS_iterations':a.iterations,'gamma':1.0,
      'development_test_image_excluded':'100007','patch_denoiser_contraction_bound':model.contraction_bound,'mean_PSNR':float(np.mean([r['PSNR'] for r in rows])),
      'mean_SSIM':float(np.mean([r['SSIM'] for r in rows])),'per_image':rows}
    (a.out/'project_metrics.json').write_text(json.dumps(report,indent=2))
    back_report={'method':'Adjoint/backprojection baseline','operator':'same normalized 25x25 Gaussian sigma=1.6 circular A','noise_std':a.noise_std,
      'matched_images':len(back_rows),'mean_PSNR':float(np.mean([r['PSNR'] for r in back_rows])),'mean_SSIM':float(np.mean([r['SSIM'] for r in back_rows])),'per_image':back_rows}
    (a.out/'backprojection_metrics.json').write_text(json.dumps(back_report,indent=2))
    print('FINAL',json.dumps(report,indent=2),flush=True)
if __name__=='__main__': main()
