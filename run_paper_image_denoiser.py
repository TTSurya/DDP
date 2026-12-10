"""Train a patch AWGN denoiser, then restore whole images with paper PnP-FBS."""
from __future__ import annotations
import argparse, csv, json, random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.utils.data import DataLoader
from run_bsd500_restoration import RandomPatchDataset
from image_denoiser import ContractivePatchDenoiser, PaperImageDenoiser, GaussianBlurOperator, pnp_fbs

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/BSDS500/BSR/BSDS500/data/images'

def load_rgb(path):
    with Image.open(path) as im:
        a=np.asarray(im.convert('RGB'), dtype=np.float32)/255
    return torch.from_numpy(a.copy()).permute(2,0,1).unsqueeze(0)

def save_rgb(t, path):
    a=(t.detach().clamp(0,1)[0].permute(1,2,0).cpu().numpy()*255).round().astype(np.uint8)
    Image.fromarray(a).save(path)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--epochs',type=int,default=5); ap.add_argument('--samples-per-epoch',type=int,default=1024)
    ap.add_argument('--batch-size',type=int,default=8); ap.add_argument('--depth',type=int,default=30)
    ap.add_argument('--lr',type=float,default=1e-4); ap.add_argument('--noise-std',type=float,default=.04)
    ap.add_argument('--threshold-init',type=float,default=-.05)
    ap.add_argument('--seed',type=int,default=41); ap.add_argument('--stride',type=int,default=8)
    ap.add_argument('--patch-batch-size',type=int,default=256); ap.add_argument('--iterations',type=int,default=5)
    ap.add_argument('--test-images',type=int,default=1); ap.add_argument('--output-dir',type=Path,default=ROOT/'outputs/paper_gaussian25_sigma1p6')
    ap.add_argument('--resume',action='store_true')
    a=ap.parse_args(); random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type=='cpu': torch.set_num_threads(min(4,torch.get_num_threads()))
    a.output_dir.mkdir(parents=True,exist_ok=True)
    ckpt=a.output_dir/'patch_denoiser.pth'
    model=ContractivePatchDenoiser(a.depth,a.noise_std,threshold_init=a.threshold_init).to(device)
    history=[]
    if a.resume and ckpt.exists():
        model.load_state_dict(torch.load(ckpt,map_location=device,weights_only=True))
        history=json.loads((a.output_dir/'training_history.json').read_text()) if (a.output_dir/'training_history.json').exists() else []
    else:
        ds=RandomPatchDataset(DATA/'train',samples=a.samples_per_epoch,seed=a.seed,augment=True)
        loader=DataLoader(ds,batch_size=a.batch_size,shuffle=False,num_workers=0)
        opt=torch.optim.Adam(model.parameters(),lr=a.lr)
        for epoch in range(a.epochs):
            ds.set_epoch(epoch); model.train(); losses=[]
            for clean in loader:
                clean=clean.to(device); noisy=clean+torch.randn_like(clean)*a.noise_std
                pred=model(noisy); loss=F.mse_loss(pred,clean)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss.detach()))
            row={'epoch':epoch+1,'train_mse':float(np.mean(losses)),'train_psnr':float(-10*np.log10(np.mean(losses)))}
            history.append(row); print(json.dumps(row),flush=True)
            torch.save(model.state_dict(),ckpt)
            (a.output_dir/'training_history.json').write_text(json.dumps(history,indent=2))
    model.eval()
    # The first test image was used only for a discarded initialization check;
    # exclude it from every reported metric and comparison input.
    paths=sorted((DATA/'test').glob('*.jpg'))[1:a.test_images+1]
    # Every image uses a deterministic independent noise draw; the saved noisy
    # observation is also fed identically to all matched comparators.
    rng=torch.Generator(device='cpu').manual_seed(a.seed+1000)
    outrows=[]; vis=a.output_dir/'images'; vis.mkdir(exist_ok=True)
    for idx,path in enumerate(paths):
        clean=load_rgb(path).to(device)
        op=GaussianBlurOperator(size=clean.shape[-2:],device=device)
        noise=torch.randn(clean.shape,generator=rng).to(device)*a.noise_std
        y=op.forward(clean)+noise
        den=PaperImageDenoiser(model,a.stride,a.patch_batch_size).to(device)
        pred,residuals=pnp_fbs(op,den,y,a.iterations,gamma=1.0)
        pred=pred.clamp(0,1); backprojection=op.adjoint(y).clamp(0,1)
        ref=clean[0].permute(1,2,0).cpu().numpy(); rec=pred[0].permute(1,2,0).cpu().numpy()
        bp=backprojection[0].permute(1,2,0).cpu().numpy()
        obs=y[0].permute(1,2,0).cpu().numpy()
        row={'image':path.stem,'width':clean.shape[-1],'height':clean.shape[-2],
             'dirty_observation_psnr':float(peak_signal_noise_ratio(ref,obs,data_range=1)),
             'dirty_backprojection_psnr':float(peak_signal_noise_ratio(ref,bp,data_range=1)),
             'restored_psnr':float(peak_signal_noise_ratio(ref,rec,data_range=1)),
             'dirty_observation_ssim':float(structural_similarity(ref,np.clip(obs,0,1),data_range=1,channel_axis=-1)),
             'dirty_backprojection_ssim':float(structural_similarity(ref,bp,data_range=1,channel_axis=-1)),
             'restored_ssim':float(structural_similarity(ref,rec,data_range=1,channel_axis=-1)),
             'final_relative_iterate_change':residuals[-1], 'iterations':a.iterations}
        outrows.append(row); stem=path.stem
        save_rgb(clean,vis/f'{stem}_clean.png'); save_rgb(y,vis/f'{stem}_dirty.png'); save_rgb(backprojection,vis/f'{stem}_backprojection.png'); save_rgb(pred,vis/f'{stem}_reconstruction.png')
        (a.output_dir/f'{stem}_iteration_residuals.json').write_text(json.dumps(residuals,indent=2))
        print(json.dumps(row),flush=True)
    mean={k:float(np.mean([r[k] for r in outrows])) for k in ('dirty_observation_psnr','dirty_backprojection_psnr','restored_psnr','dirty_observation_ssim','dirty_backprojection_ssim','restored_ssim')}
    summary={'model':'30-layer contractive wavelet patch denoiser + stride-8 full-image overlap-average denoiser + PnP-FBS',
      'operator':'normalized 25x25 Gaussian PSF, sigma=1.6, circular boundary',
      'noise_std':a.noise_std,'sigma_max_A':float(op.sigma_max),'sigma_min_A':float(op.sigma_min),'gamma':1.0,'gradient_step_lipschitz_bound':float(max(abs(1-op.sigma_min**2),abs(1-op.sigma_max**2))),'training':{'dataset':'BSD500 train split','method':'random 64x64 clean patches + AWGN; supervised denoising MSE','epochs':a.epochs,'samples_per_epoch':a.samples_per_epoch,'batch_size':a.batch_size,'depth':a.depth,'stride':a.stride,'threshold_raw_initialization':a.threshold_init},
      'evaluation':{'dataset':'BSD500 test split','images':len(outrows),'full_resolution':True,'iterations':a.iterations,'gamma':1.0,'patches_per_pixel':(64//a.stride)**2},
      'patch_denoiser_contraction_bound':model.contraction_bound,'per_image':outrows,'mean':mean}
    (a.output_dir/'metrics.json').write_text(json.dumps(summary,indent=2))
    if outrows:
        with (a.output_dir/'per_image_metrics.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(outrows[0]));w.writeheader();w.writerows(outrows)
    print('FINAL',json.dumps(summary,indent=2),flush=True)
if __name__=='__main__': main()
