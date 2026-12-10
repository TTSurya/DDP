"""Overlap-add full-image reconstruction with the A-conditioned patch model."""
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from image_denoiser import GaussianBlurOperator
from linear_inverse import ContractiveInverseNet

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/BSDS500/BSR/BSDS500/data/images/test"
OUT = ROOT / "outputs/matched_A_supervised_gaussian25"

def load(path, device):
    with Image.open(path) as im:
        arr = np.asarray(im.convert('RGB'), dtype=np.float32) / 255.
    return torch.from_numpy(arr.copy()).permute(2,0,1).unsqueeze(0).to(device)

def save(t, path):
    arr = (t[0].detach().clamp(0,1).cpu().permute(1,2,0).numpy()*255).round().astype(np.uint8)
    Image.fromarray(arr).save(path)

def tukey_window(n, alpha=.5):
    if alpha <= 0: return torch.ones(n)
    w = torch.ones(n)
    edge = int(alpha*(n-1)/2)
    if edge:
        t = torch.arange(edge, dtype=torch.float32)
        vals = .5*(1+torch.cos(math.pi*(2*t/(alpha*(n-1))-1)))
        # Symmetric smooth taper, with a small positive floor for periodic edges.
        w[:edge] = vals.clamp_min(.02)
        w[-edge:] = vals.flip(0).clamp_min(.02)
    return w

@torch.inference_mode()
def restore(model, op_patch, y, stride, batch_size):
    _, c, h, w = y.shape
    p = 64
    ys = list(range(0, h, stride)); xs = list(range(0, w, stride))
    coords = [(yy,xx) for yy in ys for xx in xs]
    accum = torch.zeros_like(y)
    # One shared coverage map broadcasts over RGB channels.
    weights = torch.zeros((1,1,h,w),device=y.device,dtype=y.dtype)
    accum_flat=accum[0].reshape(c,-1); weights_flat=weights[0,0].reshape(-1)
    py = torch.arange(p, device=y.device); px = torch.arange(p, device=y.device)
    tw = tukey_window(p).to(y.device)
    win = (tw[:,None]*tw[None,:]).clamp_min(.02).view(1,1,p,p)
    for start in range(0, len(coords), batch_size):
        group = coords[start:start+batch_size]
        patches=[]
        for yy,xx in group:
            rows=(yy+py)%h; cols=(xx+px)%w
            patches.append(y.index_select(-2,rows).index_select(-1,cols)[0])
        batch=torch.stack(patches)
        init=op_patch.adjoint(batch)
        pred=model(init,batch,op_patch).clamp(0,1)
        for (yy,xx), patch in zip(group,pred):
            rows=(yy+py)%h; cols=(xx+px)%w
            # Accumulate periodic patch estimates with the paper's Tukey taper.
            idx=(rows[:,None]*w+cols[None,:]).reshape(1,-1)
            idx_c=idx.expand(c,-1)
            weighted=(patch*win[0]).reshape(c,-1)
            accum_flat.scatter_add_(1,idx_c,weighted)
            weights_flat.scatter_add_(0,idx.reshape(-1),win.reshape(-1))
    return accum / weights.clamp_min(1e-8)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--checkpoint',type=Path,default=OUT/'checkpoint.pth')
    ap.add_argument('--stride',type=int,default=16)
    ap.add_argument('--patch-batch-size',type=int,default=4)
    ap.add_argument('--images',type=int,default=6)
    ap.add_argument('--noise-std',type=float,default=.04)
    ap.add_argument('--seed',type=int,default=2028)
    a=ap.parse_args()
    torch.set_num_threads(min(4,torch.get_num_threads()))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    patch_op=GaussianBlurOperator((64,64),25,1.6,device)
    model=ContractiveInverseNet((64,64),patch_op.sigma_max,patch_op.sigma_min,depth=10,levels=3).to(device)
    model.load_state_dict(torch.load(a.checkpoint,map_location=device,weights_only=True)); model.eval()
    ids=np.load(ROOT/'outputs/paper_gaussian25_sigma1p6/comparison/matched_inputs.npz')['image_ids'].tolist()
    paths=[DATA/f'{im}.jpg' for im in ids[:a.images]]
    missing=[str(p) for p in paths if not p.exists()]
    if missing: raise FileNotFoundError(missing)
    dest=OUT/'full_image_outputs'; dest.mkdir(parents=True,exist_ok=True)
    rng=torch.Generator(device='cpu').manual_seed(a.seed)
    rows=[]
    for path in paths:
        clean=load(path,device); h,w=clean.shape[-2:]
        op=GaussianBlurOperator((h,w),25,1.6,device)
        noise=torch.randn(clean.shape,generator=rng).to(device)*a.noise_std
        y=op.forward(clean)+noise
        bp=op.adjoint(y)
        estimate=restore(model,patch_op,y,a.stride,a.patch_batch_size)
        ref=clean[0].cpu().permute(1,2,0).numpy()
        def metrics(t, raw_psnr=False):
            im=t[0].detach().cpu().permute(1,2,0).numpy()
            psnr_image=im if raw_psnr else np.clip(im,0,1)
            return (float(peak_signal_noise_ratio(ref,psnr_image,data_range=1)),
                    float(structural_similarity(ref,np.clip(im,0,1),data_range=1,channel_axis=-1)))
        yscore=metrics(y,raw_psnr=True); bscore=metrics(bp); score=metrics(estimate)
        rows.append({'image':path.stem,'height':h,'width':w,'input_psnr':yscore[0],
                     'input_ssim':yscore[1],'backprojection_psnr':bscore[0],
                     'backprojection_ssim':bscore[1],'restored_psnr':score[0],
                     'restored_ssim':score[1],'patch_stride':a.stride,
                     'patch_count':math.ceil(h/a.stride)*math.ceil(w/a.stride)})
        save(clean,dest/f'{path.stem}_clean.png'); save(y,dest/f'{path.stem}_blurred_noisy.png')
        save(estimate,dest/f'{path.stem}_restored.png')
        print(json.dumps(rows[-1]),flush=True)
    mean={k:float(np.mean([r[k] for r in rows])) for k in
          ('input_psnr','input_ssim','backprojection_psnr','backprojection_ssim','restored_psnr','restored_ssim')}
    report={'method':'A-conditioned 10-layer contractive patch inverse model; periodic patch extraction and Tukey overlap-add',
      'operator':'normalized 25x25 Gaussian PSF, sigma=1.6, circular boundary',
      'noise_std':a.noise_std,'checkpoint':str(a.checkpoint),'images':len(rows),
      'patch_size':64,'stride':a.stride,'patch_batch_size':a.patch_batch_size,
      'patch_aggregation':'Tukey-window overlap-add with periodic wraparound',
      'mean':mean,'per_image':rows,
      'caveat':'The patch model uses the same local circular A as training. Cropped patches from a full-image blur include context outside each patch; overlap-add reduces edge influence but does not make these patchwise local problems identical to global A.'}
    (OUT/'full_image_metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    with (OUT/'full_image_metrics.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    # A compact clean / observation / reconstruction figure for the report/deck.
    first=rows[0]['image']; paths=[dest/f'{first}_clean.png',dest/f'{first}_blurred_noisy.png',dest/f'{first}_restored.png']
    panels=[Image.open(p).convert('RGB') for p in paths]
    panel_w=440; panel_h=320; header_h=38
    canvas=Image.new('RGB',(3*panel_w, panel_h+header_h),(248,247,243)); draw=ImageDraw.Draw(canvas)
    labels=['Clean reference', 'Blurred + noisy input', 'A-matched patch reconstruction']
    for i,(im,label) in enumerate(zip(panels,labels)):
        im.thumbnail((panel_w,panel_h),Image.Resampling.LANCZOS)
        x=i*panel_w+(panel_w-im.width)//2; y=header_h+(panel_h-im.height)//2
        canvas.paste(im,(x,y)); draw.text((i*panel_w+14,10),label,fill=(20,40,62))
    canvas.save(OUT/'full_image_comparison.png')
    print('SUMMARY',json.dumps(report,indent=2),flush=True)

if __name__=='__main__': main()
