"""Choose the starting wavelet threshold using validation images only."""
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio
from image_denoiser import ContractivePatchDenoiser

ROOT=Path(__file__).resolve().parent
def main():
    torch.set_num_threads(4); paths=sorted((ROOT/'data/BSDS500/BSR/BSDS500/data/images/val').glob('*.jpg'))[:12]
    xs=[]
    for path in paths:
        with Image.open(path) as im: a=np.asarray(im.convert('RGB'),dtype=np.float32)/255
        h,w=a.shape[:2]; y=(h-64)//2; x=(w-64)//2
        xs.append(torch.from_numpy(a[y:y+64,x:x+64].copy()).permute(2,0,1))
    clean=torch.stack(xs); gen=torch.Generator(device='cpu').manual_seed(7123); noisy=clean+torch.randn(clean.shape,generator=gen)*.04
    rows=[]
    for init in (-.10,-.05,0.0):
        model=ContractivePatchDenoiser(depth=30,noise_std=.04,threshold_init=init).eval()
        with torch.no_grad(): pred=model(noisy).clamp(0,1)
        scores=[peak_signal_noise_ratio(x.permute(1,2,0).numpy(),z.permute(1,2,0).numpy(),data_range=1) for x,z in zip(clean,pred)]
        rows.append({'raw_threshold_initialization':init,'mean_validation_psnr':float(np.mean(scores))})
    selected=max(rows,key=lambda r:r['mean_validation_psnr'])['raw_threshold_initialization']
    report={'selection_split':'BSD500 validation','images':len(paths),'noise_std':.04,'noise_seed':7123,'candidates':rows,'selected_raw_initialization':selected}
    out=ROOT/'outputs/paper_gaussian25_sigma1p6'; out.mkdir(parents=True,exist_ok=True); (out/'threshold_init_selection.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
