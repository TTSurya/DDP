"""Assemble matched local model and pretrained-model comparison metrics."""
import csv,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/paper_gaussian25_sigma1p6/comparison'
models=['project_metrics','backprojection_metrics','usrnet_metrics','dsdnet_metrics']
rows=[]
for name in models:
    p=OUT/f'{name}.json'
    if p.exists():
        d=json.loads(p.read_text())
        method=d.get('method') or ('Project patch denoiser + PnP-FBS' if name=='project_metrics' else name.replace('_metrics',''))
        notes=('10 PnP-FBS iterations' if name=='project_metrics' else 'classical adjoint baseline' if name=='backprojection_metrics' else d.get('prior_training_domain','official pretrained checkpoint'))
        rows.append({'method':method,
          'PSNR_dB':d['mean_PSNR'],'SSIM':d['mean_SSIM'],'images':d.get('images',d.get('matched_images')),
          'iterations':d.get('iterations',d.get('NFE',d.get('PnP_FBS_iterations'))),'operator_mapping_max_error':d.get('operator_mapping_max_error'),
          'notes':notes})
# Include the optional fixed-A patch inverse when its completed metrics exist.
matched_path=ROOT/'outputs/matched_A_supervised_gaussian25/metrics.json'
if matched_path.exists():
    d=json.loads(matched_path.read_text())
    ev=d['evaluation']
    rows.append({'method':'A-conditioned contractive patch inverse (trained on Ax+n)',
      'PSNR_dB':ev['PSNR_dB'],'SSIM':ev['SSIM'],'images':ev.get('images'),
      'iterations':d.get('training',{}).get('depth'),
      'operator_mapping_max_error':0.0,
      'notes':'10-layer supervised patch inverse; same six crops and saved observations'})
rows.sort(key=lambda r:r['PSNR_dB'],reverse=True)
protocol={'dataset':'held-out BSD500 test images; first test image 100007 excluded after a discarded initialization check',
 'patches':'six center 64x64 RGB crops from test images 100039 onward','operator':'normalized 25x25 Gaussian PSF, sigma=1.6, periodic/circular convolution',
 'noise_std':.04,'noise_seed':2028,'same_observations_for_all_methods':True,
 'pretrained_models_retrained':False,'interpretation':'Matched test operator, crops, noise, and noise draws; prior training data/objectives differ. This small comparison is not a published benchmark.'}
summary={'protocol':protocol,'results_sorted_by_psnr':rows,
 'excluded_methods':{'DiffPIR':'The exact-A attempt produced visibly noise-like reconstructions. Its metrics are retained as diagnostics and excluded until this inference output is independently verified.'}}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
if rows:
 with (OUT/'summary.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(OUT/'README.md').write_text('# Matched Gaussian-blur comparison\n\nReported methods use the same six held-out BSD500 crops, normalized 25x25 Gaussian PSF (sigma=1.6), circular boundaries, noise sigma=0.04, and identical noise draws. USRNet and DSDNet+ use their released non-blind deblurring paths; their pretrained weights are unchanged and use different priors/training data. The optional A-conditioned patch inverse is trained on Ax+n with this same operator and is evaluated on the exact saved observations. This is a small project-specific comparison, not a paper benchmark or an equal-data SOTA ranking.\n\nThe DiffPIR attempt used the exact operator mapping but produced visibly noise-like output; its metrics are retained as a diagnostic and excluded from the summary until that inference path is independently verified.\n\nSee `summary.csv`, `summary.json`, and per-method metric files. Operator mapping errors are recorded for pretrained methods.\n',encoding='utf-8')
print(json.dumps(summary,indent=2))
