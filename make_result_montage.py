"""Arrange the saved clean, dirty, and restored image results for the report."""
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/paper_gaussian25_sigma1p6'
def main():
    metrics=json.loads((OUT/'metrics.json').read_text(encoding='utf-8'))
    row=metrics['per_image'][0]; stem=row['image']; src=OUT/'images'
    files=[src/f'{stem}_clean.png',src/f'{stem}_dirty.png',src/f'{stem}_reconstruction.png']
    imgs=[Image.open(p).convert('RGB') for p in files]
    w,h=imgs[0].size; margin=20; title_h=48; header_h=38
    font_path=r'C:\Windows\Fonts\arial.ttf'
    font=ImageFont.truetype(font_path,24); small=ImageFont.truetype(font_path,18)
    canvas=Image.new('RGB',(3*w+4*margin, title_h+header_h+h+2*margin),'white'); d=ImageDraw.Draw(canvas)
    d.text((margin,8),f"BSD500 test image {stem} | Gaussian blur σ=1.6 | AWGN σ=0.04",font=font,fill='#14283E')
    labels=['Clean reference',f"Dirty observation y  |  {row['dirty_observation_psnr']:.2f} dB",f"PnP reconstruction  |  {row['restored_psnr']:.2f} dB"]
    for i,(im,label) in enumerate(zip(imgs,labels)):
        x=margin+i*(w+margin); d.text((x,title_h),label,font=small,fill='#1F2D3A'); canvas.paste(im,(x,title_h+header_h))
    canvas.save(OUT/'qualitative_triptych.png',quality=95)
    print(OUT/'qualitative_triptych.png')
if __name__=='__main__': main()
