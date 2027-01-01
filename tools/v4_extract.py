"""Matched frozen-backbone controls for v3_full. No adoption labels used for extraction."""
from pathlib import Path
import gc
import torch
import numpy as np
from huggingface_hub.constants import HF_HUB_CACHE
from transformers import AutoModel, AutoTokenizer
from v3_full import available, ROOT, development_rows


@torch.inference_mode()
def extract(rows, vision, dest):
    available()
    if vision:
        model_id='facebook/dinov2-base'
        have=np.flatnonzero(rows.PhotoAmt.to_numpy()>0)
        pixels=np.load(ROOT/'encoders/first_pixels.npy',mmap_mode='r')
        assert len(pixels)==len(have)
        mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
        std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
        widths=[112,224]
    else:
        model_id=Path(HF_HUB_CACHE)/'models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2/snapshots/e62509716f15c5fd03a6fd3156a4bc5e43f83f26'
        tok=AutoTokenizer.from_pretrained(model_id,local_files_only=True)
        have=np.arange(len(rows))
        texts=rows.Description.fillna('').tolist()
        widths=[96,256]
    model=AutoModel.from_pretrained(model_id,local_files_only=True).cuda().eval()
    for width in widths:
        name=('vision' if vision else 'language')+str(width)
        file=dest/(name+'.npz')
        z=np.zeros((len(rows),model.config.hidden_size),dtype='f')
        for i in range(0,len(have),48):
            idx=have[i:i+48]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                if vision:
                    x=torch.from_numpy(pixels[i:i+48].copy()).cuda().permute(0,3,1,2).float()/255
                    if width==112:
                        x=torch.nn.functional.avg_pool2d(x,2)
                    v=model(pixel_values=(x-mean)/std).last_hidden_state[:,0]
                else:
                    batch=tok(texts[i:i+48],padding='max_length',max_length=width,
                              truncation=True,return_tensors='pt').to('cuda')
                    mask=batch['attention_mask'].unsqueeze(-1)
                    v=(model(**batch).last_hidden_state*mask).sum(1)/mask.sum(1)
            z[idx]=v.float().cpu().numpy()
        assert np.isfinite(z).all()
        np.savez(file,pet=rows.PetID.to_numpy(str),x=z)
        print(name,'complete',flush=True)


if __name__=='__main__':
    torch.set_num_threads(3)
    dest=ROOT/'v4_control'
    dest.mkdir(exist_ok=True)
    rows=development_rows()
    for vision in (True,False):
        extract(rows,vision,dest)
        gc.collect()
        torch.cuda.empty_cache()
