"""Local V9 inference. python tools/v9_predict.py profile.json [first.jpg other.jpg ...]"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from v9 import FIELDS,OUT,inputs,predict


def encode(description,paths):
    import torch
    from transformers import AutoModel,AutoTokenizer
    from ceiling_embed import prepare,ENCODERS
    from PIL import Image
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(3)
    def load(name,**opts):
        model=AutoModel.from_pretrained(name,local_files_only=True,**opts).to(device).eval()
        return model.half() if device=='cuda' else model
    with torch.inference_mode():
        name='intfloat/multilingual-e5-base'
        rev='d128750597153bb5987e10b1c3493a34e5a4502a'
        tok=AutoTokenizer.from_pretrained(name,revision=rev,local_files_only=True)
        net=load(name,revision=rev,use_safetensors=True)
        batch=tok(['query: '+description],truncation=True,max_length=512,return_tensors='pt').to(device)
        h=net(**batch).last_hidden_state.float()
        mask=batch['attention_mask'].unsqueeze(-1)
        emb={'text':torch.nn.functional.normalize((h*mask).sum(1)/mask.sum(1),dim=1).cpu().numpy()}
        del net
        images=[]
        for path in paths:
            with Image.open(path) as img:
                images.append(prepare(img.convert('RGB')))
        for key,name in ENCODERS.items():
            if not images:
                emb[key]=emb[key+'_lead']=np.zeros((1,768),dtype='f')
                continue
            net=load(name)
            if key=='siglip':
                net=net.vision_model
            vectors=[]
            for image in images:
                out=net(pixel_values=image[key][None].to(device=device,dtype=net.dtype))
                v=out.pooler_output if key=='siglip' else out.last_hidden_state[:,0]
                vectors.append(v.float().cpu().numpy())
            emb[key]=np.mean(vectors,axis=0)
            emb[key+'_lead']=vectors[0]
            del net
    return emb


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('profile',type=Path)
    cli.add_argument('images',nargs='*',type=Path)
    args=cli.parse_args()
    row=json.loads(args.profile.read_text(encoding='utf-8-sig'))
    row.setdefault('PhotoAmt',len(args.images))
    if row['PhotoAmt']!=len(args.images):
        raise ValueError('Supply all photos, lead photo first')
    if not all(k in row and np.isfinite(float(row[k])) and float(row[k])>=0 for k in FIELDS):
        raise ValueError('Incomplete numeric profile')
    if row['Type'] not in [1,2] or row['Quantity']<1:
        raise ValueError('Invalid species or quantity')
    row.setdefault('Name','')
    row.setdefault('Description','')
    emb=encode(row['Description'],args.images)
    x,text=inputs(pd.DataFrame([row]),emb)
    p,m=predict(joblib.load(OUT/'adoption.joblib'),x,text,emb,np.array([0]))
    print(json.dumps(dict(long_wait=float(p[0]),separate_speed_distribution=m[0].tolist()),allow_nan=False))


if __name__=='__main__':
    with threadpool_limits(limits=3):
        main()
