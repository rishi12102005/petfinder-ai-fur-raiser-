"""Full-backbone development screen. One epoch per rescuer-disjoint fold."""
import gc
import json
import time
import subprocess
import psutil
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from sklearn.model_selection import GroupKFold
from kernel_screen import ROOT, development_rows, metrics


def available():
    while True:
        free, use = map(int, subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu',
                            '--format=csv,noheader,nounits'],text=True).splitlines()[0].split(','))
        ram = psutil.virtual_memory().available/2**30
        if free>=4900 and use<25 and ram>=3.2:
            return
        time.sleep(45)


def train(name, rows, y, splits, dest):
    vision = name=='vision'
    model_id = 'facebook/dinov2-base' if vision else (
        'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
    if not vision:
        from huggingface_hub.constants import HF_HUB_CACHE
        from pathlib import Path
        model_id = (Path(HF_HUB_CACHE)/('models--'+model_id.replace('/','--'))/
                    'snapshots/e62509716f15c5fd03a6fd3156a4bc5e43f83f26')
    have = rows.PhotoAmt.to_numpy()>0 if vision else np.ones(len(y),bool)
    if vision:
        pixels = np.load(ROOT/'encoders/first_pixels.npy',mmap_mode='r')
        assert len(pixels)==have.sum()
        lookup = have.cumsum()-1
        mean = torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
        std = torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    else:
        tok = AutoTokenizer.from_pretrained(model_id,local_files_only=True)
        data = tok(rows.Description.fillna('').tolist(),padding='max_length',truncation=True,
                   max_length=96,return_tensors='pt')
    for fold,(tr,va) in enumerate(splits):
        file = dest/f'{name}_{fold}.npz'
        tr,va = tr[have[tr]],va[have[va]]
        if file.exists():
            with np.load(file) as z:
                np.testing.assert_array_equal(z['ids'],rows.PetID.to_numpy(str)[va])
            continue
        available()
        torch.manual_seed(275+fold)
        net = AutoModel.from_pretrained(model_id,local_files_only=True).cuda()
        assert all(p.requires_grad for p in net.parameters())
        head = torch.nn.Linear(net.config.hidden_size,1).cuda()
        opt = torch.optim.AdamW([dict(params=net.parameters(),lr=1e-5),
                                 dict(params=head.parameters(),lr=.001)],weight_decay=.01,fused=True)
        def forward(idx):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                if vision:
                    x = torch.from_numpy(pixels[lookup[idx]]).cuda().permute(0,3,1,2).float()/255
                    x = torch.nn.functional.avg_pool2d(x,2)
                    features = net(pixel_values=(x-mean)/std).last_hidden_state[:,0]
                else:
                    batch = {k:v[idx].cuda() for k,v in data.items()}
                    hidden = net(**batch).last_hidden_state
                    mask = batch['attention_mask'].unsqueeze(-1)
                    features = (hidden*mask).sum(1)/mask.sum(1)
                return head(features).flatten().float()
        net.train()
        order = np.random.default_rng(275+fold).permutation(tr)
        for start in range(0,len(order),32):
            idx = order[start:start+32]
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(forward(idx),torch.tensor(y[idx],device='cuda',dtype=torch.float32))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat([forward(va[i:i+32]).sigmoid() for i in range(0,len(va),32)]).cpu().numpy()
        assert np.isfinite(pred).all()
        np.savez(file,ids=rows.PetID.to_numpy(str)[va],pred=pred)
        print(name,fold,'complete',flush=True)
        del net,head,opt,loss,forward
        gc.collect()
        torch.cuda.empty_cache()


def main():
    torch.set_num_threads(3)
    rows=development_rows()
    y=(rows.AdoptionSpeed>=3).to_numpy(int)
    dest=ROOT/'v3_full'
    dest.mkdir(exist_ok=True)
    splits=list(GroupKFold(5).split(rows,y,rows.RescuerID))
    with np.load(ROOT/'kernel_screen/oof.npz') as old:
        np.testing.assert_array_equal(old['pet'],rows.PetID.to_numpy(str))
        scores={'guarded':old['guarded'],'profile':old['profile']}
    for name in ('vision','language'):
        available()
        train(name,rows,y,splits,dest)
        p=scores['profile'].copy()
        for i,(_,va) in enumerate(splits):
            if name=='vision':
                va=va[rows.PhotoAmt.to_numpy()[va]>0]
            with np.load(dest/f'{name}_{i}.npz') as z:
                p[va]=z['pred']
        scores[name]=p
    scores['blend']=.8*scores['guarded']+.1*(scores['vision']+scores['language'])
    report={k:metrics(y,p) for k,p in scores.items()}
    (dest/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report)


if __name__=='__main__':
    main()
