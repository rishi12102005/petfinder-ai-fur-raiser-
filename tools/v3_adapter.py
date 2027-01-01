"""Compare a linear probe and trainable residual adapters on frozen embeddings."""
import json
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from kernel_screen import ROOT, development_rows, metrics


class Adapter(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.path = nn.Sequential(nn.Linear(width,48),nn.GELU(),nn.Dropout(.35),nn.Linear(48,width))
        nn.init.zeros_(self.path[-1].weight)
        nn.init.zeros_(self.path[-1].bias)

    def forward(self,x):
        return x+self.path(x)


def main():
    rows = development_rows()
    y = (rows.AdoptionSpeed>=3).to_numpy(int)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(3)
    def read(file,keys):
        with np.load(ROOT/file) as z:
            np.testing.assert_array_equal(z['pet'], rows.PetID.to_numpy(str))
            return [z[k].astype('f') for k in keys]
    vectors = read('ceiling/text_features.npz',['text'])+read('ceiling/image_features.npz',['dino','siglip'])
    target = torch.tensor(y,dtype=torch.float32,device=dev)
    scores = {k:np.full(len(y),np.nan) for k in ('linear','adapted')}
    for fold,(tr,va) in enumerate(GroupKFold(5).split(rows,y,rows.RescuerID)):
        blocks = []
        for i,v in enumerate(vectors):
            train = tr if not i else tr[rows.PhotoAmt.to_numpy()[tr]>0]
            x = StandardScaler().fit(v[train]).transform(v).clip(-5,5)
            if i:
                x[rows.PhotoAmt.to_numpy()==0]=0
            blocks.append(torch.tensor(x,device=dev))
        for key,p in scores.items():
            torch.manual_seed(105+fold)
            head = nn.Sequential(nn.Dropout(.5),nn.Linear(sum(x.size(1) for x in blocks),1)).to(dev)
            adapters = nn.ModuleList([Adapter(x.size(1)) if key=='adapted' else nn.Identity() for x in blocks]).to(dev)
            opt = torch.optim.AdamW([*head.parameters(),*adapters.parameters()],lr=.00035,weight_decay=.1)
            def forward(idx):
                return head(torch.cat([a(x[idx]) for a,x in zip(adapters,blocks)],dim=1)).flatten()
            rng = np.random.default_rng(101+fold)
            for _ in range(6):
                for batch in np.array_split(rng.permutation(tr),40):
                    loss = nn.functional.binary_cross_entropy_with_logits(forward(batch),target[batch])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            head.eval()
            adapters.eval()
            with torch.no_grad():
                p[va] = forward(va).sigmoid().cpu().numpy()
    scores['guarded'], = read('kernel_screen/oof.npz',['guarded'])
    for name in ('linear','adapted'):
        scores[name+'_blend'] = .85*scores['guarded']+.15*scores[name]
    report = {'device':dev}
    for k,p in scores.items():
        assert np.isfinite(p).all()
        report[k] = metrics(y,p)
        print(k,report[k]['accuracy'],report[k]['auc'],report[k]['brier'])
    (ROOT/'v3_adapter.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
