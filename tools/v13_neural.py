"""V13: gated multimodal neural classifier with auxiliary adoption-time distribution."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tools import v9
from tools.synthetic_trial import metrics

FIELDS = "Type Breed1 Breed2 State Color1 Color2 Color3 MaturitySize FurLength Gender Health Vaccinated Dewormed Sterilized".split()
MODES = ("text", "dino", "siglip", "dino_lead", "siglip_lead")
OUT = v9.DATA / "review/v13_neural"


class Fusion(nn.Module):
    def __init__(self, sizes, numeric, widths):
        super().__init__()
        self.tables = nn.ModuleList(nn.Embedding(n, 6, padding_idx=0) for n in sizes)
        self.profile = nn.Sequential(nn.Linear(numeric+6*len(sizes), 64),
                                     nn.LayerNorm(64), nn.SiLU(), nn.Dropout(.2), nn.Linear(64, 32))
        self.project = nn.ModuleList(nn.Sequential(nn.Dropout(.4), nn.Linear(w, 32),
                                                  nn.LayerNorm(32), nn.SiLU()) for w in widths)
        self.gate = nn.Linear(32, len(widths))
        self.head = nn.Sequential(nn.Linear(96, 48), nn.LayerNorm(48), nn.SiLU(),
                                  nn.Dropout(.3), nn.Linear(48, 6))

    def forward(self, cats, nums, valid, *modes):
        z = self.profile(torch.cat([nums]+[t(cats[:, i]) for i,t in enumerate(self.tables)], 1))
        tokens = torch.stack([layer(x) for layer,x in zip(self.project, modes)], 1)
        weights = self.gate(z).masked_fill(~valid, -1e6).softmax(1).masked_fill(~valid, 0)
        context = (tokens * weights.unsqueeze(-1)).sum(1)
        return self.head(torch.cat([z, context, z*context], 1))


def prepare(d, emb, tr, device, stats=None):
    num = d["Age Quantity Fee PhotoAmt VideoAmt".split()].copy()
    text = d.Description.fillna("").str.strip()
    num["length"] = text.str.len()
    num["words"] = text.str.count(r"w+")
    num["han"] = text.str.count("[一-鿿]")
    num["named"] = d.Name.fillna("").str.strip().ne("").astype(float)
    num["cost"] = d.Fee / d.Quantity.clip(lower=1)
    num["photos"] = d.PhotoAmt / d.Quantity.clip(lower=1)
    valid = np.column_stack([text.ne("")]+[d.PhotoAmt.gt(0)]*4)
    arrays = [np.log1p(num.to_numpy(dtype="f"))]+[emb[k] for k in MODES]
    if stats is None:
        codes = [{int(v): i+1 for i,v in enumerate(sorted(d[k].iloc[tr].unique()))} for k in FIELDS]
        scales = []
        for i,a in enumerate(arrays):
            fit = a[tr] if i == 0 else a[tr[valid[tr, i-1]]]
            scales.append((fit.mean(0), fit.std(0).clip(min=1e-5)))
        stats = (codes, scales)
    codes, scales = stats
    cats = np.column_stack([d[k].map(c).fillna(0).to_numpy('int64') for k,c in zip(FIELDS,codes)])
    vals = [torch.as_tensor(((a-m)/s).clip(-5,5), device=device) for a,(m,s) in zip(arrays, scales)]
    batch = (torch.as_tensor(cats, device=device), vals[0], torch.as_tensor(valid, device=device), *vals[1:])
    return batch, stats


def risk(out):
    return .5 * (out[:,0].sigmoid() + out[:,1:].softmax(1)[:,3:].sum(1))


def fit(batch, stats, labels, tr, va, seed):
    torch.manual_seed(seed)
    model = Fusion([len(c)+1 for c in stats[0]], batch[1].size(1),
                   [m.size(1) for m in batch[3:]]).to(labels.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.06, fused=labels.is_cuda)
    idx = torch.as_tensor(tr, device=labels.device)
    test = tuple(t[va] for t in batch)
    preds = []
    for epoch in range(10):
        model.train()
        for i in idx[torch.randperm(len(idx), device=idx.device)].split(256):
            out = model(*(t[i] for t in batch))
            y = labels[i]
            loss = F.binary_cross_entropy_with_logits(out[:,0], (y>=3).float())
            loss = loss + .45 * F.cross_entropy(out[:,1:], y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2)
            opt.step()
        if epoch >= 5:
            model.eval()
            with torch.no_grad():
                preds.append(risk(model(*test)))
    return torch.stack(preds).mean(0).cpu().numpy()


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    d, emb = v9.data()
    saved = np.load(v9.DATA/'review/v9/routes/oof.npz')
    np.testing.assert_array_equal(saved['pet'], d.PetID)
    folds = saved['folds']
    assert d.assign(fold=folds).groupby('RescuerID').fold.nunique().max() == 1
    labels = torch.tensor(d.AdoptionSpeed.to_numpy(), dtype=torch.long, device=device)
    y = (d.AdoptionSpeed.to_numpy() >= 3).astype(int)
    scores = np.full((3,len(d)), np.nan)
    for fold in np.unique(folds):
        tr, va = np.flatnonzero(folds!=fold), np.flatnonzero(folds==fold)
        batch, stats = prepare(d, emb, tr, device)
        for j,seed in enumerate([13,113,213]):
            scores[j, va] = fit(batch, stats, labels, tr, va, seed)
        print(device, int(fold), len(va), flush=True)
    assert np.isfinite(scores).all()
    p = scores.mean(0)
    base = saved['gallery_gallery']
    predictions = dict(v9=base, neural=p, blend=.75*base+.25*p)
    np.savez_compressed(OUT/'oof.npz', pet=saved['pet'], folds=folds, y=y, seeds=scores, **predictions)
    report = {}
    for name, prob in predictions.items():
        r = metrics(y, prob)
        r['hits_at_6144'] = int(y[np.argsort(-prob)[:6144]].sum())
        for key,mask in [('young', d.Age<=3), ('cat', d.Type==2), ('middle', d.AdoptionSpeed.isin([2,3]))]:
            r[key] = metrics(y[mask], prob[mask])
        report[name] = r
    (OUT/'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    for key,r in report.items():
        print(key, {k:round(v,5) for k,v in r.items() if not isinstance(v,dict)})


if __name__ == '__main__':
    main()
