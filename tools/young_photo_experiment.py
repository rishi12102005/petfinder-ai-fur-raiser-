"""Research only. Nested grouped PE-Core ordinal and binary heads, with a shared profile model.

Each outer fold gets its own inner profile predictions, feature scaling, clipping and fusion.
Compare the ordinal arm against a matched binary model and the previous development replay.
No fitted artifact from this experiment is served.
"""
import json
import numpy as np
import torch
from torch import nn
from lightgbm import LGBMClassifier
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from audit_routes import routes
from evaluate_risk_ensemble import (LGB_PARAMS, common_breeds, build_base_features,
                                    CATEGORICAL_COLS, fit_text_logit, TEXT_ALPHA)
from verify_run import DATA, development_rows
from screen_calibration import evaluate


def profile(rows, y, tr, va):
    a, b = rows.iloc[tr], rows.iloc[va]
    breeds = common_breeds(a)
    model = LGBMClassifier(**LGB_PARAMS, random_state=42, n_jobs=3)
    model.fit(build_base_features(a,breeds), y[tr], categorical_feature=CATEGORICAL_COLS)
    _, text = fit_text_logit(a,b,y[tr])
    return model.predict(build_base_features(b,breeds),raw_score=True) + TEXT_ALPHA * text


def photo_heads(features, speed, tr, va, young):
    # Small, fixed-width heads on frozen browser vectors. Train in full batches.
    x = features[tr]
    scale, center = torch.std_mean(x, dim=0)
    normalized = (features-center)/scale.clamp_min(1e-5)
    z = normalized[tr]
    labels = torch.tensor(speed[tr,None] > np.arange(4), device='cuda',dtype=torch.float32)
    design = torch.cat((z,torch.ones_like(z[:,:1])),dim=1)
    # The matched binary arm uses regularized logistic regression.
    w = nn.Parameter(torch.zeros((design.shape[1],1),device='cuda'))
    solver = torch.optim.LBFGS([w],max_iter=40,line_search_fn='strong_wolfe')
    def closure():
        solver.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(design@w,labels[:,2:3],reduction='sum')
        loss = loss + w[:-1].square().sum() / (2*.0003)
        loss.backward()
        return loss
    solver.step(closure)
    binary = normalized[va]@w[:-1].detach()
    # Train all four cumulative targets with a shared hidden layer and a young-pet interaction.
    age = torch.tensor(young[:,None],dtype=torch.float32,device='cuda')
    pred = []
    for seed in (42,224,917):
        torch.manual_seed(seed)
        block = nn.Sequential(nn.Linear(z.shape[1],64),nn.GELU(),nn.Dropout(.35)).cuda()
        head = nn.Linear(128,4).cuda()
        optimizer = torch.optim.AdamW([*block.parameters(),*head.parameters()],lr=.002,weight_decay=.05)
        def forward(ids):
            hidden = block(normalized[ids])
            return head(torch.cat([hidden,hidden*age[ids]],dim=1))
        for _ in range(24):
            logits = forward(tr)
            error = nn.functional.binary_cross_entropy_with_logits(logits,labels,reduction='none')
            loss = error.mean()+error[:,2].mean()+.1*torch.relu(logits[:,1:]-logits[:,:-1]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        block.eval()
        with torch.no_grad():
            pred.append(forward(va)[:,2]-forward(tr)[:,2].mean())
    return torch.column_stack([binary[:,0],torch.stack(pred).mean(0)]).cpu().numpy()


def main():
    rows = development_rows()
    y = (rows.AdoptionSpeed>=3).to_numpy(int)
    young = rows.Age.to_numpy()<4
    speed = rows.AdoptionSpeed.to_numpy()
    has = rows.PhotoAmt.to_numpy()>0
    groups = rows.RescuerID.to_numpy()
    x = torch.tensor(np.load(DATA/'review/encoders/pe_browser.npy'),device='cuda',dtype=torch.float32)
    assert x.shape==(len(y),768)
    def fit(tr,va):
        assert not set(groups[tr]).intersection(groups[va])
        p = profile(rows,y,tr,va)
        visual = np.zeros((len(va),2))
        visual[has[va]] = photo_heads(x,speed,tr[has[tr]],va[has[va]],young)
        return np.column_stack((p,visual))
    out = np.full((len(y),2),np.nan)
    dest = DATA/'review/young_photo'
    dest.mkdir(exist_ok=True)
    for fold,(tr,va) in enumerate(GroupKFold(5).split(rows,y,groups)):
        inner = np.full((len(tr),3),np.nan)
        for a,b in GroupKFold(3).split(tr,y[tr],groups[tr]):
            inner[b] = fit(tr[a],tr[b])
        valid = fit(tr,va)
        for arm in range(2):
            def stack(m):
                return np.column_stack((m[:,0],m[:,arm+1].clip(lo,hi)))
            lo,hi = np.percentile(inner[has[tr],arm+1],[1,99])
            model = LogisticRegression(C=1e6).fit(stack(inner),y[tr])
            out[va,arm] = np.where(has[va],model.predict_proba(stack(valid))[:,1],1/(1+np.exp(-valid[:,0])))
        print('Finished outer fold',fold+1,flush=True)
    assert np.isfinite(out).all()
    base = routes(rows)['closer']
    scores = dict(previous=base,binary=out[:,0],ordinal=out[:,1])
    report = {k:dict(all=evaluate(y,v),young=evaluate(y[young],v[young])) for k,v in scores.items()}
    rng = np.random.default_rng(1224)
    ids,idx = np.unique(groups,return_inverse=True)
    diff = []
    for _ in range(1000):
        w = np.bincount(rng.integers(len(ids),size=len(ids)),minlength=len(ids))[idx]
        a,b,c = [roc_auc_score(y,p,sample_weight=w) for p in scores.values()]
        diff.append([c-a,c-b])
    report['ordinal_minus_previous_and_binary_99ci'] = np.quantile(diff,[.005,.995],axis=0).T.tolist()
    np.savez_compressed(dest/'predictions.npz',**scores)
    (dest/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print({k:(v['all']['auc'],v['young']['recall']) for k,v in report.items() if k in scores})


if __name__ == '__main__':
    with threadpool_limits(limits=1,user_api='blas'):
        main()
