"""Recompute development diagnostics for the three shipped prediction paths."""
import json
import subprocess
from pathlib import Path
import numpy as np
from sklearn import metrics as m
from verify_run import development_rows

r=Path('data/review')
out=r/'app_checks'
out.mkdir(exist_ok=True)
d=development_rows()
y=(d.AdoptionSpeed>=3).to_numpy(int)
has=d.PhotoAmt.to_numpy()>0
base=np.load(r/'student_run/photo_risk.npz')
enc=np.load(r/'encoders/photo_risk.npz')
np.testing.assert_allclose(base['profile'],enc['profile'],atol=1e-6)
scores={'profile':base['profile'],'standard':np.where(has,base['with_photo'],base['profile']),
        'closer':np.where(has,enc['with_photo'],base['profile'])}
ref=np.load(r/'track1_distill/oof.npz')
np.testing.assert_array_equal(ref['pet'],d.PetID.to_numpy(str))
for key,p in scores.items():
    assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
    if key!='standard': np.testing.assert_allclose(p,ref[key],atol=1e-6)

def diagnostic(y,p):
    b=p>=.5
    tn,fp,fn,tp=m.confusion_matrix(y,b,labels=[0,1]).ravel().tolist()
    bins=np.minimum((p*10).astype(int),9)
    ece=sum(abs((p-y)[bins==j].sum()) for j in range(10))/len(y)
    return dict(n=len(y),tn=tn,fp=fp,fn=fn,tp=tp,auc=m.roc_auc_score(y,p),
        ap=m.average_precision_score(y,p),accuracy=m.accuracy_score(y,b),
        precision=m.precision_score(y,b,zero_division=0),recall=m.recall_score(y,b),
        specificity=tn/(tn+fp),f1=m.f1_score(y,b),brier=m.brier_score_loss(y,p),
        ece=ece,logloss=m.log_loss(y,p),top10=float(y[np.argsort(-p)[:max(1,len(p)//10)]].mean()))

groups=dict(all=np.ones(len(y),bool),photo=has,missing=~has,dog=d.Type==1,cat=d.Type==2,
    puppy=(d.Type==1)&(d.Age<4)&(d.Quantity==1),kitten=(d.Type==2)&(d.Age<4)&(d.Quantity==1),
    boundary=d.AdoptionSpeed.isin([2,3]),multiple=d.Quantity>1,one=d.Quantity==1)
report={g:{k:diagnostic(y[i],p[i]) for k,p in scores.items()} for g,i in groups.items()}
for g,models in report.items():
    print(g,models['profile']['n'],[(round(v['auc'],4),round(v['recall'],4)) for v in models.values()])
(out/'metrics.json').write_text(json.dumps(report,indent=2))
np.savez_compressed(out/'outputs.npz',pet=d.PetID.to_numpy(str),speed=d.AdoptionSpeed.to_numpy(),**scores)

tiers={}
for name,p in scores.items():
    tiers[name]={}
    for label,mask in dict(Standard=p<.4,Medium=(p>=.4)&(p<.65),High=p>=.65).items():
        tiers[name][label]=dict(n=int(mask.sum()),predicted=float(p[mask].mean()),
            observed=float(y[mask].mean()),positive_recall=float(y[mask].sum()/y.sum()))
(out/'tiers.json').write_text(json.dumps(tiers,indent=2))

# Execute the shipped JS on the same profiles without persisting user text.
# Final-fit training-row outputs are checked for consistency only.
js="""
import fs from 'node:fs';
import {predictAdoptionRisk as plain,predictAdoptionRiskWithDrivers as explain,
buildAdoptionFeatureVector as features} from './app/src/inference.js';
const model=JSON.parse(fs.readFileSync('app/models/adoption_risk_model.json'));
const rows=JSON.parse(fs.readFileSync(0,'utf8'));
let gap=0, residual=0, lo=1, hi=0;
const start=performance.now();
for (const row of rows) {
  const v=features(row,model);
  const p=plain(model,row), e=explain(model,row);
  const delta=e.baseline+e.contributions.reduce((a,x)=>a+x.delta,0)-e.raw;
  if (v.length!==model.feature_names.length || !v.every(Number.isFinite) ||
      ![p,e.prob,delta].every(Number.isFinite) || p<0 || p>1) throw Error('invalid output');
  gap=Math.max(gap,Math.abs(e.prob-p));
  residual=Math.max(residual,Math.abs(delta));
  lo=Math.min(lo,p);hi=Math.max(hi,p);
}
console.log(JSON.stringify({n:rows.length,gap,residual,lo,hi,elapsed_ms:performance.now()-start}));
"""
result=subprocess.run(['node','--input-type=module','-e',js],check=True,
    input=d.drop(columns=['AdoptionSpeed','PetID','RescuerID']).to_json(orient='records'),
    encoding='utf8',stdout=subprocess.PIPE)
(out/'js_parity.json').write_text(result.stdout)
print(result.stdout)
