"""Read-only inputs, write audit evidence under private review directory."""
from pathlib import Path
import hashlib, json, csv, zipfile, re, sqlite3, ast
from PIL import Image, ImageOps
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

review=Path('data/review')
brain=Path.home()/'.gemini/antigravity-cli/brain/7bf8fdc7-d77d-434f-8a6b-3e11b126c63a'
out=review/'dec28_audit'
out.mkdir(exist_ok=True)
roots=[Path(x) for x in 'app dist-submission docs tools tests notebooks submission reference-backend'.split()]
roots+= [review/x for x in 'track1_distill clean_slate_survival priority12_shelter_temporal priority3_fusion double_digit_analysis austin_benchmark external_shelters student_run encoders ceiling v10'.split()]
roots+= [brain,Path('.github')]+[p for p in Path().iterdir() if p.is_file() and (p.suffix=='.md' or (Path('dist-submission')/p.name).exists())]
manifest={}
errors=[]
sheet=Image.new('RGB',(900,1400),'gray')
idx=0
for root in roots:
    if not root.exists():
        errors.append(str(root))
        continue
    for p in sorted(root.rglob('*') if root.is_dir() else [root]):
        if not p.is_file(): continue
        name=str(p).replace(str(brain),'brain')
        try:
            with p.open('rb') as stream:
                item=manifest[name]=dict(size=p.stat().st_size,sha256=hashlib.file_digest(stream,'sha256').hexdigest())
            ext=p.suffix.lower()
            if ext in ('.npz','.xlsx','.zip'):
                with zipfile.ZipFile(p) as z:
                    if z.testzip(): raise ValueError('CRC')
                    item['members']=len(z.namelist())
            if ext in ('.json','.ipynb'): json.loads(p.read_text('utf-8-sig'))
            if ext=='.py': item['functions']=[n.name for n in ast.walk(ast.parse(p.read_bytes())) if isinstance(n,ast.FunctionDef)]
            if ext=='.sql' and p.parent.name=='reference-backend': sqlite3.connect(':memory:').executescript(p.read_text())
            if ext in ('.png','.jpg','.webp','.jpeg'):
                with Image.open(p) as im:
                    im.load()
                    item['dimensions']=im.size
                    if 'all_screenshots' in name:
                        sheet.paste(ImageOps.contain(im,(148,116)),(idx%6*150,idx//6*116))
                        item['tile']=idx
                        idx+=1
            if ext in ('.log','.jsonl'):
                lines=p.read_text('utf-8-sig',errors='replace').splitlines()
                item['lines']=len(lines)
                item['flags']=[i for i,s in enumerate(lines,1) if re.search(r'traceback|\bfailed\b|\berror\b|exception:',s,re.I)]
                if ext=='.jsonl' and 'chunks' not in p.parts:
                    for s in lines: json.loads(s)
            if ext=='.csv':
                with p.open(encoding='utf-8-sig',newline='') as stream:
                    rows=csv.reader(stream)
                    width=len(next(rows))
                    item['bad_width']=sum(len(r)!=width for r in rows)
                    item['lines']=rows.line_num
        except Exception as e: errors.append([name,str(e)[:100]])
for p in (brain/'.system_generated/logs').glob('*.jsonl'):
    chunks=sorted((p.parent/'chunks'/p.stem).glob('*.jsonl'))
    if not chunks or b''.join(c.read_bytes() for c in chunks)!=p.read_bytes():
        errors.append('chunk mismatch '+p.name)
for p in Path('dist-submission').rglob('*'):
    if p.is_file():
        src=p.relative_to('dist-submission')
        if not src.is_file() or src.read_bytes()!=p.read_bytes():
            errors.append('export mismatch '+str(src))
(out/'issues.json').write_text(json.dumps(errors,indent=1))
sheet.save(out/'contact.jpg')
(out/'manifest.json').write_text(json.dumps(manifest,indent=1))
print(len(manifest),idx,len(errors),errors[:5],flush=True)
print('dist',sum(k.startswith('dist-submission') for k in manifest))
df=pd.read_csv('data/petfinder-adoption-prediction/train/train.csv').set_index('PetID')
scores={}
for run in ['clean_slate_survival','priority3_fusion','track1_distill','v10']:
    z=np.load(review/run/'oof.npz',allow_pickle=False)
    ids=z['pet']
    assert len(set(ids))==len(ids)
    d=df.loc[ids]
    y=d.AdoptionSpeed.values>=3
    if 'folds' in z: assert d.assign(f=z['folds']).groupby('RescuerID').f.nunique().max()==1
    if 'speed' in z: np.testing.assert_array_equal(d.AdoptionSpeed.values,z['speed'])
    scores[run]={}
    for k in z.files:
        if k in ('folds','pet','speed'): continue
        a=z[k]
        assert np.isfinite(a).all() and a.min()>=0 and a.max()<=1,(k,a.shape)
        if a.ndim==2:
            assert a.shape[1]==5
            np.testing.assert_allclose(a.sum(1),1,atol=1e-5)
            a=a[:,3:].sum(1)
        scores[run][k]=dict(n=len(y),auc=roc_auc_score(y,a),accuracy=float(((a>=.5)==y).mean()),recall=float((a[y]>=.5).mean()))
    print(run,max(scores[run].items(),key=lambda pair:pair[1]['auc']))
    (out/'scores.json').write_text(json.dumps(scores,indent=1))

checks={}
for run,models in scores.items():
    report=json.loads((review/run/'metrics.json').read_text())
    if run=='track1_distill': report=report['subgroups']['all']
    if run=='priority3_fusion': report=report['arms']
    if run=='clean_slate_survival': report=report['models']
    for arm,values in models.items():
        if arm not in report:
            print('No direct report key',arm)
            continue
        record=report[arm]
        for field,value in values.items():
            key='roc_auc' if field=='auc' and 'roc_auc' in record else field
            if key in record:
                checks[run+'/'+arm+'/'+field]=abs(value-record[key])
(out/'metric_deltas.json').write_text(json.dumps(checks,indent=1))
print('Compared',len(checks),'maximum absolute difference',max(checks.values()))
print('Differences > 1e-6',[(k,v) for k,v in checks.items() if v>1e-6])
for p in (review/'external_shelters/figshare').glob('*/*.xlsx'):
    records=json.loads((p.parent.parent/'manifest.json').read_text())[p.parent.name]['files']
    assert any(f['name']==p.name and f['size']==p.stat().st_size for f in records)
print('Figshare XLSX sizes match')
