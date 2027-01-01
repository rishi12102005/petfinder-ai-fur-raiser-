"""Offline JSONL cohort tool. Freeze predictions before evaluating outcomes."""
import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT/'app/models/adoption_risk_model.json'
DAY = timedelta(days=1)
FIELDS = 'Type Age Breed1 Breed2 Gender Color1 Color2 Color3 MaturitySize FurLength Vaccinated Dewormed Sterilized Health Quantity Fee State VideoAmt PhotoAmt'.split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def stamp(value):
    dt = datetime.fromisoformat(value)
    require(dt.tzinfo is not None, 'Timestamp requires UTC offset')
    return dt.astimezone(timezone.utc)


def lines(path):
    with open(path, encoding='utf-8-sig') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def fingerprint():
    return hashlib.sha256(MODEL.read_bytes()+(ROOT/'app/src/inference.js').read_bytes()).hexdigest()


def range_distance(feature,heads):
    """The app's unusual-picture measure (peOutputs in app/src/inference.js)."""
    d,rows,directions=len(feature),13,32
    require(len(heads)==rows*d+rows+d+directions*d+directions+1,'The photo files do not match')
    mean=rows*d+rows
    basis=mean+d
    scale=basis+directions*d
    away=feature/max(float((feature**2).sum())**0.5,1e-8)-heads[mean:basis]
    along=heads[basis:scale].reshape(directions,d)@away
    left=float(away@away-along@along)
    return (float(((along*heads[scale:scale+directions])**2).sum())+left*heads[scale+directions])/d


def photo_predictions(folder, metadata, profiles, scores):
    import numpy as np
    import onnxruntime as ort
    from scipy.special import expit, logit
    try:
        from .photo_preprocess import prepare
    except ImportError:
        from photo_preprocess import prepare
    model_hashes={}
    paths=[]
    for row,p in zip(metadata,profiles):
        key=row['PetID']
        require(re.fullmatch(r'[a-zA-Z0-9_-]+',key),'Invalid photo identifier')
        path=(folder/(key+'-1.jpg')).resolve()
        require(path.parent==folder.resolve(),'Photo outside cohort folder')
        paths.append(path if p['PhotoAmt'] else None)
    base=ROOT/'app/models'
    cfg=(base/'photo_model.json').read_bytes()
    meta=json.loads(cfg)
    heads_raw=(base/'encoder/heads.bin').read_bytes()
    heads=np.frombuffer(heads_raw,'<f4').astype(float)
    model_hashes['gate']=hashlib.sha256(cfg+heads_raw).hexdigest()
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    for i,path in enumerate(paths):
        metadata[i]['photo_state']='missing' if path is None else 'used'
    for name,site in [('release',ROOT/'app'),('preview',ROOT/'data/review/v3_preview')]:
        require((site/'models/adoption_risk_model.json').read_bytes()==MODEL.read_bytes(),'Profile mismatch')
        folder_=site/'models/encoder'
        raw=(folder_/'head.json').read_bytes()
        h=json.loads(raw)
        model_hashes[name]=hashlib.sha256(raw).hexdigest()
        weights=b''.join((folder_/part).read_bytes() for part in h['parts'])
        require(hashlib.sha256(weights).hexdigest()==h['sha256'],'Encoder digest mismatch')
        net=ort.InferenceSession(weights,opts,providers=['CPUExecutionProvider'])
        risk=meta['risk_head'] if name=='release' else h['risk_head']
        for j,(row,path,p) in enumerate(zip(metadata,paths,scores)):
            row[name]=p
            if path is None:
                continue
            pixels,_=prepare(str(path))
            features=net.run(None,{'pixels':pixels[None].astype('float32')})[0][0].astype(float)
            if name=='release' and range_distance(features,heads)>meta['out_of_range']['threshold']:
                paths[j]=None
                row['photo_state']='unusual'
                continue
            shift=np.clip(h['bias']+np.dot(features,h['weights']),h['low'],h['high'])
            row[name]=float(expit(risk['intercept']+risk['coef_profile']*logit(p)+risk['coef_photo']*shift))
            require(0<=row[name]<=1,'Invalid photo prediction')
        del net,weights
    return model_hashes


def freeze_v9(metadata, profiles, photos, scorer=None):
    """Use precisely the local app's scorer. Photos follow the PetID-1.jpg convention."""
    import base64
    if scorer is None:
        from serve_v9 import score as scorer
    digest = hashlib.sha256()
    for path in ['tools/serve_v9.py','tools/v9_predict.py','tools/v9.py','tools/v9_routes.py',
                 'tools/ceiling_embed.py','data/review/v9/adoption.joblib',
                 'data/review/v9/routes/profile.joblib']:
        digest.update((ROOT/path).read_bytes())
    scores = []
    for entry,p in zip(metadata,profiles,strict=True):
        key = entry['PetID']
        require(re.fullmatch(r'[a-zA-Z0-9_-]+',key),'Invalid photo identifier')
        images = []
        if photos is not None:
            require(p['PhotoAmt']<=30,'Too many photos for V9')
            total = 0
            for i in range(1,int(p['PhotoAmt'])+1):
                path = (photos/f'{key}-{i}.jpg').resolve()
                require(path.parent==photos.resolve(),'Photo outside cohort folder')
                total += path.stat().st_size
                require(total<=12*1024*1024,'Gallery exceeds local service limit')
                images.append(base64.b64encode(path.read_bytes()).decode('ascii'))
        result = scorer(dict(profile=p,photos=images))
        require(result['model']=='v9' and result['photos']==len(images),'V9 route mismatch')
        entry['photo_state'] = result['route']
        entry['browser_profile'] = entry.pop('_baseline')
        scores.append(result['probability'])
    digest.update(b'gallery' if photos is not None else b'profile')
    return scores,digest.hexdigest()


def freeze_v3(metadata, profiles, photos=None):
    """Freeze offline ALL123-V3 candidate Adoption V6.1 predictions (pure Node.js runtime, zero app/ edits)."""
    base = ROOT / 'data/review/all123_v3_offline_candidate/models'
    ad_p = base / 'adoption_fusion_v6.json'
    pm_p = base / 'photo_model.json'
    rt_p = base / 'all123_v3_runtime.mjs'
    enc_dir = base / 'encoder'
    digest = hashlib.sha256()
    for p in (ad_p, pm_p, rt_p):
        digest.update(p.read_bytes())
    raw_images_by_idx = [[] for _ in metadata]
    if photos is not None:
        import onnxruntime as ort
        from PIL import Image, ImageOps
        import numpy as np
        try:
            from .all123_v2_step1_verify_int8_and_licenses import browser_photo_input_py
        except ImportError:
            from all123_v2_step1_verify_int8_and_licenses import browser_photo_input_py
        head = json.loads((enc_dir / 'head.json').read_bytes())
        weights = b''.join((enc_dir / part).read_bytes() for part in head['parts'])
        require(hashlib.sha256(weights).hexdigest() == head['sha256'], 'V3 encoder digest mismatch')
        digest.update(weights)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        sess = ort.InferenceSession(weights, opts, providers=['CPUExecutionProvider'])
        for i, (entry, p) in enumerate(zip(metadata, profiles, strict=True)):
            key = entry['PetID']
            require(re.fullmatch(r'[a-zA-Z0-9_-]+', key), 'Invalid photo identifier')
            vecs = []
            for k in range(1, min(3, int(p['PhotoAmt'])) + 1):
                fp = (photos / f'{key}-{k}.jpg').resolve()
                require(fp.parent == photos.resolve(), 'Photo outside cohort folder')
                if fp.exists():
                    with Image.open(fp) as im:
                        rgb = np.asarray(ImageOps.exif_transpose(im).convert('RGB'), dtype=np.uint8)
                    inp = browser_photo_input_py(rgb, 224)
                    vecs.append(sess.run(None, {'pixels': inp[None]})[0][0].astype(float).tolist())
            raw_images_by_idx[i] = vecs
            entry['photo_state'] = f'v3_used_{len(vecs)}' if vecs else 'missing'
        del sess, weights
    script = """
    import fs from 'node:fs';
    import { adoption } from './data/review/all123_v3_offline_candidate/models/all123_v3_runtime.mjs';
    const adM = JSON.parse(fs.readFileSync('data/review/all123_v3_offline_candidate/models/adoption_fusion_v6.json', 'utf8'));
    const pm = JSON.parse(fs.readFileSync('data/review/all123_v3_offline_candidate/models/photo_model.json', 'utf8'));
    const items = JSON.parse(fs.readFileSync(0, 'utf8'));
    console.log(JSON.stringify(items.map(({ p, imgs }) => adoption(adM, pm, p, imgs).risk)));
    """
    payload = [{'p': p, 'imgs': imgs} for p, imgs in zip(profiles, raw_images_by_idx)]
    raw = subprocess.check_output(['node', '--input-type=module', '-e', script], cwd=ROOT, input=json.dumps(payload).encode())
    scores = json.loads(raw)
    digest.update(b'v3_gallery' if photos is not None else b'v3_profile')
    return scores, digest.hexdigest()


def freeze(records, out, photos=None, *, v9=False, v3=False):
    ids, owners = set(), set()
    labels=json.loads((ROOT/'app/models/labels.json').read_bytes())
    states={s['StateID'] for s in labels['states']}
    colors={s['ColorID'] for s in labels['colors']}
    breeds={(s['Type'],s['BreedID']) for s in labels['breeds']}
    with open(ROOT/'data/petfinder-adoption-prediction/train/train.csv',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            ids.add(r['PetID'])
            owners.add(r['RescuerID'])
    now = datetime.now(timezone.utc)
    profiles, metadata = [], []
    for r in records:
        require(set(r)=={'PetID','RescuerID','published','snapshot','profile'},'Unexpected listing fields')
        for k in ('PetID','RescuerID'):
            require(isinstance(r[k],str) and r[k].strip()==r[k] and bool(r[k]),'Invalid identifier')
        require(r['PetID'] not in ids and r['RescuerID'] not in owners,'Duplicate listing or training overlap')
        ids.add(r['PetID'])
        start = stamp(r['published'])
        require(stamp(r['snapshot'])==start and start<=now<start+DAY,'Require publication snapshot within first day')
        p = r['profile']
        require(set(p)==set(FIELDS+['Name','Description']),'Incomplete or unexpected profile')
        require(all(isinstance(p[k],str) for k in ('Name','Description')),'Invalid text')
        for k in FIELDS:
            require(type(p[k]) in (float,int) and math.isfinite(p[k]) and p[k]>=0 and
                    (k=='Fee' or int(p[k])==p[k]), 'Invalid '+k)
        require(p['Type'] in (1,2) and p['Quantity']>=1,'Invalid species or quantity')
        for k in 'Gender FurLength Vaccinated Dewormed Sterilized Health'.split():
            require(p[k] in (1,2,3),'Invalid '+k)
        require(1<=p['MaturitySize']<=4,'Invalid size')
        require(p['State'] in states and p['Color1'] in colors and
                all(p[k] in colors|{0} for k in ('Color2','Color3')),'Unknown state or color')
        require((p['Type'],p['Breed1']) in breeds and
                (not p['Breed2'] or (p['Type'],p['Breed2']) in breeds),'Invalid breed')
        profiles.append(p)
        metadata.append({k:r[k] for k in ('PetID','RescuerID','published')})
    require(bool(profiles),'Empty cohort')
    script = """
    import fs from 'node:fs';
    import {predictAdoptionRisk} from './app/src/inference.js';
    const model=JSON.parse(fs.readFileSync('app/models/adoption_risk_model.json'));
    const profiles=JSON.parse(fs.readFileSync(0,'utf8'));
    console.log(JSON.stringify(profiles.map(p=>predictAdoptionRisk(model,p))));
    """
    raw = subprocess.check_output(['node','--input-type=module','-e',script],cwd=ROOT,input=json.dumps(profiles).encode())
    scores = json.loads(raw)
    require(len(scores)==len(metadata) and all(0<=p<=1 for p in scores),'Invalid predictions')
    digest = fingerprint()
    if v3:
        for row,p in zip(metadata,scores):
            row['browser_profile']=p
        scores,digest=freeze_v3(metadata,profiles,photos)
        now=datetime.now(timezone.utc)
        require(all(now<stamp(r['published'])+DAY for r in metadata),'Snapshot window expired during inference')
        require(all(0<=p<=1 for p in scores),'Invalid V3 predictions')
    elif v9:
        for row,p in zip(metadata,scores):
            row['_baseline']=p
        scores,digest=freeze_v9(metadata,profiles,photos)
        now=datetime.now(timezone.utc)
        require(all(now<stamp(r['published'])+DAY for r in metadata),'Snapshot window expired during inference')
        require(all(0<=p<=1 for p in scores),'Invalid V9 predictions')
    elif photos is not None:
        models=photo_predictions(photos,metadata,profiles,scores)
        digest=hashlib.sha256((digest+json.dumps(models,sort_keys=True)).encode()).hexdigest()
    with out.open('x',encoding='utf8') as f:
        for row,p in zip(metadata,scores):
            print(json.dumps(dict(row,score=p,model=digest,frozen=now.isoformat())),file=f)


def followup(record, outcome, events, now):
    start = stamp(record['published'])
    frozen = stamp(record['frozen'])
    end = stamp(outcome['observed'])
    require(start<=frozen<start+DAY and frozen<=end<=now,'Invalid observation window')
    state = outcome['status']
    require(state in ('active','adopted','withdrawn','unknown'),'Unexpected status')
    stop = end if state in ('active','unknown') else stamp(outcome['event_at'])
    require(start<=stop<=end and (state=='active' or stop>=frozen),'Invalid exit time')
    counts = Counter()
    seen,visitors = set(),set()
    skipped_unverified = 0
    skipped_post_day7 = 0
    for e in events:
        t=stamp(e['at'])
        require(start<=t<=stop,'Event outside observation')
        require(e['kind'] in ('impression','visit','inquiry','reply'),'Unknown event')
        require(e['event_id'] and e['event_id'] not in seen,'Duplicate or empty event ID')
        seen.add(e['event_id'])
        if e['verified'] is not True:
            skipped_unverified += 1
            continue
        if t>=start+7*DAY:
            skipped_post_day7 += 1
            continue
        counts[e['kind']]+=1
        if e['kind']=='visit':
            require(bool(e['visitor']),'Missing visitor key')
            visitors.add(e['visitor'])
    if state=='adopted' and stop<=start+30*DAY:
        y=0
    elif state!='unknown' and stop>start+30*DAY:
        y=1
    else:
        return None
    return dict(y=y,score=record['score'],day7=stop>start+7*DAY,
                unique_visitors=len(visitors),
                skipped_unverified=skipped_unverified,skipped_post_day7=skipped_post_day7,
                **{k:counts[k] for k in ('impression','visit','inquiry','reply')})


def evaluate(frozen,outcomes,events,features,coverage=None):
    from collections import defaultdict
    from sklearn.metrics import roc_auc_score
    cohort = {}
    for r in frozen:
        require(r['PetID'] not in cohort,'Repeated snapshot')
        cohort[r['PetID']]=r
    require(len({r['model'] for r in cohort.values()})==1,'Expected one model version')
    roster=[{k:r[k] for k in ('RescuerID','published')} for r in cohort.values()]
    tracked=set()
    if coverage is not None:
        recorded=set()
        for flag in coverage:
            key=flag['PetID']
            require(key in cohort and key not in recorded,'Repeated or unmatched tracking ID')
            recorded.add(key)
            require(type(flag['complete']) is bool,'Tracking status must be boolean')
            if flag['complete']:
                tracked.add(key)
    logs = defaultdict(list)
    for e in events:
        require(e['PetID'] in cohort,'Unmatched event')
        logs[e['PetID']].append(e)
    now=datetime.now(timezone.utc)
    rows=[]
    n=len(cohort)
    for o in outcomes:
        key=o['PetID']
        require(key in cohort,'Repeated or unmatched outcome')
        r=cohort.pop(key)
        result=followup(r,o,logs[key],now)
        if result is not None:
            rows.append(dict(result,PetID=key,RescuerID=r['RescuerID'],
                             published=r['published'],observed=o['observed'],model=r['model'],
                             **{k:r[k] for k in ('release','preview','photo_state','browser_profile') if k in r}))
    require(not cohort,'Supply one outcome per listing, including unknowns')
    with features.open('x',encoding='utf8') as f:
        for r in rows:
            if r['day7'] and (coverage is None or r['PetID'] in tracked):
                print(json.dumps(r),file=f)
    if coverage is not None:
        with features.with_suffix('.roster.jsonl').open('x',encoding='utf8') as f:
            for entry in roster:
                print(json.dumps(entry),file=f)
    report={'total':n,'excluded':n-len(rows)}
    report['tracking_incomplete']=sum(r['day7'] and r['PetID'] not in tracked for r in rows) if coverage is not None else 0
    report['day7_zero_event_tracked']=sum(
        r['day7'] and (coverage is None or r['PetID'] in tracked)
        and (r['impression']+r['visit']+r['inquiry']+r['reply']==0)
        for r in rows
    )
    report['events_skipped_unverified']=sum(r.get('skipped_unverified',0) for r in rows)
    report['events_skipped_post_day7']=sum(r.get('skipped_post_day7',0) for r in rows)
    report['photos']=dict(Counter(r['photo_state'] for r in rows if 'photo_state' in r))
    groups={'all':rows,'active_day7':[r for r in rows if r['day7']]}
    for model in ('release','preview','browser_profile'):
        if rows and model in rows[0]:
            groups[model]=[dict(r,score=r[model]) for r in rows]
    for name,group in groups.items():
        y=[r['y'] for r in group]
        p=[r['score'] for r in group]
        tp=sum(a and b>=.5 for a,b in zip(y,p))
        flagged=sum(b>=.5 for b in p)
        report[name]=dict(n=len(y),rescuers=len({r['RescuerID'] for r in group}),
            accuracy=sum(a==(b>=.5) for a,b in zip(y,p))/len(y) if y else None,
            precision=tp/flagged if flagged else None,recall=tp/sum(y) if sum(y) else None,
            auc=roc_auc_score(y,p) if len(set(y))==2 else None,
            brier=sum((a-b)**2 for a,b in zip(y,p))/len(y) if y else None)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    modes=cli.add_subparsers(dest='mode',required=True)
    one=modes.add_parser('freeze')
    one.add_argument('listings')
    one.add_argument('snapshot',type=Path)
    one.add_argument('--photos',type=Path)
    one.add_argument('--v9',action='store_true')
    one.add_argument('--v3',action='store_true')
    two=modes.add_parser('evaluate')
    two.add_argument('--coverage',type=Path)
    for key in ('snapshot','outcomes','events','features'):
        two.add_argument(key,type=Path)
    a=cli.parse_args()
    if a.mode=='freeze':
        freeze(lines(a.listings),a.snapshot,a.photos,v9=a.v9,v3=a.v3)
    else:
        evaluate(lines(a.snapshot),lines(a.outcomes),lines(a.events),a.features,
                 lines(a.coverage) if a.coverage else None)
