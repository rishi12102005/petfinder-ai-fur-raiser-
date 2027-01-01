"""Locate model candidates and metrics without deserializing executable objects."""
from pathlib import Path
import os, json, time, zipfile, re, csv
from collections import Counter

dest=Path('data/review/app_checks')
inventory={x['path']:x for x in csv.DictReader((dest/'workspace.csv').open(encoding='utf8'))}
ext=set('.onnx .pt .pth .joblib .pkl .pickle .keras .h5 .bin .ckpt .safetensors .cbm .model .ubj .xgb .pmml .mlmodel .tflite .pb .npz .npy .zip .tar .gz .7z .rar .onnx_data .weights .ptl'.split())
start=time.mktime(time.strptime('2026-12-28 15:00','%Y-%m-%d %H:%M'))
errors=[]
files=[]
counts=Counter()
import sys,ast,itertools
retry='--retry' in sys.argv
old=json.loads((dest/'locations.json').read_text()) if retry else {}
roots=[ast.literal_eval(e.split(': ',1)[1]) for e in old['errors']] if retry else ['.']
assert all(Path(x).resolve().is_relative_to(Path.cwd()) for x in roots)
files.extend(old.get('files',[]))
counts.update(old.get('counts',{}))
for folder,dirs,names in itertools.chain.from_iterable(os.walk(x,onerror=lambda e:errors.append(str(e))) for x in roots):
    for name in names:
        p=Path(folder)/name
        try:
            stat=p.stat()
            counts['files']+=1
            suffix=p.suffix.lower()
            prev=inventory.get(str(p))
            recent=max(stat.st_ctime,stat.st_mtime)>=start
            changed=not prev or int(prev['bytes'])!=stat.st_size
            flags=[]
            if recent: flags.append('recent')
            if changed: flags.append('new_or_resized')
            if suffix in ext: flags.append('artifact')
            members=[]
            if suffix in ('.zip','.npz','.pt','.pth') and zipfile.is_zipfile(p):
                with zipfile.ZipFile(p) as z:
                    members=[s for s in z.namelist() if suffix=='.npz' or Path(s).suffix.lower() in ext or re.search('track2|clive|shelter|hazard|calibrat',s,re.I)]
            if recent or changed or suffix in ext or suffix in ('.json','.txt','.log','.ipynb','.md','.jsonl',''):
                if not (not recent and not changed and any(s in p.parts for s in ['train_metadata','test_metadata','train_sentiment','test_sentiment','.git','.venv'])):
                    with p.open('rb') as fp:
                        data=fp.read(min(stat.st_size,12000000) if suffix in ('.json','.txt','.log','.ipynb','.md','.jsonl','') else 512)
                    if data.startswith((b'\x80\x04',b'\x80\x05',b'PK\x03\x04',b'\x89HDF',b'CBM1',b'tree\n')): flags.append('binary_candidate')
                    if re.search(rb'0\.8591|0\.8384|0\.7703|0\.7220|9\.53147|track2_auc|nested_stacked_ensemble',data.replace(b'\x00',b'')): flags.append('metric_hit')
                    if suffix=='.json' and re.search(rb'"(trees|weights|learner|tree_info|model_state_dict|estimators_)"\s*:',data): flags.append('json_head')
            if flags:
                files.append(dict(path=str(p),size=stat.st_size,time=time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(stat.st_mtime)),flags=flags,members=members))
                counts.update(flags)
        except Exception as exc: errors.append([str(p),str(exc)])
(dest/'locations.json').write_text(json.dumps(dict(counts=counts,errors=errors,files=files),indent=1))
print(counts,len(errors),errors[:2])
