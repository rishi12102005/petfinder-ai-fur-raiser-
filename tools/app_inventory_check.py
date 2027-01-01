"""Audit the workspace without writing to source data or changing served weights."""
import os, csv, json, hashlib, ast, collections
from pathlib import Path

root=Path(__file__).resolve().parents[1]
os.chdir(root)
out=Path('data/review/app_checks')
out.mkdir(exist_ok=True)
errors=[]
totals=collections.Counter()
sizes=collections.Counter()
changes=[]
previous=json.loads(Path('data/review/dec28_audit/manifest.json').read_text())
with (out/'workspace.csv').open('w',newline='',encoding='utf8') as stream:
    writer=csv.writer(stream)
    writer.writerow(['path','bytes','sha256','kind'])
    for folder,dirs,files in os.walk('.',onerror=lambda e: errors.append(str(e))):
        parent=Path(folder)
        writer.writerow([parent,'','','directory'])
        for name in files:
            p=parent/name
            if out in p.parents: continue
            try:
                category=p.parts[0] if len(p.parts)>1 else 'root'
                size=p.stat().st_size
                totals[category]+=1
                sizes[category]+=size
                digest=''
                if category not in ('.git','.venv') and not category.startswith('.pytest') and not p.is_symlink():
                    with p.open('rb') as fp: digest=hashlib.file_digest(fp,'sha256').hexdigest()
                writer.writerow([p,size,digest,'file'])
                if category in ('app','tools','tests','docs','notebooks','submission','reference-backend','root','.github'):
                    if p.suffix=='.py': ast.parse(p.read_bytes())
                    if p.suffix in ('.json','.ipynb'): json.loads(p.read_text('utf-8-sig'))
                    if previous.get(str(p),{}).get('sha256')!=digest: changes.append(str(p))
            except Exception as e: errors.append([str(p),str(e)])
diff=[]
for p in Path('dist-submission').rglob('*'):
    if p.is_file():
        src=p.relative_to('dist-submission')
        if not src.exists() or src.read_bytes()!=p.read_bytes(): diff.append(str(src))
result=dict(counts=totals,bytes=sizes,issues=errors,changed_or_new=changes,export_diff=diff)
(out/'inventory.json').write_text(json.dumps(result,indent=2))
print(sum(totals.values()),len(errors),len(diff),errors[:1])
