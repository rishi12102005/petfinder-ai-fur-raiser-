from pathlib import Path
import requests,concurrent.futures as cf,json,hashlib
out=Path('data/review/real_engagement_search')
out.mkdir(exist_ok=True)
def search(job):
    site,q=job
    url={'hf':'https://huggingface.co/api/datasets','kg':'https://www.kaggle.com/api/v1/datasets/list'}[site]
    try:
        r=requests.get(url,params={'search':q},timeout=20)
        r.raise_for_status()
        data=r.json()
        if not isinstance(data,list):
            raise ValueError("catalog")
        name=site+'_'+q.replace(' ','_')
        (out/(name+'.json')).write_bytes(r.content)
        return dict(query=r.url,sha256=hashlib.sha256(r.content).hexdigest(),file=name,results=[v.get('ref',v.get('id')) for v in data])
    except Exception as e:
        return dict(site=site,q=q,error=str(e))
if __name__=='__main__':
    with cf.ThreadPoolExecutor(4) as pool:
        records=list(pool.map(search,[(s,q) for s in ('hf','kg') for q in ['pet adoption','petfinder','pet adoption views','animal adoption','pet adoption engagement','petfinder malaysia','shelter dogs']]))
    (out/'catalog.json').write_text(json.dumps(records,indent=2))
    print([(v.get('file'),len(v.get('results',[])),v.get('error','')[:40]) for v in records])
    print(sorted({r for v in records for r in v.get('results',[]) if any(s in r.lower() for s in ['pet','adopt'])})[:75])

def inspect_archive(ref):
    import zipfile,io,csv
    ref=ref.strip('/')
    url='https://www.kaggle.com/api/v1/datasets/download/'+ref
    r=requests.get(url,timeout=30)
    r.raise_for_status()
    local_train=Path('data/petfinder-adoption-prediction/train/train.csv')
    local_ids=set()
    if local_train.exists():
        with local_train.open(encoding='utf-8-sig',newline='') as lf:
            local_ids={row['PetID'] for row in csv.DictReader(lf) if row.get('PetID')}
    result=dict(ref=ref,source=url,sha256=hashlib.sha256(r.content).hexdigest(),files={},petid_overlap={})
    with zipfile.ZipFile(io.BytesIO(r.content)) as archive:
        if sum(x.file_size for x in archive.infolist())>100000000:
            raise ValueError("Oversized archive")
        for info in archive.infolist():
            if info.filename.lower().endswith('.csv'):
                with archive.open(info) as f:
                    reader=csv.reader(io.TextIOWrapper(f,encoding="utf-8-sig",errors="replace"))
                    header=next(reader)
                    pet_idx=header.index('PetID') if 'PetID' in header else None
                    n_rows,shared,new_ids=0,0,0
                    for row in reader:
                        n_rows+=1
                        if pet_idx is not None and pet_idx<len(row) and local_ids:
                            if row[pet_idx] in local_ids:
                                shared+=1
                            else:
                                new_ids+=1
                    result['files'][info.filename]=dict(header=header,rows=n_rows)
                    if pet_idx is not None and local_ids:
                        result['petid_overlap'][info.filename]=dict(shared_with_local_train=shared,new_ids=new_ids)
            else:
                result['files'][info.filename]=info.file_size
    name=ref.split('/')[-1]
    (out/(name+'.zip')).write_bytes(r.content)
    (out/(name+'.audit.json')).write_text(json.dumps(result,indent=2))
    return result
