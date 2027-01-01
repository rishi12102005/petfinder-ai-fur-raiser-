"""Read-only dataset inventory and source downloads. No external uploads."""
import os, json, hashlib, csv
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import requests
import pandas as pd

out = Path("data/review/v6_sources")
out.mkdir(exist_ok=True)
urls = {"population":"https://storage.dosm.gov.my/population/population_state.csv",
        "historical":"https://storage.dosm.gov.my/hies/hh_income_state.csv",
        "income":"https://storage.dosm.gov.my/hies/hies_state.csv",
        "hf":"https://huggingface.co/api/datasets?search=petfinder&limit=100",
        "kaggle":"https://www.kaggle.com/api/v1/datasets/list?search=petfinder",
        "hf_paw":"https://huggingface.co/api/datasets?search=pawpularity&limit=100",
        "kaggle_paw":"https://www.kaggle.com/api/v1/datasets/list?search=pawpularity"}


def retrieve():
    for key,url in urls.items():
        dest = out/(key+(".csv" if key in ("population","income","historical") else ".json"))
        meta = out/(key+".source.json")
        if dest.exists():
            if hashlib.sha256(dest.read_bytes()).hexdigest()!=json.loads(meta.read_text())["sha256"]:
                raise ValueError("source drift")
            continue
        try:
            r = requests.get(url,timeout=35)
            r.raise_for_status()
            if dest.suffix==".csv":
                if b"state" not in r.content[:200] or b"date" not in r.content[:200]:
                    raise ValueError("Unexpected CSV")
            elif not isinstance(r.json(),list):
                raise ValueError("Unexpected catalog")
            record = dict(url=url,accessed=datetime.now(timezone.utc).isoformat(),
                          sha256=hashlib.sha256(r.content).hexdigest(),size=len(r.content),
                          license="DOSM CC BY 4.0" if dest.suffix==".csv" else "catalog only")
            meta.write_text(json.dumps(record,indent=2))
            dest.write_bytes(r.content)
            print(key,len(r.content),flush=True)
        except (ValueError,requests.RequestException) as e:
            print(key,str(e),flush=True)


def inventory():
    errors, counts = [], Counter()
    with (out/"inventory.csv").open("w",encoding="utf8",newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["path","bytes","modified_ns"])
        for base,dirs,files in os.walk(".",onerror=lambda e:errors.append(str(e))):
            dirs[:] = [s for s in dirs if s not in (".git",".venv","node_modules","__pycache__") and Path(base)/s!=out and not (Path(base)/s).is_junction()]
            for name in files:
                p=Path(base)/name
                try:
                    st=p.stat()
                    writer.writerow([str(p),st.st_size,st.st_mtime_ns])
                    counts[p.suffix.lower()]+=1
                except OSError as e:
                    errors.append(str(e))
    print(sum(counts.values()),counts.most_common(15),len(errors),flush=True)
    (out/"inventory_summary.json").write_text(json.dumps(dict(counts=counts,errors=errors),indent=2))


if __name__=="__main__":
    inventory()
    retrieve()
