"""CSV structural audit. Keep values and raw rows out of the report."""
from tools.v6_sources import out, pd, hashlib, json, csv, Path
from collections import Counter


def profile(path):
    info = dict(path=str(path),use="excluded unless explicitly selected")
    try:
        with path.open("rb") as f:
            info["sha256"]=hashlib.file_digest(f,"sha256").hexdigest()
        with path.open(encoding="utf-8-sig",newline="") as f:
            reader=csv.reader(f,strict=True)
            header=next(reader)
            missing=Counter()
            n=bad=0
            for row in reader:
                n+=1
                if len(row)!=len(header):
                    bad+=1
                else:
                    missing.update(i for i,v in enumerate(row) if not v.strip())
            info.update(rows=n,columns=len(header),duplicate_headers=len(header)-len(set(header)),
                        bad_width=bad,empty_cells_by_index=dict(missing))
    except (OSError,UnicodeError,csv.Error,StopIteration) as exc:
        info["error"]=type(exc).__name__
    return info


if __name__=="__main__":
    csv.field_size_limit(16*1024*1024)
    paths=[Path(p) for p in pd.read_csv(out/"inventory.csv").path if p.lower().endswith(".csv")]
    profiles=[profile(path) for path in paths]
    (out/"csv_profiles.json").write_text(json.dumps(profiles,indent=2))
    print(len(profiles),[(x["path"],x.get("error"),x.get("bad_width")) for x in profiles if x.get("error") or x.get("bad_width") or x.get("duplicate_headers")][:12])
