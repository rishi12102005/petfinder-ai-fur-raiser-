from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from PIL import Image
from tools.v6_sources import out, Path, pd, hashlib, json
base=Path("data/training_v2/real")


def inspect(item):
    path,expected,w,h=item
    try:
        raw=Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=expected:
            return path,"digest"
        with Image.open(BytesIO(raw)) as im:
            if im.size!=(w,h):
                return path,"dimensions"
            im.verify()
    except Exception as exc:
        return path,str(exc)


def audit():
    z=pd.read_csv(base/"image_manifest.csv",dtype={"record_id":str})
    meta=json.loads((base/"source_manifest.json").read_text())
    bad=[name for name,sha in meta["sha256_clean_csvs"].items() if hashlib.sha256((base/"tables"/name).read_bytes()).hexdigest()!=sha]
    print("table mismatches",bad,flush=True)
    with ThreadPoolExecutor(6) as pool:
        issues=[v for v in pool.map(inspect,z[["path","sha256","width","height"]].itertuples(index=False,name=None),buffersize=64) if v]
    rep=dict(images=len(z),failed_images=issues,failed_tables=bad,tables=len(meta["sha256_clean_csvs"]),
             cross_dataset_hashes=int((z.groupby("sha256").dataset.nunique()>1).sum()),
             cross_split_hashes=int((z.groupby("sha256").split.nunique()>1).sum()))
    (out/"integrity.json").write_text(json.dumps(rep,indent=2))
    print(str(rep)[:400])
    if bad or issues:
        raise ValueError("Quarantine failed sources")


if __name__=="__main__":
    audit()
