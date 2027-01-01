"""Read-only source discovery. No model imports, training, or label changes."""
import argparse
import csv
import json
import os
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/review/source_readiness"
KEYS = re.compile(r"impression|inquir|engagement|page.?view|placement|published|reply|visitor|adopt.*date|date.*adopt|click|exposure|day30|day7|outcome|pawpularity", re.I)


def inventory():
    counts = Counter()
    with (OUT/"inventory.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "size", "signals", "issue"])

        def error(exc):
            counts["errors"] += 1
            writer.writerow([exc.filename, "", "", str(exc)])

        for folder, dirs, files in os.walk(ROOT, onerror=error):
            path = Path(folder)
            dirs[:] = [d for d in dirs if path/d != OUT]
            for name in files:
                p = path/name
                rel = p.relative_to(ROOT)
                counts["files"] += 1
                try:
                    size = p.stat().st_size
                    header = ""
                    if p.suffix.lower() in (".csv", ".tsv", ".jsonl", ".tab"):
                        with p.open("rb") as src:
                            header = src.readline(8192).decode("utf8", "replace")
                        counts["headers"] += 1
                    elif p.suffix.lower() == ".zip" and size < 100_000_000:
                        with ZipFile(p) as z:
                            header = " ".join(z.namelist()[:1000])
                        counts["zip_indexes"] += 1
                    hits = sorted(set(KEYS.findall(name+" "+header)))
                    if hits:
                        counts["flagged"] += 1
                    writer.writerow([rel, size, "|".join(hits), ""])
                except Exception as exc:
                    counts["errors"] += 1
                    writer.writerow([rel, "", "", str(exc)])
    print(dict(counts))


def catalog():
    import requests
    sources = {
        "github": ("https://api.github.com/search/repositories", {"q": '"PetFinder.my" adoption', "per_page": 50}),
        "github_views": ("https://api.github.com/search/repositories", {"q": '"PetFinder.my" views'}),
        "hf": ("https://huggingface.co/api/datasets", {"search": "petfinder"}),
        "hf_pop": ("https://huggingface.co/api/datasets", {"search": "pawpularity"}),
        "kaggle": ("https://www.kaggle.com/api/v1/datasets/list", {"search": "petfinder"}),
        "kaggle_views": ("https://www.kaggle.com/api/v1/datasets/list", {"search": "pet adoption engagement"}),
    }
    for key, (base, params) in sources.items():
        url = base + "?" + urlencode(params)
        try:
            r = requests.get(url, timeout=20)
            r.raise_for_status()
            data = r.json()
            rows = data["items"] if isinstance(data, dict) else data
            records = [dict(id=x.get("full_name") or x.get("ref") or x.get("id"),
                            description=(x.get("description") or x.get("subtitle") or "")[:500]) for x in rows]
            (OUT/(key+".json")).write_text(json.dumps(dict(url=url, records=records), indent=2), encoding="utf8")
            print(key, len(records))
        except (requests.RequestException, ValueError, KeyError) as exc:
            print(key, str(exc)[:130])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    catalog() if args.catalog else inventory()
