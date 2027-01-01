"""Download open-license Figshare animal shelter & dog behavior datasets via public Figshare v2 API:
  - 28347134: Orange County Animal Care (CA) Intakes & Outcomes 2018-2024
  - 34875669: Irvine Animal Care Center (CA) Intakes & Outcomes 2018-2025
  - 1282218:  Ethogram of In-Kennel Behaviors & Length of Stay in Shelter Dogs (PLOS ONE)
Saved privately under data/review/external_shelters/figshare/. Never merged with PetFinder.my training data.
"""
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'data/review/external_shelters/figshare'
DEST.mkdir(parents=True, exist_ok=True)

ARTICLES = {
    'orange_county': 28347134,
    'irvine': 34875669,
    'dog_behavior_ethogram': 1282218,
}


def fetch_json(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'PetFinder-AI-Fur-Raiser-Research/1.0'})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode('utf-8'))


def download_file(url, out_path):
    if out_path.exists() and out_path.stat().st_size > 1000:
        print(f'  [cached] {out_path.name} ({out_path.stat().st_size / 1e6:.2f} MB)')
        return
    req = urllib.request.Request(url, headers={'User-Agent': 'PetFinder-AI-Fur-Raiser-Research/1.0'})
    with urllib.request.urlopen(req, timeout=180) as r, out_path.open('wb') as f:
        total = 0
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
            total += len(chunk)
    print(f'  [downloaded] {out_path.name} ({total / 1e6:.2f} MB)')


def main():
    manifest = {}
    for label, aid in ARTICLES.items():
        print(f'=== {label} (figshare {aid}) ===')
        try:
            meta = fetch_json(f'https://api.figshare.com/v2/articles/{aid}')
        except Exception as e:
            print(f'  [error] metadata: {e}')
            continue
        sub = DEST / label
        sub.mkdir(parents=True, exist_ok=True)
        manifest[label] = {
            'id': aid,
            'title': meta.get('title'),
            'license': meta.get('license', {}).get('name'),
            'files': [],
        }
        print(f"  Title: {meta.get('title')} | License: {manifest[label]['license']}")
        for fmeta in meta.get('files', []):
            name = fmeta['name']
            size_mb = fmeta.get('size', 0) / 1e6
            if size_mb > 80:
                print(f'  [skip >80MB] {name} ({size_mb:.1f} MB)')
                continue
            try:
                download_file(fmeta['download_url'], sub / name)
                manifest[label]['files'].append({'name': name, 'size': fmeta.get('size', 0)})
            except Exception as e:
                print(f'  [error] {name}: {e}')
    (DEST / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Done.')


if __name__ == '__main__':
    main()
