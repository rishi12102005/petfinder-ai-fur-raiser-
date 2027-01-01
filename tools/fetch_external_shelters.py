"""Download public-domain municipal shelter datasets (Sonoma County CA + Long Beach CA)
into data/review/external_shelters/ for Priority 2 temporal/congestion/survival benchmarking.
Never merged into PetFinder.my training data.
"""
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'data/review/external_shelters'
DEST.mkdir(parents=True, exist_ok=True)

SOURCES = {
    'sonoma.csv': 'https://data.sonomacounty.ca.gov/api/views/xk66-2ujh/rows.csv?accessType=DOWNLOAD',
    'longbeach.csv': 'https://data.longbeach.gov/api/explore/v2.1/catalog/datasets/animal-shelter-intakes-and-outcomes/exports/csv?delimiter=%2C',
}


def download(name, url):
    out = DEST / name
    if out.exists() and out.stat().st_size > 100_000:
        print(f'[cached] {out} ({out.stat().st_size / 1e6:.2f} MB)')
        return
    req = urllib.request.Request(url, headers={'User-Agent': 'PetFinder-AI-Fur-Raiser-Research/1.0'})
    with urllib.request.urlopen(req, timeout=120) as resp, out.open('wb') as f:
        total = 0
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
            total += len(chunk)
    print(f'[downloaded] {out} ({total / 1e6:.2f} MB)')


if __name__ == '__main__':
    for name, url in SOURCES.items():
        try:
            download(name, url)
        except Exception as e:
            print(f'[error] {name}: {e}')
