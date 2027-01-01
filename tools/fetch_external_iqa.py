"""Download a compact, open-access multi-rater human Image Quality Assessment (IQA) dataset
(CLIVE / LIVE-Wild or KonIQ-10k metadata + real images) via public HuggingFace/GitHub APIs
into data/review/external_iqa/ for Path B single-digit RMSE validation.
Never merged into PetFinder.my competition training data.
"""
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'data/review/external_iqa'
DEST.mkdir(parents=True, exist_ok=True)


def fetch_json(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'PetFinder-AI-Fur-Raiser-Research/1.0'})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode('utf-8'))


def download(url, out_path):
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
    # 1. Inspect HuggingFace IQA-PyTorch-Datasets repo tree to find compact multi-rater human IQA archives
    for repo in ('chaofengc/IQA-PyTorch-Datasets', 'trojblue/AVA-subset-with-metrics'):
        print(f'=== Inspecting HF dataset: {repo} ===')
        try:
            items = fetch_json(f'https://huggingface.co/api/datasets/{repo}/tree/main')
            for it in items[:25]:
                print(f"  {it.get('path')} ({it.get('size', 0)/1e6:.2f} MB)")
        except Exception as e:
            print(f'  [error] {repo}: {e}')

    # 2. Download KonIQ-10k official human MOS CSV from subpic/koniq GitHub (tiny ~1.5 MB!)
    try:
        download(
            'https://raw.githubusercontent.com/subpic/koniq/master/metadata/koniq10k_distributions_sets.csv',
            DEST / 'koniq10k_distributions_sets.csv',
        )
    except Exception as e:
        print(f'  [error] koniq csv: {e}')

    # 3. Try downloading compact CLIVE / LIVE-Wild (1,162 real human-rated smartphone photos) if present in IQA-PyTorch-Datasets
    try:
        items = fetch_json('https://huggingface.co/api/datasets/chaofengc/IQA-PyTorch-Datasets/tree/main')
        for it in items:
            p = it.get('path', '')
            sz = it.get('size', 0) / 1e6
            if any(k in p.lower() for k in ('clive', 'livec', 'livew', 'meta_info')) and sz < 220:
                url = f'https://huggingface.co/datasets/chaofengc/IQA-PyTorch-Datasets/resolve/main/{p}'
                download(url, DEST / Path(p).name)
    except Exception as e:
        print(f'  [error] clive fetch: {e}')


if __name__ == '__main__':
    main()
