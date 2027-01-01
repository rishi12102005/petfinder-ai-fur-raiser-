"""Download and extract LIVE-in-the-Wild Image Quality Challenge (CLIVE, 1,162 real smartphone photos
rated by >8,100 human evaluators, MOS 0-100) from chaofengc/IQA-PyTorch-Datasets on HuggingFace.
Also downloads the CLIVE MOS metadata file from the same repo if separate.
"""
import tarfile
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'data/review/external_iqa'
DEST.mkdir(parents=True, exist_ok=True)


def download(url, out_path):
    if out_path.exists() and out_path.stat().st_size > 1000:
        print(f'[cached] {out_path.name} ({out_path.stat().st_size / 1e6:.1f} MB)', flush=True)
        return
    req = urllib.request.Request(url, headers={'User-Agent': 'PetFinder-AI-Fur-Raiser-Research/1.0'})
    with urllib.request.urlopen(req, timeout=300) as r, out_path.open('wb') as f:
        total = 0
        while True:
            chunk = r.read(1 << 18)
            if not chunk:
                break
            f.write(chunk)
            total += len(chunk)
    print(f'[downloaded] {out_path.name} ({total / 1e6:.1f} MB)', flush=True)


def main():
    tgz = DEST / 'live_challenge.tgz'
    extract_dir = DEST / 'live_challenge'
    if not extract_dir.exists():
        download('https://huggingface.co/datasets/chaofengc/IQA-PyTorch-Datasets/resolve/main/live_challenge.tgz', tgz)
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tgz, 'r:gz') as tf:
            tf.extractall(extract_dir)
        print(f'[extracted] {extract_dir}', flush=True)
        tgz.unlink(missing_ok=True)
    # List top contents
    for p in sorted(extract_dir.rglob('*'))[:20]:
        print(' ', p.relative_to(extract_dir))


if __name__ == '__main__':
    main()
