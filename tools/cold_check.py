"""Validate the release notebook and optionally execute into a new private directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT/'notebooks/petfinder_fundraising_model.ipynb'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', help='Run full training including image extraction')
    args = parser.parse_args()
    book = json.loads(BOOK.read_bytes())
    code = [''.join(c['source']) for c in book['cells'] if c['cell_type']=='code']
    for i, source in enumerate(code):
        compile(source, f'cell_{i}', 'exec')
    if "OUT_DIR = RUN_DIR / 'models'" not in code[0] or 'build_closer(' not in code[-1]:
        raise RuntimeError('Check export isolation and encoder before training')
    photo = (ROOT/'app/src/photo.js').read_text(encoding='utf8')
    wasm = ROOT/'app/vendor/onnxruntime/ort-wasm-simd-threaded.wasm'
    if hashlib.sha256(wasm.read_bytes()).hexdigest()[:16] not in photo:
        raise RuntimeError('Refresh the runtime cache key')
    print(len(code), 'code cells compiled. Runtime cache key verified.')
    if not args.execute:
        return
    if Path('/kaggle/input').exists() or not (ROOT/'data/petfinder-adoption-prediction/train_images').is_dir():
        raise RuntimeError('Requires the local training data and local output mode')
    import nbformat
    from nbclient import NotebookClient
    target = ROOT/'data/review'
    target.mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix='cold_',dir=target))
    print(run, flush=True)
    os.environ.pop('PETFINDER_CLEAN_TABLES', None)
    os.environ['PETFINDER_RUN_DIR'] = str(run)
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    nb = nbformat.read(BOOK, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == 'code':
            cell.outputs = []
            cell.execution_count = None
    def progress(cell, cell_index):
        if cell.cell_type == 'code':
            print(datetime.now().isoformat(timespec='seconds'), 'starting cell', cell_index, flush=True)
            nbformat.write(nb, run/BOOK.name)

    try:
        NotebookClient(nb, timeout=None, kernel_name='python3',
                       on_cell_start=progress).execute(cwd=str(BOOK.parent))
    finally:
        nbformat.write(nb, run/BOOK.name)
    for path in sorted((ROOT/'app/models').rglob('*')):
        if path.is_file():
            rel = path.relative_to(ROOT/'app/models')
            candidate = run/'models'/rel
            identical = candidate.exists() and candidate.read_bytes() == path.read_bytes()
            print(rel, 'identical' if identical else 'requires review')


if __name__ == '__main__':
    main()
