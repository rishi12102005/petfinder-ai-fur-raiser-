"""Rerun the notebook's photo folds and also save a photo-risk score for every listing photo (about 4 hours).

Runs the tracked notebook up to the end of the photo fold loop, so nothing is exported and app/ is not touched.
It adds one save per fold, and skips folds already saved, so a stopped run carries on where it was.
Output: data/review/multiphoto_run/ (private).

Usage: python tools/multiphoto_run.py
"""
import os
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'data/review/multiphoto_run'
AFTER = "    pet_distance.append("
START = "    assert not np.intersect1d(paw_groups[tr_idx], paw_groups[va_idx]).size\n"
END = "score_net = oof_net[:, 0] * 100"
SKIP = """    if RUN_DIR and (RUN_DIR / f'photos_{fold}.npz').exists():
        continue
"""
SAVE = """    if RUN_DIR:
        every = np.flatnonzero(np.isin(photo_row, va_pet))
        np.savez(RUN_DIR / f'photos_{fold}.npz', listing=va_pet, row=photo_row[every],
                 number=np.array([pet_photos[i][1] for i in every]),
                 shift=photo_logits(net, U_img, every)[:, RISK_OUT] - centre)
"""


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    book = nbformat.read(ROOT / 'notebooks/petfinder_fundraising_model.ipynb', 4)
    loop = next(i for i, c in enumerate(book.cells) if 'photo_shift[photo_row[first]] =' in c.source)
    source = book.cells[loop].source
    assert all(source.count(mark) == 1 for mark in (AFTER, START, END))
    book.cells[loop].source = source.split(END)[0].replace(AFTER, SAVE + AFTER).replace(START, SKIP + START)
    book.cells = book.cells[:loop + 1]
    os.environ.update(PETFINDER_RUN_DIR=str(RUN), OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1')

    def log(cell, cell_index):
        print(time.strftime('%T'), 'cell', cell_index, flush=True)

    client = NotebookClient(book, timeout=28800, kernel_name='python3', on_cell_start=log,
                            resources={'metadata': {'path': str(ROOT / 'notebooks')}})
    try:
        client.execute()
        print(time.strftime('%T'), 'DONE', flush=True)
    finally:
        nbformat.write(book, RUN / 'executed.ipynb')


if __name__ == '__main__':
    main()
